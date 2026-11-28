//! Integer-quantised linears of Hugging Face safetensors files: GPTQ (`qweight` / `qzeros` /
//! `scales` / `g_idx`), AWQ (GEMM layout) and compressed-tensors `pack-quantized`
//! (`weight_packed` / `weight_scale` / `weight_shape` / `weight_zero_point`).
//!
//! Everything here is arithmetic on byte slices. [`crate::loader::SafeTensors`] finds the tensor
//! groups ([`find`]), serves each linear as a virtual `<name>.weight` of shape `[out, in]` and
//! calls [`Plan::encode_rows`] per matrix (or row range), so memory stays bounded by one matrix.
//!
//! The values are re-packed into an engine type the kernels already run: 2/4-bit weights become
//! Q4_1 blocks (`d * q + m` with `d` the group scale and `m = -zero * d`, replicated over the
//! 32-wide blocks of a group), 8-bit symmetric ones Q8_0, and everything that does not fit (rows or
//! groups that are not a multiple of 32, `desc_act` column permutations, asymmetric 8-bit) BF16.
//! Scales are rounded to f16 and `-zero * d` too, so Q4_1 is bit-exact whenever those products fit
//! an f16 mantissa (always for symmetric weights) and otherwise off by at most 2^-11 relative.
use crate::lowprec::{f32_to_f16, push_bf16};
use crate::quant::{DType, f16_to_f32};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

type Res<T> = Result<T, String>;

/// Which family of checkpoints a tensor group belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `qweight` `[in/pack, out]` packed along the input, `qzeros` `[groups, out/pack]`, `scales` `[groups, out]`.
    Gptq,
    /// `qweight` `[in, out/8]` with the interleaved nibble order, `qzeros` `[groups, out/8]`, `scales` `[groups, out]`.
    Awq,
    /// compressed-tensors: `weight_packed` `[out, in/pack]` (values offset by `2^(bits-1)`), `weight_scale` `[out, groups]`.
    Packed,
}

/// `AWQ_POS[c]`: the nibble of a 32-bit word that holds output column `c % 8` (AutoAWQ packs the
/// columns in the order 0, 2, 4, 6, 1, 3, 5, 7).
const AWQ_POS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// What was found for one quantised linear.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub layout: Layout,
    pub bits: u32,
    /// output features (rows of the served `[out, in]` matrix)
    pub rows: usize,
    /// input features
    pub cols: usize,
    pub groups: usize,
    pub group: usize,
    /// `g_idx` is not the plain `i / group` and has to be applied per column
    pub perm: bool,
    /// added to the stored GPTQ zero points (1 for the v1 format, 0 for `gptq_v2`)
    pub zshift: i32,
    /// compressed-tensors zero points are packed along the groups instead of the output rows
    pub zp_cols: bool,
    /// the checkpoint says the zero point is the middle of the range (8-bit then fits Q8_0)
    pub sym: bool,
    pub zeros: Option<String>,
    pub scales: String,
    pub g_idx: Option<String>,
}

/// The raw tensors of one linear, read whole.
pub struct Parts {
    pub qweight: Vec<u8>,
    pub qzeros: Option<Vec<u8>>,
    pub scales: Vec<f32>,
    pub g_idx: Option<Vec<i32>>,
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

impl Plan {
    fn pack(&self) -> usize {
        32 / self.bits as usize
    }
    fn mask(&self) -> u32 {
        (1u32 << self.bits) - 1
    }
    fn mid(&self) -> i32 {
        1 << (self.bits - 1)
    }
    fn zero_words(&self) -> usize {
        match self.layout {
            Layout::Gptq => self.groups * (self.rows / self.pack()),
            Layout::Awq => self.groups * (self.rows / 8),
            Layout::Packed if self.zp_cols => self.rows * self.groups.div_ceil(self.pack()),
            Layout::Packed => (self.rows / self.pack()) * self.groups,
        }
    }
    /// The stored type the served bytes have.
    pub fn dtype(&self) -> DType {
        let aligned = self.cols.is_multiple_of(32) && self.group.is_multiple_of(32) && !self.perm;
        match self.bits {
            2 | 4 if aligned => DType::Q4_1,
            8 if aligned && self.sym => DType::Q8_0,
            _ => DType::BF16,
        }
    }
    /// Check that the tensors have the sizes the plan expects.
    pub fn check(&self, p: &Parts) -> Res<()> {
        let want = |n: usize| n.checked_mul(4);
        if Some(p.qweight.len()) != want(self.rows * self.cols / self.pack()) {
            return Err("qweight has the wrong size".into());
        }
        match (&p.qzeros, &self.zeros) {
            (Some(z), Some(_)) if Some(z.len()) == want(self.zero_words()) => {}
            (None, None) => {}
            _ => return Err("qzeros has the wrong size".into()),
        }
        if p.scales.len() != self.groups * self.rows {
            return Err("scales has the wrong size".into());
        }
        if let Some(g) = &p.g_idx
            && self.perm
            && (g.len() != self.cols || g.iter().any(|v| *v < 0 || *v as usize >= self.groups))
        {
            return Err(format!(
                "g_idx must hold {} group numbers below {}",
                self.cols, self.groups
            ));
        }
        if self.perm && p.g_idx.is_none() {
            return Err("g_idx is missing".into());
        }
        Ok(())
    }
    fn qval(&self, qw: &[u8], o: usize, i: usize) -> u32 {
        let (b, pack) = (self.bits as usize, self.pack());
        match self.layout {
            Layout::Gptq => {
                (word(qw, (i / pack) * self.rows + o) >> ((i % pack) * b)) & self.mask()
            }
            Layout::Awq => (word(qw, i * (self.rows / 8) + o / 8) >> (AWQ_POS[o % 8] * 4)) & 15,
            Layout::Packed => {
                (word(qw, o * (self.cols / pack) + i / pack) >> ((i % pack) * b)) & self.mask()
            }
        }
    }
    fn zval(&self, z: Option<&[u8]>, o: usize, g: usize) -> i32 {
        let (b, pack) = (self.bits as usize, self.pack());
        let Some(z) = z else { return self.mid() };
        let m = self.mask();
        match self.layout {
            Layout::Gptq => {
                ((word(z, g * (self.rows / pack) + o / pack) >> ((o % pack) * b)) & m) as i32
                    + self.zshift
            }
            Layout::Awq => {
                ((word(z, g * (self.rows / 8) + o / 8) >> (AWQ_POS[o % 8] * 4)) & 15) as i32
            }
            Layout::Packed if self.zp_cols => {
                let per = self.groups.div_ceil(pack);
                ((word(z, o * per + g / pack) >> ((g % pack) * b)) & m) as i32
            }
            Layout::Packed => {
                ((word(z, (o / pack) * self.groups + g) >> ((o % pack) * b)) & m) as i32
            }
        }
    }
    fn sval(&self, p: &Parts, o: usize, g: usize) -> f32 {
        match self.layout {
            Layout::Packed => p.scales[o * self.groups + g],
            _ => p.scales[g * self.rows + o],
        }
    }
    /// Quantised values, zero points and scales of every input column of output row `o`.
    fn decode_row(&self, p: &Parts, o: usize, q: &mut [u32], z: &mut [i32], s: &mut [f32]) {
        let mut last = usize::MAX;
        let (mut zg, mut sg) = (0, 0.0);
        for i in 0..self.cols {
            let g = match (&p.g_idx, self.perm) {
                (Some(gi), true) => gi[i] as usize,
                _ => i / self.group,
            };
            if g != last {
                last = g;
                zg = self.zval(p.qzeros.as_deref(), o, g);
                sg = self.sval(p, o, g);
            }
            q[i] = self.qval(&p.qweight, o, i);
            z[i] = zg;
            s[i] = sg;
        }
    }
    fn span(&self, first: usize, n: usize) -> Res<()> {
        if first.checked_add(n).is_none_or(|e| e > self.rows) {
            return Err(format!(
                "rows {first}+{n} are past the end ({} rows)",
                self.rows
            ));
        }
        Ok(())
    }
    /// Rows `first..first+n` as f32: `(q - zero) * scale`. This is the reference every packed form is held to.
    pub fn dequantise_rows(&self, p: &Parts, first: usize, n: usize) -> Res<Vec<f32>> {
        self.check(p)?;
        self.span(first, n)?;
        let mut out = Vec::with_capacity(n * self.cols);
        let (mut q, mut z, mut s) = (
            vec![0u32; self.cols],
            vec![0i32; self.cols],
            vec![0f32; self.cols],
        );
        for o in first..first + n {
            self.decode_row(p, o, &mut q, &mut z, &mut s);
            out.extend((0..self.cols).map(|i| (q[i] as i32 - z[i]) as f32 * s[i]));
        }
        Ok(out)
    }
    /// Rows `first..first+n` in the stored type [`Plan::dtype`].
    pub fn encode_rows(&self, p: &Parts, first: usize, n: usize) -> Res<Vec<u8>> {
        let dt = self.dtype();
        if dt == DType::BF16 {
            let mut out = Vec::new();
            push_bf16(&self.dequantise_rows(p, first, n)?, &mut out);
            return Ok(out);
        }
        self.check(p)?;
        self.span(first, n)?;
        let mut out = Vec::new();
        let (mut q, mut z, mut s) = (
            vec![0u32; self.cols],
            vec![0i32; self.cols],
            vec![0f32; self.cols],
        );
        for o in first..first + n {
            self.decode_row(p, o, &mut q, &mut z, &mut s);
            for b in 0..self.cols / 32 {
                let i0 = b * 32;
                let dh = f32_to_f16(s[i0]);
                let d = f16_to_f32(dh);
                if !d.is_finite() {
                    return Err(format!("scale {} does not fit a half float", s[i0]));
                }
                out.extend_from_slice(&dh.to_le_bytes());
                if dt == DType::Q4_1 {
                    let mh = f32_to_f16(-(z[i0] as f32) * d);
                    out.extend_from_slice(&mh.to_le_bytes());
                    for j in 0..16 {
                        out.push((q[i0 + j] | (q[i0 + j + 16] << 4)) as u8);
                    }
                } else {
                    for i in i0..i0 + 32 {
                        let v = q[i] as i32 - z[i];
                        if !(-128..=127).contains(&v) {
                            return Err(format!(
                                "8-bit value {v} does not fit Q8_0 (the zero point is not the middle of the range)"
                            ));
                        }
                        out.push(v as i8 as u8);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Dequantise a whole linear to `[out, in]` f32 (the reference implementation).
pub fn dequantise(plan: &Plan, parts: &Parts) -> Res<Vec<f32>> {
    plan.dequantise_rows(parts, 0, plan.rows)
}

// ------------------------------------------------------------------------------------- config

/// The parts of `quantization_config` that matter here.
#[derive(Clone, Debug, Default)]
pub struct QCfg {
    pub method: Option<String>,
    pub bits: Option<u32>,
    pub group_size: Option<i64>,
    pub sym: Option<bool>,
    pub desc_act: Option<bool>,
    /// `checkpoint_format: gptq_v2`: zero points are stored as they are, not minus one
    pub v2: bool,
    /// AWQ `version: gemv`, which is laid out differently and not supported
    pub awq_gemv: bool,
}

impl QCfg {
    pub fn from_config(cfg: &Value) -> QCfg {
        let Some(qc) = [Some(cfg), cfg.get("text_config")]
            .into_iter()
            .flatten()
            .find_map(|c| {
                c.get("quantization_config")
                    .or_else(|| c.get("compression_config"))
            })
        else {
            return QCfg::default();
        };
        // compressed-tensors keeps the numbers under config_groups.<name>.weights
        let w = qc
            .get("config_groups")
            .and_then(Value::as_object)
            .and_then(|g| g.values().find_map(|v| v.get("weights")));
        let pick = |k: &str, wk: &str| qc.get(k).or_else(|| w.and_then(|w| w.get(wk)));
        let s = |k: &str| qc.get(k).and_then(Value::as_str).map(str::to_lowercase);
        QCfg {
            method: s("quant_method"),
            bits: pick("bits", "num_bits")
                .and_then(Value::as_u64)
                .map(|b| b as u32),
            group_size: pick("group_size", "group_size").and_then(Value::as_i64),
            sym: pick("sym", "symmetric").and_then(Value::as_bool),
            desc_act: qc.get("desc_act").and_then(Value::as_bool),
            v2: s("checkpoint_format").is_some_and(|f| f.contains("v2")),
            awq_gemv: s("version").is_some_and(|v| v.starts_with("gemv")),
        }
    }
    /// The `config.json` next to a model file or in a model folder.
    pub fn from_dir(path: &Path) -> QCfg {
        let dir = if path.is_dir() {
            Some(path)
        } else {
            path.parent()
        };
        dir.and_then(|d| std::fs::read(d.join("config.json")).ok())
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .map(|j| QCfg::from_config(&j))
            .unwrap_or_default()
    }
}

// --------------------------------------------------------------------------------- discovery

/// What a safetensors element type is, as far as finding groups is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    I32,
    I64,
    Float,
    Other,
}
/// Shape and element type of one stored tensor.
#[derive(Clone, Debug)]
pub struct Meta {
    pub shape: Vec<u64>,
    pub elem: Elem,
}
/// One quantised linear: the virtual weight, its main tensor and the tensors that only exist as its parts.
pub struct Found {
    pub name: String,
    pub qweight: String,
    pub plan: Plan,
    pub hidden: Vec<String>,
}

fn dims2(n: &str, m: &Meta) -> Res<(usize, usize)> {
    match m.shape[..] {
        [a, b] if a > 0 && b > 0 => Ok((a as usize, b as usize)),
        _ => Err(format!(
            "{n} must be a non-empty matrix, found {:?}",
            m.shape
        )),
    }
}
fn want<'a>(meta: &'a HashMap<String, Meta>, n: &str, elem: Elem, what: &str) -> Res<&'a Meta> {
    let m = meta
        .get(n)
        .ok_or_else(|| format!("{n} is missing ({what})"))?;
    if m.elem != elem {
        return Err(format!("{n} has the wrong element type for {what}"));
    }
    Ok(m)
}

fn group_len(cols: usize, groups: usize, cfg: Option<i64>) -> Res<usize> {
    if groups == 0 || !cols.is_multiple_of(groups) {
        return Err(format!("{groups} scale groups do not divide {cols} inputs"));
    }
    let g = cols / groups;
    if groups > 1
        && let Some(c) = cfg.filter(|c| *c > 0)
        && c as usize != g
    {
        return Err(format!(
            "the scales imply group size {g}, the config says {c}"
        ));
    }
    Ok(g)
}

fn bits_of(pack: usize) -> Res<u32> {
    if pack == 0 || 32 % pack != 0 || ![2, 4, 8].contains(&(32 / pack)) {
        return Err(format!(
            "{pack} values per 32-bit word is not a supported width (2, 4 and 8 bits are)"
        ));
    }
    Ok(32 / pack as u32)
}

/// Find every GPTQ / AWQ / compressed-tensors linear in `meta`. `read` returns the bytes of a
/// (small) tensor: `g_idx` and `weight_shape` are looked at while opening.
pub fn find(
    meta: &HashMap<String, Meta>,
    cfg: &QCfg,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Vec<Found>> {
    let mut names: Vec<&String> = meta.keys().collect();
    names.sort_unstable();
    let mut out = vec![];
    for n in names {
        let (base, packed) = match (n.strip_suffix(".qweight"), n.strip_suffix(".weight_packed")) {
            (Some(b), _) => (b, false),
            (_, Some(b)) => (b, true),
            _ => continue,
        };
        if meta[n].elem != Elem::I32 {
            continue;
        }
        let wn = format!("{base}.weight");
        if meta.contains_key(&wn) {
            continue;
        }
        let r = if packed {
            plan_packed(base, meta, cfg, read)
        } else {
            plan_int(base, meta, cfg, read)
        };
        let (plan, hidden) = r.map_err(|e| format!("{n}: {e}"))?;
        let mut hidden = hidden;
        hidden.push(n.clone());
        out.push(Found {
            name: wn,
            qweight: n.clone(),
            plan,
            hidden,
        });
    }
    Ok(out)
}

type Planned = (Plan, Vec<String>);

fn plan_int(
    base: &str,
    meta: &HashMap<String, Meta>,
    cfg: &QCfg,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Planned> {
    let q = want(meta, &format!("{base}.qweight"), Elem::I32, "qweight")?;
    let (qr, qc) = dims2("qweight", q)?;
    let sn = format!("{base}.scales");
    let s = want(meta, &sn, Elem::Float, "scales")?;
    let (groups, out) = dims2("scales", s)?;
    let zn = format!("{base}.qzeros");
    let zm = match meta.get(&zn) {
        Some(m) if m.elem == Elem::I32 => Some(m),
        Some(_) => return Err("qzeros must be I32".into()),
        None => None,
    };
    let zeros = zm.map(|_| zn.clone());
    let awq = qc != out;
    let mut hidden = vec![sn.clone()];
    hidden.extend(zeros.clone());
    let (layout, bits, cols) = if !awq {
        let bits = match zm {
            Some(z) => {
                let (zg, zc) = dims2("qzeros", z)?;
                if zg != groups || zc == 0 || !out.is_multiple_of(zc) {
                    return Err(format!(
                        "qzeros {:?} does not match scales {:?}",
                        z.shape, s.shape
                    ));
                }
                bits_of(out / zc)?
            }
            None => cfg
                .bits
                .filter(|b| [2, 4, 8].contains(b))
                .ok_or("no qzeros and no usable `bits` in the config")?,
        };
        if cfg.bits.is_some_and(|b| b != bits) {
            return Err(format!(
                "the file is {bits}-bit, the config says {:?}",
                cfg.bits
            ));
        }
        if !out.is_multiple_of(32 / bits as usize) {
            return Err("the output size is not a multiple of the pack size".into());
        }
        (Layout::Gptq, bits, qr * (32 / bits as usize))
    } else {
        if out != qc * 8 {
            return Err(format!(
                "qweight {:?} and scales {:?} fit neither GPTQ nor AWQ",
                q.shape, s.shape
            ));
        }
        if cfg.awq_gemv {
            return Err("AWQ `gemv` packing is not supported (only `gemm`)".into());
        }
        if cfg.bits.is_some_and(|b| b != 4) {
            return Err("AWQ is 4-bit only".into());
        }
        if let Some(z) = zm
            && (dims2("qzeros", z)? != (groups, qc))
        {
            return Err(format!("qzeros {:?} must be [{groups}, {qc}]", z.shape));
        }
        (Layout::Awq, 4, qr)
    };
    let group = group_len(cols, groups, cfg.group_size)?;
    let gn = format!("{base}.g_idx");
    let mut g_idx = None;
    let mut perm = false;
    if meta.contains_key(&gn) {
        hidden.push(gn.clone());
        if layout == Layout::Gptq && cfg.desc_act != Some(false) {
            if meta[&gn].elem != Elem::I32 || meta[&gn].shape != [cols as u64] {
                return Err(format!("g_idx must be I32 [{cols}]"));
            }
            let b = read(&gn)?;
            perm = b
                .chunks_exact(4)
                .enumerate()
                .any(|(i, c)| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) != (i / group) as i32);
            if perm {
                g_idx = Some(gn);
            }
        }
    }
    let plan = Plan {
        layout,
        bits,
        rows: out,
        cols,
        groups,
        group,
        perm,
        zshift: i32::from(layout == Layout::Gptq && !cfg.v2),
        zp_cols: false,
        sym: cfg.sym == Some(true),
        zeros,
        scales: sn,
        g_idx,
    };
    Ok((plan, hidden))
}

fn plan_packed(
    base: &str,
    meta: &HashMap<String, Meta>,
    cfg: &QCfg,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Planned> {
    let q = want(
        meta,
        &format!("{base}.weight_packed"),
        Elem::I32,
        "weight_packed",
    )?;
    let (rows, pc) = dims2("weight_packed", q)?;
    let sn = format!("{base}.weight_scale");
    let sm = want(meta, &sn, Elem::Float, "weight_scale")?;
    let shn = format!("{base}.weight_shape");
    let shm = meta.get(&shn).ok_or_else(|| format!("{shn} is missing"))?;
    let b = read(&shn)?;
    let dims: Vec<u64> = match shm.elem {
        Elem::I32 => b
            .chunks_exact(4)
            .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        Elem::I64 => b
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
        _ => return Err("weight_shape must be an integer tensor".into()),
    };
    let [r, cols] = dims[..] else {
        return Err("weight_shape must hold [out, in]".into());
    };
    let cols = cols as usize;
    if r as usize != rows || cols == 0 || !cols.is_multiple_of(pc) {
        return Err(format!(
            "weight_shape {dims:?} does not match weight_packed {:?}",
            q.shape
        ));
    }
    let bits = bits_of(cols / pc)?;
    if cfg.bits.is_some_and(|b| b != bits) {
        return Err(format!(
            "the file is {bits}-bit, the config says {:?}",
            cfg.bits
        ));
    }
    let groups = match sm.shape[..] {
        [a, g] if a as usize == rows && g > 0 => g as usize,
        _ => {
            return Err(format!(
                "weight_scale must be [{rows}, groups], found {:?}",
                sm.shape
            ));
        }
    };
    let group = group_len(cols, groups, cfg.group_size)?;
    let zn = format!("{base}.weight_zero_point");
    let mut hidden = vec![sn.clone(), shn];
    let mut zeros = None;
    let mut zp_cols = false;
    if let Some(z) = meta.get(&zn) {
        if z.elem != Elem::I32 {
            return Err("weight_zero_point must be I32 (packed)".into());
        }
        let pack = (32 / bits) as u64;
        let by_rows = [(rows as u64).div_ceil(pack), groups as u64];
        let by_cols = [rows as u64, (groups as u64).div_ceil(pack)];
        if z.shape == by_rows && rows.is_multiple_of(pack as usize) {
            zp_cols = false;
        } else if z.shape == by_cols {
            zp_cols = true;
        } else {
            return Err(format!(
                "weight_zero_point {:?} fits neither {by_rows:?} nor {by_cols:?}",
                z.shape
            ));
        }
        hidden.push(zn.clone());
        zeros = Some(zn);
    }
    let plan = Plan {
        layout: Layout::Packed,
        bits,
        rows,
        cols,
        groups,
        group,
        perm: false,
        zshift: 0,
        zp_cols,
        sym: zeros.is_none(),
        zeros,
        scales: sn,
        g_idx: None,
    };
    Ok((plan, hidden))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::{SafeTensors, TensorSource};
    use crate::moe::RangeSource;
    use crate::quant::dequantize;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct T(String, &'static str, Vec<usize>, Vec<u8>);

    fn tmpdir() -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "engine-gptq-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn write(path: &Path, ts: &[T]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0;
        for T(n, dt, shape, b) in ts {
            hdr.insert(
                n.clone(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + b.len()]}),
            );
            off += b.len();
        }
        let h = serde_json::to_vec(&hdr).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        for x in ts {
            f.extend(&x.3);
        }
        std::fs::write(path, f).unwrap();
    }
    fn i32b(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn f16b(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| f32_to_f16(*x).to_le_bytes())
            .collect()
    }
    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// A synthetic quantised linear: the integers, zero points, scales (few mantissa bits, so every
    /// product below is exact) and the float matrix `(q - z) * s` computed straight from them.
    struct Lin {
        out: usize,
        inn: usize,
        bits: u32,
        group: usize,
        /// group of every input column
        gidx: Vec<usize>,
        q: Vec<Vec<u32>>,
        z: Vec<Vec<u32>>,
        s: Vec<Vec<f32>>,
        want: Vec<f32>,
    }
    fn lin(
        r: &mut Rng,
        out: usize,
        inn: usize,
        bits: u32,
        group: usize,
        (sym, desc, pow2_scale): (bool, bool, bool),
    ) -> Lin {
        let groups = inn / group;
        let mask = (1u32 << bits) - 1;
        let mut gidx: Vec<usize> = (0..inn).map(|i| i / group).collect();
        if desc {
            // a permutation of the columns, as act-order produces
            for i in (1..inn).rev() {
                let j = r.below(i as u32 + 1) as usize;
                gidx.swap(i, j);
            }
        }
        let q: Vec<Vec<u32>> = (0..out)
            .map(|_| (0..inn).map(|_| r.below(mask + 1)).collect())
            .collect();
        let z: Vec<Vec<u32>> = (0..groups)
            .map(|_| {
                (0..out)
                    .map(|_| {
                        if sym {
                            1 << (bits - 1)
                        } else {
                            1 + r.below(mask)
                        }
                    })
                    .collect()
            })
            .collect();
        let s: Vec<Vec<f32>> = (0..groups)
            .map(|_| {
                (0..out)
                    .map(|_| {
                        let e = 2f32.powi(r.below(5) as i32 - 6);
                        if pow2_scale {
                            e
                        } else {
                            (1 + r.below(100)) as f32 / 64.0 * e
                        }
                    })
                    .collect()
            })
            .collect();
        let mut want = vec![];
        for o in 0..out {
            for i in 0..inn {
                let g = gidx[i];
                want.push((q[o][i] as f32 - z[g][o] as f32) * s[g][o]);
            }
        }
        Lin {
            out,
            inn,
            bits,
            group,
            gidx,
            q,
            z,
            s,
            want,
        }
    }

    /// GPTQ tensors as AutoGPTQ writes them (zero points minus one unless `v2`).
    fn gptq_tensors(l: &Lin, name: &str, v2: bool, with_g: bool) -> Vec<T> {
        let pack = 32 / l.bits as usize;
        let groups = l.inn / l.group;
        let mut qw = vec![0u32; l.inn / pack * l.out];
        for o in 0..l.out {
            for i in 0..l.inn {
                qw[(i / pack) * l.out + o] |= l.q[o][i] << ((i % pack) as u32 * l.bits);
            }
        }
        let mut qz = vec![0u32; groups * l.out / pack];
        for (g, zr) in l.z.iter().enumerate() {
            for (o, z) in zr.iter().enumerate() {
                let stored = if v2 { *z } else { z - 1 };
                qz[g * (l.out / pack) + o / pack] |= stored << ((o % pack) as u32 * l.bits);
            }
        }
        let sc: Vec<f32> = l.s.iter().flatten().copied().collect();
        let mut v = vec![
            T(
                format!("{name}.qweight"),
                "I32",
                vec![l.inn / pack, l.out],
                i32b(&qw),
            ),
            T(
                format!("{name}.qzeros"),
                "I32",
                vec![groups, l.out / pack],
                i32b(&qz),
            ),
            T(
                format!("{name}.scales"),
                "F16",
                vec![groups, l.out],
                f16b(&sc),
            ),
        ];
        if with_g {
            let g: Vec<u32> = l.gidx.iter().map(|g| *g as u32).collect();
            v.push(T(format!("{name}.g_idx"), "I32", vec![l.inn], i32b(&g)));
        }
        v
    }
    /// AWQ tensors: packed along the output, nibble order 0 2 4 6 1 3 5 7.
    fn awq_tensors(l: &Lin, name: &str) -> Vec<T> {
        let order = [0usize, 2, 4, 6, 1, 3, 5, 7];
        let groups = l.inn / l.group;
        let pk = |get: &dyn Fn(usize) -> u32, n: usize| -> Vec<u32> {
            (0..n / 8)
                .map(|c| (0..8).fold(0u32, |w, p| w | (get(c * 8 + order[p]) << (p as u32 * 4))))
                .collect()
        };
        let mut qw = vec![];
        for i in 0..l.inn {
            qw.extend(pk(&|o| l.q[o][i], l.out));
        }
        let mut qz = vec![];
        for g in 0..groups {
            qz.extend(pk(&|o| l.z[g][o], l.out));
        }
        let sc: Vec<f32> = l.s.iter().flatten().copied().collect();
        vec![
            T(
                format!("{name}.qweight"),
                "I32",
                vec![l.inn, l.out / 8],
                i32b(&qw),
            ),
            T(
                format!("{name}.qzeros"),
                "I32",
                vec![groups, l.out / 8],
                i32b(&qz),
            ),
            T(
                format!("{name}.scales"),
                "F16",
                vec![groups, l.out],
                f16b(&sc),
            ),
        ]
    }

    fn decode(raw: &crate::loader::RawTensor) -> Vec<f32> {
        let mut v = vec![];
        dequantize(raw.dtype, raw.bytes.as_slice(), raw.rows * raw.cols, &mut v).unwrap();
        v
    }

    /// Open a one-linear file and check every way of reading it against the float reference.
    fn check_served(ts: Vec<T>, cfg: &str, l: &Lin, dtype: DType) {
        let d = tmpdir();
        write(&d.join("model.safetensors"), &ts);
        std::fs::write(d.join("config.json"), cfg).unwrap();
        let st = SafeTensors::open(&d).unwrap();
        let w = "m.weight";
        assert!(st.has(w));
        let info: Vec<_> = st.infos().into_iter().collect();
        assert_eq!(info.len(), 1, "companions stay hidden: {info:?}");
        assert_eq!(info[0].name, w);
        assert_eq!(info[0].dims, vec![l.out as u64, l.inn as u64]);
        assert_eq!(info[0].dtype, dtype);
        let raw = st.read_raw(w, false).unwrap().unwrap();
        assert_eq!((raw.dtype, raw.rows, raw.cols), (dtype, l.out, l.inn));
        assert_eq!(decode(&raw), l.want, "raw bytes decode to the reference");
        assert_eq!(st.read(w).unwrap(), l.want, "f32 read");
        // a row range, as one expert / one slice is read
        let (r0, n) = (1usize, l.out - 2);
        let part = st
            .read_range_raw(w, r0 * l.inn, n, l.inn, false)
            .unwrap()
            .unwrap();
        assert_eq!(decode(&part), l.want[r0 * l.inn..(r0 + n) * l.inn]);
        assert_eq!(
            st.read_range(w, r0 * l.inn, n * l.inn).unwrap(),
            l.want[r0 * l.inn..(r0 + n) * l.inn]
        );
    }

    fn cfg(bits: u32, group: usize, sym: bool, desc: bool, extra: &str) -> String {
        format!(
            r#"{{"model_type":"llama","quantization_config":{{"quant_method":"gptq","bits":{bits},"group_size":{group},"sym":{sym},"desc_act":{desc}{extra}}}}}"#
        )
    }

    #[test]
    fn gptq_4bit_every_group_size_sym_and_asym_is_exact() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        for group in [32, 64, 128] {
            for sym in [true, false] {
                let l = lin(&mut r, 24, 256, 4, group, (sym, false, false));
                check_served(
                    gptq_tensors(&l, "m", false, true),
                    &cfg(4, group, sym, false, ""),
                    &l,
                    DType::Q4_1,
                );
                // the same without a config: everything is inferred from the shapes
                let l = lin(&mut r, 16, 128, 4, group.min(128), (sym, false, false));
                let d = tmpdir();
                write(
                    &d.join("m.safetensors"),
                    &gptq_tensors(&l, "m", false, false),
                );
                let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
                assert_eq!(
                    decode(&st.read_raw("m.weight", false).unwrap().unwrap()),
                    l.want
                );
            }
        }
    }

    #[test]
    fn gptq_2_and_8_bit() {
        let mut r = Rng(77);
        let l = lin(&mut r, 16, 128, 2, 64, (false, false, false));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(2, 64, false, false, ""),
            &l,
            DType::Q4_1,
        );
        // symmetric 8-bit fits Q8_0
        let l = lin(&mut r, 8, 128, 8, 32, (true, false, false));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(8, 32, true, false, ""),
            &l,
            DType::Q8_0,
        );
        // asymmetric 8-bit goes to BF16 (power-of-two scales keep it exact)
        let l = lin(&mut r, 8, 128, 8, 64, (false, false, true));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(8, 64, false, false, ""),
            &l,
            DType::BF16,
        );
    }

    #[test]
    fn gptq_v2_zero_points_are_not_shifted() {
        let mut r = Rng(5);
        let l = lin(&mut r, 8, 64, 4, 32, (false, false, false));
        check_served(
            gptq_tensors(&l, "m", true, false),
            &cfg(4, 32, false, false, r#","checkpoint_format":"gptq_v2""#),
            &l,
            DType::Q4_1,
        );
    }

    #[test]
    fn desc_act_permutation_is_applied_per_column_in_bf16() {
        let mut r = Rng(99);
        for bits in [4, 8] {
            // power-of-two scales: the BF16 fallback is exact
            let l = lin(&mut r, 16, 128, bits, 32, (false, true, true));
            assert!(l.gidx.iter().enumerate().any(|(i, g)| *g != i / 32));
            check_served(
                gptq_tensors(&l, "m", false, true),
                &cfg(bits, 32, false, true, ""),
                &l,
                DType::BF16,
            );
        }
        // desc_act with a g_idx that is the identity layout stays Q4_1
        let l = lin(&mut r, 8, 64, 4, 32, (false, false, false));
        check_served(
            gptq_tensors(&l, "m", false, true),
            &cfg(4, 32, false, true, ""),
            &l,
            DType::Q4_1,
        );
    }

    #[test]
    fn awq_interleave_order() {
        let mut r = Rng(31337);
        for group in [32, 128] {
            let l = lin(&mut r, 24, 256, 4, group, (false, false, false));
            // zero points of AWQ are stored as they are, so they may be 0
            let mut l = l;
            for zr in l.z.iter_mut() {
                zr[0] = 0;
            }
            let (out, inn) = (l.out, l.inn);
            for o in 0..out {
                for i in 0..inn {
                    let g = l.gidx[i];
                    l.want[o * inn + i] = (l.q[o][i] as f32 - l.z[g][o] as f32) * l.s[g][o];
                }
            }
            check_served(
                awq_tensors(&l, "m"),
                &format!(
                    r#"{{"model_type":"llama","quantization_config":{{"quant_method":"awq","bits":4,"group_size":{group},"version":"gemm","zero_point":true}}}}"#
                ),
                &l,
                DType::Q4_1,
            );
        }
        // the order really matters: reading it as plain order must differ
        let l = lin(&mut r, 8, 32, 4, 32, (false, false, false));
        let mut ts = awq_tensors(&l, "m");
        // a "plain order" file of the same values decodes differently
        let plain: Vec<u32> = (0..32)
            .flat_map(|i| [(0..8).fold(0u32, |w, p| w | (l.q[p][i] << (p as u32 * 4)))])
            .collect();
        ts[0].3 = i32b(&plain);
        let d = tmpdir();
        write(&d.join("m.safetensors"), &ts);
        let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
        assert_ne!(st.read("m.weight").unwrap(), l.want);
    }

    #[test]
    fn compressed_tensors_symmetric_and_asymmetric() {
        let mut r = Rng(4242);
        for (bits, sym, dt) in [
            (4u32, true, DType::Q4_1),
            (4, false, DType::Q4_1),
            (8, true, DType::Q8_0),
        ] {
            let l = lin(&mut r, 16, 128, bits, 32, (sym, false, false));
            let pack = 32 / bits as usize;
            let groups = 128 / 32;
            let mut wp = vec![0u32; 16 * 128 / pack];
            for o in 0..16 {
                for i in 0..128 {
                    wp[o * (128 / pack) + i / pack] |= l.q[o][i] << ((i % pack) as u32 * bits);
                }
            }
            // scales are [out, groups]
            let mut sc = vec![];
            for o in 0..16 {
                for g in 0..groups {
                    sc.push(l.s[g][o]);
                }
            }
            let mut ts = vec![
                T(
                    "m.weight_packed".into(),
                    "I32",
                    vec![16, 128 / pack],
                    i32b(&wp),
                ),
                T("m.weight_scale".into(), "F16", vec![16, groups], f16b(&sc)),
                T(
                    "m.weight_shape".into(),
                    "I64",
                    vec![2],
                    [16u64, 128].iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
            ];
            if !sym {
                // packed along the output rows, [out/pack, groups]
                let mut zp = vec![0u32; 16 / pack * groups];
                for g in 0..groups {
                    for o in 0..16 {
                        zp[(o / pack) * groups + g] |= l.z[g][o] << ((o % pack) as u32 * bits);
                    }
                }
                ts.push(T(
                    "m.weight_zero_point".into(),
                    "I32",
                    vec![16 / pack, groups],
                    i32b(&zp),
                ));
            }
            check_served(
                ts,
                &format!(
                    r#"{{"model_type":"llama","quantization_config":{{"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{{"group_0":{{"weights":{{"num_bits":{bits},"group_size":32,"symmetric":{sym}}}}}}}}}}}"#
                ),
                &l,
                dt,
            );
        }
    }

    #[test]
    fn per_expert_names_work_and_real_weights_win() {
        let mut r = Rng(8);
        let a = lin(&mut r, 8, 64, 4, 32, (true, false, false));
        let b = lin(&mut r, 8, 64, 4, 32, (true, false, false));
        let mut ts = gptq_tensors(&a, "moe.experts.0.w1", false, false);
        ts.extend(gptq_tensors(&b, "moe.experts.1.w1", false, false));
        ts.push(T("plain.weight".into(), "F32", vec![2], f32b(&[1.0, 2.0])));
        let d = tmpdir();
        write(&d.join("model.safetensors"), &ts);
        let st = SafeTensors::open(&d).unwrap();
        assert_eq!(st.infos().len(), 3);
        assert_eq!(st.read("moe.experts.0.w1.weight").unwrap(), a.want);
        assert_eq!(st.read("moe.experts.1.w1.weight").unwrap(), b.want);
        assert_eq!(st.read("plain.weight").unwrap(), vec![1.0, 2.0]);
        // a real `.weight` next to a qweight wins; the quantised tensors stay unused
        let mut ts = gptq_tensors(&a, "x", false, false);
        ts.push(T("x.weight".into(), "F32", vec![1, 1], f32b(&[5.0])));
        write(&d.join("model.safetensors"), &ts);
        let st = SafeTensors::open(&d).unwrap();
        assert_eq!(st.read("x.weight").unwrap(), vec![5.0]);
    }

    #[test]
    fn unaligned_shapes_fall_back_to_bf16() {
        let mut r = Rng(12);
        // 48 inputs: not a multiple of 32; group 16
        let l = lin(&mut r, 8, 48, 4, 16, (true, false, true));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(4, 16, true, false, ""),
            &l,
            DType::BF16,
        );
    }

    #[test]
    fn arbitrary_scales_are_close() {
        let mut r = Rng(2024);
        let l = lin(&mut r, 16, 128, 4, 128, (false, false, false));
        let mut l2 = l;
        // scales with a full f16 mantissa: -zero * scale is rounded to f16
        for sr in l2.s.iter_mut() {
            for s in sr.iter_mut() {
                *s = f16_to_f32(f32_to_f16(0.01 + (r.below(1000) as f32) / 3000.0));
            }
        }
        for o in 0..16 {
            for i in 0..128 {
                l2.want[o * 128 + i] = (l2.q[o][i] as f32 - l2.z[0][o] as f32) * l2.s[0][o];
            }
        }
        let d = tmpdir();
        write(
            &d.join("m.safetensors"),
            &gptq_tensors(&l2, "m", false, false),
        );
        let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
        let got = decode(&st.read_raw("m.weight", false).unwrap().unwrap());
        for (k, (g, w)) in got.iter().zip(&l2.want).enumerate() {
            let s = l2.s[0][k / 128];
            assert!((g - w).abs() <= 16.0 * s / 1024.0, "{g} vs {w}");
        }
    }

    #[test]
    fn malformed_tensors_are_errors() {
        let mut r = Rng(3);
        let l = lin(&mut r, 8, 64, 4, 32, (false, false, false));
        let open = |ts: Vec<T>, cfg: Option<&str>| {
            let d = tmpdir();
            write(&d.join("model.safetensors"), &ts);
            if let Some(c) = cfg {
                std::fs::write(d.join("config.json"), c).unwrap();
            }
            SafeTensors::open(&d).map(|_| ()).map_err(|e| e.to_string())
        };
        let good = |name: &str| gptq_tensors(&l, name, false, false);
        assert!(open(good("m"), None).is_ok());
        // scales missing
        let mut ts = good("m");
        ts.remove(2);
        assert!(open(ts, None).unwrap_err().contains("scales"));
        // qzeros of the wrong group count
        let mut ts = good("m");
        ts[1].2 = vec![1, 1];
        ts[1].3 = vec![0; 4];
        assert!(open(ts, None).is_err());
        // scales whose group count does not divide the inputs
        let mut ts = good("m");
        ts[2].2 = vec![3, 8];
        ts[2].3 = vec![0; 48];
        ts[1].2 = vec![3, 1];
        ts[1].3 = vec![0; 12];
        assert!(open(ts, None).is_err());
        // config says 8-bit, the file is 4-bit
        assert!(open(good("m"), Some(&cfg(8, 32, false, false, ""))).is_err());
        // config group size disagrees with the scales
        assert!(open(good("m"), Some(&cfg(4, 16, false, false, ""))).is_err());
        // AWQ gemv
        let a = awq_tensors(&l, "m");
        assert!(
            open(
                a,
                Some(r#"{"quantization_config":{"quant_method":"awq","version":"gemv"}}"#)
            )
            .unwrap_err()
            .contains("gemv")
        );
        // qweight of the wrong element type
        let mut ts = good("m");
        ts[0].1 = "F32";
        assert!(
            open(ts, None).is_ok(),
            "an F32 qweight is just a plain tensor"
        );
        // 3-bit-looking packing
        let mut ts = good("m");
        ts[1].2 = vec![2, 3];
        ts[1].3 = vec![0; 24];
        assert!(open(ts, None).is_err());
        // a g_idx with out-of-range groups fails when read, not when opened
        let ld = lin(&mut r, 8, 64, 4, 32, (false, true, false));
        let mut ts = gptq_tensors(&ld, "m", false, true);
        let bad: Vec<u32> = vec![9; 64];
        ts[3].3 = i32b(&bad);
        let d = tmpdir();
        write(&d.join("model.safetensors"), &ts);
        let st = SafeTensors::open(&d).unwrap();
        assert!(
            st.read("m.weight")
                .unwrap_err()
                .to_string()
                .contains("g_idx")
        );
        assert!(st.read_raw("m.weight", false).is_err());
        // a truncated qweight
        let mut ts = good("m");
        ts[0].2 = vec![8, 9];
        ts[0].3 = vec![0; 288];
        let d = tmpdir();
        write(&d.join("model.safetensors"), &ts);
        let st = SafeTensors::open(&d);
        assert!(st.is_err() || st.unwrap().read("m.weight").is_err());
    }

    /// A tiny llama whose every linear is quantised (`quant`) next to the same weights as plain F32.
    #[test]
    fn a_fully_quantised_llama_matches_its_dequantised_twin() {
        use crate::family::{AnyModel, load_any};
        let (h, ff, v, layers) = (32usize, 64usize, 40usize, 2usize);
        let mut r = Rng(0xfeed_beef_1234_5678);
        let mut plain: Vec<T> = vec![];
        let mut quant: Vec<T> = vec![];
        let mut dense = |name: &str, shape: Vec<usize>, r: &mut Rng| {
            let n: usize = shape.iter().product();
            let w: Vec<f32> = (0..n)
                .map(|_| (r.below(2000) as f32 / 1000.0 - 1.0) * 0.4)
                .collect();
            let t = |w: &[f32]| T(name.into(), "F32", shape.clone(), f32b(w));
            plain.push(t(&w));
            quant.push(t(&w));
        };
        dense("model.embed_tokens.weight", vec![v, h], &mut r);
        dense("lm_head.weight", vec![v, h], &mut r);
        dense("model.norm.weight", vec![h], &mut r);
        for l in 0..layers {
            for n in ["input_layernorm", "post_attention_layernorm"] {
                dense(&format!("model.layers.{l}.{n}.weight"), vec![h], &mut r);
            }
        }
        let mut quantised = |name: String, out: usize, inn: usize, desc: bool, r: &mut Rng| {
            // act-order columns only with power-of-two scales (the BF16 fallback is then exact)
            let m = lin(r, out, inn, 4, 32, (!desc, desc, desc));
            plain.push(T(
                format!("{name}.weight"),
                "F32",
                vec![out, inn],
                f32b(&m.want),
            ));
            quant.extend(gptq_tensors(&m, &name, false, desc));
        };
        for l in 0..layers {
            let p = format!("model.layers.{l}");
            quantised(format!("{p}.self_attn.q_proj"), h, h, false, &mut r);
            quantised(format!("{p}.self_attn.k_proj"), 16, h, false, &mut r);
            quantised(format!("{p}.self_attn.v_proj"), 16, h, l == 1, &mut r);
            quantised(format!("{p}.self_attn.o_proj"), h, h, false, &mut r);
            quantised(format!("{p}.mlp.gate_proj"), ff, h, false, &mut r);
            quantised(format!("{p}.mlp.up_proj"), ff, h, false, &mut r);
            quantised(format!("{p}.mlp.down_proj"), h, ff, false, &mut r);
        }
        let base = r#""model_type":"llama","hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":40,"rms_norm_eps":1e-5,"max_position_embeddings":64,"tie_word_embeddings":false"#;
        let (a, b) = (tmpdir(), tmpdir());
        write(&a.join("model.safetensors"), &plain);
        std::fs::write(a.join("config.json"), format!("{{{base}}}")).unwrap();
        write(&b.join("model.safetensors"), &quant);
        std::fs::write(
            b.join("config.json"),
            format!(
                r#"{{{base},"quantization_config":{{"quant_method":"gptq","bits":4,"group_size":32,"sym":false,"desc_act":true}}}}"#
            ),
        )
        .unwrap();
        let logits = |d: &Path| {
            let AnyModel::Dense(m) = load_any(d).unwrap() else {
                panic!("not a dense model");
            };
            let mut st = m.new_state();
            m.forward_batch(&mut st, &[3, 7, 1, 19, 0, 7, 12, 5])
                .unwrap()
        };
        let (want, got) = (logits(&a), logits(&b));
        assert_eq!(want.len(), got.len());
        assert!(want.iter().any(|x| x.abs() > 0.01));
        for (w, g) in want.iter().zip(&got) {
            assert!((w - g).abs() < 1e-3, "{w} vs {g}");
        }
    }

    #[test]
    fn reference_dequantise_matches_the_floats() {
        let mut r = Rng(606);
        let l = lin(&mut r, 8, 64, 4, 32, (false, true, false));
        let plan = Plan {
            layout: Layout::Gptq,
            bits: 4,
            rows: 8,
            cols: 64,
            groups: 2,
            group: 32,
            perm: true,
            zshift: 0,
            zp_cols: false,
            sym: false,
            zeros: Some("z".into()),
            scales: "s".into(),
            g_idx: Some("g".into()),
        };
        let mut tens = gptq_tensors(&l, "m", true, true);
        let g = tens.pop().unwrap();
        let gi: Vec<i32> = g.3.chunks_exact(4).map(|c| c[0] as i32).collect();
        let parts = Parts {
            qweight: std::mem::take(&mut tens[0].3),
            qzeros: Some(std::mem::take(&mut tens[1].3)),
            scales: l.s.iter().flatten().copied().collect(),
            g_idx: Some(gi),
        };
        assert_eq!(dequantise(&plan, &parts).unwrap(), l.want);
        assert!(plan.dequantise_rows(&parts, 7, 2).is_err());
    }
}
