//! Low-precision tensor formats of Hugging Face safetensors files: 8-bit floats with block scales
//! (DeepSeek-V3 / MiniMax-M2 style `F8_E4M3` weights plus `weight_scale_inv`), gpt-oss MXFP4
//! (`*_blocks` + `*_scales`), and the plain integer dtypes such files carry next to them.
//!
//! Everything here is pure arithmetic on byte slices; [`crate::loader::SafeTensors`] does the file
//! access and calls in per tensor or per row range, so memory stays bounded by one matrix (or one
//! expert) at a time. FP8 weights are re-packed to Q8_0 (so the quantised kernels, GPU ones included,
//! run on them directly) or, when the row length is not a multiple of 32, to BF16. MXFP4 is
//! re-ordered into the engine's own MXFP4 blocks (GGML type 39), which hold exactly the same values.
use crate::quant::{DType, f16_to_f32};
use serde_json::Value;
use std::sync::OnceLock;

type Res<T> = Result<T, String>;

// ------------------------------------------------------------------------------ dtype table

/// An 8-bit float format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8 {
    /// 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinity, `S.1111.111` is NaN, largest 448.
    E4M3,
    /// 1 sign, 5 exponent (bias 15), 2 mantissa bits; IEEE-like with infinities and NaNs, largest 57344.
    E5M2,
}

/// A safetensors element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDtype {
    /// F32 / F16 / BF16, readable as numbers.
    Float(DType),
    Fp8(Fp8),
    /// Integer data (`U8`, `I8`, `I32`, `I64`): kept as raw bytes; only the MXFP4 pairs use them as weights.
    Int(u8),
}

impl StDtype {
    /// Parse the `dtype` string of a safetensors header.
    pub fn parse(s: Option<&str>) -> Res<StDtype> {
        Ok(match s {
            Some("F32") => StDtype::Float(DType::F32),
            Some("F16") => StDtype::Float(DType::F16),
            Some("BF16") => StDtype::Float(DType::BF16),
            Some("F8_E4M3") => StDtype::Fp8(Fp8::E4M3),
            Some("F8_E5M2") => StDtype::Fp8(Fp8::E5M2),
            Some("U8" | "I8") => StDtype::Int(1),
            Some("I16" | "U16") => StDtype::Int(2),
            Some("I32") => StDtype::Int(4),
            Some("I64") => StDtype::Int(8),
            other => {
                return Err(format!(
                    "dtype {other:?} is not supported (F32, F16, BF16, F8_E4M3, F8_E5M2, U8, I8, I16, I32 and I64 are)"
                ));
            }
        })
    }
    /// Bytes for `n` elements, `None` on overflow or a misaligned plain type.
    pub fn bytes_for(self, n: u64) -> Option<u64> {
        match self {
            StDtype::Float(d) => d.bytes_for(n),
            StDtype::Fp8(_) => Some(n),
            StDtype::Int(w) => n.checked_mul(u64::from(w)),
        }
    }
}

impl Fp8 {
    fn table(self) -> &'static [f32; 256] {
        static E4: OnceLock<[f32; 256]> = OnceLock::new();
        static E5: OnceLock<[f32; 256]> = OnceLock::new();
        match self {
            Fp8::E4M3 => E4.get_or_init(|| std::array::from_fn(|i| decode(Fp8::E4M3, i as u8))),
            Fp8::E5M2 => E5.get_or_init(|| std::array::from_fn(|i| decode(Fp8::E5M2, i as u8))),
        }
    }
    /// The value of one code (NaN / infinity where the format has them).
    pub fn value(self, code: u8) -> f32 {
        self.table()[code as usize]
    }
}

fn decode(f: Fp8, b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let (eb, mb, bias) = match f {
        Fp8::E4M3 => (4u32, 3u32, 7i32),
        Fp8::E5M2 => (5, 2, 15),
    };
    let m = u32::from(b) & ((1 << mb) - 1);
    let e = (u32::from(b) >> mb) & ((1 << eb) - 1);
    let top = (1u32 << eb) - 1;
    let mant = m as f32 / (1u32 << mb) as f32;
    let mag = if e == 0 {
        mant * 2f32.powi(1 - bias)
    } else if f == Fp8::E4M3 && e == top && m == (1 << mb) - 1 {
        f32::NAN
    } else if f == Fp8::E5M2 && e == top {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + mant) * 2f32.powi(e as i32 - bias)
    };
    sign * mag
}

// ----------------------------------------------------------------------------- output formats

/// IEEE half precision, round to nearest even (overflow becomes infinity).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let ex = e - 127 + 15;
    if ex >= 31 {
        return s | 0x7c00;
    }
    if ex <= 0 {
        if ex < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - ex) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let up = rem > mid || (rem == mid && half & 1 == 1);
        return s | (half + u32::from(up)) as u16;
    }
    let half = ((ex as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    let up = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    s | (half + u32::from(up)) as u16
}

/// Append `row` (any length) as BF16, round to nearest even.
pub fn push_bf16(row: &[f32], out: &mut Vec<u8>) {
    for v in row {
        let b = v.to_bits();
        let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
        out.extend_from_slice(&((r >> 16) as u16).to_le_bytes());
    }
}

/// Append `row` (a multiple of 32 values) as Q8_0 blocks: f16 scale `max|x| / 127` and 32 signed bytes.
pub fn push_q8_0(row: &[f32], out: &mut Vec<u8>) {
    for blk in row.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let h = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(h);
        out.extend_from_slice(&h.to_le_bytes());
        for v in blk {
            let q = if d > 0.0 {
                (v / d).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            out.push(q as u8);
        }
    }
}

// ------------------------------------------------------------------------------- FP8 scales

/// How the scale tensor of an FP8 weight maps onto the weight: the weight is `batches` matrices of
/// `rows x cols`, and each matrix has `sr x sc` scales, one per `b0 x b1` block (a per-tensor scale is
/// one block, a per-row scale has `b1 == cols`). The dequantised value is `code * scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub sr: usize,
    pub sc: usize,
    pub b0: usize,
    pub b1: usize,
    /// one scale set shared by every matrix of a stacked tensor
    pub shared: bool,
}

/// `ceil(dim / b) == s`, i.e. `s` blocks of size `b` cover `dim`.
fn covers(dim: usize, b: usize, s: usize) -> bool {
    b > 0 && dim.div_ceil(b) == s
}
/// The block size along one axis, from the config's hint, else 128, else the only consistent one.
fn block_len(dim: usize, s: usize, hint: Option<usize>) -> Res<usize> {
    if s == 1 {
        return Ok(dim);
    }
    if s == dim {
        return Ok(1);
    }
    if let Some(h) = hint {
        return if covers(dim, h, s) {
            Ok(h)
        } else {
            Err(format!(
                "{s} scales along {dim} values do not fit the configured block size {h}"
            ))
        };
    }
    [128, 64, 256, 32, 512, 16, 1024]
        .into_iter()
        .find(|b| covers(dim, *b, s))
        .ok_or_else(|| format!("{s} scales cannot cover {dim} values in power-of-two blocks"))
}

impl Grid {
    /// A placeholder (1 x 1, one scale) until a tensor's real grid is known.
    pub const UNIT: Grid = Grid {
        rows: 1,
        cols: 1,
        sr: 1,
        sc: 1,
        b0: 1,
        b1: 1,
        shared: true,
    };
    /// Work out the grid of a weight of `shape` from the shape of its scale tensor. `block` is the
    /// `weight_block_size` of the checkpoint's `quantization_config`, when known.
    pub fn plan(shape: &[u64], sshape: &[u64], block: Option<(usize, usize)>) -> Res<Grid> {
        let rows = if shape.len() >= 2 {
            shape[shape.len() - 2]
        } else {
            1
        } as usize;
        let cols = shape.last().copied().unwrap_or(1) as usize;
        let elems = shape.iter().product::<u64>() as usize;
        if rows == 0 || cols == 0 || elems == 0 {
            return Err("the weight is empty".into());
        }
        let batches = elems / (rows * cols);
        let total = sshape.iter().product::<u64>() as usize;
        if total == 0 {
            return Err("the scale tensor is empty".into());
        }
        if total == 1 {
            return Ok(Grid {
                rows,
                cols,
                sr: 1,
                sc: 1,
                b0: rows,
                b1: cols,
                shared: true,
            });
        }
        let (sr, sc) = match sshape.len() {
            0 => (1, 1),
            1 => (total / batches, 1),
            n => (sshape[n - 2] as usize, sshape[n - 1] as usize),
        };
        if sr == 0
            || sc == 0
            || sr.checked_mul(sc).and_then(|x| x.checked_mul(batches)) != Some(total)
        {
            return Err(format!(
                "scale shape {sshape:?} does not match weight shape {shape:?}"
            ));
        }
        Ok(Grid {
            rows,
            cols,
            sr,
            sc,
            b0: block_len(rows, sr, block.map(|b| b.0))?,
            b1: block_len(cols, sc, block.map(|b| b.1))?,
            shared: false,
        })
    }
    /// Index of the scale row (of `sc` scales) that matrix row `global_row` uses.
    pub fn scale_row(&self, global_row: usize) -> usize {
        if self.shared {
            return 0;
        }
        (global_row / self.rows) * self.sr + (global_row % self.rows) / self.b0
    }
}

/// `weight_block_size` of a `config.json` (`quantization_config`, also under `text_config`).
pub fn block_size_from_config(cfg: &Value) -> Option<(usize, usize)> {
    [Some(cfg), cfg.get("text_config")]
        .into_iter()
        .flatten()
        .find_map(|c| {
            let a = c
                .get("quantization_config")?
                .get("weight_block_size")?
                .as_array()?;
            let n = |i: usize| a.get(i)?.as_u64().filter(|v| *v > 0).map(|v| v as usize);
            Some((n(0)?, n(1)?))
        })
}

/// Decode whole rows of FP8 `codes` (matrix rows `first_row..`) times their scales and hand each row,
/// as f32, to `sink`. `scales(i)` returns scale row `i` (`grid.sc` values); `None` means scale 1.
/// A NaN or infinite result is an error, not silently converted.
pub fn fp8_rows(
    fmt: Fp8,
    g: &Grid,
    first_row: usize,
    codes: &[u8],
    mut scales: Option<&mut dyn FnMut(usize) -> Res<Vec<f32>>>,
    sink: &mut dyn FnMut(&[f32]),
) -> Res<()> {
    if !codes.len().is_multiple_of(g.cols) {
        return Err("an FP8 range must cover whole rows".into());
    }
    let tab = fmt.table();
    let mut cache: Option<(usize, Vec<f32>)> = None;
    let mut row = vec![0f32; g.cols];
    for (i, src) in codes.chunks_exact(g.cols).enumerate() {
        if let Some(sf) = scales.as_mut() {
            let idx = g.scale_row(first_row + i);
            if cache.as_ref().is_none_or(|c| c.0 != idx) {
                let v = sf(idx)?;
                if v.len() != g.sc {
                    return Err(format!(
                        "scale row {idx} has {} values, {} expected",
                        v.len(),
                        g.sc
                    ));
                }
                cache = Some((idx, v));
            }
            if let Some((_, sv)) = cache.as_ref() {
                for (c, (o, b)) in row.iter_mut().zip(src).enumerate() {
                    *o = tab[*b as usize] * sv[c / g.b1];
                }
            }
        } else {
            for (o, b) in row.iter_mut().zip(src) {
                *o = tab[*b as usize];
            }
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "row {} of an FP8 tensor decodes to NaN or infinity",
                first_row + i
            ));
        }
        sink(&row);
    }
    Ok(())
}

/// The stored type FP8 weights are re-packed to for rows of `cols` values.
pub fn fp8_repack_dtype(cols: usize) -> DType {
    if cols.is_multiple_of(32) {
        DType::Q8_0
    } else {
        DType::BF16
    }
}

// ------------------------------------------------------------------------------------ MXFP4

/// Re-order gpt-oss MXFP4 data into the engine's blocks. `blocks` holds 16 bytes per group of 32
/// values (byte `j`: value `2j` in the low nibble, `2j+1` in the high one), `scales` one e8m0
/// exponent byte per group. The engine block is `[exponent, 16 bytes]` with value `i` in the low
/// and value `i + 16` in the high nibble of byte `i`; the exponent byte and the nibble codes are
/// the same numbers, so the decoded values are identical.
pub fn mxfp4_repack(blocks: &[u8], scales: &[u8]) -> Res<Vec<u8>> {
    if Some(blocks.len()) != scales.len().checked_mul(16) {
        return Err(format!(
            "{} MXFP4 block bytes do not match {} scale bytes",
            blocks.len(),
            scales.len()
        ));
    }
    let mut out = Vec::with_capacity(scales.len() * 17);
    for (b, &e) in blocks.chunks_exact(16).zip(scales) {
        let mut v = [0u8; 32];
        for (j, x) in b.iter().enumerate() {
            v[2 * j] = x & 15;
            v[2 * j + 1] = x >> 4;
        }
        out.push(e);
        for i in 0..16 {
            out.push(v[i] | (v[i + 16] << 4));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_known_values() {
        let f = Fp8::E4M3;
        assert_eq!(f.value(0x00), 0.0);
        assert_eq!(f.value(0x38), 1.0);
        assert_eq!(f.value(0xB8), -1.0);
        assert_eq!(f.value(0x7E), 448.0);
        assert_eq!(f.value(0x01), 2f32.powi(-9));
        assert_eq!(f.value(0x08), 2f32.powi(-6));
        assert_eq!(f.value(0x40), 2.0);
        assert_eq!(f.value(0x39), 1.125);
        assert!(f.value(0x7F).is_nan() && f.value(0xFF).is_nan());
        assert_eq!(f.value(0x80), 0.0);
    }

    #[test]
    fn e5m2_known_values() {
        let f = Fp8::E5M2;
        assert_eq!(f.value(0x3C), 1.0);
        assert_eq!(f.value(0x7B), 57344.0);
        assert_eq!(f.value(0x7C), f32::INFINITY);
        assert_eq!(f.value(0xFC), f32::NEG_INFINITY);
        assert!(f.value(0x7D).is_nan());
        assert_eq!(f.value(0x01), 2f32.powi(-16));
        assert_eq!(f.value(0x04), 2f32.powi(-14));
        assert_eq!(f.value(0x3D), 1.25);
    }

    #[test]
    fn half_conversion_matches_the_decoder() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(x), h, "{h:#06x}");
        }
        assert_eq!(f32_to_f16(1.0e9), 0x7c00);
        // ties go to even: 1 + 2^-11 is halfway between 1.0 and the next half
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    }

    #[test]
    fn dtype_table_and_errors() {
        assert_eq!(StDtype::parse(Some("F8_E4M3")), Ok(StDtype::Fp8(Fp8::E4M3)));
        assert_eq!(StDtype::parse(Some("U8")), Ok(StDtype::Int(1)));
        assert_eq!(
            StDtype::parse(Some("BF16")),
            Ok(StDtype::Float(DType::BF16))
        );
        assert!(StDtype::parse(Some("F64")).unwrap_err().contains("F64"));
        assert!(StDtype::parse(None).is_err());
        assert_eq!(StDtype::Int(4).bytes_for(3), Some(12));
    }

    #[test]
    fn grid_shapes() {
        let g = Grid::plan(&[256, 384], &[2, 3], Some((128, 128))).unwrap();
        assert_eq!((g.sr, g.sc, g.b0, g.b1), (2, 3, 128, 128));
        assert_eq!(g.scale_row(130), 1);
        // stacked experts: the scale rows continue across matrices
        let g = Grid::plan(&[4, 256, 128], &[4, 2, 1], None).unwrap();
        assert_eq!((g.b0, g.b1), (128, 128));
        assert_eq!(g.scale_row(256 + 129), 3);
        // ragged edge blocks
        let g = Grid::plan(&[200, 130], &[2, 2], None).unwrap();
        assert_eq!((g.b0, g.b1), (128, 128));
        // per tensor, per row
        assert!(Grid::plan(&[8, 8], &[1], None).unwrap().shared);
        let g = Grid::plan(&[8, 64], &[8, 1], None).unwrap();
        assert_eq!((g.b0, g.b1), (1, 64));
        // errors
        assert!(Grid::plan(&[256, 256], &[3, 2], Some((128, 128))).is_err());
        assert!(Grid::plan(&[256, 256], &[2, 2, 2], None).is_err());
        assert!(Grid::plan(&[256, 256], &[0], None).is_err());
    }

    #[test]
    fn config_block_size() {
        let j: Value =
            serde_json::from_str(r#"{"quantization_config":{"weight_block_size":[128,64]}}"#)
                .unwrap();
        assert_eq!(block_size_from_config(&j), Some((128, 64)));
        let j: Value = serde_json::from_str(
            r#"{"text_config":{"quantization_config":{"weight_block_size":[1,0]}}}"#,
        )
        .unwrap();
        assert_eq!(block_size_from_config(&j), None);
        assert_eq!(block_size_from_config(&Value::Null), None);
    }

    #[test]
    fn mxfp4_repack_keeps_every_value() {
        // 32 codes 0..16 twice, scale byte 127 (= 1.0 in the HF convention)
        let codes: Vec<u8> = (0..32).map(|i| (i * 7 % 16) as u8).collect();
        let hf: Vec<u8> = (0..16)
            .map(|j| codes[2 * j] | (codes[2 * j + 1] << 4))
            .collect();
        let out = mxfp4_repack(&hf, &[127]).unwrap();
        assert_eq!(out.len(), 17);
        let mut v = vec![];
        crate::quant::dequantize(DType::MXFP4, &out, 32, &mut v).unwrap();
        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (i, c) in codes.iter().enumerate() {
            let want = if *c < 8 {
                lut[*c as usize]
            } else {
                -lut[*c as usize - 8]
            };
            assert_eq!(v[i], want, "value {i}");
        }
        assert!(mxfp4_repack(&hf, &[127, 127]).is_err());
    }
}

/// Whole-file tests: synthetic safetensors with low-precision tensors, read back through
/// [`crate::loader::SafeTensors`] and compared with straightforward f32 references.
#[cfg(test)]
mod file_tests {
    use super::*;
    use crate::loader::{SafeTensors, TensorSource};
    use crate::moe::RangeSource;
    use crate::quant::dequantize;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    struct T(&'static str, &'static str, Vec<usize>, Vec<u8>);

    fn tmpdir() -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "engine-lowprec-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn t(name: &'static str, dt: &'static str, shape: &[usize], b: Vec<u8>) -> T {
        T(name, dt, shape.to_vec(), b)
    }
    fn write(path: &Path, ts: &[T]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0;
        for T(n, dt, shape, b) in ts {
            hdr.insert(
                (*n).into(),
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
        /// FP8 codes that are neither NaN nor infinity in either format
        fn codes(&mut self, n: usize) -> Vec<u8> {
            (0..n)
                .map(|_| {
                    loop {
                        let c = self.next() as u8;
                        if c & 0x7f < 0x78 {
                            return c;
                        }
                    }
                })
                .collect()
        }
        fn scales(&mut self, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| 0.002 + (self.next() % 1000) as f32 * 1e-5)
                .collect()
        }
    }
    /// e4m3fn written out by the formula, not the table
    fn e4m3(c: u8) -> f32 {
        let (s, e, m) = (c >> 7, (c >> 3) & 15, (c & 7) as f32);
        let v = if e == 0 {
            m * 2f32.powi(-9)
        } else {
            (8.0 + m) * 2f32.powi(e as i32 - 10)
        };
        if s == 1 { -v } else { v }
    }
    fn e5m2(c: u8) -> f32 {
        let (s, e, m) = (c >> 7, (c >> 2) & 31, (c & 3) as f32);
        let v = if e == 0 {
            m * 2f32.powi(-16)
        } else {
            (4.0 + m) * 2f32.powi(e as i32 - 17)
        };
        if s == 1 { -v } else { v }
    }
    /// reference: `code * scale[r / b0][c / b1]`
    #[allow(clippy::too_many_arguments)]
    fn reference(
        dec: fn(u8) -> f32,
        codes: &[u8],
        rows: usize,
        cols: usize,
        sc: &[f32],
        sc_cols: usize,
        b0: usize,
        b1: usize,
    ) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                dec(codes[i]) * sc[(r / b0) * sc_cols + c / b1]
            })
            .collect()
    }
    fn q8(b: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![];
        dequantize(DType::Q8_0, b, n, &mut v).unwrap();
        v
    }
    /// every Q8_0 value is within half a step of the reference (step = block max / 127) plus the f16 scale rounding
    fn assert_q8_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.chunks(32).zip(want.chunks(32)) {
            let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let tol = amax / 127.0 * 0.51 + amax * 2e-3;
            for (a, b) in g.iter().zip(w) {
                assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
            }
        }
    }

    #[test]
    fn fp8_with_block_scales_matches_the_f32_reference() {
        let d = tmpdir();
        std::fs::write(
            d.join("config.json"),
            r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]}}"#,
        )
        .unwrap();
        let (rows, cols) = (200, 192); // ragged edge blocks: 2 x 2 scales
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let codes = r.codes(rows * cols);
        let sc = r.scales(4);
        write(
            &d.join("model.safetensors"),
            &[
                t("w.weight", "F8_E4M3", &[rows, cols], codes.clone()),
                t("w.weight_scale_inv", "F32", &[2, 2], f32b(&sc)),
                t("n.weight", "F32", &[3], f32b(&[1.0, 2.0, 3.0])),
            ],
        );
        let st = SafeTensors::open(&d).unwrap();
        let want = reference(e4m3, &codes, rows, cols, &sc, 2, 128, 128);
        assert_eq!(st.read("w.weight").unwrap(), want);
        // the scale tensor is an implementation detail: not planned for as a separate matrix
        let names: Vec<String> = st.infos().into_iter().map(|i| i.name).collect();
        assert!(
            names.contains(&"w.weight".to_string()) && !names.iter().any(|n| n.contains("scale"))
        );
        let info = st
            .infos()
            .into_iter()
            .find(|i| i.name == "w.weight")
            .unwrap();
        assert_eq!(
            (info.dtype, info.dims.clone()),
            (DType::Q8_0, vec![200, 192])
        );
        // quantised read: Q8_0 rows, close to the reference
        let raw = st.read_raw("w.weight", false).unwrap().unwrap();
        assert_eq!((raw.dtype, raw.rows, raw.cols), (DType::Q8_0, rows, cols));
        assert_eq!(raw.bytes.len(), rows * cols / 32 * 34);
        assert_q8_close(&q8(raw.bytes.as_slice(), rows * cols), &want);
        // a row range across the block boundary (rows 120..140) reads the same rows
        let part = st
            .read_range_raw("w.weight", 120 * cols, 20, cols, false)
            .unwrap()
            .unwrap();
        assert_eq!(
            part.bytes.as_slice(),
            &raw.bytes.as_slice()[120 * cols / 32 * 34..140 * cols / 32 * 34]
        );
        assert_eq!(
            st.read_range("w.weight", 120 * cols, 20 * cols).unwrap(),
            want[120 * cols..140 * cols]
        );
        // ranges that do not start / end on rows are errors, a different width is not served raw
        assert!(st.read_range("w.weight", 1, cols).is_err());
        assert!(st.read_range("w.weight", 0, cols + 1).is_err());
        assert!(st.read_range("w.weight", 0, 300 * cols).is_err());
        assert!(
            st.read_range_raw("w.weight", 0, 2, cols / 2, false)
                .unwrap()
                .is_none()
        );
        assert_eq!(st.read("n.weight").unwrap(), vec![1.0, 2.0, 3.0]);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn fp8_block_size_is_inferred_without_a_config_and_odd_rows_fall_back_to_bf16() {
        let d = tmpdir();
        let mut r = Rng(7);
        // 256 x 256 in 128-blocks
        let c1 = r.codes(256 * 256);
        let s1 = r.scales(4);
        // 4 x 48: not a multiple of 32 -> BF16, one scale per row (shape [4, 1])
        let c2 = r.codes(4 * 48);
        let s2 = r.scales(4);
        // E5M2, one scale for the whole tensor
        let c3 = r.codes(8 * 32);
        write(
            &d.join("m.safetensors"),
            &[
                t("a.weight", "F8_E4M3", &[256, 256], c1.clone()),
                t("a.weight_scale_inv", "BF16", &[2, 2], {
                    s1.iter()
                        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                        .collect()
                }),
                t("b.weight", "F8_E4M3", &[4, 48], c2.clone()),
                t("b.weight_scale", "F32", &[4, 1], f32b(&s2)),
                t("c.weight", "F8_E5M2", &[8, 32], c3.clone()),
                t("c.weight_scale", "F32", &[1], f32b(&[0.25])),
            ],
        );
        let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
        let bf = |v: f32| f32::from_bits(v.to_bits() & 0xffff_0000);
        let s1b: Vec<f32> = s1.iter().map(|v| bf(*v)).collect(); // the scales were stored as truncated BF16
        let s1t: Vec<f32> = s1
            .iter()
            .map(|v| f32::from_bits(((v.to_bits() >> 16) as u16 as u32) << 16))
            .collect();
        assert_eq!(s1b, s1t);
        assert_eq!(
            st.read("a.weight").unwrap(),
            reference(e4m3, &c1, 256, 256, &s1t, 2, 128, 128)
        );
        let want_b = reference(e4m3, &c2, 4, 48, &s2, 1, 1, 48);
        assert_eq!(st.read("b.weight").unwrap(), want_b);
        let raw = st.read_raw("b.weight", false).unwrap().unwrap();
        assert_eq!(raw.dtype, DType::BF16);
        let mut back = vec![];
        dequantize(DType::BF16, raw.bytes.as_slice(), 4 * 48, &mut back).unwrap();
        for (a, b) in back.iter().zip(&want_b) {
            assert!((a - b).abs() <= b.abs() * 0.004 + 1e-9, "{a} vs {b}");
        }
        let want_c = reference(e5m2, &c3, 8, 32, &[0.25], 1, 8, 32);
        assert_eq!(st.read("c.weight").unwrap(), want_c);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn fp8_without_a_scale_decodes_exactly() {
        let d = tmpdir();
        let all: Vec<u8> = (0..=255u8).filter(|c| c & 0x7f != 0x7f).collect();
        let n = all.len();
        write(
            &d.join("m.safetensors"),
            &[t("w", "F8_E4M3", &[n / 2, 2], all.clone())],
        );
        let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
        let v = st.read("w").unwrap();
        assert!(v.iter().zip(&all).all(|(a, c)| *a == e4m3(*c)));
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(v[all.iter().position(|c| *c == 0x7e).unwrap()], 448.0);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn stacked_fp8_experts_are_read_one_expert_at_a_time() {
        let d = tmpdir();
        let (e, rows, cols) = (3, 64, 128);
        let mut r = Rng(99);
        let codes = r.codes(e * rows * cols);
        // per expert one 128x128 block grid cell column: scale shape [E, 1, 1]
        let sc = r.scales(e);
        let mut ts = vec![
            t("x.weight", "F8_E4M3", &[e, rows, cols], codes.clone()),
            t("x.weight_scale_inv", "F32", &[e, 1, 1], f32b(&sc)),
        ];
        // the same experts as separate 2-D tensors
        let names = ["e0.weight", "e1.weight", "e2.weight"];
        let snames = [
            "e0.weight_scale_inv",
            "e1.weight_scale_inv",
            "e2.weight_scale_inv",
        ];
        for i in 0..e {
            ts.push(t(
                names[i],
                "F8_E4M3",
                &[rows, cols],
                codes[i * rows * cols..(i + 1) * rows * cols].to_vec(),
            ));
            ts.push(t(snames[i], "F32", &[1, 1], f32b(&sc[i..i + 1])));
        }
        write(&d.join("m.safetensors"), &ts);
        let st = SafeTensors::open(&d.join("m.safetensors")).unwrap();
        let full = st.read("x.weight").unwrap();
        for i in 0..e {
            let unit = rows * cols;
            let want: Vec<f32> = codes[i * unit..(i + 1) * unit]
                .iter()
                .map(|c| e4m3(*c) * sc[i])
                .collect();
            assert_eq!(st.read_range("x.weight", i * unit, unit).unwrap(), want);
            assert_eq!(full[i * unit..(i + 1) * unit], want[..]);
            let a = st
                .read_range_raw("x.weight", i * unit, rows, cols, false)
                .unwrap()
                .unwrap();
            let b = st.read_raw(names[i], false).unwrap().unwrap();
            assert_eq!(a.bytes.as_slice(), b.bytes.as_slice(), "expert {i}");
            assert_q8_close(&q8(a.bytes.as_slice(), unit), &want);
            assert_eq!(st.read(names[i]).unwrap(), want);
        }
        // a 3-D tensor is not a matrix
        assert!(st.read_raw("x.weight", false).unwrap().is_none());
        assert!(st.read_range("x.weight", 3 * rows * cols, 1).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn fp8_errors_are_reported_not_hidden() {
        let d = tmpdir();
        let p = d.join("m.safetensors");
        let codes = vec![0x38u8; 256 * 256];
        // scale grid that does not fit the weight
        write(
            &p,
            &[
                t("w.weight", "F8_E4M3", &[256, 256], codes.clone()),
                t("w.weight_scale_inv", "F32", &[3, 2], f32b(&[1.0; 6])),
            ],
        );
        let e = SafeTensors::open(&p).err().unwrap().to_string();
        assert!(e.contains("w.weight") && e.contains("scale"), "{e}");
        // scale stored as an integer type
        write(
            &p,
            &[
                t("w.weight", "F8_E4M3", &[256, 256], codes.clone()),
                t("w.weight_scale_inv", "U8", &[2, 2], vec![1; 4]),
            ],
        );
        assert!(SafeTensors::open(&p).is_err());
        // a scale with the wrong number of elements for a stacked tensor
        write(
            &p,
            &[
                t(
                    "w.weight",
                    "F8_E4M3",
                    &[2, 128, 128],
                    vec![0x38; 2 * 128 * 128],
                ),
                t("w.weight_scale_inv", "F32", &[3, 1, 1], f32b(&[1.0; 3])),
            ],
        );
        assert!(SafeTensors::open(&p).is_err());
        // a NaN code
        write(
            &p,
            &[
                t("w", "F8_E4M3", &[2, 2], vec![0x38, 0x7f, 0x38, 0x38]),
                t("i", "F8_E5M2", &[1, 2], vec![0x7c, 0x38]),
            ],
        );
        let st = SafeTensors::open(&p).unwrap();
        assert!(st.read("w").unwrap_err().to_string().contains("NaN"));
        assert!(st.read("i").is_err());
        // truncated data
        write(&p, &[t("w", "F8_E4M3", &[16, 16], vec![0x38; 256])]);
        let mut b = std::fs::read(&p).unwrap();
        b.truncate(b.len() - 10);
        std::fs::write(&p, b).unwrap();
        assert!(SafeTensors::open(&p).is_err());
        // a size that disagrees with the shape
        write(&p, &[t("w", "F8_E4M3", &[16, 16], vec![0x38; 255])]);
        assert!(SafeTensors::open(&p).is_err());
        // dtypes we do not know
        write(&p, &[t("w", "F64", &[1], vec![0; 8])]);
        let e = SafeTensors::open(&p).err().unwrap().to_string();
        assert!(e.contains("F64") && e.contains("not supported"), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn integer_tensors_open_but_are_not_weights() {
        let d = tmpdir();
        let p = d.join("m.safetensors");
        write(
            &p,
            &[
                t("a", "U8", &[4], vec![1, 2, 3, 4]),
                t("b", "I8", &[2], vec![255, 1]),
                t("c", "I32", &[2], vec![0; 8]),
                t("f", "F32", &[1], f32b(&[2.0])),
            ],
        );
        let st = SafeTensors::open(&p).unwrap();
        assert!(st.has("a") && st.has("b") && st.has("c"));
        assert_eq!(st.read("f").unwrap(), vec![2.0]);
        assert!(st.read("a").unwrap_err().to_string().contains("integer"));
        assert!(st.read_raw("a", false).unwrap().is_none());
        assert_eq!(st.infos().len(), 1);
        std::fs::remove_dir_all(d).unwrap();
    }

    // ------------------------------------------------------------------------- MXFP4

    /// gpt-oss decode written the way the Hugging Face code does: low nibble = even element.
    fn hf_mxfp4(blocks: &[u8], scales: &[u8]) -> Vec<f32> {
        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let val = |c: u8| {
            let m = lut[(c & 7) as usize];
            if c & 8 != 0 { -m } else { m }
        };
        let mut out = vec![];
        for (g, s) in scales.iter().enumerate() {
            let sc = 2f32.powi(*s as i32 - 127);
            for j in 0..16 {
                let b = blocks[g * 16 + j];
                out.push(val(b & 15) * sc);
                out.push(val(b >> 4) * sc);
            }
        }
        out
    }
    fn mx_fixture(e: usize, rows: usize, groups: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut r = Rng(seed);
        let blocks: Vec<u8> = (0..e * rows * groups * 16)
            .map(|_| r.next() as u8)
            .collect();
        let scales: Vec<u8> = (0..e * rows * groups)
            .map(|_| 118 + (r.next() % 14) as u8)
            .collect();
        (blocks, scales)
    }

    #[test]
    fn mxfp4_blocks_decode_like_the_gguf_mxfp4_path() {
        let d = tmpdir();
        let (e, rows, groups) = (2, 3, 2);
        let (blocks, scales) = mx_fixture(e, rows, groups, 5);
        write(
            &d.join("m.safetensors"),
            &[
                t(
                    "mlp.down_proj_blocks",
                    "U8",
                    &[e, rows, groups, 16],
                    blocks.clone(),
                ),
                t(
                    "mlp.down_proj_scales",
                    "U8",
                    &[e, rows, groups],
                    scales.clone(),
                ),
                t("mlp.down_proj_bias", "F32", &[e, rows], f32b(&[0.5; 6])),
            ],
        );
        let st = SafeTensors::open(&d).unwrap();
        let cols = groups * 32;
        let want = hf_mxfp4(&blocks, &scales);
        assert_eq!(want.len(), e * rows * cols);
        // the virtual tensor has the logical shape and the engine type; its parts are hidden
        let infos = st.infos();
        let i = infos.iter().find(|i| i.name == "mlp.down_proj").unwrap();
        assert_eq!((i.dtype, i.dims.clone()), (DType::MXFP4, vec![2, 3, 64]));
        assert!(
            !infos
                .iter()
                .any(|i| i.name.ends_with("_blocks") || i.name.ends_with("_scales"))
        );
        assert_eq!(st.read("mlp.down_proj").unwrap(), want);
        // the GGUF path: encode the same values with the engine's encoder and decode them again
        let gg = crate::quant::enc_mxfp4(&want);
        let mut via_gguf = vec![];
        dequantize(DType::MXFP4, &gg, want.len(), &mut via_gguf).unwrap();
        assert_eq!(via_gguf, want);
        // per-expert raw ranges: whole matrices, still MXFP4, same values; and the exact engine bytes
        let rb = cols / 32 * 17;
        for x in 0..e {
            let raw = st
                .read_range_raw("mlp.down_proj", x * rows * cols, rows, cols, false)
                .unwrap()
                .unwrap();
            assert_eq!((raw.dtype, raw.rows, raw.cols), (DType::MXFP4, rows, cols));
            assert_eq!(raw.bytes.len(), rows * rb);
            let mut v = vec![];
            dequantize(DType::MXFP4, raw.bytes.as_slice(), rows * cols, &mut v).unwrap();
            assert_eq!(v, want[x * rows * cols..(x + 1) * rows * cols]);
            assert_eq!(
                st.read_range("mlp.down_proj", x * rows * cols, rows * cols)
                    .unwrap(),
                v
            );
        }
        // a single row and a misaligned start
        let one = st
            .read_range_raw("mlp.down_proj", (rows + 1) * cols, 1, cols, false)
            .unwrap()
            .unwrap();
        let mut v = vec![];
        dequantize(DType::MXFP4, one.bytes.as_slice(), cols, &mut v).unwrap();
        assert_eq!(v, want[(rows + 1) * cols..(rows + 2) * cols]);
        assert!(st.read_range("mlp.down_proj", 1, 32).is_err());
        assert!(st.read_range("mlp.down_proj", 0, 33).is_err());
        assert!(st.read_range("mlp.down_proj", e * rows * cols, 32).is_err());
        assert!(
            st.read_range_raw("mlp.down_proj", 0, 1, 16, false)
                .unwrap()
                .is_none()
        );
        assert_eq!(st.read("mlp.down_proj_bias").unwrap(), vec![0.5; 6]);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn mxfp4_two_dimensional_and_split_across_shards() {
        let d = tmpdir();
        let (blocks, scales) = mx_fixture(1, 4, 1, 21);
        write(
            &d.join("a.safetensors"),
            &[t("w_blocks", "U8", &[4, 1, 16], blocks.clone())],
        );
        write(
            &d.join("b.safetensors"),
            &[t("w_scales", "U8", &[4, 1], scales.clone())],
        );
        let st = SafeTensors::open(&d).unwrap();
        let raw = st.read_raw("w", true).unwrap().unwrap();
        assert_eq!((raw.dtype, raw.rows, raw.cols), (DType::MXFP4, 4, 32));
        let mut v = vec![];
        dequantize(DType::MXFP4, raw.bytes.as_slice(), 128, &mut v).unwrap();
        assert_eq!(v, hf_mxfp4(&blocks, &scales));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn mxfp4_mismatches_are_errors() {
        let d = tmpdir();
        let p = d.join("m.safetensors");
        let (b, s) = mx_fixture(1, 2, 1, 3);
        let bl = |shape: &[usize]| t("w_blocks", "U8", shape, b.clone());
        // blocks without scales
        write(&p, &[bl(&[2, 1, 16])]);
        let e = SafeTensors::open(&p).err().unwrap().to_string();
        assert!(e.contains("w_scales"), "{e}");
        // scales for a different number of groups
        write(
            &p,
            &[bl(&[2, 1, 16]), t("w_scales", "U8", &[3, 1], vec![127; 3])],
        );
        assert!(SafeTensors::open(&p).is_err());
        // not 16 bytes per group
        write(
            &p,
            &[bl(&[2, 2, 8]), t("w_scales", "U8", &[2, 2], vec![127; 4])],
        );
        assert!(SafeTensors::open(&p).is_err());
        // scales of the wrong type
        write(
            &p,
            &[
                bl(&[2, 1, 16]),
                t("w_scales", "F32", &[2, 1], f32b(&[127.0; 2])),
            ],
        );
        assert!(SafeTensors::open(&p).is_err());
        // truncated blocks
        write(
            &p,
            &[bl(&[2, 1, 16]), t("w_scales", "U8", &[2, 1], s.clone())],
        );
        let mut x = std::fs::read(&p).unwrap();
        x.truncate(x.len() - 3);
        std::fs::write(&p, x).unwrap();
        assert!(SafeTensors::open(&p).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }
}
