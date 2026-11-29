//! Integer-quantised linears of Hugging Face safetensors files:
//!
//! * GPTQ (`qweight` / `qzeros` / `scales` / `g_idx`) at 2, 3 (the AutoGPTQ 32-values-in-3-words
//!   layout), 4 and 8 bits;
//! * AWQ in the GEMM layout (`qweight` `[in, out/8]`, interleaved nibbles) and the GEMV layout
//!   (`qweight` `[out, in/8]` in plain order, scales and zero points padded per row);
//! * Marlin repacks (IST-DASLab `B` / `s`, and `qweight` / `scales` of `gptq_marlin` / `awq_marlin`
//!   checkpoints, 4 and 8 bit, with act-order sort indices and AWQ zero points): the 16x64 tile
//!   permutation, the nibble interleave and the scale / zero-point permutations are inverted;
//! * compressed-tensors `pack-quantized` (`weight_packed` / `weight_scale` / `weight_shape` /
//!   `weight_zero_point` / `weight_g_idx`; any width from 2 to 8 bits, per-tensor, per-channel and
//!   per-group scales) and `int-quantized` (`weight` I8 + `weight_scale` [+ `weight_zero_point`]);
//! * bitsandbytes: 4-bit NF4 / FP4 (`weight` U8 + `absmax`, `quant_map`, the double-quantisation
//!   `nested_absmax` / `nested_quant_map` and the JSON `quant_state.bitsandbytes__*` tensor) and
//!   LLM.int8() (`weight` I8 + `SCB`).
//!
//! Everything here is arithmetic on byte slices. [`crate::loader::SafeTensors`] finds the tensor
//! groups ([`find`]), serves each linear as a virtual `<name>.weight` of shape `[out, in]` and
//! calls [`Plan::encode_rows`] per matrix (or row range), so memory stays bounded by one matrix.
//!
//! The values are re-packed into an engine type the kernels already run: 2/3/4-bit weights become
//! Q4_1 blocks (`d * q + m` with `d` the group scale and `m = -zero * d`, replicated over the
//! 32-wide blocks of a group), 8-bit ones whose zero point is the middle of the range Q8_0, and
//! everything that does not fit (rows or groups that are not a multiple of 32, `desc_act` column
//! permutations, 5 to 7 bits, NF4 / FP4 tables) BF16. Asymmetric 8-bit weights (`q - zero` needs 9
//! bits) become F16, which holds every `q - zero` exactly. Scales are rounded to f16 and
//! `-zero * d` too, so Q4_1 is bit-exact whenever those products fit an f16 mantissa (always for
//! symmetric weights) and otherwise off by at most 2^-11 relative.
use crate::lowprec::{f32_to_f16, push_bf16};
use crate::quant::{DType, f16_to_f32};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

type Res<T> = Result<T, String>;

/// Which family of checkpoints a tensor group belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// `qweight` `[in/pack, out]` packed along the input, `qzeros` `[groups, out/pack]`, `scales` `[groups, out]`.
    #[default]
    Gptq,
    /// `qweight` `[in, out/8]` with the interleaved nibble order, `qzeros` `[groups, out/8]`, `scales` `[groups, out]`.
    Awq,
    /// `weight_packed` `[out, in/pack]` (compressed-tensors, values offset by `2^(bits-1)`) with
    /// `weight_scale` `[out, groups]`; also AWQ GEMV (`qweight` `[out, in/8]`, scales and zeros padded per row).
    Packed,
    /// Marlin: `qweight` / `B` `[in/16, out*16/pack]` in 16x64 tiles, permuted `scales` `[groups, out]`.
    Marlin,
    /// bitsandbytes NF4 / FP4: `weight` U8 `[numel/2, 1]` plus `absmax` and the code table.
    Bnb4,
    /// bitsandbytes LLM.int8(): `weight` I8 `[out, in]`, `SCB` `[out]` (value `q * SCB / 127`).
    Bnb8,
    /// compressed-tensors `int-quantized`: `weight` I8 `[out, in]`, `weight_scale`, optional I8 `weight_zero_point`.
    Int8,
    /// AutoAWQ `gemv_fast`: `qweight` I16 `[out/4, in]` (four rows interleaved in every 16-bit word,
    /// values reordered inside blocks of 32 columns), `scales` and `zeros` F16 `[groups, out]`
    /// (or `[out, groups]`), the zeros stored as `-zero * scale`.
    AwqFast,
    /// HQQ: `W_q` bit-packed along the rows of the `[R, C]` matrix the weight was reshaped to
    /// (`[numel/group, group]` for `axis` 1, `[group, numel/group]` for `axis` 0), float `scale`
    /// and `zero` with one value per row (axis 1) or per column (axis 0) of that matrix.
    Hqq,
    /// Marlin 2:4 sparse (`marlin_24`): `B_24` I32 `[in/32, out*16/pack]` holding the kept half of
    /// every group of four inputs in 16x64 tiles, `meta` I16 `[in/32, out*2]` (CUTLASS-ordered 2-bit
    /// positions), permuted `s` `[groups, out]`; values are offset by `2^(bits-1)`.
    Marlin24,
}

/// `AWQ_POS[c]`: the nibble of a 32-bit word that holds output column `c % 8` (AutoAWQ packs the
/// columns in the order 0, 2, 4, 6, 1, 3, 5, 7).
const AWQ_POS: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// What was found for one quantised linear.
#[derive(Clone, Debug, Default, PartialEq)]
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
    /// zero points are packed along the groups instead of the output rows (compressed-tensors, AWQ gemv)
    pub zp_cols: bool,
    /// every zero point is the middle of the range (8-bit then fits Q8_0)
    pub sym: bool,
    pub zeros: Option<String>,
    /// float zero points stored as a plain tensor (`value = (q - zf) * scale`; AWQ `gemv_fast` keeps
    /// `-zero * scale` there instead), one per scale
    pub zf: Option<String>,
    /// HQQ `axis` 0: the groups are strided over the flattened weight, not runs of inputs
    pub strided: bool,
    /// the scale tensor; empty when the layout has none (bitsandbytes 4-bit)
    pub scales: String,
    pub g_idx: Option<String>,
    /// further whole tensors the layout reads, in order: the Marlin act-order sort indices; for
    /// bitsandbytes 4-bit `absmax`, `quant_map` and, when double-quantised, `nested_absmax` and `nested_quant_map`
    pub extra: Vec<String>,
    /// values of one row of scales / words of one row of zero points (AWQ gemv pads both)
    pub sstride: usize,
    pub zstride: usize,
    /// one scale for the whole matrix
    pub scalar: bool,
    /// one zero point for the whole matrix (compressed-tensors `strategy: tensor`)
    pub zscalar: bool,
    /// bitsandbytes 4-bit: values per absmax
    pub block: usize,
    /// bitsandbytes double quantisation: absmax values per second-level absmax (0: not nested), and its offset
    pub nested_block: usize,
    pub nested_offset: f32,
}

/// The raw tensors of one linear, read whole.
#[derive(Default)]
pub struct Parts {
    pub qweight: Vec<u8>,
    pub qzeros: Option<Vec<u8>>,
    pub scales: Vec<f32>,
    pub g_idx: Option<Vec<i32>>,
    /// the floats of [`Plan::zf`]
    pub zf: Vec<f32>,
    /// the bytes of [`Plan::extra`]
    pub extra: Vec<Vec<u8>>,
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}
fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// Value `j` (0..32) of the 3-bit AutoGPTQ group: 32 values in 3 words. Word 0 holds values 0..10 in
/// bits 0..30 and the low 2 bits of value 10 on top; word 1 the third bit of value 10, values 11..21
/// in bits 1..31 and the low bit of value 21; word 2 the upper 2 bits of value 21 and values 22..32.
fn get3(w: [u32; 3], j: usize) -> u32 {
    match j {
        0..=9 => (w[0] >> (3 * j)) & 7,
        10 => ((w[0] >> 30) & 3) | ((w[1] & 1) << 2),
        11..=20 => (w[1] >> (3 * (j - 11) + 1)) & 7,
        21 => ((w[1] >> 31) & 1) | ((w[2] & 3) << 1),
        _ => (w[2] >> (3 * (j - 22) + 2)) & 7,
    }
}

// ------------------------------------------------------------------------------------ Marlin

/// The inverse permutations of the Marlin repack (all of them are fixed tables).
struct Tables {
    /// Marlin 2:4, `[4-bit, 8-bit]`: where the value at tile position `p` of a 1024-long chunk ended up
    w24: [Vec<usize>; 2],
    /// Marlin 2:4: where the scale at position `p` of a 64-long chunk ended up
    s24: Vec<usize>,
    /// AWQ `gemv_fast`: where column `k` of a block of 32 sits after the two in-block reorders
    fast: [usize; 32],
    /// `[4-bit, 8-bit]`: where the value at tile position `p` of a 1024-long chunk ended up
    weights: [Vec<usize>; 2],
    /// where the scale at position `p` of a 64-long (grouped) / 32-long (per-channel) chunk ended up
    scales: [Vec<usize>; 2],
    /// `[4-bit, 8-bit]`: inverse of the zero-point interleave
    interleave: [Vec<usize>; 2],
}

/// `perm` of the Marlin repack: `packed[j] = tile[perm[j]]` within every chunk of 1024 values of a
/// row of 16x16 tiles; the values are then interleaved for the dequantisation code.
fn marlin_weight_perm(bits: u32) -> Vec<usize> {
    let mut base = vec![];
    for i in 0..32 {
        let col = i / 4;
        let mut p1 = vec![];
        for block in 0..2 {
            for row in [
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ] {
                p1.push(16 * row + col + 8 * block);
            }
        }
        for j in 0..4 {
            base.extend(p1.iter().map(|p| p + 256 * j));
        }
    }
    let il = marlin_interleave(bits);
    base.chunks(il.len())
        .flat_map(|c| il.iter().map(move |t| c[*t]))
        .collect()
}
/// `get_weight_perm_24`: like [`marlin_weight_perm`] with the column split of the compressed tiles.
fn marlin24_weight_perm(bits: u32) -> Vec<usize> {
    let mut base = vec![];
    for i in 0..32 {
        let col = i / 4;
        let col_o = col / 2;
        let mut p1 = vec![];
        for block in 0..2 {
            for row in [
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ] {
                p1.push(16 * row + col_o * 256 + 8 * (col % 2) + 4 * block);
            }
        }
        for j in 0..4 {
            base.extend(p1.iter().map(|p| p + j));
        }
    }
    let il = marlin_interleave(bits);
    base.chunks(il.len())
        .flat_map(|c| il.iter().map(move |t| c[*t]))
        .collect()
}
/// `get_scale_perms_24()[0]` (grouped scales; the per-channel one is the identity).
fn marlin24_scale_perm() -> Vec<usize> {
    (0..8)
        .flat_map(|i| [0, 4, 1, 5, 2, 6, 3, 7].map(|j| i * 8 + j))
        .collect()
}
/// Where CUTLASS' metadata reordering puts element `(row, col)` of the `m x ncols` int16 matrix.
fn marlin24_meta_offset(m: usize, row: usize, col: usize) -> usize {
    let dr = row / 64 * 64
        + (row % 2) * 2
        + (row % 8) / 4
        + ((row % 32) % 4) / 2 * 32
        + ((row % 64) / 8) * 4;
    let tr = i64::from(dr.is_multiple_of(2) && col % 2 == 1);
    let bl = i64::from(dr % 2 == 1 && col.is_multiple_of(2));
    let (dr, dc) = (dr as i64 + tr - bl, col as i64 - (tr - bl));
    ((dc / 2) * m as i64 * 2 + dr * 2 + dc % 2) as usize
}
fn marlin_interleave(bits: u32) -> &'static [usize] {
    if bits == 4 {
        &[0, 2, 4, 6, 1, 3, 5, 7]
    } else {
        &[0, 2, 1, 3]
    }
}
/// `scale_perm` (grouped scales and every zero point) or `scale_perm_single` (one group).
fn marlin_scale_perm(single: bool) -> Vec<usize> {
    if single {
        (0..4)
            .flat_map(|i| [0, 1, 8, 9, 16, 17, 24, 25].map(|j| 2 * i + j))
            .collect()
    } else {
        (0..8)
            .flat_map(|i| (0..8).map(move |j| i + 8 * j))
            .collect()
    }
}
fn invert(p: &[usize]) -> Vec<usize> {
    let mut inv = vec![0; p.len()];
    for (j, v) in p.iter().enumerate() {
        inv[*v] = j;
    }
    inv
}
/// AutoAWQ `pack_intweight`, in-block part: columns `k` of a block of 32 are first regrouped as
/// `(a, b, c) -> (b, a, c)` over 4x4x2, then each 8 as `(x, y) -> (y, x)` over 4x2.
fn fast_positions() -> [usize; 32] {
    let mut a = [0usize; 32];
    for (k, v) in a.iter_mut().enumerate() {
        *v = k;
    }
    let mut b = [0usize; 32];
    for i in 0..4 {
        for j in 0..4 {
            for c in 0..2 {
                b[j * 8 + i * 2 + c] = a[i * 8 + j * 2 + c];
            }
        }
    }
    let mut y = [0usize; 32];
    for g in 0..4 {
        for yy in 0..2 {
            for x in 0..4 {
                y[g * 8 + yy * 4 + x] = b[g * 8 + x * 2 + yy];
            }
        }
    }
    // `y[position] = k`; the table wanted is `position[k]`
    let mut pos = [0usize; 32];
    for (p, k) in y.iter().enumerate() {
        pos[*k] = p;
    }
    pos
}
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        fast: fast_positions(),
        w24: [4, 8].map(|b| invert(&marlin24_weight_perm(b))),
        s24: invert(&marlin24_scale_perm()),
        weights: [4, 8].map(|b| invert(&marlin_weight_perm(b))),
        scales: [false, true].map(|s| invert(&marlin_scale_perm(s))),
        interleave: [4, 8].map(|b| invert(marlin_interleave(b))),
    })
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
    /// Words that hold `n` values packed along one axis.
    fn words_along(&self, n: usize) -> usize {
        if self.layout == Layout::Gptq && self.bits == 3 {
            n / 32 * 3
        } else {
            n.div_ceil(self.pack())
        }
    }
    /// Bytes `qweight` has to have.
    fn qbytes(&self) -> usize {
        match self.layout {
            Layout::Gptq => 4 * self.words_along(self.cols) * self.rows,
            Layout::Awq => 4 * self.cols * (self.rows / 8),
            Layout::Packed => 4 * self.rows * self.words_along(self.cols),
            Layout::Marlin => 4 * (self.cols / 16) * (self.rows * 16 / self.pack()),
            Layout::Bnb4 => self.rows * self.cols / 2,
            Layout::Bnb8 | Layout::Int8 => self.rows * self.cols,
            Layout::AwqFast => 2 * (self.rows / 4) * self.cols,
            Layout::Marlin24 => 4 * (self.cols / 32) * (self.rows * 16 / self.pack()),
            Layout::Hqq => {
                let (r, c) = self.hqq_dims();
                let w = if self.bits == 3 { 4 } else { 1 };
                w * c * self.hqq_stored_rows(r)
            }
        }
    }
    /// Bytes the zero-point tensor has to have.
    fn zero_bytes(&self) -> usize {
        if self.zscalar {
            return if self.layout == Layout::Int8 { 1 } else { 4 };
        }
        4 * match self.layout {
            Layout::Gptq => self.groups * self.words_along(self.rows),
            Layout::Awq => self.groups * (self.rows / 8),
            Layout::Marlin => self.groups * (self.rows / self.pack()),
            Layout::Packed if self.zp_cols => self.rows * self.zstride,
            Layout::Packed => (self.rows / self.pack()) * self.groups,
            // one byte per zero point
            Layout::Int8 => return self.rows * self.groups,
            Layout::Bnb4 | Layout::Bnb8 | Layout::AwqFast | Layout::Hqq | Layout::Marlin24 => 0,
        }
    }
    /// `[R, C]`: the matrix an HQQ weight was reshaped to before it was quantised.
    fn hqq_dims(&self) -> (usize, usize) {
        let n = self.rows * self.cols;
        if self.strided {
            (self.group, n / self.group)
        } else {
            (n / self.group, self.group)
        }
    }
    /// Rows of the packed `W_q` for a matrix of `r` rows.
    fn hqq_stored_rows(&self, r: usize) -> usize {
        match self.bits {
            3 => r.div_ceil(10),
            b => r / (8 / b as usize),
        }
    }
    /// Floats the scale tensor has to have.
    fn scale_len(&self) -> usize {
        match self.layout {
            Layout::Bnb4 => 0,
            Layout::Bnb8 => self.rows,
            Layout::Hqq => self.rows * self.cols / self.group,
            Layout::AwqFast => self.sstride * self.rows,
            _ if self.scalar => 1,
            Layout::Packed | Layout::Int8 => self.rows * self.sstride,
            _ => self.groups * self.rows,
        }
    }
    /// The stored type the served bytes have.
    pub fn dtype(&self) -> DType {
        let aligned = self.cols.is_multiple_of(32)
            && self.group.is_multiple_of(32)
            && !self.perm
            && !self.strided;
        match (self.layout, self.bits) {
            (Layout::Bnb4, _) => DType::BF16,
            (_, 2..=4) if aligned => DType::Q4_1,
            (_, 8) if self.sym && aligned => DType::Q8_0,
            // `q - zero` needs 9 bits: half floats keep every such integer
            (_, 8) if !self.sym => DType::F16,
            _ => DType::BF16,
        }
    }
    /// Check that the tensors have the sizes the plan expects.
    pub fn check(&self, p: &Parts) -> Res<()> {
        if p.qweight.len() != self.qbytes() {
            return Err("qweight has the wrong size".into());
        }
        match (&p.qzeros, &self.zeros) {
            (Some(z), Some(_)) if z.len() == self.zero_bytes() => {}
            (None, None) => {}
            _ => return Err("qzeros has the wrong size".into()),
        }
        if p.scales.len() != self.scale_len() {
            return Err("scales has the wrong size".into());
        }
        if self.zf.is_some() && p.zf.len() != self.scale_len() {
            return Err("the zero points have the wrong size".into());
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
        if p.extra.len() != self.extra.len() {
            return Err("a companion tensor is missing".into());
        }
        if self.layout == Layout::Bnb4 {
            self.check_bnb4(p)?;
        }
        if self.layout == Layout::Marlin24 && p.extra[0].len() != self.rows * self.cols / 8 {
            return Err("the metadata has the wrong size".into());
        }
        Ok(())
    }
    fn check_bnb4(&self, p: &Parts) -> Res<()> {
        let numel = self.rows * self.cols;
        let blocks = numel.div_ceil(self.block);
        let nested = self.nested_block > 0;
        let sizes = if nested {
            vec![blocks, 64, 4 * blocks.div_ceil(self.nested_block), 1024]
        } else {
            vec![4 * blocks, 64]
        };
        let names = ["absmax", "quant_map", "nested_absmax", "nested_quant_map"];
        for ((b, n), name) in p.extra.iter().zip(&sizes).zip(names) {
            if b.len() != *n {
                return Err(format!(
                    "{name} has {} bytes, {n} expected (float32 values; uint8 codes for a nested absmax)",
                    b.len()
                ));
            }
        }
        Ok(())
    }
    fn qval(&self, qw: &[u8], o: usize, i: usize) -> u32 {
        let (b, pack) = (self.bits as usize, self.pack());
        match self.layout {
            Layout::Gptq if self.bits == 3 => {
                let at = (i / 32) * 3 * self.rows + o;
                let w = [
                    word(qw, at),
                    word(qw, at + self.rows),
                    word(qw, at + 2 * self.rows),
                ];
                get3(w, i % 32)
            }
            Layout::Gptq => {
                (word(qw, (i / pack) * self.rows + o) >> ((i % pack) * b)) & self.mask()
            }
            Layout::Awq => (word(qw, i * (self.rows / 8) + o / 8) >> (AWQ_POS[o % 8] * 4)) & 15,
            Layout::Packed => {
                let per = self.cols.div_ceil(pack);
                (word(qw, o * per + i / pack) >> ((i % pack) * b)) & self.mask()
            }
            Layout::Marlin => {
                // `i` is the Marlin row (input feature) here, `o` the output column
                let idx = (o / 16) * 256 + (i % 16) * 16 + o % 16;
                let t = &tables().weights[usize::from(self.bits == 8)];
                let j = (idx / 1024) * 1024 + t[idx % 1024];
                let at = (i / 16) * (self.rows * 16 / pack) + j / pack;
                (word(qw, at) >> ((j % pack) * b)) & self.mask()
            }
            Layout::Int8 | Layout::Bnb8 => u32::from(qw[o * self.cols + i] ^ 0x80),
            // served by `bnb4_rows`, never value by value
            Layout::Bnb4 => 0,
            Layout::Marlin24 => {
                // `i` is the row of the compressed matrix (half the inputs), `o` the output column
                let idx = (o / 16) * 256 + (i % 16) * 16 + o % 16;
                let j = (idx / 1024) * 1024 + tables().w24[usize::from(self.bits == 8)][idx % 1024];
                let at = (i / 16) * (self.rows * 16 / pack) + j / pack;
                (word(qw, at) >> ((j % pack) * b)) & self.mask()
            }
            Layout::Hqq => {
                let (r, c) = self.hqq_dims();
                let f = o * self.cols + i;
                let (row, col) = (f / c, f % c);
                if self.bits == 8 {
                    u32::from(qw[row * c + col])
                } else if self.bits == 3 {
                    let step = self.hqq_stored_rows(r);
                    let (k, srow) = (row / step, row % step);
                    (word(qw, srow * c + col) >> (27 - 3 * k)) & 7
                } else {
                    let b = self.bits as usize;
                    let step = r / (8 / b);
                    let (k, srow) = (row / step, row % step);
                    (u32::from(qw[srow * c + col]) >> (8 - b * (k + 1))) & ((1 << b) - 1)
                }
            }
            Layout::AwqFast => {
                // where the column `i` of its 32-wide block went, then the row interleave
                let y = (i / 32) * 32 + tables().fast[i % 32];
                let f = (o % 4) * 64 + y % 64;
                let at = (o / 4) * self.cols + (y / 64) * 64 + f / 4;
                let h = u32::from(u16::from_le_bytes([qw[2 * at], qw[2 * at + 1]]));
                (h >> (4 * (f % 4))) & 15
            }
        }
    }
    fn zval(&self, z: Option<&[u8]>, o: usize, g: usize) -> i32 {
        let (b, pack) = (self.bits as usize, self.pack());
        let Some(z) = z else { return self.mid() };
        let m = self.mask();
        if self.zscalar {
            return match self.layout {
                Layout::Int8 => 128 + i32::from(z[0] as i8),
                _ => (word(z, 0) & m) as i32,
            };
        }
        match self.layout {
            Layout::Gptq if self.bits == 3 => {
                let at = g * (self.rows / 32 * 3) + (o / 32) * 3;
                get3([word(z, at), word(z, at + 1), word(z, at + 2)], o % 32) as i32 + self.zshift
            }
            Layout::Gptq => {
                ((word(z, g * (self.rows / pack) + o / pack) >> ((o % pack) * b)) & m) as i32
                    + self.zshift
            }
            Layout::Awq => {
                ((word(z, g * (self.rows / 8) + o / 8) >> (AWQ_POS[o % 8] * 4)) & 15) as i32
            }
            Layout::Marlin => {
                // undo the 64-wide scale permutation, then the interleave, then the column packing
                let t = tables();
                let idx = g * self.rows + o;
                let a = (idx / 64) * 64 + t.scales[0][idx % 64];
                let il = &t.interleave[usize::from(self.bits == 8)];
                let c = (a / pack) * pack + il[a % pack];
                let col = c % self.rows;
                ((word(z, g * (self.rows / pack) + col / pack) >> ((col % pack) * b)) & m) as i32
            }
            Layout::Packed if self.zp_cols => {
                ((word(z, o * self.zstride + g / pack) >> ((g % pack) * b)) & m) as i32
            }
            Layout::Packed => {
                ((word(z, (o / pack) * self.groups + g) >> ((o % pack) * b)) & m) as i32
            }
            Layout::Int8 => 128 + i32::from(z[o * self.groups + g] as i8),
            Layout::Bnb4 | Layout::Bnb8 | Layout::AwqFast | Layout::Hqq | Layout::Marlin24 => {
                self.mid()
            }
        }
    }
    fn sval(&self, p: &Parts, o: usize, g: usize) -> f32 {
        if self.scalar {
            return p.scales[0];
        }
        match self.layout {
            Layout::Packed | Layout::Int8 => p.scales[o * self.sstride + g],
            Layout::Bnb8 => p.scales[o] / 127.0,
            Layout::Marlin24 => {
                let idx = g * self.rows + o;
                if self.groups == 1 {
                    p.scales[idx]
                } else {
                    p.scales[idx / 64 * 64 + tables().s24[idx % 64]]
                }
            }
            Layout::AwqFast if self.zp_cols => p.scales[o * self.groups + g],
            Layout::Marlin => {
                let single = self.groups == 1;
                let (m, inv) = (
                    if single { 32 } else { 64 },
                    &tables().scales[usize::from(single)],
                );
                let idx = g * self.rows + o;
                p.scales[(idx / m) * m + inv[idx % m]]
            }
            _ => p.scales[g * self.rows + o],
        }
    }
    /// For Marlin act-order files: the Marlin row that holds each input column.
    fn col_rows(&self, p: &Parts) -> Res<Option<Vec<usize>>> {
        if self.layout != Layout::Marlin || !self.perm {
            return Ok(None);
        }
        let sort = &p.extra[0];
        if sort.len() != 4 * self.cols {
            return Err("the sort indices have the wrong size".into());
        }
        let mut inv = vec![usize::MAX; self.cols];
        for r in 0..self.cols {
            let c = word(sort, r) as i32;
            if c < 0 || c as usize >= self.cols || inv[c as usize] != usize::MAX {
                return Err("the sort indices are not a permutation of the inputs".into());
            }
            inv[c as usize] = r;
        }
        Ok(Some(inv))
    }
    /// Quantised values, zero points and scales of every input column of output row `o`.
    fn decode_row(
        &self,
        p: &Parts,
        cr: Option<&[usize]>,
        o: usize,
        q: &mut [u32],
        z: &mut [f32],
        s: &mut [f32],
    ) {
        if self.layout == Layout::Marlin24 {
            let meta = &p.extra[0];
            let ncols = self.cols / 16;
            let flat = |at: usize| u16::from_le_bytes([meta[2 * at], meta[2 * at + 1]]);
            let row: Vec<u16> = (0..ncols)
                .map(|c| flat(marlin24_meta_offset(self.rows, o, c)))
                .collect();
            let mid = self.mid() as u32;
            for i in 0..self.cols {
                let quad = i / 4;
                let nib = (row[quad / 4] >> (4 * (quad % 4))) & 15;
                let (i0, i1) = (usize::from(nib & 3), usize::from(nib >> 2));
                // the kept values sit at `2 * quad + {0, 1}` of the compressed row
                q[i] = if i % 4 == i0 {
                    self.qval(&p.qweight, o, 2 * quad)
                } else if i % 4 == i1 {
                    self.qval(&p.qweight, o, 2 * quad + 1)
                } else {
                    mid
                };
                let g = i / self.group;
                s[i] = self.sval(p, o, g);
                z[i] = mid as f32;
            }
            return;
        }
        if self.layout == Layout::Hqq {
            let (_, c) = self.hqq_dims();
            for i in 0..self.cols {
                let f = o * self.cols + i;
                // one scale and zero per row of the reshaped matrix (axis 1) or per column (axis 0)
                let at = if self.strided { f % c } else { f / c };
                q[i] = self.qval(&p.qweight, o, i);
                s[i] = p.scales[at];
                z[i] = p.zf[at];
            }
            return;
        }
        let mut last = usize::MAX;
        let (mut zg, mut sg) = (0.0f32, 0.0);
        for i in 0..self.cols {
            // the stored row of this column (Marlin act-order stores the inputs sorted by group)
            let r = cr.map_or(i, |c| c[i]);
            let g = match (&p.g_idx, self.perm) {
                (Some(gi), true) => gi[r] as usize,
                _ => i / self.group,
            };
            if g != last {
                last = g;
                sg = self.sval(p, o, g);
                zg = if self.layout == Layout::AwqFast {
                    // stored as the float `-zero * scale`: the integer zero point is recovered by rounding
                    if p.zf.is_empty() || sg == 0.0 {
                        self.mid() as f32
                    } else {
                        let at = if self.zp_cols {
                            o * self.groups + g
                        } else {
                            g * self.rows + o
                        };
                        (-p.zf[at] / sg).round()
                    }
                } else {
                    self.zval(p.qzeros.as_deref(), o, g) as f32
                };
            }
            q[i] = self.qval(&p.qweight, o, r);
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
    /// Rows of a bitsandbytes 4-bit weight: `code[nibble] * absmax[element / block]`, the first
    /// element of a byte in its high nibble, blocks running over the flattened `[out, in]` matrix.
    fn bnb4_rows(&self, p: &Parts, first: usize, n: usize) -> Res<Vec<f32>> {
        let code: Vec<f32> = (0..16).map(|i| f32_at(&p.extra[1], i)).collect();
        let nested = self.nested_block > 0;
        let absmax = |b: usize| {
            if nested {
                // the absmax values are themselves 8-bit codes with a second-level absmax and offset
                let q = usize::from(p.extra[0][b]);
                f32_at(&p.extra[3], q) * f32_at(&p.extra[2], b / self.nested_block)
                    + self.nested_offset
            } else {
                f32_at(&p.extra[0], b)
            }
        };
        let start = first * self.cols;
        let mut out = Vec::with_capacity(n * self.cols);
        let (mut last, mut am) = (usize::MAX, 0.0);
        for f in start..start + n * self.cols {
            if f / self.block != last {
                last = f / self.block;
                am = absmax(last);
            }
            let b = p.qweight[f / 2];
            let nib = if f % 2 == 0 { b >> 4 } else { b & 15 };
            out.push(code[usize::from(nib)] * am);
        }
        Ok(out)
    }
    /// Rows `first..first+n` as f32: `(q - zero) * scale`. This is the reference every packed form is held to.
    pub fn dequantise_rows(&self, p: &Parts, first: usize, n: usize) -> Res<Vec<f32>> {
        self.check(p)?;
        self.span(first, n)?;
        if self.layout == Layout::Bnb4 {
            return self.bnb4_rows(p, first, n);
        }
        let cr = self.col_rows(p)?;
        let mut out = Vec::with_capacity(n * self.cols);
        let (mut q, mut z, mut s) = (
            vec![0u32; self.cols],
            vec![0f32; self.cols],
            vec![0f32; self.cols],
        );
        for o in first..first + n {
            self.decode_row(p, cr.as_deref(), o, &mut q, &mut z, &mut s);
            out.extend((0..self.cols).map(|i| (q[i] as f32 - z[i]) * s[i]));
        }
        Ok(out)
    }
    /// Rows `first..first+n` in the stored type [`Plan::dtype`].
    pub fn encode_rows(&self, p: &Parts, first: usize, n: usize) -> Res<Vec<u8>> {
        let dt = self.dtype();
        if matches!(dt, DType::BF16 | DType::F16) {
            let mut out = Vec::new();
            let v = self.dequantise_rows(p, first, n)?;
            if dt == DType::BF16 {
                push_bf16(&v, &mut out);
            } else {
                for x in &v {
                    let h = f32_to_f16(*x);
                    if !f16_to_f32(h).is_finite() {
                        return Err(format!("{x} does not fit a half float"));
                    }
                    out.extend_from_slice(&h.to_le_bytes());
                }
            }
            return Ok(out);
        }
        self.check(p)?;
        self.span(first, n)?;
        let cr = self.col_rows(p)?;
        let mut out = Vec::new();
        let (mut q, mut z, mut s) = (
            vec![0u32; self.cols],
            vec![0f32; self.cols],
            vec![0f32; self.cols],
        );
        for o in first..first + n {
            self.decode_row(p, cr.as_deref(), o, &mut q, &mut z, &mut s);
            for b in 0..self.cols / 32 {
                let i0 = b * 32;
                let dh = f32_to_f16(s[i0]);
                let d = f16_to_f32(dh);
                if !d.is_finite() {
                    return Err(format!("scale {} does not fit a half float", s[i0]));
                }
                out.extend_from_slice(&dh.to_le_bytes());
                if dt == DType::Q4_1 {
                    let mh = f32_to_f16(-z[i0] * d);
                    out.extend_from_slice(&mh.to_le_bytes());
                    for j in 0..16 {
                        out.push((q[i0 + j] | (q[i0 + j + 16] << 4)) as u8);
                    }
                } else {
                    for i in i0..i0 + 32 {
                        let v = q[i] as f32 - z[i];
                        if v.fract() != 0.0 || !(-128.0..=127.0).contains(&v) {
                            return Err(format!(
                                "8-bit value {v} does not fit Q8_0 (the zero point is not the middle of the range)"
                            ));
                        }
                        out.push(v as i32 as i8 as u8);
                    }
                }
            }
        }
        Ok(out)
    }
    /// Does every zero point in `z` (the stored bytes) sit in the middle of the range?
    fn all_mid(&self, z: &[u8]) -> bool {
        (0..self.groups).all(|g| (0..self.rows).all(|o| self.zval(Some(z), o, g) == self.mid()))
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
    /// AWQ `version: gemv` (`qweight` `[out, in/8]`)
    pub awq_gemv: bool,
    /// AWQ `version: gemv_fast`, whose interleaved packing is not supported
    pub awq_fast: bool,
    /// `quant_method` marlin / gptq_marlin / awq_marlin, `checkpoint_format: marlin` or `is_marlin_format`
    pub marlin: bool,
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
        let (method, fmt, version) = (s("quant_method"), s("checkpoint_format"), s("version"));
        QCfg {
            marlin: matches!(
                method.as_deref(),
                Some("marlin" | "gptq_marlin" | "awq_marlin")
            ) || fmt.as_deref() == Some("marlin")
                || qc.get("is_marlin_format").and_then(Value::as_bool) == Some(true),
            method,
            // older AutoAWQ files say w_bit / q_group_size
            bits: pick("bits", "num_bits")
                .or_else(|| qc.get("w_bit"))
                .and_then(Value::as_u64)
                .map(|b| b as u32),
            group_size: pick("group_size", "group_size")
                .or_else(|| qc.get("q_group_size"))
                .and_then(Value::as_i64),
            sym: pick("sym", "symmetric").and_then(Value::as_bool),
            desc_act: qc.get("desc_act").and_then(Value::as_bool),
            v2: fmt.is_some_and(|f| f.contains("v2")),
            awq_gemv: version.as_deref() == Some("gemv"),
            awq_fast: version.is_some_and(|v| v.starts_with("gemv_fast")),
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
    I16,
    I32,
    I64,
    Float,
    /// `U8` or `I8`
    Byte,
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
fn count(m: &Meta) -> u64 {
    m.shape.iter().product()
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
            "{pack} values per 32-bit word is not a supported width (2, 3, 4 and 8 bits are)"
        ));
    }
    Ok(32 / pack as u32)
}

/// Names of the main tensors of a GPTQ-like group.
struct Names {
    qweight: &'static str,
    scales: &'static str,
    qzeros: &'static str,
}
const GPTQ_NAMES: Names = Names {
    qweight: "qweight",
    scales: "scales",
    qzeros: "qzeros",
};
/// The IST-DASLab / AutoGPTQ Marlin checkpoint: `B` and `s` (no zero points).
const MARLIN_NAMES: Names = Names {
    qweight: "B",
    scales: "s",
    qzeros: "qzeros",
};

/// `qweight` `[in/16, out*16/pack]` with `pack` 8 (4-bit) or 4 (8-bit): the Marlin shape for `out` outputs.
fn marlin_pack(qc: usize, out: usize) -> Option<usize> {
    [8, 4].into_iter().find(|p| qc * p == 16 * out)
}

/// Find every quantised linear in `meta`. `read` returns the bytes of a (small) tensor: `g_idx`,
/// `weight_shape`, zero points and the bitsandbytes `quant_state` are looked at while opening.
pub fn find(
    meta: &HashMap<String, Meta>,
    cfg: &QCfg,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Vec<Found>> {
    let mut names: Vec<&String> = meta.keys().collect();
    names.sort_unstable();
    let mut out = vec![];
    for n in names {
        let int = meta[n].elem == Elem::I32;
        // layouts that are recognised but not implemented: say so instead of failing on a missing weight
        if let Some(b) = n.strip_suffix(".B_24") {
            let wn = format!("{b}.weight");
            if meta.contains_key(&wn) {
                continue;
            }
            let (plan, mut hidden) =
                plan_marlin24(b, meta, cfg).map_err(|e| format!("{n}: {e}"))?;
            hidden.push(n.clone());
            out.push(Found {
                qweight: n.clone(),
                name: wn,
                plan,
                hidden,
            });
            continue;
        }
        if let Some(b) = n.strip_suffix(".W_q")
            && meta.contains_key(&format!("{b}.nbits"))
        {
            let wn = format!("{b}.weight");
            if meta.contains_key(&wn) {
                continue;
            }
            let (plan, mut hidden) = plan_hqq(b, meta, read).map_err(|e| format!("{n}: {e}"))?;
            hidden.push(n.clone());
            out.push(Found {
                qweight: n.clone(),
                name: wn,
                plan,
                hidden,
            });
            continue;
        }
        if meta[n].elem == Elem::I16
            && let Some(b) = n.strip_suffix(".qweight")
        {
            let wn = format!("{b}.weight");
            if meta.contains_key(&wn) {
                continue;
            }
            let (plan, mut hidden) =
                plan_awq_fast(b, meta, cfg).map_err(|e| format!("{n}: {e}"))?;
            hidden.push(n.clone());
            out.push(Found {
                qweight: n.clone(),
                name: wn,
                plan,
                hidden,
            });
            continue;
        }
        let bnb4 = [
            ".quant_state.bitsandbytes__nf4",
            ".quant_state.bitsandbytes__fp4",
        ]
        .into_iter()
        .find_map(|s| n.strip_suffix(s));
        let (wn, planned, own) = if let (true, Some(b)) = (int, n.strip_suffix(".qweight")) {
            let wn = format!("{b}.weight");
            if meta.contains_key(&wn) {
                continue;
            }
            (wn, plan_int(b, &GPTQ_NAMES, meta, cfg, read), true)
        } else if let (true, Some(b)) = (int, n.strip_suffix(".weight_packed")) {
            let wn = format!("{b}.weight");
            if meta.contains_key(&wn) {
                continue;
            }
            (wn, plan_packed(b, meta, cfg, read), true)
        } else if let (true, Some(b)) = (int, n.strip_suffix(".B")) {
            let wn = format!("{b}.weight");
            let sn = format!("{b}.s");
            if meta.contains_key(&wn) || meta.get(&sn).is_none_or(|s| s.elem != Elem::Float) {
                continue;
            }
            (wn, plan_int(b, &MARLIN_NAMES, meta, cfg, read), true)
        } else if let Some(wn) = bnb4 {
            (wn.to_string(), plan_bnb4(wn, n, meta, read), false)
        } else if let Some(b) = n.strip_suffix(".SCB") {
            let wn = format!("{b}.weight");
            if meta.get(&wn).is_none_or(|w| w.elem != Elem::Byte) || meta[n].elem != Elem::Float {
                continue;
            }
            (wn.clone(), plan_bnb8(&wn, b, meta), false)
        } else if let Some(b) = n.strip_suffix(".weight_scale") {
            let wn = format!("{b}.weight");
            let ct = cfg
                .method
                .as_deref()
                .is_none_or(|m| m.contains("compressed"));
            if !ct
                || meta.get(&wn).is_none_or(|w| w.elem != Elem::Byte)
                || meta[n].elem != Elem::Float
            {
                continue;
            }
            (wn.clone(), plan_int8(&wn, b, meta, cfg), false)
        } else {
            continue;
        };
        let (mut plan, mut hidden) = planned.map_err(|e| format!("{n}: {e}"))?;
        // 8-bit weights whose zero points all sit in the middle are plain symmetric (Q8_0)
        if plan.bits == 8
            && let Some(zn) = plan.zeros.clone()
        {
            let z = read(&zn).map_err(|e| format!("{n}: {e}"))?;
            if z.len() == plan.zero_bytes() && plan.all_mid(&z) {
                plan.sym = true;
            }
        }
        if own {
            hidden.push(n.clone());
        }
        out.push(Found {
            qweight: if own { n.clone() } else { wn.clone() },
            name: wn,
            plan,
            hidden,
        });
    }
    Ok(out)
}

type Planned = (Plan, Vec<String>);

/// `g_idx` of a GPTQ-like tensor: is it anything but the plain `i / group`?
fn read_g_idx(
    gn: &str,
    meta: &HashMap<String, Meta>,
    cols: usize,
    group: usize,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<bool> {
    if meta[gn].elem != Elem::I32 || meta[gn].shape != [cols as u64] {
        return Err(format!("{gn} must be I32 [{cols}]"));
    }
    let b = read(gn)?;
    Ok(b.chunks_exact(4)
        .enumerate()
        .any(|(i, c)| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) != (i / group) as i32))
}

fn plan_int(
    base: &str,
    nm: &Names,
    meta: &HashMap<String, Meta>,
    cfg: &QCfg,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Planned> {
    let q = want(
        meta,
        &format!("{base}.{}", nm.qweight),
        Elem::I32,
        "qweight",
    )?;
    let (qr, qc) = dims2("qweight", q)?;
    let sn = format!("{base}.{}", nm.scales);
    let s = want(meta, &sn, Elem::Float, "scales")?;
    let (sr, sc) = dims2("scales", s)?;
    let zn = format!("{base}.{}", nm.qzeros);
    let zm = match meta.get(&zn) {
        Some(m) if m.elem == Elem::I32 => Some(m),
        Some(_) => return Err("qzeros must be I32".into()),
        None => None,
    };
    let zeros = zm.map(|_| zn.clone());
    let mut hidden = vec![sn.clone()];
    hidden.extend(zeros.clone());
    // the four families are told apart by the shape of qweight against the scales
    let mut plan = Plan {
        zeros,
        scales: sn,
        sstride: sr,
        ..Plan::default()
    };
    // AWQ gemv: qweight [out, in/8] and scales [out, W*8] share their row count (and, by accident,
    // sometimes their column count with a GPTQ file, so this is decided first)
    let gemv = qr == sr
        && sc != qc * 8
        && !cfg.awq_fast
        && (cfg.awq_gemv || cfg.method.as_deref() == Some("awq"));
    if gemv {
        // AutoAWQ GEMV: qweight [out, in/8] in plain order, scales [out, W*8] and qzeros [out, W]
        // padded so that W*8 >= groups
        let (rows, cols) = (qr, qc * 8);
        if cfg.bits.is_some_and(|b| b != 4) {
            return Err("AWQ is 4-bit only".into());
        }
        let g = match cfg.group_size {
            Some(g) if g > 0 => g as usize,
            Some(_) => cols,
            None => return Err("AWQ `gemv` needs `group_size` (q_group_size) in the config".into()),
        };
        if !cols.is_multiple_of(g) || cols / g > sc || !sc.is_multiple_of(8) {
            return Err(format!(
                "AWQ gemv scales {:?} do not fit {cols} inputs in groups of {g}",
                s.shape
            ));
        }
        if let Some(z) = zm
            && dims2("qzeros", z)? != (rows, sc / 8)
        {
            return Err(format!("qzeros {:?} must be [{rows}, {}]", z.shape, sc / 8));
        }
        plan.layout = Layout::Packed;
        plan.bits = 4;
        (plan.rows, plan.cols, plan.groups, plan.group) = (rows, cols, cols / g, g);
        plan.zp_cols = true;
        (plan.sstride, plan.zstride) = (sc, sc / 8);
    } else if let Some(pack) = marlin_pack(qc, sc) {
        let (groups, out) = (sr, sc);
        let bits = 32 / pack as u32;
        if cfg.bits.is_some_and(|b| b != bits) {
            return Err(format!(
                "the file is {bits}-bit Marlin, the config says {:?}",
                cfg.bits
            ));
        }
        if !out.is_multiple_of(64) {
            return Err(format!(
                "Marlin tiles need a multiple of 64 outputs, found {out}"
            ));
        }
        if let Some(z) = zm
            && dims2("qzeros", z)? != (groups, out / pack)
        {
            return Err(format!(
                "qzeros {:?} must be [{groups}, {}]",
                z.shape,
                out / pack
            ));
        }
        let cols = qr * 16;
        plan.layout = Layout::Marlin;
        plan.bits = bits;
        (plan.rows, plan.cols, plan.groups) = (out, cols, groups);
        plan.group = group_len(cols, groups, cfg.group_size)?;
        // act-order: the stored rows are the inputs sorted by group (`g_idx` sorted, `g_idx_sort_indices`)
        let (gn, xn) = (
            format!("{base}.g_idx"),
            format!("{base}.g_idx_sort_indices"),
        );
        let both = meta.contains_key(&gn) && meta.contains_key(&xn);
        hidden.extend([gn.clone(), xn.clone()]);
        if both && meta[&gn].shape == [cols as u64] && meta[&xn].shape == [cols as u64] {
            if meta[&gn].elem != Elem::I32 || meta[&xn].elem != Elem::I32 {
                return Err("g_idx and g_idx_sort_indices must be I32".into());
            }
            let b = read(&xn)?;
            plan.perm = b
                .chunks_exact(4)
                .enumerate()
                .any(|(i, c)| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) != i as i32);
            if plan.perm {
                plan.g_idx = Some(gn);
                plan.extra = vec![xn];
            }
        }
    } else if qc == sc {
        let (groups, out) = (sr, sc);
        let bits = match zm {
            Some(z) => {
                let (zg, zc) = dims2("qzeros", z)?;
                if zg != groups || (zc * 32 != out * 3 && !out.is_multiple_of(zc)) {
                    return Err(format!(
                        "qzeros {:?} does not match scales {:?}",
                        z.shape, s.shape
                    ));
                }
                if zc * 32 == out * 3 {
                    3
                } else {
                    bits_of(out / zc)?
                }
            }
            None => cfg
                .bits
                .filter(|b| [2, 3, 4, 8].contains(b))
                .ok_or("no qzeros and no usable `bits` in the config")?,
        };
        if cfg.bits.is_some_and(|b| b != bits) {
            return Err(format!(
                "the file is {bits}-bit, the config says {:?}",
                cfg.bits
            ));
        }
        let cols = if bits == 3 {
            if !out.is_multiple_of(32) || !qr.is_multiple_of(3) {
                return Err("3-bit GPTQ packs 32 values in 3 words: the sizes do not fit".into());
            }
            qr / 3 * 32
        } else {
            if !out.is_multiple_of(32 / bits as usize) {
                return Err("the output size is not a multiple of the pack size".into());
            }
            qr * (32 / bits as usize)
        };
        plan.layout = Layout::Gptq;
        plan.bits = bits;
        (plan.rows, plan.cols, plan.groups) = (out, cols, groups);
        plan.group = group_len(cols, groups, cfg.group_size)?;
        plan.zshift = i32::from(!cfg.v2);
        let gn = format!("{base}.g_idx");
        if meta.contains_key(&gn) {
            hidden.push(gn.clone());
            if cfg.desc_act != Some(false) {
                plan.perm = read_g_idx(&gn, meta, cols, plan.group, read)?;
                if plan.perm {
                    plan.g_idx = Some(gn);
                }
            }
        }
    } else if sc == qc * 8 && !cfg.awq_gemv {
        let (groups, out) = (sr, sc);
        if cfg.bits.is_some_and(|b| b != 4) {
            return Err("AWQ is 4-bit only".into());
        }
        if let Some(z) = zm
            && (dims2("qzeros", z)? != (groups, qc))
        {
            return Err(format!("qzeros {:?} must be [{groups}, {qc}]", z.shape));
        }
        plan.layout = Layout::Awq;
        plan.bits = 4;
        (plan.rows, plan.cols, plan.groups) = (out, qr, groups);
        plan.group = group_len(qr, groups, cfg.group_size)?;
        hidden.push(format!("{base}.g_idx"));
    } else if cfg.awq_gemv {
        return Err(
            "the config says AWQ `gemv`, but the tensors are laid out as `gemm` (or neither)"
                .into(),
        );
    } else {
        let hint = if cfg.marlin {
            " (the config says Marlin, which needs qweight [in/16, out*16/pack])"
        } else {
            ""
        };
        return Err(format!(
            "qweight {:?} and scales {:?} fit none of GPTQ, AWQ or Marlin{hint}",
            q.shape, s.shape
        ));
    }
    plan.sym = plan.zeros.is_none();
    Ok((plan, hidden))
}

/// AutoAWQ `gemv_fast`: `qweight` I16 `[out/4, in]`, `scales` and `qzeros` (F16, the latter holding
/// `-zero * scale`) either `[groups, out]` or `[out, groups]`.
fn plan_awq_fast(base: &str, meta: &HashMap<String, Meta>, cfg: &QCfg) -> Res<Planned> {
    let q = &meta[&format!("{base}.qweight")];
    let (n4, cols) = dims2("qweight", q)?;
    let rows = n4 * 4;
    if cfg.bits.is_some_and(|b| b != 4) {
        return Err("AWQ is 4-bit only".into());
    }
    if !cols.is_multiple_of(64) {
        return Err(format!(
            "AWQ gemv_fast needs a multiple of 64 inputs, found {cols}"
        ));
    }
    let sn = format!("{base}.scales");
    let sm = want(meta, &sn, Elem::Float, "scales")?;
    let (sr, sc) = dims2("scales", sm)?;
    // AutoAWQ pads the group rows to a multiple of 8 words (`calculate_zeros_width`)
    let group = match cfg.group_size {
        Some(g) if g > 0 => g as usize,
        Some(_) => cols,
        None => {
            return Err("AWQ `gemv_fast` needs `group_size` (q_group_size) in the config".into());
        }
    };
    if !cols.is_multiple_of(group) {
        return Err(format!("group_size {group} does not divide {cols} inputs"));
    }
    let groups = cols / group;
    let mult = match group {
        g if g >= 128 => 1,
        64 => 2,
        32 => 4,
        _ => {
            return Err(format!(
                "AWQ `gemv_fast` supports group sizes 32, 64 and 128+, not {group}"
            ));
        }
    };
    let padded = groups.div_ceil(8).div_ceil(mult) * mult * 8;
    if sc != rows || sr != padded {
        return Err(format!(
            "scales {:?} must be [{padded}, {rows}] for {groups} groups of {group}",
            sm.shape
        ));
    }
    let zp_cols = false;
    let zn = format!("{base}.qzeros");
    let mut hidden = vec![sn.clone()];
    let mut zf = None;
    if let Some(z) = meta.get(&zn) {
        if z.elem != Elem::Float || z.shape != sm.shape {
            return Err(format!(
                "qzeros must be a float tensor {:?} like the scales, found {:?}",
                sm.shape, z.shape
            ));
        }
        hidden.push(zn.clone());
        zf = Some(zn);
    }
    let plan = Plan {
        layout: Layout::AwqFast,
        bits: 4,
        rows,
        cols,
        groups,
        group,
        zp_cols,
        sym: zf.is_none(),
        zf,
        scales: sn,
        sstride: sr,
        ..Plan::default()
    };
    Ok((plan, hidden))
}

/// Marlin 2:4 sparse: `B_24`, `meta` (or `B_meta`) and `s`.
fn plan_marlin24(base: &str, meta: &HashMap<String, Meta>, cfg: &QCfg) -> Res<Planned> {
    let q = want(meta, &format!("{base}.B_24"), Elem::I32, "B_24")?;
    let (qr, qc) = dims2("B_24", q)?;
    let sn = format!("{base}.s");
    let sm = want(meta, &sn, Elem::Float, "s")?;
    let (groups, rows) = dims2("s", sm)?;
    let mn = [format!("{base}.meta"), format!("{base}.B_meta")]
        .into_iter()
        .find(|n| meta.contains_key(n))
        .ok_or("the metadata tensor (`meta`) is missing")?;
    let mm = want(meta, &mn, Elem::I16, "meta")?;
    let cols = qr * 32;
    let pack = [8usize, 4]
        .into_iter()
        .find(|p| qc * p == rows * 16)
        .ok_or(format!(
            "B_24 {:?} does not fit {rows} outputs at 4 or 8 bits",
            q.shape
        ))?;
    let bits = 32 / pack as u32;
    if cfg.bits.is_some_and(|b| b != bits) {
        return Err(format!(
            "the file is {bits}-bit Marlin 2:4, the config says {:?}",
            cfg.bits
        ));
    }
    if !rows.is_multiple_of(64) || mm.shape != [(cols / 32) as u64, 2 * rows as u64] {
        return Err(format!(
            "meta {:?} must be [{}, {}] (outputs must be a multiple of 64)",
            mm.shape,
            cols / 32,
            2 * rows
        ));
    }
    let group = group_len(cols, groups, cfg.group_size)?;
    let plan = Plan {
        layout: Layout::Marlin24,
        bits,
        rows,
        cols,
        groups,
        group,
        sym: true,
        scales: sn.clone(),
        extra: vec![mn.clone()],
        sstride: groups,
        ..Plan::default()
    };
    Ok((plan, vec![sn, mn]))
}

/// HQQ (`save_to_safetensors`): per layer `W_q`, `scale`, `zero` and the one-value tensors `shape`
/// (I64 `[out, in]`), `nbits`, `group_size`, `axis`, `view_as_float`, `quant_scale`, `quant_zero`, ...
fn plan_hqq(
    base: &str,
    meta: &HashMap<String, Meta>,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Planned> {
    let mut int = |k: &str| -> Res<i64> {
        let n = format!("{base}.{k}");
        let m = meta.get(&n).ok_or_else(|| format!("{n} is missing"))?;
        let b = read(&n)?;
        match m.elem {
            Elem::I32 if b.len() == 4 => {
                Ok(i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            Elem::I64 if b.len() == 8 => Ok(i64::from_le_bytes(b[..8].try_into().unwrap())),
            Elem::Byte if b.len() == 1 => Ok(i64::from(b[0])),
            _ => Err(format!("{n} must hold one integer")),
        }
    };
    // HQQ's own safetensors writer refuses to store quantised scales or zeros
    // (`Unsupported serialization for quantized scale/zero`), so such a file is not a real HQQ one.
    for flag in ["quant_scale", "quant_zero"] {
        if meta.contains_key(&format!("{base}.{flag}")) && int(flag)? != 0 {
            return Err(format!(
                "HQQ with `{flag}` is not supported (HQQ itself cannot save it to safetensors)"
            ));
        }
    }
    // `view_as_float`: the packed bytes are stored as a float tensor (`W_q.view(float32 / compute
    // dtype)`), the same bytes in the same order
    let view_as_float =
        meta.contains_key(&format!("{base}.view_as_float")) && int("view_as_float")? != 0;
    let (bits, group, axis) = (int("nbits")?, int("group_size")?, int("axis")?);
    let bits = u32::try_from(bits)
        .ok()
        .filter(|b| [1, 2, 3, 4, 8].contains(b))
        .ok_or(format!("{bits}-bit HQQ is not supported"))?;
    if group <= 0 || ![0, 1].contains(&axis) {
        return Err(format!(
            "HQQ group_size {group} / axis {axis} are not usable"
        ));
    }
    let shn = format!("{base}.shape");
    let shm = meta.get(&shn).ok_or_else(|| format!("{shn} is missing"))?;
    let b = read(&shn)?;
    let dims: Vec<usize> = match shm.elem {
        Elem::I64 => b
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect(),
        Elem::I32 => b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect(),
        _ => return Err("shape must be an integer tensor".into()),
    };
    let [rows, cols] = dims[..] else {
        return Err(format!("HQQ shape {dims:?} is not [out, in]"));
    };
    // sizes come from the file: a product that overflows is a corrupt shape, not a panic
    let group = group as usize;
    let Some(numel) = rows.checked_mul(cols) else {
        return Err(format!("HQQ shape {rows}x{cols} is too large"));
    };
    if rows == 0 || cols == 0 || !numel.is_multiple_of(group) {
        return Err(format!("group_size {group} does not divide {rows}x{cols}"));
    }
    let mut plan = Plan {
        layout: Layout::Hqq,
        bits,
        rows,
        cols,
        group,
        groups: numel / group,
        strided: axis == 0,
        sstride: 1,
        ..Plan::default()
    };
    let (r, c) = plan.hqq_dims();
    if bits != 3 && !r.is_multiple_of((8 / bits) as usize) {
        return Err(format!("{r} rows do not fit {bits}-bit packing"));
    }
    // the packed tensor: U8 (I32 words for 3 bits)
    let wm = &meta[&format!("{base}.W_q")];
    let packed_width = if bits == 3 { 4 } else { 1 };
    let want = (plan.hqq_stored_rows(r) * c * packed_width) as u64;
    let have = wm.shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d));
    let elems_ok = match wm.elem {
        Elem::Byte if bits != 3 && !view_as_float => {
            have.and_then(|h| h.checked_mul(1)) == Some(want)
        }
        Elem::I32 if bits == 3 && !view_as_float => {
            have.and_then(|h| h.checked_mul(4)) == Some(want)
        }
        // 16- or 32-bit floats holding the same bytes: only one of the two widths can match
        Elem::Float if view_as_float => [2u64, 4]
            .iter()
            .any(|w| have.and_then(|h| h.checked_mul(*w)) == Some(want)),
        _ => {
            return Err(if view_as_float {
                "W_q must be a float tensor when `view_as_float` is set".to_string()
            } else {
                "W_q must be U8 (I32 for 3 bits); set `view_as_float` only for float tensors"
                    .to_string()
            });
        }
    };
    if !elems_ok {
        return Err(format!(
            "W_q {:?} does not hold a {rows}x{cols} weight at {bits} bits",
            wm.shape
        ));
    }
    let (sn, zn) = (format!("{base}.scale"), format!("{base}.zero"));
    let n = (numel / group) as u64;
    for t in [&sn, &zn] {
        let m = want_float(meta, t)?;
        if count(m) != n {
            return Err(format!("{t} {:?} must hold {n} values", m.shape));
        }
    }
    plan.scales = sn.clone();
    plan.zf = Some(zn.clone());
    let mut hidden = vec![sn, zn];
    for k in [
        "shape",
        "nbits",
        "group_size",
        "axis",
        "packing",
        "unpack_view_dtype",
        "view_as_float",
        "quant_scale",
        "quant_zero",
        "compute_dtype",
        "offload_meta",
        "encoded_state_dict",
        "stores_quant_config",
        "channel_wise",
        "optimize",
        "round_zero",
    ] {
        let n = format!("{base}.{k}");
        if meta.contains_key(&n) {
            hidden.push(n);
        }
    }
    Ok((plan, hidden))
}
fn want_float<'a>(meta: &'a HashMap<String, Meta>, n: &str) -> Res<&'a Meta> {
    want(meta, n, Elem::Float, "a float tensor")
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
    if r as usize != rows || cols == 0 {
        return Err(format!(
            "weight_shape {dims:?} does not match weight_packed {:?}",
            q.shape
        ));
    }
    // any width from 2 to 8 bits: 32 / bits values per word, the last word of a row zero-padded
    let bits = match cfg.bits.filter(|b| (2..=8).contains(b)) {
        Some(b) if cols.div_ceil(32 / b as usize) == pc => b,
        _ if cols.is_multiple_of(pc) => bits_of(cols / pc)?,
        _ => {
            return Err(format!(
                "weight_shape {dims:?} does not match weight_packed {:?}",
                q.shape
            ));
        }
    };
    if cfg.bits.is_some_and(|b| b != bits) {
        return Err(format!(
            "the file is {bits}-bit, the config says {:?}",
            cfg.bits
        ));
    }
    // a [out, groups] grid, [out] (one group), or a single per-tensor scale
    let (groups, scalar) = match sm.shape[..] {
        _ if count(sm) == 1 => (1, true),
        [a, g] if a as usize == rows && g > 0 => (g as usize, false),
        [a] if a as usize == rows => (1, false),
        _ => {
            return Err(format!(
                "weight_scale must be [{rows}, groups], [{rows}] or a single value, found {:?}",
                sm.shape
            ));
        }
    };
    let group = group_len(cols, groups, cfg.group_size)?;
    let zn = format!("{base}.weight_zero_point");
    let mut hidden = vec![sn.clone(), shn];
    let mut zeros = None;
    let mut zp_cols = false;
    let mut zscalar = false;
    if let Some(z) = meta.get(&zn) {
        if z.elem != Elem::I32 {
            return Err("weight_zero_point must be I32 (packed)".into());
        }
        let pack = (32 / bits) as u64;
        // `strategy: tensor`: one zero point for the whole matrix
        zscalar = count(z) == 1 && z.shape.len() <= 1;
        let by_rows = [(rows as u64).div_ceil(pack), groups as u64];
        let by_cols = [rows as u64, (groups as u64).div_ceil(pack)];
        if zscalar {
        } else if z.shape == by_rows && rows.is_multiple_of(pack as usize) {
            zp_cols = false;
        } else if z.shape == by_cols {
            zp_cols = true;
        } else {
            return Err(format!(
                "weight_zero_point {:?} fits neither {by_rows:?} nor {by_cols:?}{}",
                z.shape, ""
            ));
        }
        hidden.push(zn.clone());
        zeros = Some(zn);
    }
    // act-order ("group" actorder): the group of every input column
    let gn = format!("{base}.weight_g_idx");
    let (mut perm, mut g_idx) = (false, None);
    if meta.contains_key(&gn) {
        hidden.push(gn.clone());
        perm = read_g_idx(&gn, meta, cols, group, read)?;
        if perm {
            g_idx = Some(gn);
        }
    }
    let plan = Plan {
        layout: Layout::Packed,
        bits,
        rows,
        cols,
        groups,
        group,
        perm,
        zp_cols,
        zscalar,
        sym: zeros.is_none(),
        zeros,
        scales: sn,
        g_idx,
        sstride: groups,
        zstride: groups.div_ceil((32 / bits) as usize),
        scalar,
        ..Plan::default()
    };
    Ok((plan, hidden))
}

/// bitsandbytes NF4 / FP4: `wn` is `<name>.weight` (U8 `[numel/2, 1]`), `qs` the JSON tensor.
fn plan_bnb4(
    wn: &str,
    qs: &str,
    meta: &HashMap<String, Meta>,
    read: &mut dyn FnMut(&str) -> Res<Vec<u8>>,
) -> Res<Planned> {
    let w = want(meta, wn, Elem::Byte, "the packed 4-bit weight")?;
    if meta[qs].elem != Elem::Byte {
        return Err("the quant_state tensor must be U8 (JSON text)".into());
    }
    let j: Value =
        serde_json::from_slice(&read(qs)?).map_err(|e| format!("quant_state is not JSON: {e}"))?;
    let shape: Vec<u64> = j
        .get("shape")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let [rows, cols] = shape[..] else {
        return Err("quant_state `shape` must be [out, in]".into());
    };
    let (rows, cols) = (rows as usize, cols as usize);
    let block = j
        .get("blocksize")
        .and_then(Value::as_u64)
        .filter(|b| *b > 0)
        .ok_or("quant_state has no `blocksize`")? as usize;
    if rows == 0 || cols == 0 || (rows * cols) as u64 != 2 * count(w) {
        return Err(format!(
            "weight {:?} does not hold {rows}x{cols} 4-bit values",
            w.shape
        ));
    }
    let numel = rows * cols;
    let blocks = numel.div_ceil(block);
    let mut hidden = vec![qs.to_string()];
    let part = |suffix: &str, elem: Elem, n: usize, hidden: &mut Vec<String>| -> Res<String> {
        let nm = format!("{wn}.{suffix}");
        let m = want(meta, &nm, elem, suffix)?;
        if count(m) != n as u64 {
            return Err(format!("{nm} must hold {n} values, found {:?}", m.shape));
        }
        hidden.push(nm.clone());
        Ok(nm)
    };
    let nested = j.get("nested_blocksize").and_then(Value::as_u64);
    let mut plan = Plan {
        layout: Layout::Bnb4,
        bits: 4,
        rows,
        cols,
        groups: 1,
        group: cols,
        block,
        ..Plan::default()
    };
    if let Some(nb) = nested {
        if nb == 0 {
            return Err("quant_state has a zero `nested_blocksize`".into());
        }
        plan.nested_block = nb as usize;
        plan.nested_offset = j
            .get("nested_offset")
            .and_then(Value::as_f64)
            .ok_or("quant_state has no `nested_offset`")? as f32;
        plan.extra = vec![
            part("absmax", Elem::Byte, blocks, &mut hidden)?,
            part("quant_map", Elem::Float, 16, &mut hidden)?,
            part(
                "nested_absmax",
                Elem::Float,
                blocks.div_ceil(nb as usize),
                &mut hidden,
            )?,
            part("nested_quant_map", Elem::Float, 256, &mut hidden)?,
        ];
    } else {
        plan.extra = vec![
            part("absmax", Elem::Float, blocks, &mut hidden)?,
            part("quant_map", Elem::Float, 16, &mut hidden)?,
        ];
    }
    Ok((plan, hidden))
}

/// bitsandbytes LLM.int8(): `wn` is `<base>.weight` (I8 `[out, in]`), `<base>.SCB` the row scales.
fn plan_bnb8(wn: &str, base: &str, meta: &HashMap<String, Meta>) -> Res<Planned> {
    let w = &meta[wn];
    let (rows, cols) = dims2(wn, w)?;
    let sn = format!("{base}.SCB");
    if count(&meta[&sn]) != rows as u64 {
        return Err(format!(
            "SCB must hold one scale per output row ({rows}), found {:?}",
            meta[&sn].shape
        ));
    }
    let mut hidden = vec![sn.clone()];
    // an old serialisation also stored the layout name
    hidden.push(format!("{base}.weight_format"));
    let plan = Plan {
        layout: Layout::Bnb8,
        bits: 8,
        rows,
        cols,
        groups: 1,
        group: cols,
        sym: true,
        scales: sn,
        sstride: 1,
        ..Plan::default()
    };
    Ok((plan, hidden))
}

/// compressed-tensors `int-quantized`: `wn` is `<base>.weight` (I8 `[out, in]`).
fn plan_int8(wn: &str, base: &str, meta: &HashMap<String, Meta>, cfg: &QCfg) -> Res<Planned> {
    let (rows, cols) = dims2(wn, &meta[wn])?;
    let sn = format!("{base}.weight_scale");
    let sm = &meta[&sn];
    let (groups, scalar) = match sm.shape[..] {
        _ if count(sm) == 1 => (1, true),
        [a, g] if a as usize == rows && g > 0 => (g as usize, false),
        [a] if a as usize == rows => (1, false),
        _ => {
            return Err(format!(
                "weight_scale must be [{rows}, groups], [{rows}] or a single value, found {:?}",
                sm.shape
            ));
        }
    };
    if cfg.bits.is_some_and(|b| b != 8) {
        return Err(format!(
            "an 8-bit integer weight, but the config says {:?} bits",
            cfg.bits
        ));
    }
    let group = group_len(cols, groups, cfg.group_size)?;
    let zn = format!("{base}.weight_zero_point");
    let mut hidden = vec![sn.clone()];
    let mut zeros = None;
    let mut zscalar = false;
    if let Some(z) = meta.get(&zn) {
        if z.elem != Elem::Byte || (count(z) != (rows * groups) as u64 && count(z) != 1) {
            return Err(format!(
                "weight_zero_point must be I8 with {rows}x{groups} values (or one), found {:?}",
                z.shape
            ));
        }
        zscalar = count(z) == 1;
        hidden.push(zn.clone());
        zeros = Some(zn);
    }
    // the activation quantisation parameters of a static W8A8 checkpoint are not weights
    hidden.extend(["input_scale", "input_zero_point"].map(|s| format!("{base}.{s}")));
    let plan = Plan {
        layout: Layout::Int8,
        bits: 8,
        rows,
        cols,
        groups,
        group,
        zscalar,
        sym: zeros.is_none(),
        zeros,
        scales: sn,
        sstride: groups,
        scalar,
        ..Plan::default()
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

    #[derive(Clone)]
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

    /// AutoGPTQ's 3-bit packer (`QuantLinear.pack`): 32 values in 3 words, transcribed literally.
    fn pack3(v: &[u32]) -> Vec<u32> {
        let mut out = vec![0u32; v.len() / 32 * 3];
        let (mut i, mut row) = (0, 0);
        while row < out.len() {
            for j in i..i + 10 {
                out[row] |= v[j] << (3 * (j - i));
            }
            i += 10;
            out[row] |= v[i] << 30;
            row += 1;
            out[row] |= (v[i] >> 2) & 1;
            i += 1;
            for j in i..i + 10 {
                out[row] |= v[j] << (3 * (j - i) + 1);
            }
            i += 10;
            out[row] |= v[i] << 31;
            row += 1;
            out[row] |= (v[i] >> 1) & 0x3;
            i += 1;
            for j in i..i + 10 {
                out[row] |= v[j] << (3 * (j - i) + 2);
            }
            i += 10;
            row += 1;
        }
        out
    }

    /// GPTQ tensors as AutoGPTQ writes them (zero points minus one unless `v2`).
    fn gptq_tensors(l: &Lin, name: &str, v2: bool, with_g: bool) -> Vec<T> {
        let pack = 32 / l.bits as usize;
        let groups = l.inn / l.group;
        let (qw, qz, qrows, zcols) = if l.bits == 3 {
            // 32 values in 3 words: along the inputs for qweight, along the outputs for qzeros
            let mut qw = vec![0u32; l.inn / 32 * 3 * l.out];
            for o in 0..l.out {
                for (k, w) in pack3(&l.q[o]).into_iter().enumerate() {
                    qw[k * l.out + o] = w;
                }
            }
            let mut qz = vec![];
            for zr in &l.z {
                let stored: Vec<u32> = zr.iter().map(|z| if v2 { *z } else { z - 1 }).collect();
                qz.extend(pack3(&stored));
            }
            (qw, qz, l.inn / 32 * 3, l.out / 32 * 3)
        } else {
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
            (qw, qz, l.inn / pack, l.out / pack)
        };
        let sc: Vec<f32> = l.s.iter().flatten().copied().collect();
        let mut v = vec![
            T(
                format!("{name}.qweight"),
                "I32",
                vec![qrows, l.out],
                i32b(&qw),
            ),
            T(
                format!("{name}.qzeros"),
                "I32",
                vec![groups, zcols],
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

    fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            let ok = if tol == 0.0 {
                g == w
            } else {
                (g - w).abs() <= tol * w.abs() + 1e-12
            };
            assert!(ok, "{what}: element {k}: {g} vs {w}");
        }
    }

    /// Open a one-linear file and check every way of reading it against the float reference.
    fn check_served(ts: Vec<T>, cfg: &str, l: &Lin, dtype: DType) {
        check_served_tol(ts, cfg, l, dtype, 0.0);
    }
    /// The same, with a relative tolerance for the re-packed (raw) forms; the f32 reads stay exact.
    fn check_served_tol(ts: Vec<T>, cfg: &str, l: &Lin, dtype: DType, tol: f32) {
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
        close(
            &decode(&raw),
            &l.want,
            tol,
            "raw bytes decode to the reference",
        );
        assert_eq!(st.read(w).unwrap(), l.want, "f32 read");
        // a row range, as one expert / one slice is read
        let (r0, n) = (1usize, l.out - 2);
        let part = st
            .read_range_raw(w, r0 * l.inn, n, l.inn, false)
            .unwrap()
            .unwrap();
        close(
            &decode(&part),
            &l.want[r0 * l.inn..(r0 + n) * l.inn],
            tol,
            "row range",
        );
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
        // asymmetric 8-bit goes to F16, which holds every `q - zero` (power-of-two scales: exact)
        let l = lin(&mut r, 8, 128, 8, 64, (false, false, true));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(8, 64, false, false, ""),
            &l,
            DType::F16,
        );
        // a config that says asymmetric, with every zero point in the middle: still Q8_0
        let l = lin(&mut r, 8, 128, 8, 32, (true, false, false));
        check_served(
            gptq_tensors(&l, "m", false, false),
            &cfg(8, 32, false, false, ""),
            &l,
            DType::Q8_0,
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
            // power-of-two scales: the 16-bit fallback is exact
            let l = lin(&mut r, 16, 128, bits, 32, (false, true, true));
            assert!(l.gidx.iter().enumerate().any(|(i, g)| *g != i / 32));
            check_served(
                gptq_tensors(&l, "m", false, true),
                &cfg(bits, 32, false, true, ""),
                &l,
                if bits == 8 { DType::F16 } else { DType::BF16 },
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
            zeros: Some("z".into()),
            scales: "s".into(),
            g_idx: Some("g".into()),
            ..Plan::default()
        };
        let mut tens = gptq_tensors(&l, "m", true, true);
        let g = tens.pop().unwrap();
        let gi: Vec<i32> = g.3.chunks_exact(4).map(|c| c[0] as i32).collect();
        let parts = Parts {
            qweight: std::mem::take(&mut tens[0].3),
            qzeros: Some(std::mem::take(&mut tens[1].3)),
            scales: l.s.iter().flatten().copied().collect(),
            g_idx: Some(gi),
            ..Parts::default()
        };
        assert_eq!(dequantise(&plan, &parts).unwrap(), l.want);
        assert!(plan.dequantise_rows(&parts, 7, 2).is_err());
    }

    // ------------------------------------------------------------------ helpers for the new formats

    /// Recompute the float matrix of a `Lin` after its integers, zero points or scales were changed.
    fn refresh(l: &mut Lin) {
        l.want.clear();
        for o in 0..l.out {
            for i in 0..l.inn {
                let g = l.gidx[i];
                l.want
                    .push((l.q[o][i] as f32 - l.z[g][o] as f32) * l.s[g][o]);
            }
        }
    }
    /// A `Lin` that only carries the expected floats.
    fn flat(out: usize, inn: usize, want: Vec<f32>) -> Lin {
        Lin {
            out,
            inn,
            bits: 0,
            group: inn,
            gidx: vec![],
            q: vec![],
            z: vec![],
            s: vec![],
            want,
        }
    }
    fn u8t(name: &str, dt: &'static str, shape: Vec<usize>, b: Vec<u8>) -> T {
        T(name.into(), dt, shape, b)
    }
    fn open_err(ts: Vec<T>, cfg: Option<&str>) -> String {
        let d = tmpdir();
        write(&d.join("model.safetensors"), &ts);
        if let Some(c) = cfg {
            std::fs::write(d.join("config.json"), c).unwrap();
        }
        match SafeTensors::open(&d) {
            Err(e) => e.to_string(),
            Ok(st) => match st.read("m.weight") {
                Err(e) => e.to_string(),
                Ok(_) => String::new(),
            },
        }
    }
    fn quant_cfg(body: &str) -> String {
        format!(r#"{{"model_type":"llama","quantization_config":{{{body}}}}}"#)
    }

    // ---------------------------------------------------------------------------------- 3-bit GPTQ

    #[test]
    fn three_bit_words_hold_32_values_as_autogptq_packs_them() {
        let mut r = Rng(303);
        for _ in 0..20 {
            let v: Vec<u32> = (0..64).map(|_| r.below(8)).collect();
            let w = pack3(&v);
            assert_eq!(w.len(), 6);
            for (j, x) in v.iter().enumerate() {
                let b = j / 32 * 3;
                assert_eq!(get3([w[b], w[b + 1], w[b + 2]], j % 32), *x, "value {j}");
            }
        }
        // the layout is fixed: value 10 straddles words 0 and 1, value 21 words 1 and 2
        let mut v = vec![0u32; 32];
        v[10] = 0b101;
        v[21] = 0b111;
        assert_eq!(pack3(&v), vec![1 << 30, 1 | (1 << 31), 0b11]);
    }

    #[test]
    fn gptq_3bit_every_group_size_sym_and_asym_is_exact() {
        let mut r = Rng(3003);
        for group in [32, 64, 128] {
            for sym in [true, false] {
                let l = lin(&mut r, 64, 256, 3, group, (sym, false, false));
                check_served(
                    gptq_tensors(&l, "m", false, true),
                    &cfg(3, group, sym, false, ""),
                    &l,
                    DType::Q4_1,
                );
            }
        }
        // no qzeros: the config has to say 3 bits, and every zero point is 4
        let l = lin(&mut r, 32, 96, 3, 32, (true, false, false));
        let mut ts = gptq_tensors(&l, "m", false, false);
        ts.remove(1);
        check_served(ts, &cfg(3, 32, true, false, ""), &l, DType::Q4_1);
        // v2 zero points and act-order (BF16, power-of-two scales)
        let l = lin(&mut r, 32, 64, 3, 32, (false, false, false));
        check_served(
            gptq_tensors(&l, "m", true, false),
            &cfg(3, 32, false, false, r#","checkpoint_format":"gptq_v2""#),
            &l,
            DType::Q4_1,
        );
        let l = lin(&mut r, 32, 128, 3, 32, (false, true, true));
        check_served(
            gptq_tensors(&l, "m", false, true),
            &cfg(3, 32, false, true, ""),
            &l,
            DType::BF16,
        );
        // sizes that cannot hold 32-value groups
        let l = lin(&mut r, 32, 64, 3, 32, (true, false, false));
        let mut ts = gptq_tensors(&l, "m", false, false);
        ts.remove(1);
        ts[0].2 = vec![4, 32];
        ts[0].3 = vec![0; 4 * 32 * 4];
        assert!(!open_err(ts, Some(&cfg(3, 32, true, false, ""))).is_empty());
    }

    // ---------------------------------------------------------------- compressed-tensors, more

    #[derive(Clone, Copy, PartialEq)]
    enum Sc {
        Group,
        Channel,
        Scalar,
    }
    /// compressed-tensors `pack-quantized` tensors (any width; the last word of a row is padded).
    fn ct_tensors(l: &Lin, sym: bool, sc: Sc, g_idx: bool) -> Vec<T> {
        let (bits, pack) = (l.bits, 32 / l.bits as usize);
        let groups = l.inn / l.group;
        let per = l.inn.div_ceil(pack);
        let mut wp = vec![0u32; l.out * per];
        for o in 0..l.out {
            for i in 0..l.inn {
                wp[o * per + i / pack] |= l.q[o][i] << ((i % pack) as u32 * bits);
            }
        }
        let (sv, sshape): (Vec<f32>, Vec<usize>) = match sc {
            Sc::Group => (
                (0..l.out)
                    .flat_map(|o| (0..groups).map(move |g| (o, g)))
                    .map(|(o, g)| l.s[g][o])
                    .collect(),
                vec![l.out, groups],
            ),
            Sc::Channel => (l.s[0].clone(), vec![l.out, 1]),
            Sc::Scalar => (vec![l.s[0][0]], vec![1]),
        };
        let mut ts = vec![
            u8t("m.weight_packed", "I32", vec![l.out, per], i32b(&wp)),
            u8t("m.weight_scale", "F16", sshape, f16b(&sv)),
            u8t(
                "m.weight_shape",
                "I64",
                vec![2],
                [l.out as u64, l.inn as u64]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            ),
        ];
        if !sym {
            let mut zp = vec![0u32; l.out / pack * groups];
            for g in 0..groups {
                for o in 0..l.out {
                    zp[(o / pack) * groups + g] |= l.z[g][o] << ((o % pack) as u32 * bits);
                }
            }
            ts.push(u8t(
                "m.weight_zero_point",
                "I32",
                vec![l.out / pack, groups],
                i32b(&zp),
            ));
        }
        if g_idx {
            let g: Vec<u32> = l.gidx.iter().map(|g| *g as u32).collect();
            ts.push(u8t("m.weight_g_idx", "I32", vec![l.inn], i32b(&g)));
        }
        ts
    }
    fn ct_cfg(bits: u32, group: &str, sym: bool, fmt: &str) -> String {
        quant_cfg(&format!(
            r#""quant_method":"compressed-tensors","format":"{fmt}","config_groups":{{"group_0":{{"weights":{{"num_bits":{bits},"group_size":{group},"symmetric":{sym}}}}}}}"#
        ))
    }

    #[test]
    fn compressed_tensors_odd_widths_pad_the_last_word() {
        let mut r = Rng(555);
        // 3 bits: 10 per word, 128 inputs need 13 words; 5, 6 and 7 bits go through BF16
        for (bits, sym, dt) in [
            (3u32, true, DType::Q4_1),
            (3, false, DType::Q4_1),
            (5, true, DType::BF16),
            (6, false, DType::BF16),
            (7, true, DType::BF16),
        ] {
            // 60 outputs: a multiple of every pack factor used (10, 6, 5, 4)
            let l = lin(&mut r, 60, 128, bits, 32, (sym, false, true));
            check_served(
                ct_tensors(&l, sym, Sc::Group, false),
                &ct_cfg(bits, "32", sym, "pack-quantized"),
                &l,
                dt,
            );
        }
        // the width is also found from the shapes alone: 128 / 16 words of 8 values
        let l = lin(&mut r, 8, 128, 4, 32, (true, false, false));
        check_served(
            ct_tensors(&l, true, Sc::Group, false),
            r#"{"model_type":"llama"}"#,
            &l,
            DType::Q4_1,
        );
    }

    #[test]
    fn compressed_tensors_per_tensor_and_per_channel_scales() {
        let mut r = Rng(556);
        for bits in [4u32, 8] {
            let dt = if bits == 4 { DType::Q4_1 } else { DType::Q8_0 };
            // one group per row: a [out, 1] channel scale
            let l = lin(&mut r, 16, 128, bits, 128, (true, false, false));
            check_served(
                ct_tensors(&l, true, Sc::Channel, false),
                &ct_cfg(bits, "null", true, "pack-quantized"),
                &l,
                dt,
            );
            // and a single scale for the whole matrix
            let mut l = lin(&mut r, 16, 128, bits, 128, (true, false, false));
            let v = l.s[0][0];
            l.s[0].fill(v);
            refresh(&mut l);
            check_served(
                ct_tensors(&l, true, Sc::Scalar, false),
                &ct_cfg(bits, "null", true, "pack-quantized"),
                &l,
                dt,
            );
        }
        // channel-wise asymmetric: zero points [out/pack, 1]
        let l = lin(&mut r, 16, 64, 4, 64, (false, false, false));
        check_served(
            ct_tensors(&l, false, Sc::Channel, false),
            &ct_cfg(4, "null", false, "pack-quantized"),
            &l,
            DType::Q4_1,
        );
        // a single zero point for the whole matrix (`strategy: tensor`), 4-bit and 8-bit
        for (bits, dt) in [(4u32, DType::Q4_1), (8, DType::F16)] {
            let mut l = lin(&mut r, 16, 64, bits, 64, (false, false, false));
            let v = l.s[0][0];
            l.s[0].fill(v);
            let zp = if bits == 4 { 5 } else { 100 };
            for zr in l.z.iter_mut() {
                zr.fill(zp);
            }
            refresh(&mut l);
            let mut ts = ct_tensors(&l, false, Sc::Scalar, false);
            let z = ts.iter().position(|t| t.0.ends_with("zero_point")).unwrap();
            ts[z].2 = vec![1];
            ts[z].3 = zp.to_le_bytes().to_vec();
            check_served_tol(
                ts,
                &ct_cfg(bits, "null", false, "pack-quantized"),
                &l,
                dt,
                2e-3,
            );
        }
    }

    #[test]
    fn compressed_tensors_act_order_g_idx() {
        let mut r = Rng(557);
        let l = lin(&mut r, 16, 128, 4, 32, (true, true, true));
        assert!(l.gidx.iter().enumerate().any(|(i, g)| *g != i / 32));
        check_served(
            ct_tensors(&l, true, Sc::Group, true),
            &ct_cfg(4, "32", true, "pack-quantized"),
            &l,
            DType::BF16,
        );
        // an identity g_idx changes nothing
        let l = lin(&mut r, 16, 128, 4, 32, (true, false, false));
        check_served(
            ct_tensors(&l, true, Sc::Group, true),
            &ct_cfg(4, "32", true, "pack-quantized"),
            &l,
            DType::Q4_1,
        );
    }

    /// compressed-tensors `int-quantized`: `weight` I8, `weight_scale`, `weight_zero_point` I8.
    fn ct_int8_tensors(l: &Lin, sym: bool, sc: Sc, cols_first: bool) -> Vec<T> {
        let groups = l.inn / l.group;
        let w: Vec<u8> = (0..l.out)
            .flat_map(|o| l.q[o].iter().map(|q| (*q as i32 - 128) as i8 as u8))
            .collect();
        let (sv, sshape): (Vec<f32>, Vec<usize>) = match sc {
            Sc::Group => (
                (0..l.out)
                    .flat_map(|o| (0..groups).map(move |g| (o, g)))
                    .map(|(o, g)| l.s[g][o])
                    .collect(),
                vec![l.out, groups],
            ),
            Sc::Channel if cols_first => (l.s[0].clone(), vec![l.out, 1]),
            Sc::Channel => (l.s[0].clone(), vec![l.out]),
            Sc::Scalar => (vec![l.s[0][0]], vec![1]),
        };
        let mut ts = vec![
            u8t("m.weight", "I8", vec![l.out, l.inn], w),
            u8t("m.weight_scale", "BF16", sshape, {
                let mut b = vec![];
                push_bf16(&sv, &mut b);
                b
            }),
            u8t("m.input_scale", "F32", vec![1], f32b(&[0.5])),
        ];
        if !sym {
            let z: Vec<u8> = (0..l.out)
                .flat_map(|o| (0..groups).map(move |g| (o, g)))
                .map(|(o, g)| (l.z[g][o] as i32 - 128) as i8 as u8)
                .collect();
            ts.push(u8t("m.weight_zero_point", "I8", vec![l.out, groups], z));
        }
        ts
    }

    #[test]
    fn compressed_tensors_int8_weights() {
        let mut r = Rng(558);
        let cfg8 = |sym| ct_cfg(8, "null", sym, "int-quantized");
        // per-channel (both [out, 1] and [out]) and per-group symmetric weights are Q8_0
        let l = lin(&mut r, 16, 128, 8, 128, (true, false, false));
        for cols_first in [true, false] {
            let mut ts = ct_int8_tensors(&l, true, Sc::Channel, cols_first);
            // the activation scale of a static W8A8 file is not a tensor of its own
            ts.retain(|t| !t.0.contains("input_scale"));
            check_served(ts, &cfg8(true), &l, DType::Q8_0);
        }
        let l = lin(&mut r, 16, 128, 8, 32, (true, false, false));
        let mut ts = ct_int8_tensors(&l, true, Sc::Group, true);
        ts.retain(|t| !t.0.contains("input_scale"));
        check_served(ts, &ct_cfg(8, "32", true, "int-quantized"), &l, DType::Q8_0);
        // one scale for the tensor
        let mut l = lin(&mut r, 16, 128, 8, 128, (true, false, false));
        let v = l.s[0][0];
        l.s[0].fill(v);
        refresh(&mut l);
        let mut ts = ct_int8_tensors(&l, true, Sc::Scalar, true);
        ts.retain(|t| !t.0.contains("input_scale"));
        check_served(ts, &cfg8(true), &l, DType::Q8_0);
        // asymmetric: q - zero needs 9 bits, so F16 (power-of-two scales: exact)
        let l = lin(&mut r, 16, 128, 8, 64, (false, false, true));
        let mut ts = ct_int8_tensors(&l, false, Sc::Group, true);
        ts.retain(|t| !t.0.contains("input_scale"));
        check_served(ts, &ct_cfg(8, "64", false, "int-quantized"), &l, DType::F16);
        // rows that are not a multiple of 32 are BF16
        let l = lin(&mut r, 8, 48, 8, 48, (true, false, true));
        let mut ts = ct_int8_tensors(&l, true, Sc::Channel, true);
        ts.retain(|t| !t.0.contains("input_scale"));
        check_served(ts, &cfg8(true), &l, DType::BF16);
        // the activation scale is hidden together with the weight's parts
        let l = lin(&mut r, 8, 64, 8, 64, (true, false, false));
        let d = tmpdir();
        write(
            &d.join("model.safetensors"),
            &ct_int8_tensors(&l, true, Sc::Channel, true),
        );
        std::fs::write(d.join("config.json"), cfg8(true)).unwrap();
        let st = SafeTensors::open(&d).unwrap();
        assert_eq!(st.infos().len(), 1);
        // a zero point of the wrong size
        let l = lin(&mut r, 8, 64, 8, 32, (false, false, false));
        let mut ts = ct_int8_tensors(&l, false, Sc::Group, true);
        ts.retain(|t| !t.0.contains("input_scale"));
        let z = ts.iter().position(|t| t.0.ends_with("zero_point")).unwrap();
        ts[z].2 = vec![3];
        ts[z].3 = vec![0; 3];
        assert!(
            open_err(ts, Some(&ct_cfg(8, "32", false, "int-quantized"))).contains("zero_point")
        );
        // a scale grid that does not match the rows
        let l = lin(&mut r, 8, 64, 8, 64, (true, false, false));
        let mut ts = ct_int8_tensors(&l, true, Sc::Channel, true);
        ts[1].2 = vec![3, 5];
        ts[1].3 = vec![0; 30];
        assert!(open_err(ts, Some(&cfg8(true))).contains("weight_scale"));
        // config says 4 bits for an int8 tensor
        let l = lin(&mut r, 8, 64, 8, 64, (true, false, false));
        let ts = ct_int8_tensors(&l, true, Sc::Channel, true);
        assert!(open_err(ts, Some(&ct_cfg(4, "null", true, "int-quantized"))).contains("config"));
    }

    // -------------------------------------------------------------------------------- AWQ gemv

    /// AutoAWQ `WQLinear_GEMV`: `qweight` `[out, in/8]` in plain order, `scales` `[out, W*8]` and
    /// `qzeros` `[out, W]` with `W` from `calculate_zeros_width` (padding is zero).
    fn awq_gemv_tensors(l: &Lin, name: &str) -> Vec<T> {
        let groups = l.inn / l.group;
        let mult = match l.group {
            g if g >= 128 => 1,
            64 => 2,
            32 => 4,
            _ => 8,
        };
        let w = (l.inn / l.group / 8).max(1).div_ceil(mult) * mult;
        assert!(w * 8 >= groups);
        let mut qw = vec![0u32; l.out * l.inn / 8];
        let mut qz = vec![0u32; l.out * w];
        let mut sc = vec![0f32; l.out * w * 8];
        for o in 0..l.out {
            for i in 0..l.inn {
                qw[o * (l.inn / 8) + i / 8] |= l.q[o][i] << (4 * (i % 8) as u32);
            }
            for g in 0..groups {
                qz[o * w + g / 8] |= l.z[g][o] << (4 * (g % 8) as u32);
                sc[o * w * 8 + g] = l.s[g][o];
            }
        }
        vec![
            u8t(
                &format!("{name}.qweight"),
                "I32",
                vec![l.out, l.inn / 8],
                i32b(&qw),
            ),
            u8t(&format!("{name}.qzeros"), "I32", vec![l.out, w], i32b(&qz)),
            u8t(
                &format!("{name}.scales"),
                "F16",
                vec![l.out, w * 8],
                f16b(&sc),
            ),
        ]
    }

    #[test]
    fn awq_gemv_layout() {
        let mut r = Rng(9090);
        for group in [32, 64, 128] {
            let mut l = lin(&mut r, 24, 256, 4, group, (false, false, false));
            for zr in l.z.iter_mut() {
                zr[0] = 0;
            }
            refresh(&mut l);
            let c = format!(
                r#"{{"model_type":"llama","quantization_config":{{"quant_method":"awq","bits":4,"group_size":{group},"version":"gemv","zero_point":true}}}}"#
            );
            check_served(awq_gemv_tensors(&l, "m"), &c, &l, DType::Q4_1);
        }
        // older AutoAWQ keys, and no `version` at all (the shapes tell the layouts apart)
        let l = lin(&mut r, 16, 512, 4, 64, (false, false, false));
        check_served(
            awq_gemv_tensors(&l, "m"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq","w_bit":4,"q_group_size":64}}"#,
            &l,
            DType::Q4_1,
        );
        // more groups than one padded word row: 2048 inputs in groups of 32
        let l = lin(&mut r, 8, 2048, 4, 32, (false, false, false));
        check_served(
            awq_gemv_tensors(&l, "m"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemv"}}"#,
            &l,
            DType::Q4_1,
        );
        // one group per row (group_size -1)
        let l = lin(&mut r, 8, 128, 4, 128, (false, false, false));
        check_served(
            awq_gemv_tensors(&l, "m"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":-1,"version":"gemv"}}"#,
            &l,
            DType::Q4_1,
        );
        // errors: no group size, gemv_fast, gemv named for gemm tensors, a wrong zero-point width
        let l = lin(&mut r, 8, 128, 4, 32, (false, false, false));
        let e = open_err(
            awq_gemv_tensors(&l, "m"),
            Some(r#"{"quantization_config":{"quant_method":"awq","version":"gemv"}}"#),
        );
        assert!(e.contains("group_size"), "{e}");
        let mut ts = awq_gemv_tensors(&l, "m");
        ts[1].2 = vec![8, 3];
        ts[1].3 = vec![0; 96];
        let e = open_err(
            ts,
            Some(
                r#"{"quantization_config":{"quant_method":"awq","version":"gemv","group_size":32}}"#,
            ),
        );
        assert!(e.contains("qzeros"), "{e}");
        let e = open_err(
            awq_gemv_tensors(&l, "m"),
            Some(
                r#"{"quantization_config":{"quant_method":"awq","version":"gemv","group_size":64,"bits":8}}"#,
            ),
        );
        assert!(e.contains("4-bit"), "{e}");
    }

    // ------------------------------------------------------------------------- AWQ gemv_fast

    /// AutoAWQ `pack_intweight(w, interleave = 4, kstride = 64)`, step by step on flat arrays.
    fn fast_pack(w: &[Vec<u32>], out: usize, inn: usize) -> Vec<u8> {
        // [N, K/32, 4, 4, 2] -> transpose(0, 1, 3, 2, 4)
        let mut a = vec![0u32; out * inn];
        for n in 0..out {
            for blk in 0..inn / 32 {
                for (d0, d1, d2) in
                    (0..4).flat_map(|x| (0..4).flat_map(move |y| (0..2).map(move |z| (x, y, z))))
                {
                    a[n * inn + blk * 32 + d1 * 8 + d0 * 2 + d2] =
                        w[n][blk * 32 + d0 * 8 + d1 * 2 + d2];
                }
            }
        }
        // [N, K/32, 4, 4, 2] -> transpose(0, 1, 2, 4, 3) on every 8
        let mut b = vec![0u32; out * inn];
        for n in 0..out {
            for blk in 0..inn / 32 {
                for g in 0..4 {
                    for (d0, d1) in (0..4).flat_map(|x| (0..2).map(move |y| (x, y))) {
                        b[n * inn + blk * 32 + g * 8 + d1 * 4 + d0] =
                            a[n * inn + blk * 32 + g * 8 + d0 * 2 + d1];
                    }
                }
            }
        }
        // [N/4, 4, K/64, 64] -> transpose(0, 2, 1, 3) -> [N/4, K/64, 64, 4] -> or the four values
        let mut p = vec![0u16; out / 4 * inn];
        for n4 in 0..out / 4 {
            for kb in 0..inn / 64 {
                // the transposed array flattened: index il * 64 + kk
                for s in 0..64 {
                    let mut h = 0u16;
                    for t in 0..4 {
                        let f = s * 4 + t;
                        let (il, kk) = (f / 64, f % 64);
                        h |= (b[(n4 * 4 + il) * inn + kb * 64 + kk] as u16) << (4 * t);
                    }
                    p[n4 * inn + kb * 64 + s] = h;
                }
            }
        }
        p.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn awq_fast_tensors(l: &Lin, name: &str) -> Vec<T> {
        let groups = l.inn / l.group;
        let mult = match l.group {
            g if g >= 128 => 1,
            64 => 2,
            _ => 4,
        };
        let padded = groups.div_ceil(8).div_ceil(mult) * mult * 8;
        let mut sc = vec![0f32; padded * l.out];
        let mut zs = vec![0f32; padded * l.out];
        for g in 0..groups {
            for o in 0..l.out {
                sc[g * l.out + o] = l.s[g][o];
                zs[g * l.out + o] = -(l.z[g][o] as f32) * l.s[g][o];
            }
        }
        vec![
            u8t(
                &format!("{name}.qweight"),
                "I16",
                vec![l.out / 4, l.inn],
                fast_pack(&l.q, l.out, l.inn),
            ),
            u8t(
                &format!("{name}.scales"),
                "F16",
                vec![padded, l.out],
                f16b(&sc),
            ),
            u8t(
                &format!("{name}.qzeros"),
                "F16",
                vec![padded, l.out],
                f16b(&zs),
            ),
        ]
    }

    // -------------------------------------------------------------------------- Marlin 2:4 sparse

    /// vLLM `marlin_utils_test_24.py` written forwards.
    fn m24_perm(bits: u32) -> Vec<usize> {
        let mut perm = vec![];
        for i in 0..32usize {
            let (col, mut perm1) = (i / 4, vec![]);
            for block in 0..2 {
                for row in [
                    2 * (i % 4),
                    2 * (i % 4) + 1,
                    2 * (i % 4 + 4),
                    2 * (i % 4 + 4) + 1,
                ] {
                    perm1.push(16 * row + (col / 2) * 256 + 8 * (col % 2) + 4 * block);
                }
            }
            for j in 0..4 {
                perm.extend(perm1.iter().map(|p| p + j));
            }
        }
        let il: &[usize] = if bits == 4 {
            &[0, 2, 4, 6, 1, 3, 5, 7]
        } else {
            &[0, 2, 1, 3]
        };
        let mut out = vec![];
        for c in perm.chunks(il.len()) {
            out.extend(il.iter().map(|t| c[*t]));
        }
        out
    }
    fn m24_meta_offsets(m: usize, ncols: usize) -> Vec<usize> {
        let mut v = vec![0; m * ncols];
        for row in 0..m {
            for col in 0..ncols {
                let mut dr = row / 64 * 64
                    + (row % 2) * 2
                    + (row % 8) / 4
                    + ((row % 32) % 4) / 2 * 32
                    + ((row % 64) / 8) * 4;
                let mut dc = col;
                if dr % 2 == 0 && dc % 2 == 1 {
                    dr += 1;
                    dc -= 1;
                } else if dr % 2 == 1 && dc % 2 == 0 {
                    dr -= 1;
                    dc += 1;
                }
                v[row * ncols + col] = (dc / 2) * m * 2 + dr * 2 + dc % 2;
            }
        }
        v
    }
    fn m24_tensors(r: &mut Rng, out: usize, inn: usize, bits: u32, group: usize) -> (Vec<T>, Lin) {
        let mid = 1u32 << (bits - 1);
        let groups = inn / group;
        // every group of four inputs keeps two (sorted) positions
        const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)];
        let mut q = vec![vec![mid; inn]; out];
        let mut idx = vec![vec![(0, 1); inn / 4]; out];
        for o in 0..out {
            for quad in 0..inn / 4 {
                let (a, b) = PAIRS[r.below(6) as usize];
                idx[o][quad] = (a, b);
                for p in [a, b] {
                    let mut v = r.below(1 << bits);
                    if v == mid {
                        v += 1;
                    }
                    q[o][quad * 4 + p] = v;
                }
            }
        }
        let s: Vec<Vec<f32>> = (0..groups)
            .map(|_| (0..out).map(|_| 0.25 * (1 << r.below(3)) as f32).collect())
            .collect();
        let mut want = vec![];
        for (o, row) in q.iter().enumerate() {
            for (i, v) in row.iter().enumerate() {
                want.push((*v as f32 - mid as f32) * s[i / group][o]);
            }
        }
        // compressed values and the metadata matrix [out, in/16]
        let ncols = inn / 16;
        let mut comp = vec![vec![0u32; inn / 2]; out];
        let mut meta = vec![0u16; out * ncols];
        for o in 0..out {
            for quad in 0..inn / 4 {
                let (a, b) = idx[o][quad];
                comp[o][2 * quad] = q[o][quad * 4 + a];
                comp[o][2 * quad + 1] = q[o][quad * 4 + b];
                meta[o * ncols + quad / 4] |= ((a | (b << 2)) as u16) << (4 * (quad % 4));
            }
        }
        let offs = m24_meta_offsets(out, ncols);
        let mut flat = vec![0u16; out * ncols];
        for (k, v) in meta.iter().enumerate() {
            flat[offs[k]] = *v;
        }
        // weights: [k/2, n] -> 16x16 tiles -> permute -> pack
        let (kc, pack) = (inn / 2, (32 / bits) as usize);
        let perm = m24_perm(bits);
        let mut tiled = vec![0u32; kc * out];
        for kk in 0..kc {
            for o in 0..out {
                tiled[(kk / 16) * out * 16 + (o / 16) * 256 + (kk % 16) * 16 + o % 16] =
                    comp[o][kk];
            }
        }
        let mut permuted = tiled.clone();
        for (chunk, dst) in permuted.chunks_mut(1024).zip(tiled.chunks(1024)) {
            for (j, d) in chunk.iter_mut().enumerate() {
                *d = dst[perm[j]];
            }
        }
        let words: Vec<u32> = permuted
            .chunks(pack)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |a, (i, v)| a | (v << (bits as usize * i)))
            })
            .collect();
        // scales
        let flat_s: Vec<f32> = s.iter().flatten().copied().collect();
        let scales: Vec<f32> = if groups > 1 {
            let sp: Vec<usize> = (0..8)
                .flat_map(|i| [0, 4, 1, 5, 2, 6, 3, 7].map(|j| i * 8 + j))
                .collect();
            flat_s
                .chunks(64)
                .flat_map(|c| sp.iter().map(|p| c[*p]))
                .collect()
        } else {
            flat_s
        };
        let ts = vec![
            u8t(
                "m.B_24",
                "I32",
                vec![inn / 32, out * 16 / pack],
                i32b(&words),
            ),
            u8t(
                "m.meta",
                "I16",
                vec![inn / 32, out * 2],
                flat.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
            u8t("m.s", "F16", vec![groups, out], f16b(&scales)),
        ];
        (ts, flat_lin(out, inn, want))
    }
    fn flat_lin(out: usize, inn: usize, want: Vec<f32>) -> Lin {
        flat(out, inn, want)
    }

    #[test]
    fn marlin_24_sparse_4_and_8_bit() {
        let mut r = Rng(2424);
        for bits in [4u32, 8] {
            for (inn, group) in [(256usize, 128usize), (256, 256), (128, 128)] {
                let (ts, l) = m24_tensors(&mut r, 64, inn, bits, group);
                let c = format!(
                    r#"{{"model_type":"llama","quantization_config":{{"quant_method":"gptq","bits":{bits},"group_size":{},"checkpoint_format":"marlin_24"}}}}"#,
                    if group == inn { -1 } else { group as i64 }
                );
                check_served(
                    ts,
                    &c,
                    &l,
                    if bits == 4 { DType::Q4_1 } else { DType::Q8_0 },
                );
            }
        }
        // errors: a wrong metadata shape, a missing metadata tensor
        let (mut ts, _) = m24_tensors(&mut r, 64, 128, 4, 128);
        ts[1].2 = vec![2, 64];
        let e = open_err(ts, None);
        assert!(e.contains("meta"), "{e}");
        let (mut ts, _) = m24_tensors(&mut r, 64, 128, 4, 128);
        ts.remove(1);
        let e = open_err(ts, None);
        assert!(e.contains("meta"), "{e}");
    }

    // ------------------------------------------------------------------------------------- HQQ

    /// `BitPack.pack_*` of hqq/core/bitpack.py on the `[R, C]` matrix `q` (values below `2^bits`).
    fn hqq_pack(q: &[Vec<u32>], bits: u32) -> (Vec<u8>, usize) {
        let (r, c) = (q.len(), q[0].len());
        match bits {
            8 => (q.iter().flatten().map(|v| *v as u8).collect(), r),
            3 => {
                let step = r.div_ceil(10);
                let mut w = vec![0u32; step * c];
                for row in 0..step {
                    for col in 0..c {
                        for k in 0..10 {
                            let src = k * step + row;
                            let v = if src < r { q[src][col] } else { 0 };
                            w[row * c + col] |= v << (27 - 3 * k);
                        }
                    }
                }
                (i32b(&w), step)
            }
            b => {
                let n = (8 / b) as usize;
                let step = r / n;
                let mut out = vec![0u8; step * c];
                for row in 0..step {
                    for col in 0..c {
                        for k in 0..n {
                            out[row * c + col] |=
                                (q[k * step + row][col] as u8) << (8 - b as usize * (k + 1));
                        }
                    }
                }
                (out, step)
            }
        }
    }

    fn hqq_tensors(
        r: &mut Rng,
        out: usize,
        inn: usize,
        bits: u32,
        group: usize,
        axis: usize,
    ) -> (Vec<T>, Lin) {
        let numel = out * inn;
        let (rr, cc) = if axis == 1 {
            (numel / group, group)
        } else {
            (group, numel / group)
        };
        let q: Vec<Vec<u32>> = (0..rr)
            .map(|_| (0..cc).map(|_| r.below(1 << bits)).collect())
            .collect();
        // power-of-two scales and half-integer zero points: every product is exact in 16 bits
        let n = if axis == 1 { rr } else { cc };
        let s: Vec<f32> = (0..n).map(|_| 0.25 * (1 << r.below(3)) as f32).collect();
        let z: Vec<f32> = (0..n)
            .map(|_| r.below((1 << bits) * 2) as f32 * 0.5)
            .collect();
        let mut want = vec![0f32; numel];
        for (f, w) in want.iter_mut().enumerate() {
            let (row, col) = (f / cc, f % cc);
            let a = if axis == 1 { row } else { col };
            *w = (q[row][col] as f32 - z[a]) * s[a];
        }
        let (wq, step) = hqq_pack(&q, bits);
        let shape = if axis == 1 { vec![rr, 1] } else { vec![1, cc] };
        let i32t =
            |n: &str, v: i32| u8t(&format!("m.{n}"), "I32", vec![], v.to_le_bytes().to_vec());
        let ts = vec![
            if bits == 3 {
                u8t("m.W_q", "I32", vec![step, cc], wq)
            } else {
                u8t("m.W_q", "U8", vec![step, cc], wq)
            },
            u8t("m.scale", "F16", shape.clone(), f16b(&s)),
            u8t("m.zero", "F16", shape, f16b(&z)),
            u8t(
                "m.shape",
                "I64",
                vec![2],
                [out as u64, inn as u64]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect(),
            ),
            i32t("nbits", bits as i32),
            i32t("group_size", group as i32),
            i32t("axis", axis as i32),
            u8t("m.view_as_float", "U8", vec![], vec![0]),
        ];
        (ts, flat(out, inn, want))
    }

    #[test]
    fn hqq_every_width_and_axis() {
        let mut r = Rng(4141);
        let cfg = r#"{"model_type":"llama","quantization_config":{"quant_method":"hqq"}}"#;
        for bits in [8u32, 4, 3, 2, 1] {
            for (axis, group) in [(1usize, 64usize), (1, 32), (1, 256), (0, 64), (0, 16)] {
                let (ts, l) = hqq_tensors(&mut r, 16, 128, bits, group, axis);
                // groups running along the inputs, multiple of 32: Q4_1 blocks; otherwise plain floats
                let dt = match (bits, axis, group % 32 == 0) {
                    (2..=4, 1, true) => DType::Q4_1,
                    (8, _, _) => DType::F16,
                    _ => DType::BF16,
                };
                check_served(ts, cfg, &l, dt);
            }
        }
        // 3-bit with a row count that is not a multiple of ten
        let (ts, l) = hqq_tensors(&mut r, 8, 96, 3, 64, 0);
        check_served(ts, cfg, &l, DType::BF16);
        // errors: quantised scales, a wrong packed size, a group size that does not divide the weight
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts.push(u8t("m.quant_scale", "U8", vec![], vec![1]));
        assert!(open_err(ts, Some(cfg)).contains("quant_scale"));
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts[0].2 = vec![3, 64];
        ts[0].3 = vec![0; 192];
        assert!(open_err(ts, Some(cfg)).contains("W_q"));
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts[5].3 = 48i32.to_le_bytes().to_vec();
        assert!(open_err(ts, Some(cfg)).contains("group_size"));
    }

    /// `view_as_float`: HQQ stores the packed bytes as a float tensor (`W_q.view(float32 or the
    /// compute dtype)`), the same bytes in the same order. The result must match the plain file.
    #[test]
    fn hqq_view_as_float_files() {
        let mut r = Rng(5252);
        let cfg = r#"{"model_type":"llama","quantization_config":{"quant_method":"hqq"}}"#;
        for bits in [8u32, 4, 3, 2, 1] {
            for (axis, group) in [(1usize, 64usize), (0, 64)] {
                for (dt, w) in [("F32", 4usize), ("F16", 2), ("BF16", 2)] {
                    let (mut ts, l) = hqq_tensors(&mut r, 16, 128, bits, group, axis);
                    // 3 bits: int32 words, already four bytes wide; otherwise single bytes
                    let per = if bits == 3 { 4 } else { 1 };
                    let last = ts[0].2.len() - 1;
                    let bytes_in_row = ts[0].2[last] * per;
                    assert_eq!(bytes_in_row % w, 0, "{bits} {axis} {dt}");
                    ts[0].2[last] = bytes_in_row / w;
                    ts[0].1 = dt;
                    ts[7].3 = vec![1];
                    let want = match (bits, axis, group % 32 == 0) {
                        (2..=4, 1, true) => DType::Q4_1,
                        (8, _, _) => DType::F16,
                        _ => DType::BF16,
                    };
                    check_served(ts, cfg, &l, want);
                }
            }
        }
        // the flag says float but the tensor is bytes, and the other way round
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts[7].3 = vec![1];
        assert!(open_err(ts, Some(cfg)).contains("float"));
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts[0].1 = "F32";
        ts[0].2[1] /= 4; // the same bytes, now declared as floats, with the flag left at 0
        assert!(open_err(ts, Some(cfg)).contains("U8"));
        // floats that do not add up to the packed size
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts[0].1 = "F32";
        ts[0].2 = vec![3, 5];
        ts[0].3 = vec![0; 60];
        ts[7].3 = vec![1];
        let e = open_err(ts, Some(cfg));
        assert!(e.contains("does not hold"), "{e}");
        // quantised scales are named, with the reason
        let (mut ts, _) = hqq_tensors(&mut r, 16, 128, 4, 64, 1);
        ts.push(u8t("m.quant_scale", "U8", vec![], vec![1]));
        let e = open_err(ts, Some(cfg));
        assert!(
            e.contains("quant_scale") && e.contains("safetensors"),
            "{e}"
        );
    }

    #[test]
    fn awq_gemv_fast_layout() {
        let mut r = Rng(9191);
        for group in [32usize, 64, 128] {
            let mut l = lin(&mut r, 24, 256, 4, group, (false, false, true));
            for zr in l.z.iter_mut() {
                zr[0] = 0;
            }
            refresh(&mut l);
            let c = format!(
                r#"{{"model_type":"llama","quantization_config":{{"quant_method":"awq","bits":4,"group_size":{group},"version":"gemv_fast","zero_point":true}}}}"#
            );
            check_served(awq_fast_tensors(&l, "m"), &c, &l, DType::Q4_1);
        }
        // more groups than one padded row: 2048 inputs in groups of 32
        let l = lin(&mut r, 8, 2048, 4, 32, (false, false, true));
        check_served(
            awq_fast_tensors(&l, "m"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":32,"version":"gemv_fast"}}"#,
            &l,
            DType::Q4_1,
        );
        // errors: no group size, a wrong group size, 8 bits
        let l = lin(&mut r, 8, 128, 4, 64, (false, false, true));
        let e = open_err(
            awq_fast_tensors(&l, "m"),
            Some(r#"{"quantization_config":{"quant_method":"awq","version":"gemv_fast"}}"#),
        );
        assert!(e.contains("group_size"), "{e}");
        let e = open_err(
            awq_fast_tensors(&l, "m"),
            Some(
                r#"{"quantization_config":{"quant_method":"awq","version":"gemv_fast","group_size":32}}"#,
            ),
        );
        assert!(e.contains("scales"), "{e}");
        let e = open_err(
            awq_fast_tensors(&l, "m"),
            Some(
                r#"{"quantization_config":{"quant_method":"awq","version":"gemv_fast","group_size":64,"bits":8}}"#,
            ),
        );
        assert!(e.contains("4-bit"), "{e}");
    }

    /// Files that lie: wrong shapes, short or long data, other element types, missing companions,
    /// flipped bytes. Whatever the layout, opening and reading must end in an error or in numbers,
    /// never in a panic, and never in an allocation sized by a shape the file cannot back.
    #[test]
    fn hostile_quantised_files_never_panic() {
        let mut r = Rng(0xBAD_5EED);
        let dims = [
            0usize, 1, 2, 3, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            1000, 4096, 16_384,
        ];
        let kinds = [
            "F16", "F32", "BF16", "I32", "I16", "I64", "U8", "I8", "BOOL",
        ];
        let mut seeds: Vec<(Vec<T>, String)> = Vec::new();
        let l = lin(&mut r, 24, 256, 4, 64, (false, false, false));
        seeds.push((
            gptq_tensors(&l, "m", false, true),
            cfg(4, 64, false, false, ""),
        ));
        seeds.push((
            gptq_tensors(&l, "m", true, true),
            cfg(4, 64, false, true, ""),
        ));
        let la = lin(&mut r, 24, 256, 4, 64, (false, false, true));
        seeds.push((
            awq_fast_tensors(&la, "m"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":64,"version":"gemv_fast"}}"#
                .to_string(),
        ));
        for bits in [4u32, 3, 8] {
            let (ts, _) = hqq_tensors(&mut r, 16, 128, bits, 64, 1);
            seeds.push((
                ts,
                r#"{"model_type":"llama","quantization_config":{"quant_method":"hqq"}}"#
                    .to_string(),
            ));
        }
        let (ts, _) = m24_tensors(&mut r, 64, 128, 4, 128);
        seeds.push((
            ts,
            r#"{"model_type":"llama","quantization_config":{"quant_method":"gptq","bits":4,"group_size":128,"checkpoint_format":"marlin_24"}}"#
                .to_string(),
        ));
        // more rounds when hunting: GPTQ_FUZZ_ROUNDS=5000 cargo test hostile_quantised
        let rounds: usize = std::env::var("GPTQ_FUZZ_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let mut panics = Vec::new();
        for (si, (seed, config)) in seeds.iter().enumerate() {
            for round in 0..rounds {
                let mut ts = seed.clone();
                for _ in 0..1 + r.next() % 3 {
                    if ts.is_empty() {
                        break;
                    }
                    let i = r.next() as usize % ts.len();
                    match r.next() % 6 {
                        0 => {
                            let n = ts[i].2.len().max(1);
                            if ts[i].2.is_empty() {
                                ts[i].2.push(1);
                            }
                            let k = r.next() as usize % n;
                            ts[i].2[k] = dims[r.next() as usize % dims.len()];
                        }
                        1 => {
                            let keep = r.next() as usize % (ts[i].3.len() + 1);
                            ts[i].3.truncate(keep);
                        }
                        2 => {
                            let more = 1 + r.next() as usize % 97;
                            ts[i].3.extend(std::iter::repeat_n(0xA5u8, more));
                        }
                        3 => {
                            ts.remove(i);
                        }
                        4 => {
                            for _ in 0..8 {
                                if !ts[i].3.is_empty() {
                                    let k = r.next() as usize % ts[i].3.len();
                                    ts[i].3[k] ^= 1 << (r.next() % 8);
                                }
                            }
                        }
                        _ => ts[i].1 = kinds[r.next() as usize % kinds.len()],
                    }
                }
                let config = config.clone();
                let d = tmpdir();
                let dd = d.clone();
                let out = std::panic::catch_unwind(move || {
                    let d = dd;
                    write(&d.join("model.safetensors"), &ts);
                    std::fs::write(d.join("config.json"), &config).unwrap();
                    let Ok(st) = SafeTensors::open(&d) else {
                        return;
                    };
                    for info in st.infos() {
                        let _ = st.read_raw(&info.name, false);
                        let _ = st.read_raw(&info.name, true);
                        let rows = info.dims.first().copied().unwrap_or(0) as usize;
                        let cols = info.dims.get(1).copied().unwrap_or(0) as usize;
                        if rows > 0 && cols > 0 && rows.saturating_mul(cols) <= 1 << 22 {
                            let _ = st.read(&info.name);
                            let _ = st.read_range(&info.name, cols, cols.min(64));
                            let _ = st.read_range_raw(&info.name, cols, 1, cols, false);
                        }
                    }
                });
                let _ = std::fs::remove_dir_all(&d);
                if out.is_err() {
                    panics.push((si, round));
                }
            }
        }
        assert!(panics.is_empty(), "panics at (seed, round): {panics:?}");
    }

    // ------------------------------------------------------------------------------------ Marlin

    /// The published Marlin repack (vLLM `marlin_utils_test` / IST-DASLab `marlin/__init__.py`),
    /// written forwards: tile the `[k, n]` weights, gather with `perm`, pack along the columns.
    fn m_weight_perm(bits: u32) -> Vec<usize> {
        let mut perm_list = vec![];
        for i in 0..32usize {
            let mut perm1 = vec![];
            let col = i / 4;
            for block in [0usize, 1] {
                for row in [
                    2 * (i % 4),
                    2 * (i % 4) + 1,
                    2 * (i % 4 + 4),
                    2 * (i % 4 + 4) + 1,
                ] {
                    perm1.push(16 * row + col + 8 * block);
                }
            }
            for j in 0..4 {
                perm_list.extend(perm1.iter().map(|p| p + 256 * j));
            }
        }
        let interleave: Vec<usize> = if bits == 4 {
            vec![0, 2, 4, 6, 1, 3, 5, 7]
        } else {
            vec![0, 2, 1, 3]
        };
        let mut out = vec![];
        for c in perm_list.chunks(interleave.len()) {
            out.extend(interleave.iter().map(|t| c[*t]));
        }
        out
    }
    fn m_scale_perms() -> (Vec<usize>, Vec<usize>) {
        let mut scale_perm = vec![];
        for i in 0..8 {
            scale_perm.extend((0..8).map(|j| i + 8 * j));
        }
        let mut single = vec![];
        for i in 0..4 {
            single.extend([0, 1, 8, 9, 16, 17, 24, 25].map(|j| 2 * i + j));
        }
        (scale_perm, single)
    }
    /// `marlin_weights`: `w[k][n]` values to `[k/16, n*16/pack]` words.
    fn m_weights(w: &[Vec<u32>], k: usize, n: usize, bits: u32) -> Vec<u32> {
        let mut res = vec![vec![0u32; n * 16]; k / 16];
        for kt in 0..k / 16 {
            for nt in 0..n / 16 {
                for a in 0..16 {
                    for b in 0..16 {
                        res[kt][nt * 256 + a * 16 + b] = w[kt * 16 + a][nt * 16 + b];
                    }
                }
            }
        }
        let perm = m_weight_perm(bits);
        let pf = 32 / bits as usize;
        let mut out = vec![];
        for row in &res {
            let mut g = vec![0u32; row.len()];
            for (ci, ch) in row.chunks(perm.len()).enumerate() {
                for (j, p) in perm.iter().enumerate() {
                    g[ci * perm.len() + j] = ch[*p];
                }
            }
            for c in 0..g.len() / pf {
                out.push((0..pf).fold(0u32, |a, i| a | (g[c * pf + i] << (bits * i as u32))));
            }
        }
        out
    }
    /// `marlin_permute_scales` of `[groups, n]` scales.
    fn m_scales(s: &[Vec<f32>], single: bool) -> Vec<f32> {
        let (grouped, one) = m_scale_perms();
        let perm = if single { one } else { grouped };
        let flat: Vec<f32> = s.iter().flatten().copied().collect();
        let mut out = vec![];
        for ch in flat.chunks(perm.len()) {
            out.extend(perm.iter().map(|p| ch[*p]));
        }
        out
    }
    /// `marlin_zero_points`: scale permutation, interleave, pack along the columns.
    fn m_zeros(z: &[Vec<u32>], bits: u32) -> Vec<u32> {
        let (perm, _) = m_scale_perms();
        let flat: Vec<u32> = z.iter().flatten().copied().collect();
        let mut a = vec![];
        for ch in flat.chunks(perm.len()) {
            a.extend(perm.iter().map(|p| ch[*p]));
        }
        let il: Vec<usize> = if bits == 4 {
            vec![0, 2, 4, 6, 1, 3, 5, 7]
        } else {
            vec![0, 2, 1, 3]
        };
        let mut b = vec![];
        for ch in a.chunks(il.len()) {
            b.extend(il.iter().map(|t| ch[*t]));
        }
        let n = z[0].len();
        let pf = 32 / bits as usize;
        let mut out = vec![];
        for row in b.chunks(n) {
            for c in 0..n / pf {
                out.push((0..pf).fold(0u32, |a, i| a | (row[c * pf + i] << (bits * i as u32))));
            }
        }
        out
    }
    /// Marlin tensors; `ist` names them `B` / `s`, otherwise `qweight` / `scales` (+ `qzeros` if `zeros`).
    /// `sorted`: act-order, the rows sorted by group with `g_idx` and `g_idx_sort_indices` next to them.
    fn marlin_tensors(l: &Lin, name: &str, ist: bool, zeros: bool, sorted: bool) -> Vec<T> {
        let (k, n, bits) = (l.inn, l.out, l.bits);
        let pf = 32 / bits as usize;
        let groups = k / l.group;
        let mut order: Vec<usize> = (0..k).collect();
        if sorted {
            order.sort_by_key(|i| (l.gidx[*i], *i));
        }
        // w[k][n]: the stored row r is input column order[r]
        let w: Vec<Vec<u32>> = order
            .iter()
            .map(|c| (0..n).map(|o| l.q[o][*c]).collect())
            .collect();
        let (qn, sn) = if ist {
            ("B", "s")
        } else {
            ("qweight", "scales")
        };
        let mut ts = vec![
            u8t(
                &format!("{name}.{qn}"),
                "I32",
                vec![k / 16, n * 16 / pf],
                i32b(&m_weights(&w, k, n, bits)),
            ),
            u8t(
                &format!("{name}.{sn}"),
                "F16",
                vec![groups, n],
                f16b(&m_scales(&l.s, groups == 1)),
            ),
        ];
        if zeros {
            ts.push(u8t(
                &format!("{name}.qzeros"),
                "I32",
                vec![groups, n / pf],
                i32b(&m_zeros(&l.z, bits)),
            ));
        }
        if sorted {
            let g: Vec<u32> = order.iter().map(|c| l.gidx[*c] as u32).collect();
            let x: Vec<u32> = order.iter().map(|c| *c as u32).collect();
            ts.push(u8t(&format!("{name}.g_idx"), "I32", vec![k], i32b(&g)));
            ts.push(u8t(
                &format!("{name}.g_idx_sort_indices"),
                "I32",
                vec![k],
                i32b(&x),
            ));
        }
        ts
    }
    fn marlin_cfg(bits: u32, group: i64, extra: &str) -> String {
        quant_cfg(&format!(
            r#""quant_method":"gptq","bits":{bits},"group_size":{group},"sym":true,"desc_act":false{extra}"#
        ))
    }

    #[test]
    fn marlin_weight_tables_have_the_published_shape() {
        // 1024 positions, a permutation; the scale permutations of 64 and 32
        for bits in [4, 8] {
            let mut p = m_weight_perm(bits);
            assert_eq!(p, marlin_weight_perm(bits));
            p.sort_unstable();
            assert_eq!(p, (0..1024).collect::<Vec<_>>());
        }
        let (a, b) = m_scale_perms();
        assert_eq!(
            (a.clone(), b.clone()),
            (marlin_scale_perm(false), marlin_scale_perm(true))
        );
        assert_eq!((a.len(), b.len()), (64, 32));
        // the first values of the published table (4-bit): thread 0 reads rows 0, 1, 8, 9 of its tile
        assert_eq!(&m_weight_perm(4)[..8], &[0, 128, 8, 136, 16, 144, 24, 152]);
    }

    #[test]
    fn gptq_marlin_4_and_8_bit_grouped_and_per_channel() {
        let mut r = Rng(64_000);
        for bits in [4u32, 8] {
            let dt = if bits == 4 { DType::Q4_1 } else { DType::Q8_0 };
            // grouped, `qweight` / `scales` names and `B` / `s` names
            for (group, ist) in [(128, false), (64, true), (256, true)] {
                let l = lin(&mut r, 128, 256, bits, group, (true, false, false));
                check_served(
                    marlin_tensors(&l, "m", ist, false, false),
                    &marlin_cfg(bits, group as i64, r#","checkpoint_format":"marlin""#),
                    &l,
                    dt,
                );
            }
            // one scale per output (scale_perm_single); no config at all
            let l = lin(&mut r, 64, 128, bits, 128, (true, false, false));
            check_served(
                marlin_tensors(&l, "m", true, false, false),
                r#"{"model_type":"llama"}"#,
                &l,
                dt,
            );
            // k that is not a multiple of 32 only costs the Q4_1 / Q8_0 repack
            let l = lin(&mut r, 64, 48, bits, 48, (true, false, true));
            check_served(
                marlin_tensors(&l, "m", false, false, false),
                &marlin_cfg(bits, -1, r#","is_marlin_format":true"#),
                &l,
                DType::BF16,
            );
        }
        // the marlin file is not read as a plain GPTQ one: a shape that is both is impossible
        let l = lin(&mut r, 64, 64, 4, 64, (true, false, false));
        let ts = marlin_tensors(&l, "m", false, false, false);
        assert_eq!(ts[0].2, vec![4, 128]);
    }

    #[test]
    fn awq_marlin_zero_points() {
        let mut r = Rng(64_001);
        for (bits, dt) in [(4u32, DType::Q4_1), (8, DType::F16)] {
            let l = lin(&mut r, 128, 256, bits, 64, (false, false, bits == 8));
            check_served(
                marlin_tensors(&l, "m", false, true, false),
                &quant_cfg(&format!(
                    r#""quant_method":"awq_marlin","bits":{bits},"group_size":64"#
                )),
                &l,
                dt,
            );
        }
        // zero points of 0 are real for AWQ
        let mut l = lin(&mut r, 64, 128, 4, 32, (false, false, false));
        for zr in l.z.iter_mut() {
            zr[3] = 0;
            zr[63] = 15;
        }
        refresh(&mut l);
        check_served(
            marlin_tensors(&l, "m", false, true, false),
            r#"{"model_type":"llama"}"#,
            &l,
            DType::Q4_1,
        );
        // zero points that are all the middle of an 8-bit range: still plain Q8_0
        let mut l = lin(&mut r, 64, 128, 8, 64, (true, false, false));
        refresh(&mut l);
        check_served(
            marlin_tensors(&l, "m", false, true, false),
            r#"{"model_type":"llama"}"#,
            &l,
            DType::Q8_0,
        );
    }

    #[test]
    fn marlin_act_order_rows_are_unsorted() {
        let mut r = Rng(64_002);
        for bits in [4u32, 8] {
            let l = lin(&mut r, 64, 256, bits, 64, (true, true, true));
            assert!(l.gidx.iter().enumerate().any(|(i, g)| *g != i / 64));
            check_served(
                marlin_tensors(&l, "m", false, false, true),
                &marlin_cfg(bits, 64, ""),
                &l,
                DType::BF16,
            );
        }
        // an identity sort (no act-order) is plain Q4_1; the g_idx tensors are just hidden
        let l = lin(&mut r, 64, 128, 4, 64, (true, false, false));
        check_served(
            marlin_tensors(&l, "m", false, false, true),
            r#"{"model_type":"llama"}"#,
            &l,
            DType::Q4_1,
        );
        // a sort that is not a permutation is an error when read
        let l = lin(&mut r, 64, 128, 4, 64, (true, true, true));
        let mut ts = marlin_tensors(&l, "m", false, false, true);
        let x = ts.len() - 1;
        let mut bad: Vec<u32> = (0..128).collect();
        bad.swap(0, 5);
        bad[7] = 3;
        ts[x].3 = i32b(&bad);
        let e = open_err(ts, None);
        assert!(e.contains("permutation"), "{e}");
    }

    #[test]
    fn marlin_errors() {
        let mut r = Rng(64_003);
        let l = lin(&mut r, 64, 128, 4, 128, (true, false, false));
        let good = || marlin_tensors(&l, "m", false, false, false);
        assert!(open_err(good(), None).is_empty());
        // the config says 8 bits for a 4-bit file
        let e = open_err(good(), Some(&marlin_cfg(8, 128, "")));
        assert!(e.contains("Marlin"), "{e}");
        // the group size of the config disagrees with the scales
        let l2 = lin(&mut r, 64, 256, 4, 128, (true, false, false));
        let e = open_err(
            marlin_tensors(&l2, "m", false, false, false),
            Some(&marlin_cfg(4, 64, "")),
        );
        assert!(e.contains("group size"), "{e}");
        // 32 outputs: not a whole 16x64 tile row
        let mut ts = good();
        ts[0].2 = vec![8, 64];
        ts[0].3 = vec![0; 8 * 64 * 4];
        ts[1].2 = vec![1, 32];
        ts[1].3 = vec![0; 64];
        let e = open_err(ts, None);
        assert!(e.contains("64"), "{e}");
        // zero points of the wrong width
        let mut ts = marlin_tensors(&l, "m", false, true, false);
        ts[2].2 = vec![1, 3];
        ts[2].3 = vec![0; 12];
        assert!(open_err(ts, None).contains("qzeros"));
        // shapes that are no GPTQ, AWQ or Marlin layout; the config's Marlin claim is mentioned
        let mut ts = good();
        ts[0].2 = vec![8, 37];
        ts[0].3 = vec![0; 8 * 37 * 4];
        let e = open_err(
            ts,
            Some(&marlin_cfg(4, 128, r#","checkpoint_format":"marlin""#)),
        );
        assert!(e.contains("Marlin"), "{e}");
    }

    // ------------------------------------------------------------------------------ bitsandbytes

    const POW2_CODE: [f32; 16] = [
        0.0, 1.0, 0.5, 0.25, -1.0, -0.5, -0.25, 2.0, -2.0, 0.125, -0.125, 4.0, -4.0, 0.0625,
        -0.0625, 8.0,
    ];
    const NF4: [f32; 16] = [
        -1.0,
        -0.6961928,
        -0.52507305,
        -0.3949175,
        -0.28444138,
        -0.18477343,
        -0.091050036,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.33791524,
        0.44070983,
        0.562617,
        0.72295684,
        1.0,
    ];
    /// bitsandbytes 4-bit tensors as `save_pretrained` writes them, and the floats they stand for.
    /// `nested`: (nested block size, offset) for double quantisation.
    fn bnb4(
        r: &mut Rng,
        (out, inn, block): (usize, usize, usize),
        code: [f32; 16],
        nested: Option<(usize, f32)>,
        tag: &str,
        exact_scales: bool,
    ) -> (Vec<T>, Lin) {
        let n = out * inn;
        let nib: Vec<u8> = (0..n).map(|_| r.below(16) as u8).collect();
        let packed: Vec<u8> = nib.chunks(2).map(|c| (c[0] << 4) | c[1]).collect();
        let nb = n.div_ceil(block);
        let mut ts = vec![u8t("m.weight", "U8", vec![n / 2, 1], packed)];
        let mut j = serde_json::json!({
            "quant_type": tag, "blocksize": block, "dtype": "bfloat16", "shape": [out, inn]
        });
        let absmax: Vec<f32> = match nested {
            None => {
                let a: Vec<f32> = (0..nb)
                    .map(|_| {
                        if exact_scales {
                            2f32.powi(r.below(5) as i32 - 3)
                        } else {
                            0.01 + r.below(1000) as f32 / 700.0
                        }
                    })
                    .collect();
                ts.push(u8t("m.weight.absmax", "F32", vec![nb], f32b(&a)));
                a
            }
            Some((nblock, off)) => {
                let codes: Vec<u8> = (0..nb).map(|_| r.below(100) as u8).collect();
                let nmap: Vec<f32> = (0..256)
                    .map(|i| {
                        if exact_scales {
                            i as f32
                        } else {
                            i as f32 / 255.0
                        }
                    })
                    .collect();
                let nabs: Vec<f32> = (0..nb.div_ceil(nblock))
                    .map(|_| {
                        if exact_scales {
                            2f32.powi(r.below(3) as i32 - 10)
                        } else {
                            0.5 + r.below(100) as f32 / 150.0
                        }
                    })
                    .collect();
                ts.push(u8t("m.weight.absmax", "U8", vec![nb], codes.clone()));
                ts.push(u8t(
                    "m.weight.nested_absmax",
                    "F32",
                    vec![nabs.len()],
                    f32b(&nabs),
                ));
                ts.push(u8t(
                    "m.weight.nested_quant_map",
                    "F32",
                    vec![256],
                    f32b(&nmap),
                ));
                j["nested_blocksize"] = nblock.into();
                j["nested_dtype"] = "float32".into();
                j["nested_offset"] = f64::from(off).into();
                (0..nb)
                    .map(|b| nmap[codes[b] as usize] * nabs[b / nblock] + off)
                    .collect()
            }
        };
        ts.push(u8t("m.weight.quant_map", "F32", vec![16], f32b(&code)));
        ts.push(u8t(
            &format!("m.weight.quant_state.bitsandbytes__{tag}"),
            "U8",
            vec![j.to_string().len()],
            j.to_string().into_bytes(),
        ));
        let want: Vec<f32> = (0..n)
            .map(|f| code[nib[f] as usize] * absmax[f / block])
            .collect();
        (ts, flat(out, inn, want))
    }

    #[test]
    fn bitsandbytes_nf4_and_fp4_blocks() {
        let mut r = Rng(4444);
        // exact: power-of-two codes and absmax values survive BF16
        for (tag, block) in [("nf4", 64usize), ("fp4", 32), ("nf4", 128), ("nf4", 256)] {
            // block 256 spans two rows of 128 inputs; 8 rows so the row range cuts through blocks
            let (ts, l) = bnb4(&mut r, (8, 128, block), POW2_CODE, None, tag, true);
            check_served(ts, r#"{"model_type":"llama"}"#, &l, DType::BF16);
        }
        // a block size that does not divide the matrix: the last block is short
        let (ts, l) = bnb4(&mut r, (6, 50, 64), POW2_CODE, None, "nf4", true);
        check_served(ts, r#"{"model_type":"llama"}"#, &l, DType::BF16);
        // the real NF4 table with arbitrary absmax: BF16 rounds (at most 2^-8 relative)
        let (ts, l) = bnb4(&mut r, (16, 128, 64), NF4, None, "nf4", false);
        check_served_tol(
            ts,
            &quant_cfg(r#""quant_method":"bitsandbytes","load_in_4bit":true"#),
            &l,
            DType::BF16,
            1.0 / 256.0,
        );
    }

    #[test]
    fn bitsandbytes_double_quantisation() {
        let mut r = Rng(4445);
        // exact: integer codes times power-of-two second-level absmax plus a power-of-two offset
        let (ts, l) = bnb4(
            &mut r,
            (16, 128, 64),
            POW2_CODE,
            Some((8, 0.001953125)),
            "nf4",
            true,
        );
        check_served(ts, r#"{"model_type":"llama"}"#, &l, DType::BF16);
        // a nested block that does not divide the absmax count, negative offset, real NF4
        let (ts, l) = bnb4(&mut r, (10, 192, 64), NF4, Some((7, -0.0123)), "nf4", false);
        check_served_tol(
            ts,
            r#"{"model_type":"llama"}"#,
            &l,
            DType::BF16,
            1.0 / 256.0,
        );
    }

    #[test]
    fn bitsandbytes_4bit_errors() {
        let mut r = Rng(4446);
        let (good, _) = bnb4(&mut r, (8, 64, 64), POW2_CODE, None, "nf4", true);
        let fresh = |r: &mut Rng, nested: bool| {
            bnb4(
                r,
                (8, 64, 64),
                POW2_CODE,
                nested.then_some((4, 0.5)),
                "nf4",
                true,
            )
            .0
        };
        let pos = |ts: &[T], s: &str| ts.iter().position(|t| t.0.ends_with(s)).unwrap();
        let json = |ts: &mut Vec<T>, f: &dyn Fn(&mut serde_json::Value)| {
            let i = pos(ts, "bitsandbytes__nf4");
            let mut j: serde_json::Value = serde_json::from_slice(&ts[i].3).unwrap();
            f(&mut j);
            let b = j.to_string().into_bytes();
            ts[i].2 = vec![b.len()];
            ts[i].3 = b;
        };
        assert!(open_err(good, None).is_empty());
        // the JSON says another shape
        let mut ts = fresh(&mut r, false);
        json(&mut ts, &|j| j["shape"] = serde_json::json!([8, 32]));
        assert!(open_err(ts, None).contains("4-bit values"));
        let mut ts = fresh(&mut r, false);
        json(&mut ts, &|j| j["shape"] = serde_json::json!([512]));
        assert!(open_err(ts, None).contains("shape"));
        // no block size / a zero block size
        let mut ts = fresh(&mut r, false);
        json(&mut ts, &|j| {
            j.as_object_mut().unwrap().remove("blocksize");
        });
        assert!(open_err(ts, None).contains("blocksize"));
        // bad JSON
        let mut ts = fresh(&mut r, false);
        let i = pos(&ts, "bitsandbytes__nf4");
        ts[i].3 = b"{not json".to_vec();
        ts[i].2 = vec![9];
        assert!(open_err(ts, None).contains("JSON"));
        // absmax with the wrong count; absmax of the wrong type; quant_map missing
        let mut ts = fresh(&mut r, false);
        let i = pos(&ts, ".absmax");
        ts[i].2 = vec![3];
        ts[i].3 = vec![0; 12];
        assert!(open_err(ts, None).contains("absmax"));
        let mut ts = fresh(&mut r, false);
        let i = pos(&ts, ".absmax");
        ts[i].1 = "U8";
        let keep = ts[i].3.len() / 4;
        ts[i].3.truncate(keep);
        ts[i].2 = vec![ts[i].3.len()];
        assert!(open_err(ts, None).contains("absmax"));
        let mut ts = fresh(&mut r, false);
        ts.remove(pos(&ts, ".quant_map"));
        assert!(open_err(ts, None).contains("quant_map"));
        // nested: nested_absmax / nested_quant_map missing or short
        let mut ts = fresh(&mut r, true);
        ts.remove(pos(&ts, ".nested_absmax"));
        assert!(open_err(ts, None).contains("nested_absmax"));
        let mut ts = fresh(&mut r, true);
        let i = pos(&ts, ".nested_quant_map");
        ts[i].2 = vec![16];
        ts[i].3.truncate(64);
        assert!(open_err(ts, None).contains("nested_quant_map"));
        let mut ts = fresh(&mut r, true);
        json(&mut ts, &|j| {
            j.as_object_mut().unwrap().remove("nested_offset");
        });
        assert!(open_err(ts, None).contains("nested_offset"));
        // a weight of another size than the shape
        let mut ts = fresh(&mut r, false);
        ts[0].2 = vec![100, 1];
        ts[0].3 = vec![0; 100];
        assert!(open_err(ts, None).contains("4-bit values"));
    }

    #[test]
    fn bitsandbytes_int8() {
        let mut r = Rng(8888);
        for (out, inn, dt) in [(16usize, 128usize, DType::Q8_0), (8, 48, DType::BF16)] {
            let q: Vec<i8> = (0..out * inn).map(|_| r.below(256) as u8 as i8).collect();
            // SCB = 127 * 2^k keeps SCB / 127 exact
            let scb: Vec<f32> = (0..out)
                .map(|_| 127.0 * 2f32.powi(r.below(5) as i32 - 6))
                .collect();
            let want: Vec<f32> = q
                .iter()
                .enumerate()
                .map(|(f, v)| f32::from(*v) * (scb[f / inn] / 127.0))
                .collect();
            let ts = vec![
                u8t(
                    "m.weight",
                    "I8",
                    vec![out, inn],
                    q.iter().map(|v| *v as u8).collect(),
                ),
                u8t("m.SCB", "F32", vec![out], f32b(&scb)),
            ];
            check_served(
                ts,
                &quant_cfg(r#""quant_method":"bitsandbytes","load_in_8bit":true"#),
                &flat(out, inn, want),
                dt,
            );
        }
        // the row scales must be one per output row
        let ts = vec![
            u8t("m.weight", "I8", vec![4, 32], vec![0; 128]),
            u8t("m.SCB", "F32", vec![3], f32b(&[1.0; 3])),
        ];
        assert!(open_err(ts, None).contains("SCB"));
        // an F32 `SCB` next to a real float weight is not int8
        let ts = vec![
            u8t("m.weight", "F32", vec![1, 2], f32b(&[1.0, 2.0])),
            u8t("m.SCB", "F32", vec![1], f32b(&[1.0])),
        ];
        assert!(open_err(ts, None).is_empty());
    }

    // ------------------------------------------------------------------------- FP8 static scales

    #[test]
    fn fp8_per_tensor_and_per_channel_static_scales() {
        use crate::lowprec::Fp8;
        let mut r = Rng(88);
        let (out, inn) = (8usize, 64usize);
        // codes without NaN (0x7f / 0xff)
        let codes: Vec<u8> = (0..out * inn)
            .map(|_| {
                let c = r.below(256) as u8;
                if c & 0x7f == 0x7f { 0x38 } else { c }
            })
            .collect();
        for (shape, scales) in [
            // compressed-tensors fp8 per tensor
            (vec![1usize], vec![0.0625f32]),
            // fbgemm_fp8 / compressed-tensors per channel
            (
                vec![out, 1],
                (0..out).map(|o| 2f32.powi(o as i32 - 4)).collect(),
            ),
        ] {
            let ts = vec![
                u8t("m.weight", "F8_E4M3", vec![out, inn], codes.clone()),
                u8t("m.weight_scale", "F32", shape.clone(), f32b(&scales)),
                u8t("m.input_scale", "F32", vec![1], f32b(&[1.0])),
            ];
            let d = tmpdir();
            write(&d.join("model.safetensors"), &ts);
            let st = SafeTensors::open(&d).unwrap();
            let got = st.read("m.weight").unwrap();
            for (f, c) in codes.iter().enumerate() {
                let s = if scales.len() == 1 {
                    scales[0]
                } else {
                    scales[f / inn]
                };
                assert_eq!(got[f], Fp8::E4M3.value(*c) * s, "{shape:?} element {f}");
            }
            assert!(st.infos().iter().all(|i| i.name != "m.weight_scale"));
        }
    }
}
