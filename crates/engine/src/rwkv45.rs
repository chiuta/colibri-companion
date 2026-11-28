//! RWKV-4 ("Dove") and RWKV-5 ("Eagle") language models: complete networks (embeddings, blocks,
//! output head) with their own state, next to the RWKV-6/7 code of [`crate::ssm`].
//!
//! Written from the published architecture descriptions (the RWKV-LM reference, the Hugging Face
//! `RwkvForCausalLM` layout and the Eagle/Finch paper); no code of another engine was read.
//!
//! Every block is `x += time_mix(ln1(x)); x += channel_mix(ln2(x))`, with a layer norm on the
//! embeddings before block 0 (`ln0`, HF `pre_ln`) and a layer norm (`ln_out`) before the head.
//! Both mixers read the previous token's (normed) input through the "token shift":
//! `lerp(x, prev, m) = x·m + prev·(1 − m)`, with a learned vector `m` per use.
//!
//! * **RWKV-4 time mix**: `k = Wk·lerp_k`, `v = Wv·lerp_v`, `r = σ(Wr·lerp_r)`, then per channel
//!   `wkv_t = (Σ_{s<t} e^{-(t-1-s)·e^{d} + k_s}·v_s + e^{u + k_t}·v_t) / (the same with v = 1)` and
//!   `out = Wo·(r ∘ wkv)`. `d` is `time_decay`, `u` is `time_first`. The sum is carried as the
//!   numerically stable triple `(aa, bb, pp)` (numerator, denominator, running maximum exponent),
//!   so that no exponential ever exceeds 1.
//! * **RWKV-5 time mix**: `r, k, v` as above (no sigmoid), a gate `g = silu(Wg·lerp_g)`; `hidden` is
//!   split into heads of `head_size`. Per head the state is a `head_size × head_size` matrix `S`
//!   (key × value): `y = r·(u ∘ (k ⊗ v) + S)`, `S ← k ⊗ v + w ∘ S` with the static per-head
//!   decay `w = e^{-e^{time_decay}}` and the bonus `u = time_faaaa`. Then a group norm per head
//!   (`ln_x`, epsilon `1e-5 · head_size_divisor²`, 64e-5 by default), `· g` and `Wo`.
//! * **Channel mix** (both): `k = relu(Wk·lerp_k)²`, `out = σ(Wr·lerp_r) ∘ (Wv·k)`.
//!
//! Tensor layouts understood: the native BlinkDL names (`emb.weight`, `blocks.N.att.key.weight`,
//! `blocks.N.ffn.value.weight`, `blocks.0.ln0`, `ln_out`, `head.weight`) and the Hugging Face
//! `rwkv` names (`rwkv.embeddings.weight`, `rwkv.blocks.N.attention.key.weight`,
//! `rwkv.blocks.N.feed_forward.value.weight`, `pre_ln`, `rwkv.ln_out`, `head.weight`; the short and
//! long spellings of the `time_mix_*` vectors are both accepted). GGUF has no `rwkv4`/`rwkv5`
//! architecture (llama.cpp has only RWKV-6/7), so GGUF is refused.
//!
//! Not covered: attention sizes different from `hidden_size`, the fp16 "rescale" tricks of the
//! HF reference (mathematically a no-op in f32), quantised weights (everything is dense f32).
//!
//! Provenance: formulas and tensor names are transcribed from the public descriptions from memory
//! and checked against an independent f64 re-implementation on synthetic checkpoints, not against a
//! real checkpoint.
//!
//! GPU: the big matrices are registered with [`crate::slicegpu`]; the recurrences stay on the CPU.
use crate::family::{FamilyError, LanguageModel, SsmNaming};
use crate::loader::TensorSource;
use crate::model::ModelError;
use crate::ops::{matvec, silu};
use crate::simd::rmath::exp;
use serde_json::Value;
use std::sync::Arc;

/// Tokens per pass through the layers (bounds the scratch memory of a long prompt).
const CHUNK: usize = 64;
const MAX_LAYERS: usize = 4096;
const MAX_DIM: usize = 1 << 22;
const MAX_VOCAB: usize = 1 << 24;
const MAX_ELEMS: u64 = 1 << 34;
const DEFAULT_CONTEXT: usize = 1 << 20;
/// "minus infinity" for the running maximum of the RWKV-4 recurrence (finite, so `-∞ − -∞` never occurs).
const NEG_BIG: f32 = -1e30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RwkvVersion {
    V4,
    V5,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv45Config {
    pub version: RwkvVersion,
    pub hidden: usize,
    /// RWKV-5 head width; RWKV-4 has no heads and keeps `hidden` here.
    pub head_size: usize,
    pub ffn: usize,
    pub layers: usize,
    /// Rows of the output head the model may use; `0` = all rows of the embedding table.
    pub vocab: usize,
    /// Advisory only: the recurrence has no hard limit.
    pub context: usize,
    pub ln_eps: f32,
    /// Epsilon of the RWKV-5 per-head group norm.
    pub gn_eps: f32,
}

fn cfg_err<T>(s: impl Into<String>) -> Result<T, FamilyError> {
    Err(FamilyError::Config(s.into()))
}
fn load_err<T>(s: impl Into<String>) -> Result<T, FamilyError> {
    Err(FamilyError::Load(s.into()))
}
fn get_u(c: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|k| c.get(*k).and_then(Value::as_u64))
        .map(|v| v as usize)
}
fn get_f(c: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| c.get(*k).and_then(Value::as_f64))
}

impl Rwkv45Config {
    pub fn n_heads(&self) -> usize {
        self.hidden / self.head_size
    }

    /// From a Hugging Face `config.json` (`model_type` `rwkv`/`rwkv4` = RWKV-4, `rwkv5` = RWKV-5).
    pub fn from_hf_config(json: &str) -> Result<Self, FamilyError> {
        let c: Value = serde_json::from_str(json)
            .map_err(|e| FamilyError::Config(format!("config.json: {e}")))?;
        if !c.is_object() {
            return cfg_err("config.json is not a JSON object");
        }
        let mt = c
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase()
            .replace(['-', '_'], "");
        let version = match mt.as_str() {
            "rwkv" | "rwkv4" => RwkvVersion::V4,
            "rwkv5" => RwkvVersion::V5,
            other => {
                return cfg_err(format!(
                    "model type `{other}` is not an RWKV-4/5 description (`rwkv`, `rwkv4` or `rwkv5`)"
                ));
            }
        };
        let hidden = get_u(&c, &["hidden_size", "n_embd"])
            .ok_or_else(|| FamilyError::Config("no hidden_size".into()))?;
        if get_u(&c, &["attention_hidden_size"]).is_some_and(|a| a != hidden) {
            return cfg_err("attention_hidden_size differs from hidden_size (not supported)");
        }
        let layers = get_u(&c, &["num_hidden_layers", "n_layer"])
            .ok_or_else(|| FamilyError::Config("no num_hidden_layers".into()))?;
        let head_size = match version {
            RwkvVersion::V4 => hidden,
            RwkvVersion::V5 => get_u(&c, &["head_size", "head_dim"]).unwrap_or(64),
        };
        let div = get_f(&c, &["head_size_divisor"]).unwrap_or(8.0);
        let cfg = Rwkv45Config {
            version,
            hidden,
            head_size,
            ffn: get_u(&c, &["intermediate_size", "dim_ffn"])
                .unwrap_or_else(|| hidden.saturating_mul(4)),
            layers,
            vocab: get_u(&c, &["vocab_size"]).unwrap_or(0),
            context: get_u(&c, &["context_length", "max_position_embeddings"])
                .map_or(DEFAULT_CONTEXT, |v| v.max(1)),
            ln_eps: get_f(&c, &["layer_norm_epsilon", "norm_epsilon"]).unwrap_or(1e-5) as f32,
            gn_eps: (1e-5 * div * div) as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), FamilyError> {
        for (n, v, max) in [
            ("hidden_size", self.hidden, MAX_DIM),
            ("head_size", self.head_size, MAX_DIM),
            ("intermediate_size", self.ffn, MAX_DIM),
            ("num_hidden_layers", self.layers, MAX_LAYERS),
        ] {
            if v == 0 || v > max {
                return cfg_err(format!("{n} = {v} is out of range"));
            }
        }
        if self.vocab > MAX_VOCAB {
            return cfg_err(format!("vocab_size = {} is out of range", self.vocab));
        }
        if !self.hidden.is_multiple_of(self.head_size) {
            return cfg_err("hidden_size is not a multiple of head_size");
        }
        if !(self.ln_eps.is_finite()
            && self.ln_eps >= 0.0
            && self.gn_eps.is_finite()
            && self.gn_eps >= 0.0)
        {
            return cfg_err("a layer-norm epsilon is not a finite non-negative number");
        }
        let (h, f) = (self.hidden as u64, self.ffn as u64);
        if h * h > MAX_ELEMS || h * f > MAX_ELEMS || h * self.vocab as u64 > MAX_ELEMS {
            return cfg_err("dimensions are too large");
        }
        if self.version == RwkvVersion::V5 && h * self.head_size as u64 > MAX_ELEMS {
            return cfg_err("dimensions are too large");
        }
        Ok(())
    }

    /// Work out the configuration of a native (BlinkDL) RWKV-4/5 checkpoint without a
    /// `config.json` from the tensor names and shapes alone. The head width of RWKV-5 comes from
    /// the shape of `time_faaaa` (`[heads, head_size]`) and is 64 when the shape is flat.
    pub fn infer_native(src: &dyn TensorSource) -> Result<Self, FamilyError> {
        let version = if src.has("blocks.0.att.time_mix_g") {
            RwkvVersion::V5
        } else if src.has("blocks.0.att.time_first") && src.has("blocks.0.att.time_mix_k") {
            RwkvVersion::V4
        } else {
            return cfg_err("no config.json, and the tensors are not a native RWKV-4/5 checkpoint");
        };
        let infos = src.infos();
        let dims = |name: &str| infos.iter().find(|t| t.name == name).map(|t| &t.dims);
        let len = |name: &str| -> Result<usize, FamilyError> {
            match dims(name).and_then(|d| d.iter().try_fold(1u64, |a, &b| a.checked_mul(b))) {
                Some(n) => Ok(n as usize),
                None => src
                    .read(name)
                    .map(|v| v.len())
                    .map_err(|e| FamilyError::Load(e.to_string())),
            }
        };
        let hidden = len("blocks.0.ln1.weight")?;
        if hidden == 0 {
            return load_err("blocks.0.ln1.weight is empty");
        }
        let ffn_total = len("blocks.0.ffn.key.weight")?;
        let layers = (0..MAX_LAYERS)
            .take_while(|i| src.has(&format!("blocks.{i}.ln1.weight")))
            .count();
        let head_size = match (version, dims("blocks.0.att.time_faaaa")) {
            (RwkvVersion::V4, _) => hidden,
            (RwkvVersion::V5, Some(d)) if d.len() == 2 && d[1] > 0 => d[1] as usize,
            (RwkvVersion::V5, _) => 64,
        };
        let cfg = Rwkv45Config {
            version,
            hidden,
            head_size,
            ffn: ffn_total / hidden,
            layers,
            vocab: 0,
            context: DEFAULT_CONTEXT,
            ln_eps: 1e-5,
            gn_eps: 64e-5,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// True for the tensors of a native RWKV-4/5 checkpoint (RWKV-6 has `time_maa_*`, RWKV-7 `x_r`).
pub fn is_native_rwkv45(src: &dyn TensorSource) -> bool {
    src.has("emb.weight")
        && src.has("blocks.0.att.time_mix_k")
        && src.has("blocks.0.att.time_decay")
}

// ------------------------------------------------------------------------------- numeric kernels

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let k = 1.0 / (var + eps).sqrt();
    for (((o, v), w), b) in out.iter_mut().zip(x).zip(w).zip(b) {
        *o = (v - mean) * k * w + b;
    }
}

/// Per-head group norm of one token (`heads × head_size` values), then the affine `w`, `b`.
fn group_norm(y: &mut [f32], w: &[f32], b: &[f32], hs: usize, eps: f32) {
    for (h, s) in y.chunks_exact_mut(hs).enumerate() {
        let mean = s.iter().sum::<f32>() / hs as f32;
        let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hs as f32;
        let k = 1.0 / (var + eps).sqrt();
        for (i, v) in s.iter_mut().enumerate() {
            *v = (*v - mean) * k * w[h * hs + i] + b[h * hs + i];
        }
    }
}

/// `out[i] = W · x[i]` for the `n` rows of `x`: on the device when `w` is registered with
/// [`crate::slicegpu`] and the device works, otherwise on the CPU.
fn rows(w: &[f32], cols: usize, x: &[f32], n: usize, out: &mut [f32]) {
    if crate::slicegpu::active() && crate::slicegpu::try_rows(w, cols, x, n, None, out) {
        return;
    }
    let r = w.len() / cols;
    for (xi, oi) in x.chunks_exact(cols).zip(out.chunks_exact_mut(r)) {
        matvec(w, cols, xi, oi);
    }
}
fn product(w: &[f32], cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0; n * (w.len() / cols)];
    rows(w, cols, x, n, &mut out);
    out
}

/// Token shift for a chunk: `out[t] = x[t]·m + prev[t]·(1 − m)` where `prev[0]` is the stored
/// previous token and `prev[t] = x[t-1]`.
fn lerp_rows(x: &[f32], first_prev: &[f32], m: &[f32]) -> Vec<f32> {
    let d = m.len();
    let mut out = vec![0.0; x.len()];
    for (t, (xr, o)) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).enumerate() {
        let prev = if t == 0 {
            first_prev
        } else {
            &x[(t - 1) * d..t * d]
        };
        for i in 0..d {
            o[i] = xr[i] * m[i] + prev[i] * (1.0 - m[i]);
        }
    }
    out
}

/// One step of the RWKV-4 recurrence for one channel, in the numerically stable form. `st` is
/// `(aa, bb, pp)`: numerator, denominator and the exponent they are scaled by (`true value =
/// stored · e^{pp}`); `w = -e^{time_decay}` (negative), `u = time_first`. Returns `wkv`.
fn wkv4_channel(st: (&mut f32, &mut f32, &mut f32), w: f32, u: f32, k: f32, v: f32) -> f32 {
    let (aa, bb, pp) = st;
    let ww = u + k;
    let p = pp.max(ww);
    let (e1, e2) = (exp(*pp - p), exp(ww - p));
    let out = (e1 * *aa + e2 * v) / (e1 * *bb + e2);
    let ww = *pp + w;
    let p = ww.max(k);
    let (e1, e2) = (exp(ww - p), exp(k - p));
    *aa = e1 * *aa + e2 * v;
    *bb = e1 * *bb + e2;
    *pp = p;
    out
}

/// One step of the RWKV-5 recurrence for one head (`s[i·hs + j]`, key `i`, value `j`):
/// `y = r·(u ∘ (k ⊗ v) + S)`, `S ← k ⊗ v + w ∘ S`.
fn wkv5_head(s: &mut [f32], r: &[f32], k: &[f32], v: &[f32], u: &[f32], w: &[f32], y: &mut [f32]) {
    let hs = r.len();
    y.fill(0.0);
    for i in 0..hs {
        let row = &mut s[i * hs..(i + 1) * hs];
        let (ri, ki, ui, wi) = (r[i], k[i], u[i], w[i]);
        for ((sij, yj), vj) in row.iter_mut().zip(y.iter_mut()).zip(v) {
            let a = ki * vj;
            *yj += ri * (ui * a + *sij);
            *sij = a + wi * *sij;
        }
    }
}

// ----------------------------------------------------------------------------------------- layers

struct Time4 {
    mix: [Vec<f32>; 3], // k, v, r
    /// `-exp(time_decay)`
    w: Vec<f32>,
    /// `time_first`
    u: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wr: Vec<f32>,
    wo: Vec<f32>,
}
struct Time5 {
    mix: [Vec<f32>; 4], // k, v, r, g
    /// `exp(-exp(time_decay))`
    w: Vec<f32>,
    /// `time_faaaa`
    u: Vec<f32>,
    wr: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wg: Vec<f32>,
    wo: Vec<f32>,
    ln_x_w: Vec<f32>,
    ln_x_b: Vec<f32>,
}
enum Time {
    V4(Time4),
    V5(Time5),
}
struct Ffn {
    mix_k: Vec<f32>,
    mix_r: Vec<f32>,
    wk: Vec<f32>,
    wr: Vec<f32>,
    wv: Vec<f32>,
}
struct Block {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    time: Time,
    ffn: Ffn,
}

#[derive(Clone, Debug, PartialEq)]
struct LayerState {
    shift_att: Vec<f32>,
    /// RWKV-4: `aa`, `bb`, `pp` (`3 · hidden`); RWKV-5: `heads · head_size²`.
    wkv: Vec<f32>,
    shift_ffn: Vec<f32>,
}

/// Per-conversation state of a [`Rwkv45Model`]; its size does not depend on the number of tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv45State {
    version: RwkvVersion,
    layers: Vec<LayerState>,
    pub pos: usize,
}
impl Rwkv45State {
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| 4 * (l.shift_att.len() + l.wkv.len() + l.shift_ffn.len()))
            .sum()
    }
}

impl Time {
    fn matrices(&self, d: usize) -> Vec<(&[f32], usize)> {
        match self {
            Time::V4(t) => [&t.wk, &t.wv, &t.wr, &t.wo]
                .iter()
                .map(|w| (&w[..], d))
                .collect(),
            Time::V5(t) => [&t.wr, &t.wk, &t.wv, &t.wg, &t.wo]
                .iter()
                .map(|w| (&w[..], d))
                .collect(),
        }
    }

    /// Time mix of `n` consecutive (already layer-normed) tokens `x`.
    fn forward(&self, cfg: &Rwkv45Config, st: &mut LayerState, x: &[f32], n: usize) -> Vec<f32> {
        let d = cfg.hidden;
        let prev = st.shift_att.clone();
        let out = match self {
            Time::V4(t) => {
                let xk = lerp_rows(x, &prev, &t.mix[0]);
                let xv = lerp_rows(x, &prev, &t.mix[1]);
                let xr = lerp_rows(x, &prev, &t.mix[2]);
                let k = product(&t.wk, d, &xk, n);
                let v = product(&t.wv, d, &xv, n);
                let r = product(&t.wr, d, &xr, n);
                let (aa, rest) = st.wkv.split_at_mut(d);
                let (bb, pp) = rest.split_at_mut(d);
                let mut y = vec![0.0; n * d];
                for ti in 0..n {
                    for c in 0..d {
                        let j = ti * d + c;
                        let wkv = wkv4_channel(
                            (&mut aa[c], &mut bb[c], &mut pp[c]),
                            t.w[c],
                            t.u[c],
                            k[j],
                            v[j],
                        );
                        y[j] = sigmoid(r[j]) * wkv;
                    }
                }
                product(&t.wo, d, &y, n)
            }
            Time::V5(t) => {
                let hs = cfg.head_size;
                let xk = lerp_rows(x, &prev, &t.mix[0]);
                let xv = lerp_rows(x, &prev, &t.mix[1]);
                let xr = lerp_rows(x, &prev, &t.mix[2]);
                let xg = lerp_rows(x, &prev, &t.mix[3]);
                let k = product(&t.wk, d, &xk, n);
                let v = product(&t.wv, d, &xv, n);
                let r = product(&t.wr, d, &xr, n);
                let mut g = product(&t.wg, d, &xg, n);
                g.iter_mut().for_each(|g| *g = silu(*g));
                let mut y = vec![0.0; n * d];
                for ti in 0..n {
                    let at = ti * d;
                    for (h, s) in st.wkv.chunks_exact_mut(hs * hs).enumerate() {
                        let (a, b) = (at + h * hs, at + (h + 1) * hs);
                        let (u, w) = (&t.u[h * hs..(h + 1) * hs], &t.w[h * hs..(h + 1) * hs]);
                        wkv5_head(s, &r[a..b], &k[a..b], &v[a..b], u, w, &mut y[a..b]);
                    }
                    let row = &mut y[at..at + d];
                    group_norm(row, &t.ln_x_w, &t.ln_x_b, hs, cfg.gn_eps);
                    row.iter_mut()
                        .zip(&g[at..at + d])
                        .for_each(|(y, g)| *y *= g);
                }
                product(&t.wo, d, &y, n)
            }
        };
        st.shift_att.copy_from_slice(&x[(n - 1) * d..]);
        out
    }
}

impl Ffn {
    fn forward(&self, cfg: &Rwkv45Config, st: &mut LayerState, x: &[f32], n: usize) -> Vec<f32> {
        let d = cfg.hidden;
        let prev = st.shift_ffn.clone();
        let xk = lerp_rows(x, &prev, &self.mix_k);
        let xr = lerp_rows(x, &prev, &self.mix_r);
        let mut k = product(&self.wk, d, &xk, n);
        k.iter_mut().for_each(|v| *v = v.max(0.0) * v.max(0.0));
        let mut out = product(&self.wv, cfg.ffn, &k, n);
        let r = product(&self.wr, d, &xr, n);
        out.iter_mut().zip(&r).for_each(|(o, r)| *o *= sigmoid(*r));
        st.shift_ffn.copy_from_slice(&x[(n - 1) * d..]);
        out
    }
}

impl Block {
    /// A whole block for `n` tokens (`xs` is the residual stream, updated in place).
    fn forward(&self, cfg: &Rwkv45Config, st: &mut LayerState, xs: &mut [f32], n: usize) {
        let d = cfg.hidden;
        let mut normed = vec![0.0; n * d];
        for (x, o) in xs.chunks_exact(d).zip(normed.chunks_exact_mut(d)) {
            layer_norm(x, &self.ln1_w, &self.ln1_b, cfg.ln_eps, o);
        }
        let a = self.time.forward(cfg, st, &normed, n);
        xs.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
        for (x, o) in xs.chunks_exact(d).zip(normed.chunks_exact_mut(d)) {
            layer_norm(x, &self.ln2_w, &self.ln2_b, cfg.ln_eps, o);
        }
        let f = self.ffn.forward(cfg, st, &normed, n);
        xs.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
    }
}

// ----------------------------------------------------------------------------------------- model

pub struct Rwkv45Model {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    cfg: Rwkv45Config,
    vocab: usize,
    embed: Vec<f32>,
    /// `ln0` (HF `pre_ln`), applied to the embeddings.
    pre_ln: Option<(Vec<f32>, Vec<f32>)>,
    blocks: Vec<Block>,
    ln_out: (Vec<f32>, Vec<f32>),
    /// `None` = tied to the embedding table.
    head: Option<Vec<f32>>,
}

fn detect_naming(src: &dyn TensorSource) -> Option<SsmNaming> {
    if src.has("emb.weight") {
        Some(SsmNaming::Native)
    } else if src.has("rwkv.embeddings.weight") {
        Some(SsmNaming::Hf)
    } else if src.has("token_embd.weight") {
        Some(SsmNaming::Gguf)
    } else {
        None
    }
}

/// The first of `leaves` (under `prefix`) the source has, read and checked for `len` values.
fn take(
    src: &dyn TensorSource,
    prefix: &str,
    leaves: &[&str],
    len: usize,
) -> Result<Vec<f32>, FamilyError> {
    let name = leaves
        .iter()
        .map(|l| format!("{prefix}{l}"))
        .find(|n| src.has(n))
        .ok_or_else(|| {
            FamilyError::Load(format!("the model has no tensor `{prefix}{}`", leaves[0]))
        })?;
    let v = src.read(&name)?;
    if v.len() != len {
        return load_err(format!("{name}: {} values, expected {len}", v.len()));
    }
    Ok(v)
}

impl Rwkv45Model {
    /// Load the model described by `cfg` from `src`.
    pub fn load(
        cfg: Rwkv45Config,
        src: &dyn TensorSource,
        naming: SsmNaming,
    ) -> Result<Self, FamilyError> {
        cfg.validate()?;
        let (d, f) = (cfg.hidden, cfg.ffn);
        let (emb, pre, out_ln, att_dir, ffn_dir) = match naming {
            SsmNaming::Native => ("emb.weight", "blocks.0.ln0.", "ln_out.", "att.", "ffn."),
            SsmNaming::Hf => (
                "rwkv.embeddings.weight",
                "rwkv.blocks.0.pre_ln.",
                "rwkv.ln_out.",
                "attention.",
                "feed_forward.",
            ),
            SsmNaming::Gguf => {
                return Err(FamilyError::Unsupported(
                    "RWKV-4/5 in GGUF files (llama.cpp has no such architecture; use the original or Hugging Face checkpoint)"
                        .into(),
                ));
            }
        };
        let embed = src
            .read(emb)
            .map_err(|_| FamilyError::Load(format!("the model has no tensor `{emb}`")))?;
        if embed.is_empty() || !embed.len().is_multiple_of(d) {
            return load_err(format!(
                "{emb}: {} values is not a whole number of {d}-wide rows",
                embed.len()
            ));
        }
        let vocab = embed.len() / d;
        if cfg.vocab > vocab {
            return load_err(format!(
                "the configuration has a vocabulary of {} but the embedding table has only {vocab} rows",
                cfg.vocab
            ));
        }
        let head = if src.has("head.weight") {
            Some(take(src, "", &["head.weight"], vocab * d)?)
        } else {
            None
        };
        let pre_ln = if src.has(&format!("{pre}weight")) || src.has(&format!("{pre}bias")) {
            Some((
                take(src, pre, &["weight"], d)?,
                take(src, pre, &["bias"], d)?,
            ))
        } else {
            None
        };
        let ln_out = (
            take(src, out_ln, &["weight"], d)?,
            take(src, out_ln, &["bias"], d)?,
        );
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let base = match naming {
                SsmNaming::Hf => format!("rwkv.blocks.{i}."),
                _ => format!("blocks.{i}."),
            };
            let (att, ffn_p) = (format!("{base}{att_dir}"), format!("{base}{ffn_dir}"));
            let t = |p: &str, l: &[&str], n: usize| take(src, p, l, n);
            let time = match cfg.version {
                RwkvVersion::V4 => {
                    let mut w = t(&att, &["time_decay"], d)?;
                    w.iter_mut().for_each(|v| *v = -exp(*v));
                    Time::V4(Time4 {
                        mix: [
                            t(&att, &["time_mix_k", "time_mix_key"], d)?,
                            t(&att, &["time_mix_v", "time_mix_value"], d)?,
                            t(&att, &["time_mix_r", "time_mix_receptance"], d)?,
                        ],
                        w,
                        u: t(&att, &["time_first", "time_faaaa"], d)?,
                        wk: t(&att, &["key.weight"], d * d)?,
                        wv: t(&att, &["value.weight"], d * d)?,
                        wr: t(&att, &["receptance.weight"], d * d)?,
                        wo: t(&att, &["output.weight"], d * d)?,
                    })
                }
                RwkvVersion::V5 => {
                    let mut w = t(&att, &["time_decay"], d)?;
                    w.iter_mut().for_each(|v| *v = exp(-exp(*v)));
                    Time::V5(Time5 {
                        mix: [
                            t(&att, &["time_mix_k", "time_mix_key"], d)?,
                            t(&att, &["time_mix_v", "time_mix_value"], d)?,
                            t(&att, &["time_mix_r", "time_mix_receptance"], d)?,
                            t(&att, &["time_mix_g", "time_mix_gate"], d)?,
                        ],
                        w,
                        u: t(&att, &["time_faaaa", "time_first"], d)?,
                        wr: t(&att, &["receptance.weight"], d * d)?,
                        wk: t(&att, &["key.weight"], d * d)?,
                        wv: t(&att, &["value.weight"], d * d)?,
                        wg: t(&att, &["gate.weight"], d * d)?,
                        wo: t(&att, &["output.weight"], d * d)?,
                        ln_x_w: t(&att, &["ln_x.weight"], d)?,
                        ln_x_b: t(&att, &["ln_x.bias"], d)?,
                    })
                }
            };
            blocks.push(Block {
                ln1_w: t(&base, &["ln1.weight"], d)?,
                ln1_b: t(&base, &["ln1.bias"], d)?,
                ln2_w: t(&base, &["ln2.weight"], d)?,
                ln2_b: t(&base, &["ln2.bias"], d)?,
                time,
                ffn: Ffn {
                    mix_k: t(&ffn_p, &["time_mix_k", "time_mix_key"], d)?,
                    mix_r: t(&ffn_p, &["time_mix_r", "time_mix_receptance"], d)?,
                    wk: t(&ffn_p, &["key.weight"], f * d)?,
                    wr: t(&ffn_p, &["receptance.weight"], d * d)?,
                    wv: t(&ffn_p, &["value.weight"], d * f)?,
                },
            });
        }
        Ok(Rwkv45Model {
            reg: Default::default(),
            cfg,
            vocab,
            embed,
            pre_ln,
            blocks,
            ln_out,
            head,
        })
    }

    /// Detect the naming and (without a description) the configuration, then load. `config_json`
    /// is the Hugging Face `config.json`, if there is one; native checkpoints can do without.
    pub fn load_auto(
        src: &dyn TensorSource,
        config_json: Option<&str>,
    ) -> Result<Self, FamilyError> {
        let naming = detect_naming(src)
            .ok_or_else(|| FamilyError::Load("no RWKV embedding tensor was found".into()))?;
        let cfg = match config_json {
            Some(j) => Rwkv45Config::from_hf_config(j)?,
            None if naming == SsmNaming::Native => Rwkv45Config::infer_native(src)?,
            None => return cfg_err("a Hugging Face RWKV checkpoint needs its config.json"),
        };
        Rwkv45Model::load(cfg, src, naming)
    }

    /// Put the big matrices on `be`; never fails, the CPU stays the fall-back.
    pub fn attach_backend(
        &mut self,
        be: Arc<dyn crate::backend::Backend>,
    ) -> crate::accel::AttachReport {
        self.reg = Default::default();
        let d = self.cfg.hidden;
        let mut mats: Vec<(&[f32], usize)> = vec![(self.head.as_deref().unwrap_or(&self.embed), d)];
        for b in &self.blocks {
            mats.extend(b.time.matrices(d));
            let f = &b.ffn;
            mats.extend([(&f.wk[..], d), (&f.wv[..], self.cfg.ffn), (&f.wr[..], d)]);
        }
        let (reg, rep) = crate::slicegpu::register(be, &mats);
        self.reg = reg;
        rep
    }

    /// Why the accelerator was switched off while running, if it was.
    pub fn accel_failure(&self) -> Option<String> {
        crate::slicegpu::failure()
    }

    pub fn config(&self) -> &Rwkv45Config {
        &self.cfg
    }
    pub fn version(&self) -> RwkvVersion {
        self.cfg.version
    }
    pub fn hidden(&self) -> usize {
        self.cfg.hidden
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn new_state(&self) -> Rwkv45State {
        let (d, hs) = (self.cfg.hidden, self.cfg.head_size);
        let layers = (0..self.cfg.layers)
            .map(|_| LayerState {
                shift_att: vec![0.0; d],
                wkv: match self.cfg.version {
                    RwkvVersion::V4 => {
                        let mut v = vec![0.0; 3 * d];
                        v[2 * d..].fill(NEG_BIG);
                        v
                    }
                    RwkvVersion::V5 => vec![0.0; self.cfg.n_heads() * hs * hs],
                },
                shift_ffn: vec![0.0; d],
            })
            .collect();
        Rwkv45State {
            version: self.cfg.version,
            layers,
            pos: 0,
        }
    }

    pub fn forward(&self, st: &mut Rwkv45State, token: usize) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(st, &[token])
    }

    /// Process `tokens` (continuing from `st`) and return the logits of the last one. Equal, within
    /// rounding, to calling [`Rwkv45Model::forward`] for each token.
    pub fn forward_batch(
        &self,
        st: &mut Rwkv45State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.vocab) {
            return Err(ModelError::Token(t));
        }
        let d = self.cfg.hidden;
        let want = self.new_state();
        let fits = st.version == want.version
            && st.layers.len() == want.layers.len()
            && st.layers.iter().zip(&want.layers).all(|(a, b)| {
                a.shift_att.len() == d && a.shift_ffn.len() == d && a.wkv.len() == b.wkv.len()
            });
        if !fits {
            return Err(ModelError::Shape(
                "the state belongs to a different model".into(),
            ));
        }
        let mut last = vec![0.0; d];
        for chunk in tokens.chunks(CHUNK) {
            let n = chunk.len();
            let mut xs = Vec::with_capacity(n * d);
            for &tok in chunk {
                xs.extend_from_slice(&self.embed[tok * d..(tok + 1) * d]);
            }
            if let Some((w, b)) = &self.pre_ln {
                let mut tmp = vec![0.0; d];
                for x in xs.chunks_exact_mut(d) {
                    layer_norm(x, w, b, self.cfg.ln_eps, &mut tmp);
                    x.copy_from_slice(&tmp);
                }
            }
            for (blk, ls) in self.blocks.iter().zip(st.layers.iter_mut()) {
                blk.forward(&self.cfg, ls, &mut xs, n);
            }
            last.copy_from_slice(&xs[(n - 1) * d..]);
        }
        st.pos += tokens.len();
        let mut nx = vec![0.0; d];
        layer_norm(
            &last,
            &self.ln_out.0,
            &self.ln_out.1,
            self.cfg.ln_eps,
            &mut nx,
        );
        let mut logits = vec![0.0; self.vocab];
        matvec(
            self.head.as_deref().unwrap_or(&self.embed),
            d,
            &nx,
            &mut logits,
        );
        Ok(logits)
    }
}

impl LanguageModel for Rwkv45Model {
    type State = Rwkv45State;
    fn new_state(&self) -> Rwkv45State {
        Rwkv45Model::new_state(self)
    }
    fn forward_batch(
        &self,
        st: &mut Rwkv45State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        Rwkv45Model::forward_batch(self, st, tokens)
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn context(&self) -> usize {
        self.cfg.context
    }
    fn position(&self, st: &Rwkv45State) -> usize {
        st.pos
    }
}

// ------------------------------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::LoadError;
    use std::collections::HashMap;

    struct MapSource(HashMap<String, Vec<f32>>);
    impl TensorSource for MapSource {
        fn read(&self, name: &str) -> Result<Vec<f32>, LoadError> {
            self.0
                .get(name)
                .cloned()
                .ok_or_else(|| LoadError::Missing(name.into()))
        }
        fn has(&self, name: &str) -> bool {
            self.0.contains_key(name)
        }
    }

    fn rnd(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((*s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    const V4_CFG: &str = r#"{"model_type":"rwkv","hidden_size":16,"num_hidden_layers":2,"vocab_size":20,"intermediate_size":32,"context_length":128}"#;
    const V5_CFG: &str = r#"{"model_type":"rwkv5","hidden_size":16,"head_size":8,"num_hidden_layers":2,"vocab_size":20,"intermediate_size":32}"#;
    const TOKS: [usize; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];

    /// A checkpoint under the native (BlinkDL) names.
    fn synth(cfg: &Rwkv45Config, seed: u64) -> HashMap<String, Vec<f32>> {
        let (d, f, v) = (cfg.hidden, cfg.ffn, 20);
        let mut s = seed;
        let mut m: HashMap<String, Vec<f32>> = HashMap::new();
        let mut put = |n: &str, x: Vec<f32>| {
            m.insert(n.to_string(), x);
        };
        let norm = |s: &mut u64, n: usize| -> Vec<f32> {
            rnd(s, n, 0.4).into_iter().map(|x| 1.0 + x).collect()
        };
        let mix = |s: &mut u64, n: usize| -> Vec<f32> {
            rnd(s, n, 1.0).into_iter().map(|x| x + 0.5).collect()
        };
        put("emb.weight", rnd(&mut s, v * d, 1.0));
        put("head.weight", rnd(&mut s, v * d, 1.0));
        put("ln_out.weight", norm(&mut s, d));
        put("ln_out.bias", rnd(&mut s, d, 0.2));
        put("blocks.0.ln0.weight", norm(&mut s, d));
        put("blocks.0.ln0.bias", rnd(&mut s, d, 0.2));
        for i in 0..cfg.layers {
            let b = format!("blocks.{i}.");
            for ln in ["ln1", "ln2"] {
                put(&format!("{b}{ln}.weight"), norm(&mut s, d));
                put(&format!("{b}{ln}.bias"), rnd(&mut s, d, 0.2));
            }
            put(&format!("{b}att.time_decay"), rnd(&mut s, d, 3.0));
            for k in ["k", "v", "r"] {
                put(&format!("{b}att.time_mix_{k}"), mix(&mut s, d));
            }
            for w in ["key", "value", "receptance", "output"] {
                put(&format!("{b}att.{w}.weight"), rnd(&mut s, d * d, 0.8));
            }
            match cfg.version {
                RwkvVersion::V4 => put(&format!("{b}att.time_first"), rnd(&mut s, d, 1.0)),
                RwkvVersion::V5 => {
                    put(&format!("{b}att.time_faaaa"), rnd(&mut s, d, 1.0));
                    put(&format!("{b}att.time_mix_g"), mix(&mut s, d));
                    put(&format!("{b}att.gate.weight"), rnd(&mut s, d * d, 0.8));
                    put(&format!("{b}att.ln_x.weight"), norm(&mut s, d));
                    put(&format!("{b}att.ln_x.bias"), rnd(&mut s, d, 0.2));
                }
            }
            put(&format!("{b}ffn.time_mix_k"), mix(&mut s, d));
            put(&format!("{b}ffn.time_mix_r"), mix(&mut s, d));
            put(&format!("{b}ffn.key.weight"), rnd(&mut s, f * d, 0.8));
            put(
                &format!("{b}ffn.receptance.weight"),
                rnd(&mut s, d * d, 0.8),
            );
            put(&format!("{b}ffn.value.weight"), rnd(&mut s, d * f, 0.8));
        }
        m
    }
    /// The same tensors under the Hugging Face `rwkv` names.
    fn to_hf(m: &HashMap<String, Vec<f32>>) -> HashMap<String, Vec<f32>> {
        m.iter()
            .map(|(n, v)| {
                let mut n = n.clone();
                if n == "emb.weight" {
                    n = "rwkv.embeddings.weight".into();
                } else if n.starts_with("ln_out") {
                    n = format!("rwkv.{n}");
                } else if n != "head.weight" {
                    n = format!("rwkv.{n}")
                        .replace(".att.", ".attention.")
                        .replace(".ffn.", ".feed_forward.")
                        .replace(".ln0.", ".pre_ln.")
                        .replace("time_mix_k", "time_mix_key")
                        .replace("time_mix_v", "time_mix_value")
                        .replace("time_mix_r", "time_mix_receptance")
                        .replace("time_mix_g", "time_mix_gate");
                }
                (n, v.clone())
            })
            .collect()
    }
    fn cfg_of(json: &str) -> Rwkv45Config {
        Rwkv45Config::from_hf_config(json).unwrap()
    }
    fn model(json: &str, seed: u64) -> Rwkv45Model {
        let cfg = cfg_of(json);
        Rwkv45Model::load(
            cfg.clone(),
            &MapSource(synth(&cfg, seed)),
            SsmNaming::Native,
        )
        .unwrap()
    }
    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }

    // ---------------------------------------------------- independent f64 reference of the model
    fn ln64(x: &[f64], w: &[f32], b: &[f32], eps: f32) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        x.iter()
            .enumerate()
            .map(|(i, v)| {
                (v - mean) / (var + f64::from(eps)).sqrt() * f64::from(w[i]) + f64::from(b[i])
            })
            .collect()
    }
    fn mv64(w: &[f32], cols: usize, x: &[f64]) -> Vec<f64> {
        w.chunks(cols)
            .map(|r| r.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum())
            .collect()
    }
    fn lerp64(x: &[f64], prev: &[f64], m: &[f32]) -> Vec<f64> {
        (0..x.len())
            .map(|i| x[i] * f64::from(m[i]) + prev[i] * (1.0 - f64::from(m[i])))
            .collect()
    }
    fn sig64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Whole model in f64, written from the formulas (explicit sum over the history, no state).
    fn naive(cfg: &Rwkv45Config, m: &HashMap<String, Vec<f32>>, toks: &[usize]) -> Vec<f32> {
        let (d, f, hs) = (cfg.hidden, cfg.ffn, cfg.head_size);
        let g = |n: &str| &m[n][..];
        let t = toks.len();
        let mut xs: Vec<Vec<f64>> = toks
            .iter()
            .map(|&k| {
                let row: Vec<f64> = g("emb.weight")[k * d..(k + 1) * d]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                ln64(
                    &row,
                    g("blocks.0.ln0.weight"),
                    g("blocks.0.ln0.bias"),
                    cfg.ln_eps,
                )
            })
            .collect();
        let zero = vec![0.0f64; d];
        for l in 0..cfg.layers {
            let b = format!("blocks.{l}.");
            let n1: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| {
                    ln64(
                        x,
                        g(&format!("{b}ln1.weight")),
                        g(&format!("{b}ln1.bias")),
                        cfg.ln_eps,
                    )
                })
                .collect();
            let a = |n: &str| g(&format!("{b}att.{n}"));
            let mut out = vec![];
            let (mut ks, mut vs): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]);
            for i in 0..t {
                let prev = if i == 0 { &zero } else { &n1[i - 1] };
                let xk = lerp64(&n1[i], prev, a("time_mix_k"));
                let xv = lerp64(&n1[i], prev, a("time_mix_v"));
                let xr = lerp64(&n1[i], prev, a("time_mix_r"));
                ks.push(mv64(a("key.weight"), d, &xk));
                vs.push(mv64(a("value.weight"), d, &xv));
                let r = mv64(a("receptance.weight"), d, &xr);
                let td = a("time_decay");
                let mut y = vec![0.0f64; d];
                match cfg.version {
                    RwkvVersion::V4 => {
                        let u = a("time_first");
                        for c in 0..d {
                            let w = -f64::from(td[c]).exp();
                            let mut num = (f64::from(u[c]) + ks[i][c]).exp() * vs[i][c];
                            let mut den = (f64::from(u[c]) + ks[i][c]).exp();
                            for s in 0..i {
                                let e = (w * (i - 1 - s) as f64 + ks[s][c]).exp();
                                num += e * vs[s][c];
                                den += e;
                            }
                            y[c] = sig64(r[c]) * num / den;
                        }
                    }
                    RwkvVersion::V5 => {
                        let u = a("time_faaaa");
                        let xg = lerp64(&n1[i], prev, a("time_mix_g"));
                        let gate: Vec<f64> = mv64(a("gate.weight"), d, &xg)
                            .iter()
                            .map(|x| x * sig64(*x))
                            .collect();
                        for h in 0..d / hs {
                            for j in 0..hs {
                                let mut acc = 0.0;
                                for ii in 0..hs {
                                    let c = h * hs + ii;
                                    let w = (-f64::from(td[c]).exp()).exp();
                                    let mut sum = f64::from(u[c]) * ks[i][c] * vs[i][h * hs + j];
                                    for s in 0..i {
                                        sum += w.powi((i - 1 - s) as i32)
                                            * ks[s][c]
                                            * vs[s][h * hs + j];
                                    }
                                    acc += r[c] * sum;
                                }
                                y[h * hs + j] = acc;
                            }
                            let hy = &mut y[h * hs..(h + 1) * hs];
                            let mean = hy.iter().sum::<f64>() / hs as f64;
                            let var =
                                hy.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / hs as f64;
                            for (j, v) in hy.iter_mut().enumerate() {
                                let c = h * hs + j;
                                *v = (*v - mean) / (var + f64::from(cfg.gn_eps)).sqrt()
                                    * f64::from(a("ln_x.weight")[c])
                                    + f64::from(a("ln_x.bias")[c]);
                            }
                        }
                        y.iter_mut().zip(&gate).for_each(|(y, g)| *y *= g);
                    }
                }
                out.push(mv64(a("output.weight"), d, &y));
            }
            for (x, o) in xs.iter_mut().zip(&out) {
                x.iter_mut().zip(o).for_each(|(x, o)| *x += o);
            }
            let n2: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| {
                    ln64(
                        x,
                        g(&format!("{b}ln2.weight")),
                        g(&format!("{b}ln2.bias")),
                        cfg.ln_eps,
                    )
                })
                .collect();
            let ff = |n: &str| g(&format!("{b}ffn.{n}"));
            for i in 0..t {
                let prev = if i == 0 { &zero } else { &n2[i - 1] };
                let xk = lerp64(&n2[i], prev, ff("time_mix_k"));
                let xr = lerp64(&n2[i], prev, ff("time_mix_r"));
                let k: Vec<f64> = mv64(ff("key.weight"), d, &xk)
                    .iter()
                    .map(|v| v.max(0.0).powi(2))
                    .collect();
                let kv = mv64(ff("value.weight"), f, &k);
                let r = mv64(ff("receptance.weight"), d, &xr);
                for c in 0..d {
                    xs[i][c] += sig64(r[c]) * kv[c];
                }
            }
        }
        let last = ln64(&xs[t - 1], g("ln_out.weight"), g("ln_out.bias"), cfg.ln_eps);
        mv64(g("head.weight"), d, &last)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }

    #[test]
    fn both_versions_match_the_independent_history_reference() {
        for (json, seed) in [(V4_CFG, 1), (V5_CFG, 2), (V5_CFG, 3)] {
            let cfg = cfg_of(json);
            let w = synth(&cfg, seed);
            let m =
                Rwkv45Model::load(cfg.clone(), &MapSource(w.clone()), SsmNaming::Native).unwrap();
            for n in [1, 4, TOKS.len()] {
                let got = m.forward_batch(&mut m.new_state(), &TOKS[..n]).unwrap();
                let want = naive(&cfg, &w, &TOKS[..n]);
                assert!(
                    close(&got, &want, 2e-3),
                    "{:?} n={n}: {got:?} vs {want:?}",
                    cfg.version
                );
            }
        }
    }

    #[test]
    fn output_is_finite_deterministic_and_depends_on_the_history() {
        for json in [V4_CFG, V5_CFG] {
            let m = model(json, 7);
            let a = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            let b = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert_eq!(a, b);
            assert!(a.len() == 20 && a.iter().all(|v| v.is_finite()));
            let mut other = TOKS;
            other[0] = 8;
            assert_ne!(a, m.forward_batch(&mut m.new_state(), &other).unwrap());
            // the head is the same model run on its last token alone: different, so history matters
            assert_ne!(a, m.forward_batch(&mut m.new_state(), &TOKS[8..]).unwrap());
        }
    }

    #[test]
    fn batch_equals_token_by_token_and_splits_anywhere() {
        for json in [V4_CFG, V5_CFG] {
            let m = model(json, 11);
            let long: Vec<usize> = (0..150).map(|i| (i * 7 + 3) % 20).collect(); // crosses CHUNK twice
            let whole = m.forward_batch(&mut m.new_state(), &long).unwrap();
            let mut st = m.new_state();
            let mut last = vec![];
            for &t in &long {
                last = m.forward(&mut st, t).unwrap();
            }
            assert!(close(&whole, &last, 1e-3), "{json}");
            for cut in [1, 5, 64, 100] {
                let mut s2 = m.new_state();
                m.forward_batch(&mut s2, &long[..cut]).unwrap();
                let tail = m.forward_batch(&mut s2, &long[cut..]).unwrap();
                assert!(close(&tail, &whole, 1e-3));
                assert_eq!(s2.pos, 150);
            }
        }
    }

    #[test]
    fn native_and_huggingface_names_give_the_same_model() {
        for json in [V4_CFG, V5_CFG] {
            let cfg = cfg_of(json);
            let w = synth(&cfg, 5);
            let hf = to_hf(&w);
            assert!(hf.contains_key("rwkv.blocks.1.attention.key.weight"));
            assert!(hf.contains_key("rwkv.blocks.1.feed_forward.value.weight"));
            assert!(hf.contains_key("rwkv.blocks.0.pre_ln.weight"));
            assert!(hf.contains_key("rwkv.embeddings.weight") && hf.contains_key("head.weight"));
            let a =
                Rwkv45Model::load(cfg.clone(), &MapSource(w.clone()), SsmNaming::Native).unwrap();
            let b = Rwkv45Model::load(cfg.clone(), &MapSource(hf.clone()), SsmNaming::Hf).unwrap();
            assert_eq!(
                a.forward_batch(&mut a.new_state(), &TOKS).unwrap(),
                b.forward_batch(&mut b.new_state(), &TOKS).unwrap()
            );
            // load_auto detects the naming and takes the description from config.json (or the shapes)
            let c = Rwkv45Model::load_auto(&MapSource(hf), Some(json)).unwrap();
            assert_eq!(
                c.forward_batch(&mut c.new_state(), &TOKS).unwrap(),
                a.forward_batch(&mut a.new_state(), &TOKS).unwrap()
            );
            assert!(Rwkv45Model::load_auto(&MapSource(to_hf(&w)), None).is_err());
            // the wrong naming is an error, and so is GGUF
            assert!(Rwkv45Model::load(cfg.clone(), &MapSource(w.clone()), SsmNaming::Hf).is_err());
            assert!(matches!(
                Rwkv45Model::load(cfg, &MapSource(w), SsmNaming::Gguf),
                Err(FamilyError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn a_missing_head_is_tied_to_the_embedding_table() {
        let cfg = cfg_of(V4_CFG);
        let mut w = synth(&cfg, 4);
        let emb = w["emb.weight"].clone();
        w.insert("head.weight".into(), emb);
        let with =
            Rwkv45Model::load(cfg.clone(), &MapSource(w.clone()), SsmNaming::Native).unwrap();
        w.remove("head.weight");
        let tied = Rwkv45Model::load(cfg, &MapSource(w), SsmNaming::Native).unwrap();
        assert_eq!(
            with.forward_batch(&mut with.new_state(), &TOKS).unwrap(),
            tied.forward_batch(&mut tied.new_state(), &TOKS).unwrap()
        );
    }

    // ------------------------------------------------------------------ the recurrences alone
    #[test]
    fn wkv4_stable_recurrence_equals_the_naive_sum_for_one_channel() {
        let (td, u) = (0.3f32, -0.4f32);
        let w = -td.exp();
        let ks = [0.5f32, -1.2, 2.0, 0.1, -0.7, 3.0, 1.5];
        let vs = [1.0f32, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0];
        let (mut aa, mut bb, mut pp) = (0.0f32, 0.0f32, NEG_BIG);
        for t in 0..ks.len() {
            let got = wkv4_channel((&mut aa, &mut bb, &mut pp), w, u, ks[t], vs[t]);
            let mut num = f64::from(u + ks[t]).exp() * f64::from(vs[t]);
            let mut den = f64::from(u + ks[t]).exp();
            for s in 0..t {
                let e = (f64::from(w) * (t - 1 - s) as f64 + f64::from(ks[s])).exp();
                num += e * f64::from(vs[s]);
                den += e;
            }
            assert!((f64::from(got) - num / den).abs() < 1e-5, "t={t}");
        }
        // the first token sees only itself: wkv = v
        let (mut a, mut b, mut p) = (0.0, 0.0, NEG_BIG);
        assert_eq!(
            wkv4_channel((&mut a, &mut b, &mut p), w, u, 9.0, 1.25),
            1.25
        );
    }

    #[test]
    fn wkv4_does_not_overflow_where_the_naive_form_does() {
        // e^{200} overflows f32 (and e^{600} f64's neighbourhood of 1e260 is fine only in f64)
        let (mut aa, mut bb, mut pp) = (0.0f32, 0.0f32, NEG_BIG);
        let ks = [200.0f32, -300.0, 250.0, 600.0, -600.0, 90.0];
        let vs = [1.0f32, 2.0, -3.0, 4.0, 5.0, -6.0];
        for t in 0..ks.len() {
            let got = wkv4_channel((&mut aa, &mut bb, &mut pp), -0.5, 150.0, ks[t], vs[t]);
            assert!(got.is_finite(), "t={t}");
            let (u, w) = (150.0f64, -0.5f64);
            let lse = |terms: &[(f64, f64)]| {
                // log-domain reference: Σ e^{x}·v / Σ e^{x}
                let m = terms.iter().map(|x| x.0).fold(f64::MIN, f64::max);
                let num: f64 = terms.iter().map(|x| (x.0 - m).exp() * x.1).sum();
                let den: f64 = terms.iter().map(|x| (x.0 - m).exp()).sum();
                num / den
            };
            let mut terms = vec![(u + f64::from(ks[t]), f64::from(vs[t]))];
            for s in 0..t {
                terms.push((w * (t - 1 - s) as f64 + f64::from(ks[s]), f64::from(vs[s])));
            }
            let want = lse(&terms);
            assert!(
                (f64::from(got) - want).abs() < 1e-3 * (1.0 + want.abs()),
                "t={t}: {got} vs {want}"
            );
        }
        assert!(aa.is_finite() && bb.is_finite() && pp.is_finite() && bb > 0.0);
    }

    #[test]
    fn wkv5_head_equals_the_naive_history_sum() {
        let hs = 3;
        let mut s = 21u64;
        let u = rnd(&mut s, hs, 2.0);
        let w: Vec<f32> = rnd(&mut s, hs, 1.0).iter().map(|x| 0.5 + x * 0.8).collect();
        let steps = 6;
        let (r, k, v): (Vec<_>, Vec<_>, Vec<_>) = (
            rnd(&mut s, steps * hs, 2.0),
            rnd(&mut s, steps * hs, 2.0),
            rnd(&mut s, steps * hs, 2.0),
        );
        let mut st = vec![0.0f32; hs * hs];
        for t in 0..steps {
            let mut y = vec![0.0f32; hs];
            let a = t * hs..(t + 1) * hs;
            wkv5_head(&mut st, &r[a.clone()], &k[a.clone()], &v[a], &u, &w, &mut y);
            for j in 0..hs {
                let mut want = 0.0f64;
                for i in 0..hs {
                    let mut sum = f64::from(u[i] * k[t * hs + i] * v[t * hs + j]);
                    for q in 0..t {
                        sum += f64::from(w[i]).powi((t - 1 - q) as i32)
                            * f64::from(k[q * hs + i] * v[q * hs + j]);
                    }
                    want += f64::from(r[t * hs + i]) * sum;
                }
                assert!((f64::from(y[j]) - want).abs() < 1e-4, "t={t} j={j}");
            }
        }
    }

    #[test]
    fn group_norm_and_gate_of_rwkv5() {
        // group norm: each head normalised on its own, then scale and shift
        let mut y = [1.0f32, 3.0, 10.0, 14.0];
        group_norm(&mut y, &[2.0, 2.0, 1.0, 1.0], &[0.5, 0.5, 0.0, 0.0], 2, 0.0);
        assert!(close(&y, &[-1.5, 2.5, -1.0, 1.0], 1e-5), "{y:?}");
        // epsilon keeps a constant head finite (all zeros after the shift)
        let mut c = [4.0f32, 4.0];
        group_norm(&mut c, &[1.0, 1.0], &[0.0, 0.25], 2, 1e-5);
        assert_eq!(c, [0.0, 0.25]);
        // gate: a zero gate matrix gives silu(0) = 0, so the whole time mix is exactly zero
        let cfg = cfg_of(V5_CFG);
        let mut w = synth(&cfg, 6);
        w.get_mut("blocks.0.att.gate.weight").unwrap().fill(0.0);
        let m = Rwkv45Model::load(cfg.clone(), &MapSource(w), SsmNaming::Native).unwrap();
        let mut st = m.new_state();
        let x: Vec<f32> = (0..32).map(|i| (i as f32).sin()).collect();
        let Time::V5(t) = &m.blocks[0].time else {
            panic!()
        };
        let out = Time::V5(clone5(t)).forward(&cfg, &mut st.layers[0], &x, 2);
        assert!(out.iter().all(|v| *v == 0.0));
    }
    fn clone5(t: &Time5) -> Time5 {
        Time5 {
            mix: t.mix.clone(),
            w: t.w.clone(),
            u: t.u.clone(),
            wr: t.wr.clone(),
            wk: t.wk.clone(),
            wv: t.wv.clone(),
            wg: t.wg.clone(),
            wo: t.wo.clone(),
            ln_x_w: t.ln_x_w.clone(),
            ln_x_b: t.ln_x_b.clone(),
        }
    }

    #[test]
    fn long_runs_stay_finite_with_extreme_weights() {
        // large keys and strong bonus: the stable form must not overflow
        let cfg = cfg_of(V4_CFG);
        let mut w = synth(&cfg, 9);
        for l in 0..2 {
            for v in w
                .get_mut(&format!("blocks.{l}.att.key.weight"))
                .unwrap()
                .iter_mut()
            {
                *v *= 40.0;
            }
            for v in w
                .get_mut(&format!("blocks.{l}.att.time_first"))
                .unwrap()
                .iter_mut()
            {
                *v = 80.0;
            }
        }
        let m = Rwkv45Model::load(cfg, &MapSource(w), SsmNaming::Native).unwrap();
        let toks: Vec<usize> = (0..300).map(|i| (i * 13 + 1) % 20).collect();
        let l = m.forward_batch(&mut m.new_state(), &toks).unwrap();
        assert!(l.iter().all(|v| v.is_finite()));
    }

    // ------------------------------------------------------------------------ the accelerator
    #[test]
    fn the_accelerator_gives_the_cpu_answer_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        for json in [V4_CFG, V5_CFG] {
            let mut m = model(json, 3);
            let cpu = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            let cpu_steps: Vec<Vec<f32>> = {
                let mut st = m.new_state();
                TOKS.iter()
                    .map(|&t| m.forward(&mut st, t).unwrap())
                    .collect()
            };
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(
                rep.active && rep.matrices > 4 && rep.total >= rep.matrices,
                "{rep:?}"
            );
            assert!(m.accel_failure().is_none());
            let on = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert!(close(&on, &cpu, 2e-3));
            let mut st = m.new_state();
            for (&t, want) in TOKS.iter().zip(&cpu_steps) {
                assert!(close(&m.forward(&mut st, t).unwrap(), want, 2e-3));
            }
            // a device that dies after two products: the CPU finishes the job
            m.attach_backend(crate::slicegpu::testbe::flaky(2, 2));
            assert!(close(
                &m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
                &cpu,
                2e-3
            ));
            assert!(m.accel_failure().is_some());
            // a device with no memory takes nothing, and the model still runs
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, Some(0)));
            assert!(!rep.active, "{rep:?}");
            assert!(close(
                &m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
                &cpu,
                2e-3
            ));
            // reattaching to a working device recovers
            m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(m.accel_failure().is_none());
            assert!(close(
                &m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
                &cpu,
                2e-3
            ));
        }
    }

    // ----------------------------------------------------------------------- errors, configs
    #[test]
    fn bad_input_and_damaged_checkpoints_are_errors_not_panics() {
        for json in [V4_CFG, V5_CFG] {
            let m = model(json, 4);
            let mut st = m.new_state();
            assert_eq!(m.forward_batch(&mut st, &[]), Err(ModelError::NoTokens));
            assert_eq!(
                m.forward_batch(&mut st, &[1, 99]),
                Err(ModelError::Token(99))
            );
            assert_eq!(st.pos, 0);
            // a state from the other version, and from a model with other dimensions
            let other = model(if json == V4_CFG { V5_CFG } else { V4_CFG }, 4);
            assert!(m.forward(&mut other.new_state(), 1).is_err());
            let mut small = st.clone();
            small.layers.pop();
            assert!(m.forward(&mut small, 1).is_err());

            let cfg = cfg_of(json);
            let good = synth(&cfg, 4);
            for victim in good.keys() {
                let mut missing = good.clone();
                missing.remove(victim);
                let r = Rwkv45Model::load(cfg.clone(), &MapSource(missing), SsmNaming::Native);
                // only the head (tied) is optional; ln0 is a pair, one half alone is an error
                assert_eq!(r.is_ok(), victim == "head.weight", "missing {victim}");
                let mut short = good.clone();
                short.get_mut(victim).unwrap().pop();
                assert!(
                    Rwkv45Model::load(cfg.clone(), &MapSource(short), SsmNaming::Native).is_err(),
                    "truncated {victim}"
                );
            }
            let mut c2 = cfg.clone();
            c2.vocab = 999;
            assert!(Rwkv45Model::load(c2, &MapSource(good.clone()), SsmNaming::Native).is_err());
            // non-finite weights flow through as NaN, never a panic
            let mut nan = good.clone();
            nan.get_mut("blocks.0.att.key.weight").unwrap()[0] = f32::NAN;
            let mn = Rwkv45Model::load(cfg, &MapSource(nan), SsmNaming::Native).unwrap();
            let _ = mn.forward_batch(&mut mn.new_state(), &TOKS);
        }
    }

    #[test]
    fn hostile_and_foreign_descriptions_are_refused() {
        assert!(Rwkv45Config::from_hf_config("[1]").is_err());
        assert!(Rwkv45Config::from_hf_config("{").is_err());
        for bad in [
            r#"{"model_type":"rwkv6","hidden_size":16,"num_hidden_layers":2,"head_size":8}"#,
            r#"{"model_type":"rwkv7","hidden_size":16,"num_hidden_layers":2}"#,
            r#"{"model_type":"llama","hidden_size":16,"num_hidden_layers":2}"#,
            r#"{"hidden_size":16,"num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv","num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv","hidden_size":16}"#,
            r#"{"model_type":"rwkv","hidden_size":0,"num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv","hidden_size":16,"attention_hidden_size":32,"num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv5","hidden_size":100,"head_size":64,"num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv5","hidden_size":16,"head_size":0,"num_hidden_layers":2}"#,
            r#"{"model_type":"rwkv","hidden_size":16,"num_hidden_layers":99999}"#,
            r#"{"model_type":"rwkv","hidden_size":4194304,"num_hidden_layers":2,"vocab_size":16777216}"#,
            r#"{"model_type":"rwkv","hidden_size":16,"num_hidden_layers":2,"layer_norm_epsilon":-1}"#,
        ] {
            assert!(Rwkv45Config::from_hf_config(bad).is_err(), "{bad}");
        }
        let c = cfg_of(V4_CFG);
        assert_eq!(
            (c.version, c.hidden, c.ffn, c.layers, c.vocab, c.context),
            (RwkvVersion::V4, 16, 32, 2, 20, 128)
        );
        // a null intermediate_size means 4 × hidden (the HF default)
        let n = cfg_of(
            r#"{"model_type":"rwkv","hidden_size":16,"num_hidden_layers":1,"intermediate_size":null}"#,
        );
        assert_eq!(n.ffn, 64);
        let e = cfg_of(V5_CFG);
        assert_eq!(
            (e.version, e.head_size, e.n_heads()),
            (RwkvVersion::V5, 8, 2)
        );
        assert!((e.gn_eps - 64e-5).abs() < 1e-9);
        let d = cfg_of(
            r#"{"model_type":"rwkv-5","hidden_size":128,"num_hidden_layers":1,"head_size_divisor":4}"#,
        );
        assert_eq!((d.head_size, d.n_heads()), (64, 2));
        assert!((d.gn_eps - 16e-5).abs() < 1e-9);
    }

    struct Shaped(MapSource, HashMap<String, Vec<u64>>);
    impl TensorSource for Shaped {
        fn read(&self, n: &str) -> Result<Vec<f32>, LoadError> {
            self.0.read(n)
        }
        fn has(&self, n: &str) -> bool {
            self.0.has(n)
        }
        fn infos(&self) -> Vec<crate::gguf::TensorInfo> {
            self.1
                .iter()
                .map(|(n, d)| crate::gguf::TensorInfo {
                    name: n.clone(),
                    dims: d.clone(),
                    dtype: crate::quant::DType::F32,
                    offset: 0,
                })
                .collect()
        }
    }

    #[test]
    fn a_native_checkpoint_without_a_description_is_inferred_from_its_tensors() {
        for (json, ver) in [(V4_CFG, RwkvVersion::V4), (V5_CFG, RwkvVersion::V5)] {
            let cfg = cfg_of(json);
            let w = synth(&cfg, 12);
            // flat tensors (no recorded shapes): read the lengths
            let flat = MapSource(w.clone());
            assert!(is_native_rwkv45(&flat));
            let mut want = cfg.clone();
            let got = if ver == RwkvVersion::V5 {
                // flat shapes cannot give the head width: it falls back to 64, which 16 is not a multiple of
                assert!(Rwkv45Config::infer_native(&flat).is_err());
                let mut dims = HashMap::new();
                dims.insert("blocks.0.att.time_faaaa".to_string(), vec![2u64, 8]);
                dims.insert("blocks.0.ln1.weight".to_string(), vec![16u64]);
                dims.insert("blocks.0.ffn.key.weight".to_string(), vec![32u64, 16]);
                Rwkv45Config::infer_native(&Shaped(MapSource(w.clone()), dims)).unwrap()
            } else {
                Rwkv45Config::infer_native(&flat).unwrap()
            };
            want.vocab = 0;
            want.context = DEFAULT_CONTEXT;
            want.gn_eps = 64e-5;
            assert_eq!(got, want);
            // and a whole model loads from it
            let src = Shaped(
                MapSource(w.clone()),
                HashMap::from([
                    ("blocks.0.att.time_faaaa".to_string(), vec![2u64, 8]),
                    ("blocks.0.ln1.weight".to_string(), vec![16u64]),
                    ("blocks.0.ffn.key.weight".to_string(), vec![32u64, 16]),
                ]),
            );
            let m = Rwkv45Model::load_auto(&src, None).unwrap();
            let r = Rwkv45Model::load(cfg, &MapSource(w), SsmNaming::Native).unwrap();
            assert_eq!(
                m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
                r.forward_batch(&mut r.new_state(), &TOKS).unwrap()
            );
        }
        // other RWKV generations and unrelated files are not claimed
        let mut m6 = HashMap::new();
        m6.insert("emb.weight".to_string(), vec![0.0f32; 4]);
        m6.insert("blocks.0.att.time_maa_x".to_string(), vec![0.0f32; 4]);
        m6.insert("blocks.0.att.time_decay".to_string(), vec![0.0f32; 4]);
        assert!(!is_native_rwkv45(&MapSource(m6.clone())));
        assert!(Rwkv45Config::infer_native(&MapSource(m6)).is_err());
        assert!(Rwkv45Model::load_auto(&MapSource(HashMap::new()), None).is_err());
    }

    fn write_st(path: &std::path::Path, ts: &HashMap<String, Vec<f32>>) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0;
        let mut body = vec![];
        let mut names: Vec<_> = ts.keys().collect();
        names.sort();
        for n in names {
            let d = &ts[n];
            let b: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
            hdr.insert(
                n.clone(),
                serde_json::json!({"dtype": "F32", "shape": [d.len()], "data_offsets": [off, off + b.len()]}),
            );
            off += b.len();
            body.extend(b);
        }
        let h = serde_json::to_vec(&hdr).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(body);
        std::fs::write(path, f).unwrap();
    }

    #[test]
    fn loads_from_a_safetensors_folder_and_generates_through_the_common_trait() {
        use crate::family::generate;
        use crate::loader::SafeTensors;
        use crate::model::{GenerateOptions, Sampler};
        for (json, hf) in [(V4_CFG, true), (V5_CFG, true), (V4_CFG, false)] {
            let d = std::env::temp_dir().join(format!(
                "engine-rwkv45-{}-{}-{hf}",
                std::process::id(),
                json.len()
            ));
            std::fs::create_dir_all(&d).unwrap();
            let cfg = cfg_of(json);
            let w = synth(&cfg, 8);
            let files = if hf { to_hf(&w) } else { w.clone() };
            write_st(&d.join("model.safetensors"), &files);
            std::fs::write(d.join("config.json"), json).unwrap();
            let st = SafeTensors::open(&d).unwrap();
            let m = Rwkv45Model::load_auto(&st, hf.then_some(json)).unwrap();
            let direct = Rwkv45Model::load(cfg, &MapSource(w), SsmNaming::Native).unwrap();
            assert_eq!(
                m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
                direct
                    .forward_batch(&mut direct.new_state(), &TOKS)
                    .unwrap()
            );
            let mut s = LanguageModel::new_state(&m);
            let mut out = vec![];
            let mut sampler = Sampler::new(0.0, 1, 1);
            let stats = generate(
                &m,
                &mut s,
                &TOKS[..3],
                &mut sampler,
                &GenerateOptions {
                    max_tokens: 6,
                    stop_tokens: vec![],
                    cancel: None,
                },
                &mut |t| {
                    out.push(t);
                    true
                },
            )
            .unwrap();
            assert_eq!((stats.generated, out.len()), (6, 6));
            assert_eq!(LanguageModel::position(&m, &s), 3 + 5);
            assert_eq!(LanguageModel::vocab_size(&m), 20);
            assert_eq!(s.bytes(), {
                let (dd, hs) = (16, m.config().head_size);
                let per = if m.version() == RwkvVersion::V4 {
                    3 * dd
                } else {
                    2 * hs * hs
                };
                2 * 4 * (2 * dd + per)
            });
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}
