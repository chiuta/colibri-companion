//! Original Zamba (Zyphra, Hugging Face `model_type` `zamba`, the 7B): a backbone of Mamba-1 style
//! selective-scan layers with **one** shared attention + MLP block applied every `attn_layer_period`
//! layers (starting at `attn_layer_offset`).
//!
//! Written clean-room from the published architecture (the Hugging Face `ZambaForCausalLM` layout and
//! its `config.json`); no code of another engine was read. Differences from [`crate::zamba`] (Zamba2):
//!
//! * the mixers are Mamba-1 selective scans whose `x_proj` / `dt_proj` are **per head**
//!   (`n_mamba_heads`): the inner channels are cut into `n_mamba_heads` blocks, each block has its own
//!   `x_proj` (`dt_rank + 2·d_state` outputs from the block's channels) and `dt_proj`, and `B`, `C` are
//!   shared by the channels of a block. The existing [`crate::ssm::Mamba1`] has one dense `x_proj`, so
//!   the scan is implemented here;
//! * a single shared block, no LoRA adapters, no rotary embeddings, a separate gate / up / down MLP;
//! * the layer rule is otherwise Zamba2's: every backbone layer is `x += mamba(norm(x + t))`, with
//!   `t = linear(shared(x, embeddings))` at the hybrid layers (the block sees the 2 × hidden
//!   concatenation `[x, embeddings]`, RMS-normed; it has no residual of its own) and `t = 0` elsewhere.
//!   Every hybrid layer keeps a KV cache of its own.
//!
//! Not here: biased Mamba projections (`mamba_proj_bias`), a Mamba activation other than SiLU, GGUF
//! files, `num_mem_blocks` > 1 (that is Zamba2). A recurrent state cannot be truncated: no prefix reuse.
//!
//! Provenance: configuration keys, tensor names (`model.layers.<i>.mamba_decoder.mamba.*`,
//! `...shared_transf.*`, `...linear.weight`, `x_proj_weight`, `dt_proj_weight`, `dt_proj_bias`) and the
//! attention scale `(head_dim / 2)^-0.5` are written from memory of the public layout and were checked
//! only against synthetic checkpoints made with the same names; no real Zamba file was available.
//! Several tensor locations are tried for the shared block because checkpoints store the tied copies
//! under one layer's name only.
use crate::backend::Backend;
use crate::family::{FamilyError, LanguageModel};
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use crate::ops::rmsnorm;
use serde_json::Value;
use std::sync::Arc;

/// Tokens per pass through the layers (bounds the scratch memory of a long prompt).
const CHUNK: usize = 64;
const MAX_LAYERS: usize = 4096;
const MAX_DIM: u64 = 1 << 22;

pub use crate::zamba::Act;

fn act_apply(a: Act, x: f32) -> f32 {
    match a {
        Act::Silu => crate::ops::silu(x),
        Act::GeluTanh => {
            0.5 * x * (1.0 + crate::simd::rmath::tanh(0.797_884_6 * (x + 0.044_715 * x * x * x)))
        }
        Act::Gelu => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
    }
}
/// Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7).
fn erf(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
        + 0.254_829_6)
        * t;
    s * (1.0 - p * crate::simd::rmath::exp(-x * x))
}
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        crate::simd::rmath::ln64(1.0 + f64::from(crate::simd::rmath::exp(x))) as f32
    }
}

/// The multi-head Mamba-1 mixer's dimensions.
#[derive(Clone, Debug, PartialEq)]
pub struct MixerConfig {
    pub d_inner: usize,
    /// `n_mamba_heads`: how many blocks of channels have their own `x_proj` / `dt_proj`.
    pub n_heads: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub dt_rank: usize,
    pub conv_bias: bool,
}
impl MixerConfig {
    /// Channels per head.
    pub fn head_dim(&self) -> usize {
        self.d_inner / self.n_heads
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Zamba1Config {
    pub hidden: usize,
    /// 0 when the configuration does not say (the embedding table decides).
    pub vocab: usize,
    pub layers: usize,
    /// Layers that run the shared block first, ascending.
    pub hybrid_ids: Vec<usize>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub act: Act,
    pub context: usize,
    pub mamba: MixerConfig,
}

fn cfg_err<T>(s: impl Into<String>) -> Result<T, FamilyError> {
    Err(FamilyError::Config(s.into()))
}
fn uget(c: &Value, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|k| c.get(*k).and_then(Value::as_u64))
}
fn fget(c: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| c.get(*k).and_then(Value::as_f64))
}
fn bget(c: &Value, k: &str, d: bool) -> bool {
    c.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn dim(name: &str, v: u64) -> Result<usize, FamilyError> {
    if v == 0 || v > MAX_DIM {
        cfg_err(format!("`{name}` = {v} is out of range"))
    } else {
        Ok(v as usize)
    }
}

impl Zamba1Config {
    /// From a Hugging Face `config.json` of an original Zamba model.
    pub fn from_hf_config(json: &str) -> Result<Zamba1Config, FamilyError> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| FamilyError::Config(format!("config.json: {e}")))?;
        if !root.is_object() {
            return cfg_err("config.json is not a JSON object");
        }
        let c = root
            .get("text_config")
            .filter(|t| t.is_object())
            .unwrap_or(&root);
        let mt = c
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        match mt.as_str() {
            "zamba" => {}
            "zamba2" => {
                return Err(FamilyError::Unsupported(
                    "`zamba2` is Zamba2 (Mamba-2 based); this reads the original Zamba".into(),
                ));
            }
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "model type `{other}` is not an original Zamba model"
                )));
            }
        }
        if bget(c, "mamba_proj_bias", false) {
            return Err(FamilyError::Unsupported(
                "Zamba with biased Mamba projections (`mamba_proj_bias`) is not implemented".into(),
            ));
        }
        if let Some(a) = c.get("hidden_mamba_act").and_then(Value::as_str)
            && !matches!(a, "silu" | "swish")
        {
            return Err(FamilyError::Unsupported(format!(
                "Mamba activation `{a}` is not implemented"
            )));
        }
        let need = |keys: &[&str]| {
            uget(c, keys).ok_or_else(|| {
                FamilyError::Config(format!("the model description has no `{}`", keys[0]))
            })
        };
        let layers = need(&["num_hidden_layers"])? as usize;
        if layers == 0 || layers > MAX_LAYERS {
            return cfg_err(format!("{layers} layers is out of range"));
        }
        let hidden = dim("hidden_size", need(&["hidden_size"])?)?;
        let heads = dim("num_attention_heads", need(&["num_attention_heads"])?)?;
        let kv_heads = dim(
            "num_key_value_heads",
            uget(c, &["num_key_value_heads"]).unwrap_or(heads as u64),
        )?;
        if !heads.is_multiple_of(kv_heads) {
            return cfg_err("num_attention_heads is not a multiple of num_key_value_heads");
        }
        let attn_hidden = dim(
            "attention_hidden_size",
            uget(c, &["attention_hidden_size"]).unwrap_or(2 * hidden as u64),
        )?;
        if attn_hidden != 2 * hidden {
            return cfg_err(format!(
                "attention_hidden_size {attn_hidden} is not twice the hidden size {hidden}"
            ));
        }
        let head_dim = match uget(c, &["attention_head_dim", "head_dim"]) {
            Some(d) => dim("attention_head_dim", d)?,
            None => {
                if !attn_hidden.is_multiple_of(heads) {
                    return cfg_err("attention_hidden_size is not a multiple of the head count");
                }
                attn_hidden / heads
            }
        };
        let ffn = dim("intermediate_size", need(&["intermediate_size"])?)?;
        let eps = fget(c, &["rms_norm_eps"]).unwrap_or(1e-5) as f32;
        if !(eps.is_finite() && eps >= 0.0) {
            return cfg_err("rms_norm_eps is not a valid number");
        }
        let act = match c
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu")
        {
            "gelu" => Act::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Act::GeluTanh,
            "silu" | "swish" => Act::Silu,
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "activation `{other}` is not implemented"
                )));
            }
        };
        let context = uget(c, &["max_position_embeddings"]).unwrap_or(4096).max(1) as usize;
        let vocab = uget(c, &["vocab_size"]).unwrap_or(0) as usize;

        // which layers are hybrid: the explicit list, else the period / offset rule
        let mut ids: Vec<usize> = vec![];
        if let Some(a) = c.get("layers_block_type").and_then(Value::as_array) {
            if a.len() != layers {
                return cfg_err(format!(
                    "layers_block_type has {} entries for {layers} layers",
                    a.len()
                ));
            }
            for (i, v) in a.iter().enumerate() {
                match v.as_str() {
                    Some("hybrid") => ids.push(i),
                    Some("mamba") => {}
                    _ => return cfg_err("layers_block_type holds an unknown block type"),
                }
            }
        } else {
            let period = dim(
                "attn_layer_period",
                uget(c, &["attn_layer_period"]).unwrap_or(6),
            )?;
            let offset = uget(c, &["attn_layer_offset"]).unwrap_or(4) as usize;
            ids = (0..layers)
                .filter(|&i| i >= offset && (i - offset).is_multiple_of(period))
                .collect();
        }

        // the mixers
        let expand = uget(c, &["mamba_expand"]).unwrap_or(2) as usize;
        let d_inner = hidden
            .checked_mul(expand)
            .filter(|&n| n > 0 && n as u64 <= MAX_DIM)
            .ok_or_else(|| FamilyError::Config("mamba_expand is out of range".into()))?;
        let n_heads = dim("n_mamba_heads", uget(c, &["n_mamba_heads"]).unwrap_or(2))?;
        let dt_rank = match c.get("mamba_dt_rank") {
            Some(Value::Number(n)) => dim("mamba_dt_rank", n.as_u64().unwrap_or(0))?,
            Some(Value::String(s)) if s != "auto" => {
                return cfg_err("mamba_dt_rank is neither a number nor `auto`");
            }
            _ => hidden.div_ceil(16),
        };
        let mamba = MixerConfig {
            d_inner,
            n_heads,
            d_state: dim("mamba_d_state", uget(c, &["mamba_d_state"]).unwrap_or(16))?,
            d_conv: dim("mamba_d_conv", uget(c, &["mamba_d_conv"]).unwrap_or(4))?,
            dt_rank,
            conv_bias: bget(c, "mamba_conv_bias", true),
        };
        let cfg = Zamba1Config {
            hidden,
            vocab,
            layers,
            hybrid_ids: ids,
            heads,
            kv_heads,
            head_dim,
            ffn,
            eps,
            act,
            context,
            mamba,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Number of times the shared block is used.
    pub fn invocations(&self) -> usize {
        self.hybrid_ids.len()
    }
    fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn validate(&self) -> Result<(), FamilyError> {
        if self.layers == 0 || self.layers > MAX_LAYERS {
            return cfg_err(format!("{} layers is out of range", self.layers));
        }
        if self.hybrid_ids.iter().any(|&i| i >= self.layers)
            || self.hybrid_ids.windows(2).any(|w| w[0] >= w[1])
        {
            return cfg_err("hybrid layer ids must be ascending and name existing layers");
        }
        let m = &self.mamba;
        for (n, v) in [
            ("hidden_size", self.hidden),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.ffn),
            ("mamba inner size", m.d_inner),
            ("n_mamba_heads", m.n_heads),
            ("mamba_d_state", m.d_state),
            ("mamba_d_conv", m.d_conv),
            ("mamba_dt_rank", m.dt_rank),
        ] {
            dim(n, v as u64)?;
        }
        if self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
            return cfg_err("heads is not a multiple of kv_heads");
        }
        if !m.d_inner.is_multiple_of(m.n_heads) {
            return cfg_err("the Mamba inner size is not a multiple of n_mamba_heads");
        }
        let big = (2 * self.hidden)
            .checked_mul(self.q_dim().max(2 * self.ffn).max(2 * m.d_inner))
            .and_then(|n| n.checked_mul(m.d_state.max(m.d_conv)));
        if big.is_none_or(|n| n > (1 << 44)) {
            return cfg_err("dimensions are too large");
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return cfg_err("the norm epsilon is not a valid number");
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------- weights

/// A matrix `rows × cols` (the `nn.Linear` layout).
struct Lin {
    w: Weight,
    rows: usize,
    cols: usize,
}
impl Lin {
    /// `b` rows in, `b` rows out.
    fn apply(&self, x: &[f32], b: usize, nt: usize) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0f32; b * self.rows];
        let mut yt = Vec::new();
        mm(&self.w, self.cols, x, b, &mut out, &mut yt, nt)?;
        Ok(out)
    }
    fn dense(&self) -> Option<(&[f32], usize)> {
        self.w.as_dense().map(|v| (v, self.cols))
    }
}

/// `out = W · x` for `b` rows: on the device when the matrix is registered and the device works,
/// otherwise exactly [`Weight::matmat_nt`].
fn mm(
    w: &Weight,
    cols: usize,
    x: &[f32],
    b: usize,
    out: &mut [f32],
    yt: &mut Vec<f32>,
    nt: usize,
) -> Result<(), ModelError> {
    if let Weight::Dense(v) = w
        && crate::slicegpu::active()
        && crate::slicegpu::try_rows(v, cols, x, b, None, out)
    {
        return Ok(());
    }
    w.matmat_nt(cols, x, b, out, yt, nt)
}

/// The shared attention + MLP block: stored once, used at every hybrid layer.
struct SharedBlock {
    ln_in: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    ln_ff: Vec<f32>,
    gate: Lin,
    up: Lin,
    down: Lin,
}

/// One multi-head Mamba-1 mixer.
struct Mixer {
    in_proj: Lin,
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    /// `n_heads × (dt_rank + 2·d_state) × head_dim`.
    x_proj: Vec<f32>,
    /// `n_heads × head_dim × dt_rank`.
    dt_w: Vec<f32>,
    /// `d_inner` (`n_heads × head_dim`).
    dt_b: Vec<f32>,
    /// `d_inner × d_state`: `A = -exp(a_log)`.
    a_log: Vec<f32>,
    d: Vec<f32>,
    out_proj: Lin,
}

/// Recurrent state of one mixer: the conv window and the scan state.
#[derive(Clone)]
struct MixState {
    conv: Vec<f32>,
    h: Vec<f32>,
}
impl MixState {
    fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.h.len())
    }
}

/// Causal depthwise convolution of one token; `win` holds the previous `k-1` inputs of each channel.
fn conv_step(
    win: &mut [f32],
    w: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    input: &[f32],
    out: &mut [f32],
) {
    let m = k - 1;
    for (c, o) in out.iter_mut().enumerate().take(input.len()) {
        let wc = &w[c * k..(c + 1) * k];
        let mut acc = bias.map_or(0.0, |b| b[c]) + wc[m] * input[c];
        if m > 0 {
            let ws = &mut win[c * m..(c + 1) * m];
            for j in 0..m {
                acc += wc[j] * ws[j];
            }
            ws.copy_within(1.., 0);
            ws[m - 1] = input[c];
        }
        *o = acc;
    }
}

impl Mixer {
    fn new_state(&self, c: &MixerConfig) -> MixState {
        MixState {
            conv: vec![0.0; c.d_inner * (c.d_conv - 1)],
            h: vec![0.0; c.d_inner * c.d_state],
        }
    }

    /// `b` normed tokens (`b × hidden`) in, `b × hidden` out; the state advances by `b` tokens.
    fn prefill(
        &self,
        c: &MixerConfig,
        st: &mut MixState,
        xs: &[f32],
        b: usize,
        nt: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let di = c.d_inner;
        let xz = self.in_proj.apply(xs, b, nt)?;
        let mut y = vec![0.0f32; b * di];
        for (xzt, yt) in xz.chunks_exact(2 * di).zip(y.chunks_exact_mut(di)) {
            self.scan_token(c, st, xzt, yt);
        }
        self.out_proj.apply(&y, b, nt)
    }

    /// One token of the selective scan: `xz` is the in-projection (`x` then gate `z`).
    fn scan_token(&self, c: &MixerConfig, st: &mut MixState, xz: &[f32], y: &mut [f32]) {
        let (di, n, r) = (c.d_inner, c.d_state, c.dt_rank);
        let hd = c.head_dim();
        let (xi, z) = xz.split_at(di);
        let mut xc = vec![0.0f32; di];
        conv_step(
            &mut st.conv,
            &self.conv_w,
            self.conv_b.as_deref(),
            c.d_conv,
            xi,
            &mut xc,
        );
        xc.iter_mut().for_each(|v| *v = crate::ops::silu(*v));
        let pw = r + 2 * n;
        let mut dbc = vec![0.0f32; pw];
        let mut dt = vec![0.0f32; hd];
        for hh in 0..c.n_heads {
            let xh = &xc[hh * hd..(hh + 1) * hd];
            crate::ops::matvec(
                &self.x_proj[hh * pw * hd..(hh + 1) * pw * hd],
                hd,
                xh,
                &mut dbc,
            );
            let (dt_r, bc) = dbc.split_at(r);
            let (bb, cc) = bc.split_at(n);
            crate::ops::matvec(&self.dt_w[hh * hd * r..(hh + 1) * hd * r], r, dt_r, &mut dt);
            for j in 0..hd {
                let ch = hh * hd + j;
                let dtc = softplus(dt[j] + self.dt_b[ch]);
                let h = &mut st.h[ch * n..(ch + 1) * n];
                let a = &self.a_log[ch * n..(ch + 1) * n];
                let mut acc = 0.0;
                for s in 0..n {
                    h[s] = crate::simd::rmath::exp(dtc * -crate::simd::rmath::exp(a[s])) * h[s]
                        + dtc * bb[s] * xc[ch];
                    acc += h[s] * cc[s];
                }
                y[ch] = (acc + self.d[ch] * xc[ch]) * crate::ops::silu(z[ch]);
            }
        }
    }
}

struct Layer {
    ln: Vec<f32>,
    mixer: Mixer,
    /// Hybrid layers: `(use index, linear)`.
    hybrid: Option<(usize, Lin)>,
}

pub struct Zamba1Model {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    cfg: Zamba1Config,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    /// `None` = tied to the embedding table.
    head: Option<Weight>,
    block: Option<SharedBlock>,
    layers: Vec<Layer>,
    vocab: usize,
    threads: usize,
}

/// Keys and values of one use of the shared block, position-major.
#[derive(Clone, Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Per-conversation state: a KV cache per hybrid layer plus a recurrent state per layer. After an
/// `Err` from a `forward` call the state must be discarded.
#[derive(Clone)]
pub struct Zamba1State {
    kv: Vec<Kv>,
    ssm: Vec<MixState>,
    pub pos: usize,
}
impl Zamba1State {
    /// Bytes held: grows with the context through the shared block's caches only.
    pub fn bytes(&self) -> usize {
        self.kv_bytes() + self.ssm_bytes()
    }
    pub fn kv_bytes(&self) -> usize {
        self.kv.iter().map(|k| 4 * (k.k.len() + k.v.len())).sum()
    }
    /// Bytes of the recurrent part, which never grows.
    pub fn ssm_bytes(&self) -> usize {
        self.ssm.iter().map(MixState::bytes).sum()
    }
    /// An independent copy (for branching conversations, beam search).
    pub fn fork(&self) -> Result<Zamba1State, ModelError> {
        Ok(self.clone())
    }
}

fn load_err(e: impl std::fmt::Display) -> FamilyError {
    FamilyError::Load(e.to_string())
}

/// The first of `names` the checkpoint has, else the first one (for the error message).
fn pick<'a>(src: &dyn TensorSource, names: &'a [String]) -> &'a str {
    names
        .iter()
        .find(|n| src.has(n))
        .unwrap_or(&names[0])
        .as_str()
}

fn read_vec(
    src: &dyn TensorSource,
    names: &[String],
    want: usize,
) -> Result<Vec<f32>, FamilyError> {
    let n = pick(src, names);
    let v = src.read(n).map_err(load_err)?;
    if v.len() != want {
        return Err(load_err(format!(
            "{n}: {} values, expected {want}",
            v.len()
        )));
    }
    Ok(v)
}
fn read_lin(
    src: &dyn TensorSource,
    names: &[String],
    rows: usize,
    cols: usize,
    opts: LoadOptions,
) -> Result<Lin, FamilyError> {
    let n = pick(src, names);
    let w = load_weight(src, n, opts).map_err(load_err)?;
    if w.len() != rows * cols {
        return Err(load_err(format!(
            "{n}: {} values, expected {rows}×{cols}",
            w.len()
        )));
    }
    Ok(Lin { w, rows, cols })
}

impl Zamba1Model {
    /// Load every layer from a Hugging Face style checkpoint.
    pub fn load(
        cfg: Zamba1Config,
        src: &dyn TensorSource,
        opts: LoadOptions,
    ) -> Result<Zamba1Model, FamilyError> {
        cfg.validate()?;
        let h = cfg.hidden;
        let one = |s: &str| vec![s.to_string()];

        let embed = read_embed(src, &cfg)?;
        let vocab = embed.len() / h;
        let final_norm = read_vec(src, &one("model.final_layernorm.weight"), h)?;
        let head = if src.has("lm_head.weight") {
            let w = load_weight(src, "lm_head.weight", opts).map_err(load_err)?;
            if w.len() != vocab * h {
                return Err(load_err(format!(
                    "lm_head.weight: {} values, expected {vocab}×{h}",
                    w.len()
                )));
            }
            Some(w)
        } else {
            None
        };

        // the shared block (only when some layer uses it); the tied copies live under one layer's name
        let block = if cfg.hybrid_ids.is_empty() {
            None
        } else {
            let mut prefixes = vec![];
            for &id in &cfg.hybrid_ids {
                prefixes.push(format!("model.layers.{id}.shared_transf."));
                prefixes.push(format!("model.layers.{id}.shared_transformer."));
            }
            prefixes.push("model.shared_transf.".into());
            prefixes.push("model.blocks.0.".into());
            let names =
                |s: &str| -> Vec<String> { prefixes.iter().map(|p| format!("{p}{s}")).collect() };
            let (qd, kd, ff) = (cfg.q_dim(), cfg.kv_dim(), cfg.ffn);
            Some(SharedBlock {
                ln_in: read_vec(src, &names("input_layernorm.weight"), 2 * h)?,
                wq: read_lin(src, &names("self_attn.q_proj.weight"), qd, 2 * h, opts)?,
                wk: read_lin(src, &names("self_attn.k_proj.weight"), kd, 2 * h, opts)?,
                wv: read_lin(src, &names("self_attn.v_proj.weight"), kd, 2 * h, opts)?,
                wo: read_lin(src, &names("self_attn.o_proj.weight"), h, qd, opts)?,
                ln_ff: read_vec(src, &names("pre_ff_layernorm.weight"), h)?,
                gate: read_lin(src, &names("feed_forward.gate_proj.weight"), ff, h, opts)?,
                up: read_lin(src, &names("feed_forward.up_proj.weight"), ff, h, opts)?,
                down: read_lin(src, &names("feed_forward.down_proj.weight"), h, ff, opts)?,
            })
        };

        // the backbone
        let m = &cfg.mamba;
        let (di, n, r, k) = (m.d_inner, m.d_state, m.dt_rank, m.d_conv);
        let hd = m.head_dim();
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut next_use = 0usize;
        for i in 0..cfg.layers {
            let is_hybrid = cfg.hybrid_ids.binary_search(&i).is_ok();
            let p = if is_hybrid {
                format!("model.layers.{i}.mamba_decoder.")
            } else {
                format!("model.layers.{i}.")
            };
            let nm = |s: &str| format!("{p}mamba.{s}");
            let alt = |a: &str, b: &str| vec![nm(a), nm(b)];
            let mixer = Mixer {
                in_proj: read_lin(src, &[nm("in_proj.weight")], 2 * di, h, opts)?,
                conv_w: read_vec(src, &[nm("conv1d.weight")], di * k)?,
                conv_b: if m.conv_bias {
                    Some(read_vec(src, &[nm("conv1d.bias")], di)?)
                } else {
                    None
                },
                x_proj: read_vec(
                    src,
                    &alt("x_proj_weight", "x_proj.weight"),
                    m.n_heads * (r + 2 * n) * hd,
                )?,
                dt_w: read_vec(
                    src,
                    &alt("dt_proj_weight", "dt_proj.weight"),
                    m.n_heads * hd * r,
                )?,
                dt_b: read_vec(src, &alt("dt_proj_bias", "dt_proj.bias"), di)?,
                a_log: read_vec(src, &[nm("A_log")], di * n)?,
                d: read_vec(src, &[nm("D")], di)?,
                out_proj: read_lin(src, &[nm("out_proj.weight")], h, di, opts)?,
            };
            let hybrid = if is_hybrid {
                let j = next_use;
                next_use += 1;
                let lin = read_lin(
                    src,
                    &[
                        format!("model.layers.{i}.linear.weight"),
                        format!("model.linear_layers.{j}.weight"),
                    ],
                    h,
                    h,
                    opts,
                )?;
                Some((j, lin))
            } else {
                None
            };
            layers.push(Layer {
                ln: read_vec(src, &[format!("{p}input_layernorm.weight")], h)?,
                mixer,
                hybrid,
            });
        }
        Ok(Zamba1Model {
            reg: Default::default(),
            cfg,
            embed,
            final_norm,
            head,
            block,
            layers,
            vocab,
            threads: opts.threads,
        })
    }

    pub fn config(&self) -> &Zamba1Config {
        &self.cfg
    }
    pub fn hidden(&self) -> usize {
        self.cfg.hidden
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// How many times the (single, stored once) shared block is used.
    pub fn shared_uses(&self) -> usize {
        self.cfg.invocations()
    }
    /// Whether layer `layer` runs the shared block first.
    pub fn is_hybrid(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(|l| l.hybrid.is_some())
    }

    /// Put the big matrices on `be` (the Mamba projections, the shared block once, the per-use
    /// linears); never fails — the report says what happened and whatever the device does not take
    /// stays on the CPU. A device that fails while running is switched off and the products fall
    /// back to the CPU (see [`Zamba1Model::accel_failure`]).
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> crate::accel::AttachReport {
        self.reg = Default::default();
        let mut mats: Vec<(&[f32], usize)> = vec![];
        for l in &self.layers {
            mats.extend(l.mixer.in_proj.dense());
            mats.extend(l.mixer.out_proj.dense());
            mats.extend(l.hybrid.iter().filter_map(|h| h.1.dense()));
        }
        if let Some(b) = &self.block {
            for l in [&b.wq, &b.wk, &b.wv, &b.wo, &b.gate, &b.up, &b.down] {
                mats.extend(l.dense());
            }
        }
        if let Some(Weight::Dense(v)) = &self.head {
            mats.push((v, self.cfg.hidden));
        } else if self.head.is_none() {
            mats.push((&self.embed, self.cfg.hidden));
        }
        let (reg, rep) = crate::slicegpu::register(be, &mats);
        self.reg = reg;
        rep
    }

    /// Why the accelerator was switched off while running, if it was.
    pub fn accel_failure(&self) -> Option<String> {
        crate::slicegpu::failure()
    }

    pub fn new_state(&self) -> Zamba1State {
        Zamba1State {
            kv: vec![Kv::default(); self.cfg.invocations()],
            ssm: self
                .layers
                .iter()
                .map(|l| l.mixer.new_state(&self.cfg.mamba))
                .collect(),
            pos: 0,
        }
    }

    pub fn forward(&self, st: &mut Zamba1State, token: usize) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(st, &[token])
    }

    /// Process `tokens` (continuing from `st`) and return the logits of the last one. Equal, within
    /// rounding, to calling [`Zamba1Model::forward`] for each token.
    pub fn forward_batch(
        &self,
        st: &mut Zamba1State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.vocab) {
            return Err(ModelError::Token(t));
        }
        if st.ssm.len() != self.layers.len() || st.kv.len() != self.cfg.invocations() {
            return Err(ModelError::Shape(
                "the state belongs to a different model".into(),
            ));
        }
        if self.cfg.invocations() > 0 && st.pos + tokens.len() > self.cfg.context {
            return Err(ModelError::ContextFull(self.cfg.context));
        }
        let mut last = vec![];
        for c in tokens.chunks(CHUNK) {
            last = self.run_chunk(st, c)?;
        }
        Ok(last)
    }

    fn run_chunk(&self, st: &mut Zamba1State, toks: &[usize]) -> Result<Vec<f32>, ModelError> {
        let (h, b) = (self.cfg.hidden, toks.len());
        let mut emb = vec![0.0f32; b * h];
        for (t, &tok) in toks.iter().enumerate() {
            emb[t * h..(t + 1) * h].copy_from_slice(&self.embed[tok * h..(tok + 1) * h]);
        }
        let mut x = emb.clone();
        let pos0 = st.pos;
        for (li, l) in self.layers.iter().enumerate() {
            let tr = match &l.hybrid {
                Some((j, lin)) => {
                    let o = self.run_shared(&mut st.kv[*j], &x, &emb, b, pos0)?;
                    Some(lin.apply(&o, b, self.threads)?)
                }
                None => None,
            };
            self.mamba_layer(l, &mut st.ssm[li], &mut x, tr.as_deref(), b)?;
        }
        st.pos += b;
        let mut nx = vec![0.0f32; h];
        rmsnorm(&x[(b - 1) * h..], &self.final_norm, self.cfg.eps, &mut nx);
        let mut logits = vec![0.0f32; self.vocab];
        match &self.head {
            Some(w) => mm(w, h, &nx, 1, &mut logits, &mut Vec::new(), self.threads)?,
            None => {
                if !(crate::slicegpu::active()
                    && crate::slicegpu::try_rows(&self.embed, h, &nx, 1, None, &mut logits))
                {
                    crate::ops::matvec(&self.embed, h, &nx, &mut logits);
                }
            }
        }
        Ok(logits)
    }

    /// `x += mamba(norm(x + t))`.
    fn mamba_layer(
        &self,
        l: &Layer,
        s: &mut MixState,
        x: &mut [f32],
        t: Option<&[f32]>,
        b: usize,
    ) -> Result<(), ModelError> {
        let h = self.cfg.hidden;
        let mut normed = vec![0.0f32; b * h];
        for (i, (xr, nr)) in x
            .chunks_exact(h)
            .zip(normed.chunks_exact_mut(h))
            .enumerate()
        {
            match t {
                Some(t) => {
                    let sum: Vec<f32> = xr
                        .iter()
                        .zip(&t[i * h..(i + 1) * h])
                        .map(|(a, b)| a + b)
                        .collect();
                    rmsnorm(&sum, &l.ln, self.cfg.eps, nr);
                }
                None => rmsnorm(xr, &l.ln, self.cfg.eps, nr),
            }
        }
        let out = l
            .mixer
            .prefill(&self.cfg.mamba, s, &normed, b, self.threads)?;
        x.iter_mut().zip(&out).for_each(|(a, o)| *a += o);
        Ok(())
    }

    /// The shared block for `b` tokens at positions `pos0..` with the cache `kv` of the calling
    /// layer; returns `b × hidden`.
    fn run_shared(
        &self,
        kv: &mut Kv,
        x: &[f32],
        emb: &[f32],
        b: usize,
        pos0: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nt) = (c.hidden, self.threads);
        let blk = self
            .block
            .as_ref()
            .ok_or_else(|| ModelError::Shape("the model has no shared block".into()))?;
        let mut n = vec![0.0f32; b * 2 * h];
        let mut cat = vec![0.0f32; 2 * h];
        for t in 0..b {
            cat[..h].copy_from_slice(&x[t * h..(t + 1) * h]);
            cat[h..].copy_from_slice(&emb[t * h..(t + 1) * h]);
            rmsnorm(&cat, &blk.ln_in, c.eps, &mut n[t * 2 * h..(t + 1) * 2 * h]);
        }
        let q = blk.wq.apply(&n, b, nt)?;
        let k = blk.wk.apply(&n, b, nt)?;
        let v = blk.wv.apply(&n, b, nt)?;
        let (hd, qd, kd) = (c.head_dim, c.q_dim(), c.kv_dim());
        if kv.k.len() != pos0 * kd || kv.v.len() != pos0 * kd {
            return Err(ModelError::Shape(
                "the key/value cache does not match the position".into(),
            ));
        }
        kv.k.extend_from_slice(&k);
        kv.v.extend_from_slice(&v);
        // attention (no rotary embedding in the original Zamba)
        let scale = 1.0 / ((hd as f32) / 2.0).sqrt();
        let group = c.heads / c.kv_heads;
        let mut ctx = vec![0.0f32; b * qd];
        let mut scores = Vec::new();
        for t in 0..b {
            let len = pos0 + t + 1;
            for hh in 0..c.heads {
                let g = hh / group;
                let qh = &q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                scores.clear();
                for p in 0..len {
                    let kh = &kv.k[p * kd + g * hd..p * kd + (g + 1) * hd];
                    scores.push(crate::simd::dot_f32(qh, kh) * scale);
                }
                crate::ops::softmax(&mut scores);
                let out = &mut ctx[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                for (p, s) in scores.iter().enumerate() {
                    crate::ops::axpy(*s, &kv.v[p * kd + g * hd..p * kd + (g + 1) * hd], out);
                }
            }
        }
        let o = blk.wo.apply(&ctx, b, nt)?;
        // pre-feed-forward norm, gated MLP
        let mut n2 = vec![0.0f32; b * h];
        for (or, nr) in o.chunks_exact(h).zip(n2.chunks_exact_mut(h)) {
            rmsnorm(or, &blk.ln_ff, c.eps, nr);
        }
        let mut g = blk.gate.apply(&n2, b, nt)?;
        let u = blk.up.apply(&n2, b, nt)?;
        g.iter_mut()
            .zip(&u)
            .for_each(|(g, u)| *g = act_apply(c.act, *g) * u);
        blk.down.apply(&g, b, nt)
    }
}

fn read_embed(src: &dyn TensorSource, cfg: &Zamba1Config) -> Result<Vec<f32>, FamilyError> {
    let h = cfg.hidden;
    let e = src.read("model.embed_tokens.weight").map_err(load_err)?;
    if e.is_empty() || !e.len().is_multiple_of(h) {
        return Err(load_err(
            "the embedding table is not a whole number of rows",
        ));
    }
    if cfg.vocab != 0 && e.len() / h < cfg.vocab {
        return Err(load_err(format!(
            "the embedding table has {} rows but the configuration promises {}",
            e.len() / h,
            cfg.vocab
        )));
    }
    Ok(e)
}

impl LanguageModel for Zamba1Model {
    type State = Zamba1State;
    fn new_state(&self) -> Zamba1State {
        Zamba1Model::new_state(self)
    }
    fn forward_batch(
        &self,
        st: &mut Zamba1State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        Zamba1Model::forward_batch(self, st, tokens)
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn context(&self) -> usize {
        self.cfg.context
    }
    fn position(&self, st: &Zamba1State) -> usize {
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
    fn norm_w(s: &mut u64, n: usize) -> Vec<f32> {
        rnd(s, n, 0.4).into_iter().map(|v| 1.0 + v).collect()
    }

    /// Period / offset rule: hybrid layers 1 and 4; two Mamba heads; explicit dt rank.
    const ONE: &str = r#"{"model_type":"zamba","hidden_size":16,"num_hidden_layers":6,"num_attention_heads":4,"num_key_value_heads":2,
        "intermediate_size":24,"vocab_size":20,"max_position_embeddings":160,"attn_layer_period":3,"attn_layer_offset":1,
        "hidden_act":"gelu","n_mamba_heads":2,"mamba_d_state":4,"mamba_d_conv":3,"mamba_expand":2,"mamba_dt_rank":3,
        "mamba_conv_bias":true,"rms_norm_eps":1e-5}"#;
    /// Explicit block types, one Mamba head, auto dt rank, tanh GELU, several uses.
    const TWO: &str = r#"{"model_type":"zamba","hidden_size":16,"num_hidden_layers":5,"num_attention_heads":2,
        "attention_head_dim":16,"intermediate_size":24,"vocab_size":20,"max_position_embeddings":200,
        "layers_block_type":["hybrid","mamba","hybrid","hybrid","mamba"],"hidden_act":"gelu_new","n_mamba_heads":1,
        "mamba_d_state":3,"mamba_d_conv":4,"mamba_dt_rank":"auto","mamba_conv_bias":false,"rms_norm_eps":1e-5}"#;

    /// Where the shared block's tensors are written.
    #[derive(Clone, Copy, PartialEq)]
    enum Style {
        /// `model.layers.<first hybrid>.shared_transf.`
        First,
        /// `model.layers.<last hybrid>.shared_transformer.`
        Last,
    }

    fn synth(cfg: &Zamba1Config, seed: u64, style: Style, tied_head: bool) -> MapSource {
        let mut s = seed;
        let mut m: HashMap<String, Vec<f32>> = HashMap::new();
        let (h, ff, v) = (cfg.hidden, cfg.ffn, 20usize);
        let (qd, kd) = (cfg.q_dim(), cfg.kv_dim());
        let mc = &cfg.mamba;
        let (di, n, r, k, hd) = (mc.d_inner, mc.d_state, mc.dt_rank, mc.d_conv, mc.head_dim());
        let mut put = |k: String, d: Vec<f32>| {
            m.insert(k, d);
        };
        put("model.embed_tokens.weight".into(), rnd(&mut s, v * h, 0.6));
        put("model.final_layernorm.weight".into(), norm_w(&mut s, h));
        if !tied_head {
            put("lm_head.weight".into(), rnd(&mut s, v * h, 0.6));
        }
        for i in 0..cfg.layers {
            let hybrid = cfg.hybrid_ids.contains(&i);
            let p = if hybrid {
                format!("model.layers.{i}.mamba_decoder.")
            } else {
                format!("model.layers.{i}.")
            };
            put(format!("{p}input_layernorm.weight"), norm_w(&mut s, h));
            put(
                format!("{p}mamba.in_proj.weight"),
                rnd(&mut s, 2 * di * h, 0.6),
            );
            put(format!("{p}mamba.conv1d.weight"), rnd(&mut s, di * k, 0.8));
            if mc.conv_bias {
                put(format!("{p}mamba.conv1d.bias"), rnd(&mut s, di, 0.2));
            }
            put(
                format!("{p}mamba.x_proj_weight"),
                rnd(&mut s, mc.n_heads * (r + 2 * n) * hd, 0.6),
            );
            put(
                format!("{p}mamba.dt_proj_weight"),
                rnd(&mut s, mc.n_heads * hd * r, 0.6),
            );
            put(format!("{p}mamba.dt_proj_bias"), rnd(&mut s, di, 0.6));
            put(format!("{p}mamba.A_log"), rnd(&mut s, di * n, 1.0));
            put(format!("{p}mamba.D"), norm_w(&mut s, di));
            put(
                format!("{p}mamba.out_proj.weight"),
                rnd(&mut s, h * di, 0.6),
            );
            if hybrid {
                put(
                    format!("model.layers.{i}.linear.weight"),
                    rnd(&mut s, h * h, 0.6),
                );
            }
        }
        if let (Some(&first), Some(&last)) = (cfg.hybrid_ids.first(), cfg.hybrid_ids.last()) {
            let p = match style {
                Style::First => format!("model.layers.{first}.shared_transf."),
                Style::Last => format!("model.layers.{last}.shared_transformer."),
            };
            put(format!("{p}input_layernorm.weight"), norm_w(&mut s, 2 * h));
            put(format!("{p}pre_ff_layernorm.weight"), norm_w(&mut s, h));
            put(
                format!("{p}self_attn.q_proj.weight"),
                rnd(&mut s, qd * 2 * h, 0.5),
            );
            put(
                format!("{p}self_attn.k_proj.weight"),
                rnd(&mut s, kd * 2 * h, 0.5),
            );
            put(
                format!("{p}self_attn.v_proj.weight"),
                rnd(&mut s, kd * 2 * h, 0.5),
            );
            put(
                format!("{p}self_attn.o_proj.weight"),
                rnd(&mut s, h * qd, 0.5),
            );
            put(
                format!("{p}feed_forward.gate_proj.weight"),
                rnd(&mut s, ff * h, 0.5),
            );
            put(
                format!("{p}feed_forward.up_proj.weight"),
                rnd(&mut s, ff * h, 0.5),
            );
            put(
                format!("{p}feed_forward.down_proj.weight"),
                rnd(&mut s, h * ff, 0.5),
            );
        }
        MapSource(m)
    }

    fn model_of(json: &str, seed: u64, style: Style, tied: bool) -> Zamba1Model {
        let cfg = Zamba1Config::from_hf_config(json).unwrap();
        let src = synth(&cfg, seed, style, tied);
        Zamba1Model::load(cfg, &src, LoadOptions::default()).unwrap()
    }
    fn model(json: &str, seed: u64) -> Zamba1Model {
        model_of(json, seed, Style::First, false)
    }
    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }
    const TOKS: [usize; 9] = [3, 7, 1, 12, 5, 9, 19, 0, 4];

    #[test]
    fn config_gives_the_layout() {
        let c = Zamba1Config::from_hf_config(ONE).unwrap();
        assert_eq!(c.hybrid_ids, [1, 4], "period 3, offset 1");
        assert_eq!(
            (c.heads, c.kv_heads, c.head_dim, c.q_dim(), c.kv_dim()),
            (4, 2, 8, 32, 16),
            "head dim defaults to 2·hidden / heads"
        );
        assert_eq!(
            (c.mamba.d_inner, c.mamba.n_heads, c.mamba.head_dim()),
            (32, 2, 16)
        );
        assert_eq!(
            (c.mamba.dt_rank, c.mamba.d_state, c.mamba.d_conv),
            (3, 4, 3)
        );
        assert_eq!(c.act, Act::Gelu);
        let t = Zamba1Config::from_hf_config(TWO).unwrap();
        assert_eq!(t.hybrid_ids, [0, 2, 3], "taken from layers_block_type");
        assert_eq!(t.mamba.dt_rank, 1, "auto = ceil(hidden / 16)");
        assert!(!t.mamba.conv_bias);
        assert_eq!(t.act, Act::GeluTanh);
        // the published defaults: period 6, offset 4
        let d = Zamba1Config::from_hf_config(
            r#"{"model_type":"zamba","hidden_size":16,"num_hidden_layers":16,"num_attention_heads":4,"intermediate_size":8}"#,
        )
        .unwrap();
        assert_eq!(d.hybrid_ids, [4, 10]);
        assert_eq!(
            (d.mamba.n_heads, d.mamba.d_state, d.mamba.d_conv),
            (2, 16, 4)
        );
    }

    #[test]
    fn unusable_configs_are_errors_with_reasons() {
        assert!(matches!(
            Zamba1Config::from_hf_config(&ONE.replace("\"zamba\"", "\"zamba2\"")),
            Err(FamilyError::Unsupported(w)) if w.contains("Zamba2")
        ));
        assert!(matches!(
            Zamba1Config::from_hf_config(&ONE.replace("\"zamba\"", "\"llama\"")),
            Err(FamilyError::Unsupported(_))
        ));
        for unsupported in [
            ONE.replace("\"hidden_act\":\"gelu\"", "\"hidden_act\":\"relu2\""),
            ONE.replace(
                "\"mamba_conv_bias\":true",
                "\"mamba_conv_bias\":true,\"mamba_proj_bias\":true",
            ),
            ONE.replace(
                "\"mamba_conv_bias\":true",
                "\"mamba_conv_bias\":true,\"hidden_mamba_act\":\"gelu\"",
            ),
        ] {
            assert!(matches!(
                Zamba1Config::from_hf_config(&unsupported),
                Err(FamilyError::Unsupported(_))
            ));
        }
        for bad in [
            "[1]".to_string(),
            ONE.replace("\"num_hidden_layers\":6", "\"num_hidden_layers\":0"),
            ONE.replace("\"num_attention_heads\":4", "\"num_attention_heads\":3"),
            ONE.replace("\"hidden_size\":16", "\"hidden_size\":99999999999"),
            ONE.replace("\"mamba_d_state\":4", "\"mamba_d_state\":0"),
            ONE.replace("\"n_mamba_heads\":2", "\"n_mamba_heads\":5"),
            ONE.replace("\"attn_layer_period\":3", "\"attn_layer_period\":0"),
            ONE.replace("\"mamba_dt_rank\":3", "\"mamba_dt_rank\":\"fast\""),
            ONE.replace("\"intermediate_size\":24,", ""),
            ONE.replace(
                "\"hidden_act\"",
                "\"attention_hidden_size\":16,\"hidden_act\"",
            ),
            TWO.replace("\"hybrid\",\"mamba\",\"hybrid\"", "\"hybrid\",\"mamba\""),
            TWO.replace(
                "\"mamba\",\"hybrid\",\"hybrid\"",
                "\"mamba\",\"block\",\"hybrid\"",
            ),
        ] {
            assert!(Zamba1Config::from_hf_config(&bad).is_err(), "{bad:.80}");
        }
    }

    #[test]
    fn finite_deterministic_and_the_shared_block_is_stored_once() {
        for json in [ONE, TWO] {
            let m = model(json, 3);
            assert!(m.block.is_some());
            let a = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            let b = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert_eq!(a, b);
            assert_eq!(a.len(), 20);
            assert!(a.iter().all(|v| v.is_finite()));
            let other = model(json, 4);
            assert_ne!(
                a,
                other.forward_batch(&mut other.new_state(), &TOKS).unwrap()
            );
        }
        // the checkpoint holds one copy of the block (under the first or the last use's name)
        let cfg = Zamba1Config::from_hf_config(ONE).unwrap();
        let src = synth(&cfg, 5, Style::First, false);
        let copies = src
            .0
            .keys()
            .filter(|k| k.ends_with("self_attn.q_proj.weight"))
            .count();
        assert_eq!(copies, 1);
        let (a, b) = (
            model_of(ONE, 5, Style::First, false),
            model_of(ONE, 5, Style::Last, false),
        );
        assert_eq!(
            a.forward_batch(&mut a.new_state(), &TOKS).unwrap(),
            b.forward_batch(&mut b.new_state(), &TOKS).unwrap()
        );
    }

    #[test]
    fn prefill_equals_token_by_token_and_spans_chunk_boundaries() {
        for json in [ONE, TWO] {
            let m = model(json, 7);
            let toks: Vec<usize> = (0..150).map(|i| (i * 7 + 3) % 20).collect();
            let mut a = m.new_state();
            let la = m.forward_batch(&mut a, &toks).unwrap();
            let mut b = m.new_state();
            let mut lb = vec![];
            for &t in &toks {
                lb = m.forward(&mut b, t).unwrap();
            }
            assert!(close(&la, &lb, 2e-3), "{json:.60}");
            assert_eq!((a.pos, b.pos), (150, 150));
            let (na, nb) = (m.forward(&mut a, 6).unwrap(), m.forward(&mut b, 6).unwrap());
            assert!(close(&na, &nb, 2e-3));
            assert!(la.iter().all(|v| v.is_finite()));
            // an uneven split of the same prompt gives the same answer
            let mut c = m.new_state();
            m.forward_batch(&mut c, &toks[..37]).unwrap();
            let lc = m.forward_batch(&mut c, &toks[37..]).unwrap();
            assert!(close(&lc, &lb, 2e-3));
        }
    }

    #[test]
    fn the_cache_grows_with_the_hybrid_layers_only() {
        let m = model(ONE, 2);
        let mut st = m.new_state();
        let ssm0 = st.ssm_bytes();
        assert_eq!(st.kv_bytes(), 0);
        m.forward_batch(&mut st, &TOKS[..4]).unwrap();
        let kv4 = st.kv_bytes();
        m.forward_batch(&mut st, &TOKS[4..]).unwrap();
        assert!(st.kv_bytes() > kv4);
        assert_eq!(st.ssm_bytes(), ssm0, "the recurrent state never grows");
        // per hybrid layer: positions × kv_dim × (k and v) × 4 bytes
        assert_eq!(st.kv_bytes(), 2 * TOKS.len() * 16 * 2 * 4);
        assert_eq!(st.bytes(), st.kv_bytes() + ssm0);
        assert_eq!(m.shared_uses(), 2);
        assert!(!m.is_hybrid(0) && m.is_hybrid(1) && m.is_hybrid(4) && !m.is_hybrid(9));
    }

    /// The first token of a conversation attends only to itself, so the whole network can be written
    /// out independently with plain loops (the per-head scan included).
    #[test]
    fn one_token_matches_a_hand_written_network() {
        let cfg = Zamba1Config::from_hf_config(ONE).unwrap();
        let src = synth(&cfg, 11, Style::First, false);
        let m = Zamba1Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
        let tok = 7usize;
        let got = m.forward(&mut m.new_state(), tok).unwrap();

        let (h, ff, di, n, r, hd) = (16usize, 24usize, 32usize, 4usize, 3usize, 16usize);
        let rd = |n: &str| src.read(n).unwrap();
        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let mv = |w: &[f32], cols: usize, v: &[f32]| -> Vec<f32> {
            w.chunks(cols).map(|row| dot(row, v)).collect()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let k = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
            x.iter().zip(w).map(|(a, b)| a * k * b).collect()
        };
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let gelu = |x: f32| 0.5 * x * (1.0 + libm_erf(x / 2f32.sqrt()));
        let emb = rd("model.embed_tokens.weight")[tok * h..(tok + 1) * h].to_vec();
        let mut x = emb.clone();
        let sp = "model.layers.1.shared_transf.";
        for i in 0..6 {
            let hybrid = cfg.hybrid_ids.contains(&i);
            let p = if hybrid {
                format!("model.layers.{i}.mamba_decoder.")
            } else {
                format!("model.layers.{i}.")
            };
            let mut inp = x.clone();
            if hybrid {
                let cat: Vec<f32> = x.iter().chain(&emb).copied().collect();
                let nn = rms(&cat, &rd(&format!("{sp}input_layernorm.weight")));
                let v = mv(&rd(&format!("{sp}self_attn.v_proj.weight")), 2 * h, &nn);
                // one position: softmax over one score is 1, so each query head returns its group's value
                let ctx: Vec<f32> = (0..4)
                    .flat_map(|hh| v[(hh / 2) * 8..(hh / 2 + 1) * 8].to_vec())
                    .collect();
                let o = mv(&rd(&format!("{sp}self_attn.o_proj.weight")), 32, &ctx);
                let n2 = rms(&o, &rd(&format!("{sp}pre_ff_layernorm.weight")));
                let g = mv(&rd(&format!("{sp}feed_forward.gate_proj.weight")), h, &n2);
                let u = mv(&rd(&format!("{sp}feed_forward.up_proj.weight")), h, &n2);
                let act: Vec<f32> = (0..ff).map(|k| gelu(g[k]) * u[k]).collect();
                let d = mv(&rd(&format!("{sp}feed_forward.down_proj.weight")), ff, &act);
                let t = mv(&rd(&format!("model.layers.{i}.linear.weight")), h, &d);
                inp.iter_mut().zip(&t).for_each(|(a, b)| *a += b);
            }
            let nx = rms(&inp, &rd(&format!("{p}input_layernorm.weight")));
            let xz = mv(&rd(&format!("{p}mamba.in_proj.weight")), h, &nx);
            let (cw, cb) = (
                rd(&format!("{p}mamba.conv1d.weight")),
                rd(&format!("{p}mamba.conv1d.bias")),
            );
            let xc: Vec<f32> = (0..di)
                .map(|c| silu(cb[c] + cw[c * 3 + 2] * xz[c]))
                .collect();
            let (xw, dw, db, dd) = (
                rd(&format!("{p}mamba.x_proj_weight")),
                rd(&format!("{p}mamba.dt_proj_weight")),
                rd(&format!("{p}mamba.dt_proj_bias")),
                rd(&format!("{p}mamba.D")),
            );
            let mut y = vec![0.0f32; di];
            for hh in 0..2 {
                let pw = r + 2 * n;
                let xh = &xc[hh * hd..(hh + 1) * hd];
                let dbc = mv(&xw[hh * pw * hd..(hh + 1) * pw * hd], hd, xh);
                let (dtr, bb, cc) = (&dbc[..r], &dbc[r..r + n], &dbc[r + n..]);
                for j in 0..hd {
                    let ch = hh * hd + j;
                    let dt = dot(&dw[(hh * hd + j) * r..(hh * hd + j + 1) * r], dtr) + db[ch];
                    let sp_dt = (1.0 + dt.exp()).ln();
                    // zero initial state: only the input term survives
                    let acc: f32 = (0..n).map(|s| sp_dt * bb[s] * xc[ch] * cc[s]).sum();
                    y[ch] = (acc + dd[ch] * xc[ch]) * silu(xz[di + ch]);
                }
            }
            let o = mv(&rd(&format!("{p}mamba.out_proj.weight")), di, &y);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        let nx = rms(&x, &rd("model.final_layernorm.weight"));
        let want = mv(&rd("lm_head.weight"), h, &nx);
        assert!(close(&got, &want, 1e-3), "{got:?}\n{want:?}");
    }
    /// An independent erf (series) for the oracle.
    fn libm_erf(x: f32) -> f32 {
        let x = f64::from(x);
        let mut sum = x;
        let mut term = x;
        for n in 1..60 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        (2.0 / std::f64::consts::PI.sqrt() * sum) as f32
    }

    #[test]
    fn the_heads_are_independent_and_every_use_runs_the_same_block() {
        // heads: changing head 1's x_proj leaves head 0's channels of the first token untouched
        let m = model(ONE, 6);
        let mut m2 = model(ONE, 6);
        let hd = 16;
        let pw = 3 + 8;
        m2.layers[0].mixer.x_proj[pw * hd] += 1.0; // first row of head 1
        let c = &m.cfg.mamba;
        let xz = rnd(&mut 9, 2 * c.d_inner, 1.0);
        let (mut y1, mut y2) = (vec![0.0; c.d_inner], vec![0.0; c.d_inner]);
        m.layers[0]
            .mixer
            .scan_token(c, &mut m.layers[0].mixer.new_state(c), &xz, &mut y1);
        m2.layers[0]
            .mixer
            .scan_token(c, &mut m2.layers[0].mixer.new_state(c), &xz, &mut y2);
        assert_eq!(y1[..hd], y2[..hd], "head 0 is unaffected");
        assert!(y1[hd..].iter().zip(&y2[hd..]).any(|(a, b)| a != b));
        // the shared block: two uses with equal caches and inputs give equal outputs
        let (x, emb) = (rnd(&mut 5, 16, 1.0), rnd(&mut 6, 16, 1.0));
        let run = |m: &Zamba1Model| m.run_shared(&mut Kv::default(), &x, &emb, 1, 0).unwrap();
        let a = run(&m);
        assert!(a.iter().all(|v| v.is_finite()));
        assert_eq!(a, run(&m));
        // changing the one stored copy moves the output of every use
        let mut w = model(ONE, 6);
        if let Some(Weight::Dense(v)) = w.block.as_mut().map(|b| &mut b.wo.w) {
            v[0] += 1.0;
        }
        assert_ne!(run(&w), a);
        let (la, lb) = (
            m.forward_batch(&mut m.new_state(), &TOKS).unwrap(),
            w.forward_batch(&mut w.new_state(), &TOKS).unwrap(),
        );
        assert_ne!(la, lb);
        // the concatenated embeddings matter: another embedding input changes the block's output
        let emb2 = rnd(&mut 7, 16, 1.0);
        assert_ne!(
            m.run_shared(&mut Kv::default(), &x, &emb2, 1, 0).unwrap(),
            a
        );
    }

    #[test]
    fn the_accelerator_gives_the_cpu_answer_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        for json in [ONE, TWO] {
            let mut m = model_of(json, 3, Style::First, true);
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
            m.attach_backend(Odd::new(2, 1.0, None));
            // (single-token products go through the device's matvec, which is what fails)
            let mut st = m.new_state();
            for (&t, want) in TOKS.iter().zip(&cpu_steps) {
                assert!(close(&m.forward(&mut st, t).unwrap(), want, 2e-3));
            }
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

    #[test]
    fn fork_branches_independently() {
        let m = model(TWO, 3);
        let mut a = m.new_state();
        m.forward_batch(&mut a, &TOKS[..5]).unwrap();
        let mut b = a.fork().unwrap();
        let (la, lb) = (m.forward(&mut a, 2).unwrap(), m.forward(&mut b, 2).unwrap());
        assert_eq!(la, lb);
        let lb2 = m.forward(&mut b, 8).unwrap();
        let la2 = m.forward(&mut a, 11).unwrap();
        assert_ne!(la2, lb2);
        assert_eq!((a.pos, b.pos), (7, 7));
    }

    #[test]
    fn bad_input_and_damaged_checkpoints_are_errors_not_panics() {
        let m = model(ONE, 4);
        let mut st = m.new_state();
        assert_eq!(m.forward_batch(&mut st, &[]), Err(ModelError::NoTokens));
        assert_eq!(
            m.forward_batch(&mut st, &[1, 999]),
            Err(ModelError::Token(999))
        );
        let long: Vec<usize> = vec![1; 161];
        assert_eq!(
            m.forward_batch(&mut m.new_state(), &long),
            Err(ModelError::ContextFull(160))
        );
        // a state from another model
        let other = model(TWO, 4);
        assert!(m.forward(&mut other.new_state(), 1).is_err());

        let cfg = Zamba1Config::from_hf_config(ONE).unwrap();
        let good = synth(&cfg, 4, Style::First, false);
        for victim in [
            "model.layers.2.mamba.A_log",
            "model.layers.2.mamba.x_proj_weight",
            "model.layers.0.mamba.dt_proj_bias",
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.shared_transf.self_attn.k_proj.weight",
            "model.layers.1.shared_transf.input_layernorm.weight",
            "model.layers.1.shared_transf.feed_forward.up_proj.weight",
            "model.layers.4.linear.weight",
            "model.layers.4.mamba_decoder.mamba.out_proj.weight",
            "model.final_layernorm.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            let mut missing = MapSource(good.0.clone());
            if missing.0.remove(victim).is_some() && victim != "lm_head.weight" {
                assert!(
                    Zamba1Model::load(cfg.clone(), &missing, LoadOptions::default()).is_err(),
                    "missing {victim}"
                );
            }
            let mut short = MapSource(good.0.clone());
            if let Some(v) = short.0.get_mut(victim) {
                v.pop();
                assert!(
                    Zamba1Model::load(cfg.clone(), &short, LoadOptions::default()).is_err(),
                    "truncated {victim}"
                );
            }
        }
        // a missing head means "tied", which is fine; a configuration that promises more tokens is not
        let mut c2 = cfg.clone();
        c2.vocab = 999;
        assert!(Zamba1Model::load(c2, &good, LoadOptions::default()).is_err());
        // non-finite weights flow through as NaN logits, never a panic
        let mut nan = MapSource(good.0.clone());
        nan.0
            .get_mut("model.layers.0.mamba.in_proj.weight")
            .unwrap()[0] = f32::NAN;
        let mn = Zamba1Model::load(cfg, &nan, LoadOptions::default()).unwrap();
        let _ = mn.forward_batch(&mut mn.new_state(), &TOKS);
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
    fn loads_from_a_safetensors_folder_and_works_through_the_common_trait() {
        use crate::family::generate;
        use crate::loader::SafeTensors;
        use crate::model::{GenerateOptions, Sampler};
        let d = std::env::temp_dir().join(format!("engine-zamba1-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let cfg = Zamba1Config::from_hf_config(ONE).unwrap();
        let src = synth(&cfg, 8, Style::First, true);
        write_st(&d.join("model.safetensors"), &src.0);
        std::fs::write(d.join("config.json"), ONE).unwrap();
        let st = SafeTensors::open(&d).unwrap();
        let m = Zamba1Model::load(cfg.clone(), &st, LoadOptions::default()).unwrap();
        let direct = Zamba1Model::load(cfg, &src, LoadOptions::default()).unwrap();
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
        assert_eq!(
            (LanguageModel::vocab_size(&m), LanguageModel::context(&m)),
            (20, 160)
        );
        // a damaged file is an error
        let full = std::fs::read(d.join("model.safetensors")).unwrap();
        std::fs::write(d.join("model.safetensors"), &full[..full.len() / 2]).unwrap();
        assert!(
            SafeTensors::open(&d)
                .and_then(|s| Zamba1Model::load(
                    Zamba1Config::from_hf_config(ONE).unwrap(),
                    &s,
                    LoadOptions::default()
                )
                .map_err(|e| LoadError::Format(e.to_string())))
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
