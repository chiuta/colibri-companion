//! Zamba2 (Zyphra): a backbone of Mamba-2 blocks with one or two *shared* attention + MLP blocks that
//! are applied at fixed places of the stack.
//!
//! Written clean-room from the published architecture (the Hugging Face `Zamba2` model and its
//! `config.json`); no code of another engine was read.
//!
//! Every layer of the backbone is a Mamba-2 block `x += mamba(norm(x + t))`, where `t` is zero for a
//! plain layer. At the layers listed in `hybrid_layer_ids` (the "hybrid" layers) the shared block is
//! run first and `t = linear(shared(x, embeddings))`:
//!
//! * the block's input is the concatenation `[x, embeddings]` (2 × hidden; `embeddings` is the
//!   original token embedding, unchanged by the layers), RMS-normed;
//! * attention with `heads × attention_head_dim` wide queries (keys and values likewise, `kv_heads`
//!   of them), score scale `(attention_head_dim / 2)^-0.5`, optional RoPE (`use_mem_rope`), a
//!   KV cache of its own **per use**;
//! * the attention output goes through `pre_ff_layernorm` and a gated MLP (`gate_up_proj`, activation
//!   `hidden_act`, `down_proj`); there is no residual connection inside the block;
//! * every *use* of a block (the `j`-th hybrid layer uses block `j % num_mem_blocks`) adds low-rank
//!   (LoRA) terms `B·A·input` to the `gate_up_proj` product and, with `use_shared_attention_adapter`,
//!   to the `q`, `k` and `v` products. The base weights are stored once; only the adapters differ.
//! * the block's output is mapped by a per-use `linear` (hidden × hidden) before it enters the stream.
//!
//! The Mamba-2 mixers are those of [`crate::ssm`]; the state is a KV cache per hybrid layer plus one
//! small recurrent state per layer.
//!
//! What is **not** here: original Zamba (`model_type` `zamba`, Mamba-1 based with multi-head SSM
//! parameters; refused with a clear error), biased linear layers (`add_bias_linear`), GGUF files, and
//! quantised Mamba weights (the mixers hold dense f32; the other matrices follow [`LoadOptions`]).
//! A recurrent state cannot be truncated, so there is no prefix reuse: start a new state.
//!
//! Provenance: configuration keys and tensor names are written from memory of the public
//! `Zamba2ForCausalLM` layout and were checked only against synthetic checkpoints made with the same
//! names; no real Zamba2 file was available. Several tensor locations are tried for the shared block
//! because checkpoints store tied copies under different names.
use crate::backend::Backend;
use crate::family::{FamilyError, LanguageModel};
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use crate::ops::rmsnorm;
use crate::ssm::{Mamba2, Mamba2Config, Mamba2State, MambaNames};
use serde_json::Value;
use std::sync::Arc;

/// Tokens per pass through the layers (bounds the scratch memory of a long prompt).
const CHUNK: usize = 64;
const MAX_LAYERS: usize = 4096;
const MAX_DIM: u64 = 1 << 22;
const MAX_BLOCKS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// Exact (erf) GELU: `gelu`.
    Gelu,
    /// Tanh approximation: `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`.
    GeluTanh,
    Silu,
}
impl Act {
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Silu => crate::ops::silu(x),
            Act::GeluTanh => {
                0.5 * x
                    * (1.0 + crate::simd::rmath::tanh(0.797_884_6 * (x + 0.044_715 * x * x * x)))
            }
            Act::Gelu => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
        }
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

#[derive(Clone, Debug, PartialEq)]
pub struct ZambaConfig {
    pub hidden: usize,
    /// 0 when the configuration does not say (the embedding table decides).
    pub vocab: usize,
    pub layers: usize,
    /// Layers that run the shared block first, ascending.
    pub hybrid_ids: Vec<usize>,
    pub num_mem_blocks: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub adapter_rank: usize,
    /// LoRA adapters on the attention projections too (the MLP always has them).
    pub attn_adapter: bool,
    pub use_rope: bool,
    pub rope_theta: f64,
    pub eps: f32,
    pub act: Act,
    pub context: usize,
    pub mamba: Mamba2Config,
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

impl ZambaConfig {
    /// From a Hugging Face `config.json` of a Zamba2 model.
    pub fn from_hf_config(json: &str) -> Result<ZambaConfig, FamilyError> {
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
            "zamba2" => {}
            "zamba" => {
                return Err(FamilyError::Unsupported(
                    "the original Zamba (Mamba-1 with multi-head state-space parameters) is not implemented; only Zamba2 is".into(),
                ));
            }
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "model type `{other}` is not a Zamba2 model"
                )));
            }
        }
        if bget(c, "add_bias_linear", false) {
            return Err(FamilyError::Unsupported(
                "Zamba2 with biased linear layers (`add_bias_linear`) is not implemented".into(),
            ));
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
        if heads % kv_heads != 0 {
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
                if attn_hidden % heads != 0 {
                    return cfg_err("attention_hidden_size is not a multiple of the head count");
                }
                attn_hidden / heads
            }
        };
        let ffn = dim("intermediate_size", need(&["intermediate_size"])?)?;
        let num_mem_blocks = uget(c, &["num_mem_blocks"]).unwrap_or(1) as usize;
        if num_mem_blocks == 0 || num_mem_blocks > MAX_BLOCKS {
            return cfg_err(format!("num_mem_blocks = {num_mem_blocks} is out of range"));
        }
        let adapter_rank = dim("adapter_rank", uget(c, &["adapter_rank"]).unwrap_or(128))?;
        let eps = fget(c, &["rms_norm_eps"]).unwrap_or(1e-5) as f32;
        if !(eps.is_finite() && eps >= 0.0) {
            return cfg_err("rms_norm_eps is not a valid number");
        }
        let use_rope = bget(c, "use_mem_rope", false);
        if use_rope && head_dim % 2 != 0 {
            return cfg_err("attention_head_dim must be even to use rotary embeddings");
        }
        let rope_theta = fget(c, &["rope_theta"]).unwrap_or(10_000.0);
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return cfg_err("rope_theta is not a valid number");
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

        // which layers are hybrid
        let mut ids: Vec<usize> = vec![];
        if let Some(a) = c.get("hybrid_layer_ids").and_then(Value::as_array) {
            for v in a {
                ids.push(v.as_u64().map(|v| v as usize).ok_or_else(|| {
                    FamilyError::Config("hybrid_layer_ids holds a non-number".into())
                })?);
            }
        } else if let Some(a) = c.get("layers_block_type").and_then(Value::as_array) {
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
            return cfg_err(
                "the model description has neither `hybrid_layer_ids` nor `layers_block_type`",
            );
        }
        if ids.windows(2).any(|w| w[0] >= w[1]) || ids.iter().any(|&i| i >= layers) {
            return cfg_err("hybrid_layer_ids must be ascending and name existing layers");
        }

        // the Mamba-2 mixers
        let expand = uget(c, &["mamba_expand"]).unwrap_or(2) as usize;
        let n_heads = dim("n_mamba_heads", uget(c, &["n_mamba_heads"]).unwrap_or(8))?;
        let d_inner = hidden
            .checked_mul(expand)
            .filter(|&n| n > 0 && n as u64 <= MAX_DIM)
            .ok_or_else(|| FamilyError::Config("mamba_expand is out of range".into()))?;
        let head_dim_m = match uget(c, &["mamba_headdim"]) {
            Some(d) => dim("mamba_headdim", d)?,
            None => {
                if d_inner % n_heads != 0 {
                    return cfg_err("the Mamba inner size is not a multiple of n_mamba_heads");
                }
                d_inner / n_heads
            }
        };
        if n_heads * head_dim_m != d_inner {
            return cfg_err(format!(
                "n_mamba_heads × mamba_headdim = {} but mamba_expand × hidden_size = {d_inner}",
                n_heads * head_dim_m
            ));
        }
        let mamba = Mamba2Config {
            d_model: hidden,
            n_heads,
            head_dim: head_dim_m,
            d_state: dim("mamba_d_state", uget(c, &["mamba_d_state"]).unwrap_or(64))?,
            n_groups: dim("mamba_ngroups", uget(c, &["mamba_ngroups"]).unwrap_or(1))?,
            d_conv: dim("mamba_d_conv", uget(c, &["mamba_d_conv"]).unwrap_or(4))?,
            conv_bias: bget(c, "use_conv_bias", true),
            bias: false,
            norm_eps: eps,
            norm_before_gate: false,
            chunk_size: dim("chunk_size", uget(c, &["chunk_size"]).unwrap_or(256))?,
        };
        let cfg = ZambaConfig {
            hidden,
            vocab,
            layers,
            hybrid_ids: ids,
            num_mem_blocks,
            heads,
            kv_heads,
            head_dim,
            ffn,
            adapter_rank,
            attn_adapter: bget(c, "use_shared_attention_adapter", false),
            use_rope,
            rope_theta,
            eps,
            act,
            context,
            mamba,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Number of times a shared block is used.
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
        if self.num_mem_blocks == 0 || self.num_mem_blocks > MAX_BLOCKS {
            return cfg_err("num_mem_blocks is out of range");
        }
        for (n, v) in [
            ("hidden_size", self.hidden),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.ffn),
            ("adapter_rank", self.adapter_rank),
        ] {
            dim(n, v as u64)?;
        }
        if self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
            return cfg_err("heads is not a multiple of kv_heads");
        }
        if self.use_rope && !self.head_dim.is_multiple_of(2) {
            return cfg_err("attention_head_dim must be even to use rotary embeddings");
        }
        if self.mamba.d_model != self.hidden {
            return cfg_err("the Mamba mixer and the model disagree on the hidden size");
        }
        self.mamba
            .validate()
            .map_err(|e| FamilyError::Config(e.to_string()))?;
        let big = (2 * self.hidden)
            .checked_mul(self.q_dim().max(2 * self.ffn))
            .and_then(|n| n.checked_mul(self.num_mem_blocks));
        if big.is_none_or(|n| n > (1 << 40)) {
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

/// One use of a block's low-rank correction `B · (A · x)`.
struct Adapter {
    a: Lin,
    b: Lin,
}
impl Adapter {
    fn add_to(&self, x: &[f32], b: usize, nt: usize, out: &mut [f32]) -> Result<(), ModelError> {
        let mid = self.a.apply(x, b, nt)?;
        let d = self.b.apply(&mid, b, nt)?;
        out.iter_mut().zip(&d).for_each(|(o, d)| *o += d);
        Ok(())
    }
}

/// A shared attention + MLP block: stored once, used at several layers.
struct SharedBlock {
    ln_in: Vec<f32>,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    ln_ff: Vec<f32>,
    gate_up: Lin,
    down: Lin,
    /// Indexed by use (invocation); `None` for the uses that belong to another block, and empty
    /// when the model has no attention adapters.
    q_ad: Vec<Option<Adapter>>,
    k_ad: Vec<Option<Adapter>>,
    v_ad: Vec<Option<Adapter>>,
    gu_ad: Vec<Option<Adapter>>,
}

struct Layer {
    ln: Vec<f32>,
    mamba: Mamba2,
    /// Hybrid layers: `(use index, block index, linear)`.
    hybrid: Option<(usize, usize, Lin)>,
}

pub struct ZambaModel {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    cfg: ZambaConfig,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    /// `None` = tied to the embedding table.
    head: Option<Weight>,
    blocks: Vec<SharedBlock>,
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
pub struct ZambaState {
    kv: Vec<Kv>,
    ssm: Vec<Mamba2State>,
    pub pos: usize,
}
impl ZambaState {
    /// Bytes held: grows with the context through the shared block's caches only.
    pub fn bytes(&self) -> usize {
        self.kv_bytes() + self.ssm_bytes()
    }
    pub fn kv_bytes(&self) -> usize {
        self.kv.iter().map(|k| 4 * (k.k.len() + k.v.len())).sum()
    }
    /// Bytes of the recurrent part, which never grows.
    pub fn ssm_bytes(&self) -> usize {
        self.ssm.iter().map(Mamba2State::bytes).sum()
    }
    /// An independent copy (for branching conversations, beam search).
    pub fn fork(&self) -> Result<ZambaState, ModelError> {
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

impl ZambaModel {
    /// Load every layer from a Hugging Face style checkpoint.
    pub fn load(
        cfg: ZambaConfig,
        src: &dyn TensorSource,
        opts: LoadOptions,
    ) -> Result<ZambaModel, FamilyError> {
        cfg.validate()?;
        let h = cfg.hidden;
        let nmem = cfg.num_mem_blocks;
        let n_inv = cfg.invocations();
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

        // the shared blocks (only those that are used)
        let used = nmem.min(n_inv);
        let mut blocks = Vec::with_capacity(used);
        for k in 0..used {
            let mut prefixes = vec![format!("model.blocks.{k}.")];
            for (j, &id) in cfg.hybrid_ids.iter().enumerate() {
                if j % nmem == k {
                    prefixes.push(format!("model.layers.{id}.shared_transformer."));
                }
            }
            let names =
                |s: &str| -> Vec<String> { prefixes.iter().map(|p| format!("{p}{s}")).collect() };
            let (qd, kd, ff, r) = (cfg.q_dim(), cfg.kv_dim(), cfg.ffn, cfg.adapter_rank);
            let ad = |a: &str, rows: usize, cols: usize| -> Result<Option<Adapter>, FamilyError> {
                Ok(Some(Adapter {
                    a: read_lin(src, &names(&format!("{a}.0.weight")), r, cols, opts)?,
                    b: read_lin(src, &names(&format!("{a}.1.weight")), rows, r, opts)?,
                }))
            };
            let mut q_ad = vec![];
            let mut k_ad = vec![];
            let mut v_ad = vec![];
            let mut gu_ad = vec![];
            for j in 0..n_inv {
                let mine = j % nmem == k;
                if cfg.attn_adapter {
                    let none = |mine: bool| -> Result<Option<Adapter>, FamilyError> {
                        let _ = mine;
                        Ok(None)
                    };
                    if mine {
                        q_ad.push(ad(
                            &format!("self_attn.linear_q_adapter_list.{j}"),
                            qd,
                            2 * h,
                        )?);
                        k_ad.push(ad(
                            &format!("self_attn.linear_k_adapter_list.{j}"),
                            kd,
                            2 * h,
                        )?);
                        v_ad.push(ad(
                            &format!("self_attn.linear_v_adapter_list.{j}"),
                            kd,
                            2 * h,
                        )?);
                    } else {
                        q_ad.push(none(false)?);
                        k_ad.push(none(false)?);
                        v_ad.push(none(false)?);
                    }
                }
                gu_ad.push(if mine {
                    ad(
                        &format!("feed_forward.gate_up_proj_adapter_list.{j}"),
                        2 * ff,
                        h,
                    )?
                } else {
                    None
                });
            }
            blocks.push(SharedBlock {
                ln_in: read_vec(src, &names("input_layernorm.weight"), 2 * h)?,
                wq: read_lin(src, &names("self_attn.q_proj.weight"), qd, 2 * h, opts)?,
                wk: read_lin(src, &names("self_attn.k_proj.weight"), kd, 2 * h, opts)?,
                wv: read_lin(src, &names("self_attn.v_proj.weight"), kd, 2 * h, opts)?,
                wo: read_lin(src, &names("self_attn.o_proj.weight"), h, qd, opts)?,
                ln_ff: read_vec(src, &names("pre_ff_layernorm.weight"), h)?,
                gate_up: read_lin(
                    src,
                    &names("feed_forward.gate_up_proj.weight"),
                    2 * ff,
                    h,
                    opts,
                )?,
                down: read_lin(src, &names("feed_forward.down_proj.weight"), h, ff, opts)?,
                q_ad,
                k_ad,
                v_ad,
                gu_ad,
            });
        }

        // the backbone
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut next_use = 0usize;
        for i in 0..cfg.layers {
            let is_hybrid = cfg.hybrid_ids.binary_search(&i).is_ok();
            let prefixes: Vec<String> = if is_hybrid {
                vec![
                    format!("model.layers.{i}.mamba_decoder."),
                    format!("model.mamba_layers.{i}."),
                ]
            } else {
                vec![
                    format!("model.layers.{i}."),
                    format!("model.mamba_layers.{i}."),
                ]
            };
            let names =
                |s: &str| -> Vec<String> { prefixes.iter().map(|p| format!("{p}{s}")).collect() };
            let p = prefixes
                .iter()
                .find(|p| src.has(&format!("{p}mamba.in_proj.weight")))
                .unwrap_or(&prefixes[0])
                .clone();
            let n = |s: &str| format!("{p}mamba.{s}");
            let mn = MambaNames {
                in_proj: n("in_proj.weight"),
                in_bias: String::new(),
                conv_w: n("conv1d.weight"),
                conv_b: if cfg.mamba.conv_bias {
                    n("conv1d.bias")
                } else {
                    String::new()
                },
                x_proj: String::new(),
                dt_proj: String::new(),
                dt_bias: n("dt_bias"),
                a: n("A_log"),
                d: n("D"),
                out_proj: n("out_proj.weight"),
                out_bias: String::new(),
                norm: n("norm.weight"),
            };
            let mamba = Mamba2::load(cfg.mamba.clone(), src, &mn, false)?;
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
                Some((j, j % nmem, lin))
            } else {
                None
            };
            layers.push(Layer {
                ln: read_vec(src, &names("input_layernorm.weight"), h)?,
                mamba,
                hybrid,
            });
        }
        Ok(ZambaModel {
            reg: Default::default(),
            cfg,
            embed,
            final_norm,
            head,
            blocks,
            layers,
            vocab,
            threads: opts.threads,
        })
    }

    pub fn config(&self) -> &ZambaConfig {
        &self.cfg
    }
    pub fn hidden(&self) -> usize {
        self.cfg.hidden
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// How many distinct shared blocks are stored.
    pub fn shared_blocks(&self) -> usize {
        self.blocks.len()
    }
    /// The shared block layer `layer` uses (`None` for a plain Mamba layer).
    pub fn block_of(&self, layer: usize) -> Option<usize> {
        self.layers.get(layer)?.hybrid.as_ref().map(|h| h.1)
    }

    /// Put the big matrices on `be` (the Mamba projections, the shared blocks once, the adapters and
    /// the per-use linears); never fails — the report says what happened and whatever the device does
    /// not take stays on the CPU. A device that fails while running is switched off and the products
    /// fall back to the CPU (see [`ZambaModel::accel_failure`]).
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> crate::accel::AttachReport {
        self.reg = Default::default();
        let mut mats: Vec<(&[f32], usize)> = vec![];
        for l in &self.layers {
            mats.extend(l.mamba.matrices());
            mats.extend(l.hybrid.iter().filter_map(|h| h.2.dense()));
        }
        for b in &self.blocks {
            for l in [&b.wq, &b.wk, &b.wv, &b.wo, &b.gate_up, &b.down] {
                mats.extend(l.dense());
            }
            for list in [&b.q_ad, &b.k_ad, &b.v_ad, &b.gu_ad] {
                for a in list.iter().flatten() {
                    mats.extend(a.a.dense());
                    mats.extend(a.b.dense());
                }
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

    pub fn new_state(&self) -> ZambaState {
        ZambaState {
            kv: vec![Kv::default(); self.cfg.invocations()],
            ssm: self.layers.iter().map(|l| l.mamba.new_state()).collect(),
            pos: 0,
        }
    }

    pub fn forward(&self, st: &mut ZambaState, token: usize) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(st, &[token])
    }

    /// Process `tokens` (continuing from `st`) and return the logits of the last one. Equal, within
    /// rounding, to calling [`ZambaModel::forward`] for each token.
    pub fn forward_batch(
        &self,
        st: &mut ZambaState,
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

    fn run_chunk(&self, st: &mut ZambaState, toks: &[usize]) -> Result<Vec<f32>, ModelError> {
        let (h, b) = (self.cfg.hidden, toks.len());
        let mut emb = vec![0.0f32; b * h];
        for (t, &tok) in toks.iter().enumerate() {
            emb[t * h..(t + 1) * h].copy_from_slice(&self.embed[tok * h..(tok + 1) * h]);
        }
        let mut x = emb.clone();
        let pos0 = st.pos;
        for (li, l) in self.layers.iter().enumerate() {
            let tr = match &l.hybrid {
                Some((j, bi, lin)) => {
                    let o = self.run_shared(*bi, *j, &mut st.kv[*j], &x, &emb, b, pos0)?;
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
            None => crate::ops::matvec(&self.embed, h, &nx, &mut logits),
        }
        Ok(logits)
    }

    /// `x += mamba(norm(x + t))`.
    fn mamba_layer(
        &self,
        l: &Layer,
        s: &mut Mamba2State,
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
            .mamba
            .prefill(s, &normed)
            .map_err(|e| ModelError::Shape(e.to_string()))?;
        x.iter_mut().zip(&out).for_each(|(a, o)| *a += o);
        Ok(())
    }

    /// The shared block, use `j` of block `bi`, for `b` tokens at positions `pos0..`; returns `b × hidden`.
    #[allow(clippy::too_many_arguments)]
    fn run_shared(
        &self,
        bi: usize,
        j: usize,
        kv: &mut Kv,
        x: &[f32],
        emb: &[f32],
        b: usize,
        pos0: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nt) = (c.hidden, self.threads);
        let blk = &self.blocks[bi];
        let mut n = vec![0.0f32; b * 2 * h];
        let mut cat = vec![0.0f32; 2 * h];
        for t in 0..b {
            cat[..h].copy_from_slice(&x[t * h..(t + 1) * h]);
            cat[h..].copy_from_slice(&emb[t * h..(t + 1) * h]);
            rmsnorm(&cat, &blk.ln_in, c.eps, &mut n[t * 2 * h..(t + 1) * 2 * h]);
        }
        let proj = |w: &Lin, ad: &[Option<Adapter>]| -> Result<Vec<f32>, ModelError> {
            let mut o = w.apply(&n, b, nt)?;
            if let Some(Some(a)) = ad.get(j) {
                a.add_to(&n, b, nt, &mut o)?;
            }
            Ok(o)
        };
        let mut q = proj(&blk.wq, &blk.q_ad)?;
        let mut k = proj(&blk.wk, &blk.k_ad)?;
        let v = proj(&blk.wv, &blk.v_ad)?;
        let (hd, qd, kd) = (c.head_dim, c.q_dim(), c.kv_dim());
        if c.use_rope {
            for t in 0..b {
                let pos = pos0 + t;
                for head in q[t * qd..(t + 1) * qd].chunks_exact_mut(hd) {
                    crate::ops::rope(head, pos, c.rope_theta);
                }
                for head in k[t * kd..(t + 1) * kd].chunks_exact_mut(hd) {
                    crate::ops::rope(head, pos, c.rope_theta);
                }
            }
        }
        if kv.k.len() != pos0 * kd || kv.v.len() != pos0 * kd {
            return Err(ModelError::Shape(
                "the key/value cache does not match the position".into(),
            ));
        }
        kv.k.extend_from_slice(&k);
        kv.v.extend_from_slice(&v);
        // attention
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
        // pre-feed-forward norm, gated MLP with this use's adapter
        let mut n2 = vec![0.0f32; b * h];
        for (or, nr) in o.chunks_exact(h).zip(n2.chunks_exact_mut(h)) {
            rmsnorm(or, &blk.ln_ff, c.eps, nr);
        }
        let ff = c.ffn;
        let mut gu = blk.gate_up.apply(&n2, b, nt)?;
        if let Some(Some(a)) = blk.gu_ad.get(j) {
            a.add_to(&n2, b, nt, &mut gu)?;
        }
        let mut act = vec![0.0f32; b * ff];
        for (g, a) in gu.chunks_exact(2 * ff).zip(act.chunks_exact_mut(ff)) {
            for i in 0..ff {
                a[i] = c.act.apply(g[i]) * g[ff + i];
            }
        }
        blk.down.apply(&act, b, nt)
    }
}

fn read_embed(src: &dyn TensorSource, cfg: &ZambaConfig) -> Result<Vec<f32>, FamilyError> {
    let h = cfg.hidden;
    let e = src.read("model.embed_tokens.weight").map_err(load_err)?;
    if e.is_empty() || e.len() % h != 0 {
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

impl LanguageModel for ZambaModel {
    type State = ZambaState;
    fn new_state(&self) -> ZambaState {
        ZambaModel::new_state(self)
    }
    fn forward_batch(&self, st: &mut ZambaState, tokens: &[usize]) -> Result<Vec<f32>, ModelError> {
        ZambaModel::forward_batch(self, st, tokens)
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn context(&self) -> usize {
        self.cfg.context
    }
    fn position(&self, st: &ZambaState) -> usize {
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

    /// Two uses of one block, attention adapters, no rope.
    const ONE: &str = r#"{"model_type":"zamba2","hidden_size":16,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,
        "attention_head_dim":8,"intermediate_size":24,"vocab_size":20,"max_position_embeddings":160,"hybrid_layer_ids":[1,3],
        "num_mem_blocks":1,"adapter_rank":3,"use_shared_attention_adapter":true,"use_mem_rope":false,"hidden_act":"gelu",
        "n_mamba_heads":4,"mamba_headdim":8,"mamba_d_state":4,"mamba_d_conv":3,"mamba_ngroups":1,"chunk_size":4,"rms_norm_eps":1e-5}"#;
    /// Two blocks used three times, rope, MLP adapters only, tanh GELU.
    const TWO: &str = r#"{"model_type":"zamba2","hidden_size":16,"num_hidden_layers":5,"num_attention_heads":4,
        "intermediate_size":24,"vocab_size":20,"max_position_embeddings":200,"layers_block_type":["mamba","hybrid","hybrid","mamba","hybrid"],
        "num_mem_blocks":2,"adapter_rank":2,"use_shared_attention_adapter":false,"use_mem_rope":true,"rope_theta":10000.0,"hidden_act":"gelu_pytorch_tanh",
        "n_mamba_heads":2,"mamba_d_state":4,"mamba_d_conv":3,"mamba_ngroups":2,"chunk_size":8,"rms_norm_eps":1e-5}"#;

    /// Where the shared block's tensors are written.
    #[derive(Clone, Copy, PartialEq)]
    enum Style {
        /// `model.layers.<first use>.shared_transformer.` (tied copies stored once)
        Tied,
        /// `model.blocks.<k>.`
        Blocks,
    }

    fn synth(cfg: &ZambaConfig, seed: u64, style: Style, tied_head: bool) -> MapSource {
        let mut s = seed;
        let mut m: HashMap<String, Vec<f32>> = HashMap::new();
        let (h, ff, v, r) = (cfg.hidden, cfg.ffn, 20usize, cfg.adapter_rank);
        let (qd, kd) = (cfg.q_dim(), cfg.kv_dim());
        let mut put = |k: String, d: Vec<f32>| {
            m.insert(k, d);
        };
        put("model.embed_tokens.weight".into(), rnd(&mut s, v * h, 0.6));
        put("model.final_layernorm.weight".into(), norm_w(&mut s, h));
        if !tied_head {
            put("lm_head.weight".into(), rnd(&mut s, v * h, 0.6));
        }
        let mc = &cfg.mamba;
        let mut nuse = 0;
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
                rnd(&mut s, mc.proj_dim() * h, 0.6),
            );
            put(
                format!("{p}mamba.conv1d.weight"),
                rnd(&mut s, mc.conv_dim() * mc.d_conv, 0.8),
            );
            put(
                format!("{p}mamba.conv1d.bias"),
                rnd(&mut s, mc.conv_dim(), 0.2),
            );
            put(format!("{p}mamba.dt_bias"), rnd(&mut s, mc.n_heads, 0.6));
            put(format!("{p}mamba.A_log"), rnd(&mut s, mc.n_heads, 1.0));
            put(format!("{p}mamba.D"), norm_w(&mut s, mc.n_heads));
            put(
                format!("{p}mamba.norm.weight"),
                norm_w(&mut s, mc.d_inner()),
            );
            put(
                format!("{p}mamba.out_proj.weight"),
                rnd(&mut s, h * mc.d_inner(), 0.6),
            );
            if hybrid {
                put(
                    format!("model.layers.{i}.linear.weight"),
                    rnd(&mut s, h * h, 0.6),
                );
                nuse += 1;
            }
        }
        for k in 0..cfg.num_mem_blocks.min(nuse) {
            let first = cfg.hybrid_ids[k];
            let p = match style {
                Style::Tied => format!("model.layers.{first}.shared_transformer."),
                Style::Blocks => format!("model.blocks.{k}."),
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
                format!("{p}feed_forward.gate_up_proj.weight"),
                rnd(&mut s, 2 * ff * h, 0.5),
            );
            put(
                format!("{p}feed_forward.down_proj.weight"),
                rnd(&mut s, h * ff, 0.5),
            );
            for j in 0..nuse {
                if j % cfg.num_mem_blocks != k {
                    continue;
                }
                if cfg.attn_adapter {
                    for (nm, out) in [("q", qd), ("k", kd), ("v", kd)] {
                        let a = format!("{p}self_attn.linear_{nm}_adapter_list.{j}.");
                        put(format!("{a}0.weight"), rnd(&mut s, r * 2 * h, 0.8));
                        put(format!("{a}1.weight"), rnd(&mut s, out * r, 0.8));
                    }
                }
                let a = format!("{p}feed_forward.gate_up_proj_adapter_list.{j}.");
                put(format!("{a}0.weight"), rnd(&mut s, r * h, 0.8));
                put(format!("{a}1.weight"), rnd(&mut s, 2 * ff * r, 0.8));
            }
        }
        MapSource(m)
    }

    fn model_of(json: &str, seed: u64, style: Style, tied: bool) -> ZambaModel {
        let cfg = ZambaConfig::from_hf_config(json).unwrap();
        let src = synth(&cfg, seed, style, tied);
        ZambaModel::load(cfg, &src, LoadOptions::default()).unwrap()
    }
    fn model(json: &str, seed: u64) -> ZambaModel {
        model_of(json, seed, Style::Tied, false)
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
        let c = ZambaConfig::from_hf_config(ONE).unwrap();
        assert_eq!(c.hybrid_ids, [1, 3]);
        assert_eq!((c.num_mem_blocks, c.invocations()), (1, 2));
        assert_eq!(
            (c.heads, c.kv_heads, c.head_dim, c.q_dim(), c.kv_dim()),
            (4, 2, 8, 32, 16)
        );
        assert!(c.attn_adapter && !c.use_rope);
        assert_eq!(c.act, Act::Gelu);
        assert_eq!(
            (c.mamba.n_heads, c.mamba.head_dim, c.mamba.d_inner()),
            (4, 8, 32)
        );
        let t = ZambaConfig::from_hf_config(TWO).unwrap();
        assert_eq!(t.hybrid_ids, [1, 2, 4], "taken from layers_block_type");
        assert_eq!(t.head_dim, 8, "defaults to 2·hidden / heads");
        assert_eq!(
            t.mamba.head_dim, 16,
            "defaults to expand·hidden / n_mamba_heads"
        );
        assert!(t.use_rope && !t.attn_adapter);
        assert_eq!(t.act, Act::GeluTanh);
    }

    #[test]
    fn unusable_configs_are_errors_with_reasons() {
        assert!(matches!(
            ZambaConfig::from_hf_config(&ONE.replace("zamba2", "zamba")),
            Err(FamilyError::Unsupported(w)) if w.contains("original Zamba")
        ));
        assert!(matches!(
            ZambaConfig::from_hf_config(&ONE.replace("zamba2", "llama")),
            Err(FamilyError::Unsupported(_))
        ));
        assert!(matches!(
            ZambaConfig::from_hf_config(
                &ONE.replace("\"hidden_act\":\"gelu\"", "\"hidden_act\":\"relu2\"")
            ),
            Err(FamilyError::Unsupported(_))
        ));
        assert!(matches!(
            ZambaConfig::from_hf_config(&ONE.replace(
                "\"num_mem_blocks\":1",
                "\"num_mem_blocks\":1,\"add_bias_linear\":true"
            )),
            Err(FamilyError::Unsupported(_))
        ));
        for bad in [
            "[1]".to_string(),
            ONE.replace("[1,3]", "[3,1]"),
            ONE.replace("[1,3]", "[1,9]"),
            ONE.replace("\"hybrid_layer_ids\":[1,3],", ""),
            ONE.replace("\"num_hidden_layers\":4", "\"num_hidden_layers\":0"),
            ONE.replace("\"num_attention_heads\":4", "\"num_attention_heads\":3"),
            ONE.replace("\"num_mem_blocks\":1", "\"num_mem_blocks\":0"),
            ONE.replace("\"hidden_size\":16", "\"hidden_size\":99999999999"),
            ONE.replace("\"mamba_d_state\":4", "\"mamba_d_state\":0"),
            ONE.replace("\"mamba_headdim\":8", "\"mamba_headdim\":7"),
            ONE.replace("\"adapter_rank\":3", "\"adapter_rank\":0"),
            ONE.replace(
                "\"num_mem_blocks\":1",
                "\"num_mem_blocks\":1,\"attention_hidden_size\":16",
            ),
            TWO.replace("\"hybrid\",\"mamba\"", "\"hybrid\""),
            TWO.replace(
                "\"mamba\",\"hybrid\",\"hybrid\"",
                "\"mamba\",\"transformer\",\"hybrid\"",
            ),
        ] {
            assert!(ZambaConfig::from_hf_config(&bad).is_err(), "{bad:.80}");
        }
    }

    #[test]
    fn finite_deterministic_and_the_shared_block_is_stored_once() {
        for (json, nblocks) in [(ONE, 1), (TWO, 2)] {
            let m = model(json, 3);
            assert_eq!(m.shared_blocks(), nblocks);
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
        // both ways of naming the shared tensors load the same weights
        for json in [ONE, TWO] {
            let (a, b) = (
                model_of(json, 5, Style::Tied, false),
                model_of(json, 5, Style::Blocks, false),
            );
            assert_eq!(
                a.forward_batch(&mut a.new_state(), &TOKS).unwrap(),
                b.forward_batch(&mut b.new_state(), &TOKS).unwrap()
            );
        }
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
    fn position_matters_with_rope_and_the_context_grows_the_cache_only() {
        let m = model(TWO, 2);
        let mut st = m.new_state();
        let ssm0 = st.ssm_bytes();
        assert_eq!(st.kv_bytes(), 0);
        m.forward_batch(&mut st, &TOKS[..4]).unwrap();
        let kv4 = st.kv_bytes();
        m.forward_batch(&mut st, &TOKS[4..]).unwrap();
        assert!(st.kv_bytes() > kv4);
        assert_eq!(st.ssm_bytes(), ssm0, "the recurrent state never grows");
        // per hybrid layer: positions × kv_dim × (k and v) × 4 bytes
        assert_eq!(st.kv_bytes(), 3 * TOKS.len() * 32 * 2 * 4);
        // rope: the same tokens in another order of attention positions change the result
        let mut cfg = ZambaConfig::from_hf_config(TWO).unwrap();
        let src = synth(&cfg, 2, Style::Tied, false);
        let with = ZambaModel::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
        cfg.use_rope = false;
        let without = ZambaModel::load(cfg, &src, LoadOptions::default()).unwrap();
        let (a, b) = (
            with.forward_batch(&mut with.new_state(), &TOKS).unwrap(),
            without
                .forward_batch(&mut without.new_state(), &TOKS)
                .unwrap(),
        );
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-4));
        // a single token has position 0, where rotation is the identity
        let (a, b) = (
            with.forward(&mut with.new_state(), 5).unwrap(),
            without.forward(&mut without.new_state(), 5).unwrap(),
        );
        assert!(close(&a, &b, 1e-5));
    }

    /// The first token of a conversation attends only to itself, so the whole network can be written
    /// out independently with plain loops (Mamba mixers stepped one token, the shared block by hand).
    #[test]
    fn one_token_matches_a_hand_written_network() {
        let cfg = ZambaConfig::from_hf_config(ONE).unwrap();
        let src = synth(&cfg, 11, Style::Tied, false);
        let m = ZambaModel::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
        let tok = 7usize;
        let got = m.forward(&mut m.new_state(), tok).unwrap();

        let (h, ff) = (16usize, 24usize);
        let rd = |n: &str| src.read(n).unwrap();
        let mv = |w: &[f32], cols: usize, v: &[f32]| -> Vec<f32> {
            w.chunks(cols)
                .map(|r| r.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let k = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5).sqrt();
            x.iter().zip(w).map(|(a, b)| a * k * b).collect()
        };
        let gelu = |x: f32| 0.5 * x * (1.0 + libm_erf(x / 2f32.sqrt()));
        let emb = rd("model.embed_tokens.weight")[tok * h..(tok + 1) * h].to_vec();
        let mut x = emb.clone();
        let sp = "model.layers.1.shared_transformer.";
        for i in 0..4 {
            let hy = cfg.hybrid_ids.iter().position(|&l| l == i);
            let p = if hy.is_some() {
                format!("model.layers.{i}.mamba_decoder.")
            } else {
                format!("model.layers.{i}.")
            };
            let mut inp = x.clone();
            if let Some(j) = hy {
                let cat: Vec<f32> = x.iter().chain(&emb).copied().collect();
                let n = rms(&cat, &rd(&format!("{sp}input_layernorm.weight")));
                let lora = |nm: &str, base: &str| -> Vec<f32> {
                    let a = format!("{sp}self_attn.linear_{nm}_adapter_list.{j}.");
                    let mid = mv(&rd(&format!("{a}0.weight")), 2 * h, &n);
                    let ad = mv(&rd(&format!("{a}1.weight")), 3, &mid);
                    let mut o = mv(&rd(&format!("{sp}self_attn.{base}_proj.weight")), 2 * h, &n);
                    o.iter_mut().zip(&ad).for_each(|(a, b)| *a += b);
                    o
                };
                let v = lora("v", "v");
                // one position: softmax over one score is 1, so each query head returns its group's value
                let ctx: Vec<f32> = (0..4)
                    .flat_map(|hh| v[(hh / 2) * 8..(hh / 2 + 1) * 8].to_vec())
                    .collect();
                let o = mv(&rd(&format!("{sp}self_attn.o_proj.weight")), 32, &ctx);
                let n2 = rms(&o, &rd(&format!("{sp}pre_ff_layernorm.weight")));
                let a = format!("{sp}feed_forward.gate_up_proj_adapter_list.{j}.");
                let mut gu = mv(
                    &rd(&format!("{sp}feed_forward.gate_up_proj.weight")),
                    h,
                    &n2,
                );
                let mid = mv(&rd(&format!("{a}0.weight")), h, &n2);
                let ad = mv(&rd(&format!("{a}1.weight")), 3, &mid);
                gu.iter_mut().zip(&ad).for_each(|(a, b)| *a += b);
                let act: Vec<f32> = (0..ff).map(|k| gelu(gu[k]) * gu[ff + k]).collect();
                let d = mv(&rd(&format!("{sp}feed_forward.down_proj.weight")), ff, &act);
                let t = mv(&rd(&format!("model.layers.{i}.linear.weight")), h, &d);
                inp.iter_mut().zip(&t).for_each(|(a, b)| *a += b);
            }
            let names = MambaNames {
                in_proj: format!("{p}mamba.in_proj.weight"),
                in_bias: String::new(),
                conv_w: format!("{p}mamba.conv1d.weight"),
                conv_b: format!("{p}mamba.conv1d.bias"),
                x_proj: String::new(),
                dt_proj: String::new(),
                dt_bias: format!("{p}mamba.dt_bias"),
                a: format!("{p}mamba.A_log"),
                d: format!("{p}mamba.D"),
                out_proj: format!("{p}mamba.out_proj.weight"),
                out_bias: String::new(),
                norm: format!("{p}mamba.norm.weight"),
            };
            let mx = Mamba2::load(cfg.mamba.clone(), &src, &names, false).unwrap();
            let nx = rms(&inp, &rd(&format!("{p}input_layernorm.weight")));
            let o = mx.step(&mut mx.new_state(), &nx).unwrap();
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        let nx = rms(&x, &rd("model.final_layernorm.weight"));
        let want = mv(&rd("lm_head.weight"), h, &nx);
        assert!(close(&got, &want, 1e-3), "{got:?}\n{want:?}");
    }
    /// An independent erf (series / continued fraction) for the oracle.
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
    fn the_uses_share_the_weights_and_differ_only_by_their_adapters() {
        let m = model(ONE, 6);
        assert_eq!(
            (m.block_of(0), m.block_of(1), m.block_of(2), m.block_of(3)),
            (None, Some(0), None, Some(0))
        );
        let (x, emb) = (rnd(&mut 5, 16, 1.0), rnd(&mut 6, 16, 1.0));
        let run = |m: &ZambaModel, j: usize| {
            m.run_shared(0, j, &mut Kv::default(), &x, &emb, 1, 0)
                .unwrap()
        };
        let (a, b) = (run(&m, 0), run(&m, 1));
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(
            a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 1e-4),
            "adapters differ per use"
        );
        // same stored matrices: reading them through either use gives the same pointer
        assert_eq!(m.blocks.len(), 1);
        // zero the up-projection of every adapter: all uses then compute exactly the same thing
        let mut z = model(ONE, 6);
        let zb = &mut z.blocks[0];
        for list in [&mut zb.q_ad, &mut zb.k_ad, &mut zb.v_ad, &mut zb.gu_ad] {
            for ad in list.iter_mut().flatten() {
                if let Weight::Dense(w) = &mut ad.b.w {
                    w.fill(0.0);
                }
            }
        }
        assert_eq!(run(&z, 0), run(&z, 1));
        // changing the shared base weights moves both uses
        let mut w = model(ONE, 6);
        if let Weight::Dense(v) = &mut w.blocks[0].wo.w {
            v[0] += 1.0;
        }
        assert_ne!(run(&w, 0), a);
        assert_ne!(run(&w, 1), b);
        // two blocks: uses 0 and 2 belong to block 0, use 1 to block 1
        let t = model(TWO, 6);
        assert_eq!(
            (t.block_of(1), t.block_of(2), t.block_of(4)),
            (Some(0), Some(1), Some(0))
        );
        assert!(
            t.blocks[0].gu_ad[0].is_some()
                && t.blocks[0].gu_ad[1].is_none()
                && t.blocks[0].gu_ad[2].is_some()
        );
        assert!(t.blocks[1].gu_ad[0].is_none() && t.blocks[1].gu_ad[1].is_some());
    }

    #[test]
    fn the_accelerator_gives_the_cpu_answer_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        for json in [ONE, TWO] {
            let mut m = model_of(json, 3, Style::Tied, true);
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
            let on = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert!(close(&on, &cpu, 2e-3));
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

        let cfg = ZambaConfig::from_hf_config(ONE).unwrap();
        let good = synth(&cfg, 4, Style::Tied, false);
        for victim in [
            "model.layers.2.mamba.A_log",
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.shared_transformer.self_attn.k_proj.weight",
            "model.layers.1.shared_transformer.input_layernorm.weight",
            "model.layers.1.shared_transformer.self_attn.linear_v_adapter_list.3.1.weight",
            "model.layers.1.shared_transformer.feed_forward.gate_up_proj_adapter_list.0.0.weight",
            "model.layers.3.linear.weight",
            "model.layers.3.mamba_decoder.mamba.out_proj.weight",
            "model.final_layernorm.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            let mut missing = MapSource(good.0.clone());
            if missing.0.remove(victim).is_some() && victim != "lm_head.weight" {
                assert!(
                    ZambaModel::load(cfg.clone(), &missing, LoadOptions::default()).is_err(),
                    "missing {victim}"
                );
            }
            let mut short = MapSource(good.0.clone());
            if let Some(v) = short.0.get_mut(victim) {
                v.pop();
                assert!(
                    ZambaModel::load(cfg.clone(), &short, LoadOptions::default()).is_err(),
                    "truncated {victim}"
                );
            }
        }
        // a missing head means "tied", which is fine; a configuration that promises more tokens is not
        let mut c2 = cfg.clone();
        c2.vocab = 999;
        assert!(ZambaModel::load(c2, &good, LoadOptions::default()).is_err());
        // non-finite weights flow through as NaN logits, never a panic
        let mut nan = MapSource(good.0.clone());
        nan.0
            .get_mut("model.layers.0.mamba.in_proj.weight")
            .unwrap()[0] = f32::NAN;
        let mn = ZambaModel::load(cfg, &nan, LoadOptions::default()).unwrap();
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
        let d = std::env::temp_dir().join(format!("engine-zamba-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let cfg = ZambaConfig::from_hf_config(TWO).unwrap();
        let src = synth(&cfg, 8, Style::Tied, true);
        write_st(&d.join("model.safetensors"), &src.0);
        std::fs::write(d.join("config.json"), TWO).unwrap();
        let st = SafeTensors::open(&d).unwrap();
        let m = ZambaModel::load(cfg.clone(), &st, LoadOptions::default()).unwrap();
        let direct = ZambaModel::load(cfg, &src, LoadOptions::default()).unwrap();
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
            (20, 200)
        );
        // a damaged file is an error
        let full = std::fs::read(d.join("model.safetensors")).unwrap();
        std::fs::write(d.join("model.safetensors"), &full[..full.len() / 2]).unwrap();
        assert!(
            SafeTensors::open(&d)
                .and_then(|s| ZambaModel::load(
                    ZambaConfig::from_hf_config(TWO).unwrap(),
                    &s,
                    LoadOptions::default()
                )
                .map_err(|e| LoadError::Format(e.to_string())))
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
