//! A generic layered decoder for four hybrid families that mix attention with state-space,
//! short-convolution and mixture-of-experts blocks: **Falcon-H1**, **GraniteMoeHybrid** (Granite 4),
//! **Nemotron-H** and **LFM2** (Liquid).
//!
//! Written clean-room from the published architectures (the Hugging Face model classes and their
//! `config.json` files); no code of another inference engine was read.
//!
//! Every layer is a list of *stages*; a stage is `x += residual · Σ op(norm(x))`, where the ops of one
//! stage all see the same normed input (this is how Falcon-H1 runs attention and Mamba-2 in
//! parallel, and how Granite adds a shared MLP to the routed experts). The ops are
//!
//! * [`Op::Mamba`]: the Mamba-2 mixer of [`crate::ssm`] (any muP input scaling is folded into its
//!   input projection at load time, the output scaling is applied here);
//! * [`Op::Attn`]: grouped-query attention with an optional bias, key multiplier, per-head q/k RMS
//!   norms (LFM2), RoPE or none (Granite 4 and Nemotron-H have no positional embedding);
//! * [`Op::Conv`]: the LFM2 gated short convolution `out(C · conv(B · x))`;
//! * [`Op::Mlp`]: a gated (`up · act(gate)`) or plain (`act(up)`, squared ReLU for Nemotron-H) MLP;
//! * [`Op::Moe`]: routed experts, either Granite style (softmax over the top-k logits) or the
//!   Nemotron-H style (sigmoid scores, a selection-only correction bias, optional group-limited
//!   selection, normalised weights times a scale).
//!
//! | family | layer | stages |
//! |---|---|---|
//! | Falcon-H1 | every layer | `[Mamba ∥ Attn]`, then `Mlp` |
//! | GraniteMoeHybrid | `mamba` / `attention` per `layer_types` | the mixer, then `Moe + shared Mlp` |
//! | Nemotron-H | `M` `*` `-` `E` per `hybrid_override_pattern` | one op: Mamba, Attn, Mlp, `Moe + shared Mlp` |
//! | LFM2 | `conv` / `full_attention` per `layer_types` or `full_attn_idxs` | `Conv` or `Attn`, then `Mlp` |
//!
//! The per-conversation state is a KV cache per attention layer, a [`Mamba2State`] per Mamba layer
//! and the last `L-1` inputs of the short convolution per LFM2 conv layer. A recurrent state cannot
//! be truncated, so there is no prefix reuse: start a new state.
//!
//! What is **not** here: GGUF files (the tensor names of the GGUF conversions were not available to
//! check), Falcon-H1 with `mamba_rms_norm = false` and Nemotron-H with a latent MoE
//! (`moe_latent_size`), exact GELU, and quantised Mamba weights (the mixers hold dense f32; the other
//! matrices follow [`LoadOptions`]; stacked Granite experts are always dense f32).
//!
//! Provenance: configuration keys, tensor names and formulas are written from the public Hugging Face
//! layouts and were checked only against synthetic checkpoints made with the same names; no real
//! checkpoint of these families was available.
use crate::backend::Backend;
use crate::family::{FamilyError, LanguageModel};
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use crate::ops::rmsnorm;
use crate::ssm::{Mamba2, Mamba2Config, Mamba2State, Mamba2Weights};
use serde_json::Value;
use std::sync::Arc;

/// Tokens per pass through the layers (bounds the scratch memory of a long prompt).
const CHUNK: usize = 64;
const MAX_LAYERS: usize = 4096;
const MAX_DIM: u64 = 1 << 22;
const MAX_EXPERTS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    FalconH1,
    GraniteMoeHybrid,
    NemotronH,
    Lfm2,
}

/// What one layer of the stack is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Mamba-2 mixer (Granite `mamba`, Nemotron `M`).
    Mamba,
    /// Attention (Granite `attention`, Nemotron `*`, LFM2 `full_attention`).
    Attention,
    /// LFM2 gated short convolution.
    Conv,
    /// Nemotron `-`: a plain squared-ReLU MLP.
    Mlp,
    /// Nemotron `E`: routed experts plus the shared expert.
    Moe,
    /// Falcon-H1: attention and Mamba-2 side by side, then the MLP.
    Parallel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Silu,
    Relu,
    /// Squared ReLU (Nemotron-H).
    Relu2,
    /// Tanh approximation of GELU.
    GeluTanh,
}
impl Act {
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Silu => crate::ops::silu(x),
            Act::Relu => x.max(0.0),
            Act::Relu2 => {
                let r = x.max(0.0);
                r * r
            }
            Act::GeluTanh => {
                0.5 * x
                    * (1.0 + crate::simd::rmath::tanh(0.797_884_6 * (x + 0.044_715 * x * x * x)))
            }
        }
    }
    fn parse(s: &str) -> Result<Act, FamilyError> {
        match s {
            "silu" | "swish" => Ok(Act::Silu),
            "relu" => Ok(Act::Relu),
            "relu2" | "squared_relu" | "relu_squared" | "sqrelu" => Ok(Act::Relu2),
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Ok(Act::GeluTanh),
            other => Err(FamilyError::Unsupported(format!(
                "activation `{other}` is not implemented"
            ))),
        }
    }
}

/// How the experts of a [`Moe`] are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Route {
    /// Granite: the `top_k` largest logits, softmax over those.
    SoftmaxTopK,
    /// Nemotron-H: sigmoid scores; a bias steers the selection only; the chosen scores are
    /// optionally normalised to sum to one and multiplied by `scale`.
    Sigmoid {
        n_group: usize,
        topk_group: usize,
        norm: bool,
        scale: f32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    /// Width of one routed expert.
    pub inter: usize,
    /// Width of the shared MLP / expert added to the routed ones (0 = none).
    pub shared: usize,
    pub route: Route,
}

/// The muP style scalars of the families (all 1 where a family has none).
#[derive(Clone, Debug, PartialEq)]
pub struct Multipliers {
    pub embed: f32,
    /// Applied to the logits (Falcon-H1 `lm_head_multiplier`, Granite `1 / logits_scaling`).
    pub logits: f32,
    /// Attention score scale; `None` = `head_dim^-0.5`.
    pub attn_scale: Option<f32>,
    /// Scales the output of the attention and Mamba mixers before the residual add (Granite).
    pub residual: f32,
    pub key: f32,
    pub attn_in: f32,
    pub attn_out: f32,
    pub ssm_in: f32,
    pub ssm_out: f32,
    /// Per slice of the Mamba input projection: `z`, `x`, `B`, `C`, `dt`.
    pub ssm_mup: [f32; 5],
    /// MLP `[gate, down]`.
    pub mlp: [f32; 2],
}
impl Default for Multipliers {
    fn default() -> Self {
        Multipliers {
            embed: 1.0,
            logits: 1.0,
            attn_scale: None,
            residual: 1.0,
            key: 1.0,
            attn_in: 1.0,
            attn_out: 1.0,
            ssm_in: 1.0,
            ssm_out: 1.0,
            ssm_mup: [1.0; 5],
            mlp: [1.0; 2],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hybrid2Config {
    pub family: Family,
    pub hidden: usize,
    /// 0 when the configuration does not say (the embedding table decides).
    pub vocab: usize,
    pub layers: Vec<LayerKind>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Width of the dense MLP (0 = taken from the checkpoint, LFM2; unused when there is none).
    pub ffn: usize,
    pub eps: f32,
    pub act: Act,
    /// `None` = no positional embedding in the attention layers.
    pub rope_theta: Option<f64>,
    pub context: usize,
    pub mamba: Option<Mamba2Config>,
    pub attn_bias: bool,
    pub mlp_bias: bool,
    /// Biases of the Mamba input and output projections.
    pub mamba_bias: bool,
    pub mul: Multipliers,
    /// RMS norm of every query / key head (LFM2).
    pub qk_norm: bool,
    /// Kernel length of the LFM2 short convolution.
    pub conv_l: usize,
    pub conv_bias: bool,
    pub moe: Option<MoeConfig>,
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
fn sget<'a>(c: &'a Value, k: &str) -> Option<&'a str> {
    c.get(k).and_then(Value::as_str)
}
fn dim(name: &str, v: u64) -> Result<usize, FamilyError> {
    if v == 0 || v > MAX_DIM {
        cfg_err(format!("`{name}` = {v} is out of range"))
    } else {
        Ok(v as usize)
    }
}
fn need(c: &Value, keys: &[&str]) -> Result<usize, FamilyError> {
    let v = uget(c, keys).ok_or_else(|| {
        FamilyError::Config(format!("the model description has no `{}`", keys[0]))
    })?;
    dim(keys[0], v)
}
fn mult(c: &Value, key: &str) -> Result<f32, FamilyError> {
    match c.get(key) {
        None | Some(Value::Null) => Ok(1.0),
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() => Ok(f as f32),
            _ => cfg_err(format!("`{key}` is not a valid number")),
        },
    }
}
fn mult_list<const N: usize>(c: &Value, key: &str) -> Result<[f32; N], FamilyError> {
    let mut out = [1.0f32; N];
    match c.get(key) {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) if a.len() == N => {
            for (o, v) in out.iter_mut().zip(a) {
                match v.as_f64() {
                    Some(f) if f.is_finite() => *o = f as f32,
                    _ => return cfg_err(format!("`{key}` holds a value that is not a number")),
                }
            }
        }
        Some(_) => return cfg_err(format!("`{key}` must be a list of {N} numbers")),
    }
    Ok(out)
}
fn eps_of(c: &Value, keys: &[&str]) -> Result<f32, FamilyError> {
    let e = fget(c, keys).unwrap_or(1e-5) as f32;
    if e.is_finite() && e >= 0.0 {
        Ok(e)
    } else {
        cfg_err("the norm epsilon is not a valid number")
    }
}
fn rope_of(c: &Value) -> Result<f64, FamilyError> {
    let t = fget(c, &["rope_theta"])
        .or_else(|| {
            c.get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(10_000.0);
    if t.is_finite() && t > 0.0 {
        Ok(t)
    } else {
        cfg_err("rope_theta is not a valid number")
    }
}

/// Parse a Nemotron-H `hybrid_override_pattern`: `M` Mamba-2, `*` attention, `-` MLP, `E` MoE.
pub fn parse_pattern(p: &str) -> Result<Vec<LayerKind>, FamilyError> {
    let mut out = vec![];
    for ch in p.chars() {
        out.push(match ch {
            'M' => LayerKind::Mamba,
            '*' => LayerKind::Attention,
            '-' => LayerKind::Mlp,
            'E' => LayerKind::Moe,
            c if c.is_whitespace() => continue,
            c => return cfg_err(format!("the layer pattern holds an unknown block `{c}`")),
        });
    }
    if out.is_empty() || out.len() > MAX_LAYERS {
        return cfg_err(format!("{} layers is out of range", out.len()));
    }
    Ok(out)
}

fn head_split(c: &Value, hidden: usize, heads: usize) -> Result<usize, FamilyError> {
    match uget(c, &["head_dim"]) {
        Some(d) => dim("head_dim", d),
        None if hidden.is_multiple_of(heads) => Ok(hidden / heads),
        None => cfg_err("hidden_size is not a multiple of the head count"),
    }
}

fn kv_heads_of(c: &Value, heads: usize) -> Result<usize, FamilyError> {
    let kv = dim(
        "num_key_value_heads",
        uget(c, &["num_key_value_heads"]).unwrap_or(heads as u64),
    )?;
    if !heads.is_multiple_of(kv) {
        return cfg_err("num_attention_heads is not a multiple of num_key_value_heads");
    }
    Ok(kv)
}

/// `head_dim` of a Mamba mixer: a number, or `auto` / absent = `d_inner / n_heads`.
fn mamba_head(v: Option<&Value>, d_inner: usize, n_heads: usize) -> Result<usize, FamilyError> {
    match v {
        Some(Value::Number(n)) => dim("mamba head dimension", n.as_u64().unwrap_or(0)),
        _ => {
            if !d_inner.is_multiple_of(n_heads) {
                return cfg_err("the Mamba inner size is not a multiple of the number of heads");
            }
            Ok(d_inner / n_heads)
        }
    }
}

impl Hybrid2Config {
    /// Does this crate module handle the `model_type`?
    pub fn handles(model_type: &str) -> bool {
        matches!(
            model_type.to_ascii_lowercase().as_str(),
            "falcon_h1" | "granitemoehybrid" | "granite_moe_hybrid" | "nemotron_h" | "lfm2"
        )
    }

    /// From a Hugging Face `config.json` of one of the four families.
    pub fn from_hf_config(json: &str) -> Result<Hybrid2Config, FamilyError> {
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
        let cfg = match mt.as_str() {
            "falcon_h1" => Self::falcon(c)?,
            "granitemoehybrid" | "granite_moe_hybrid" => Self::granite(c)?,
            "nemotron_h" => Self::nemotron(c)?,
            "lfm2" => Self::lfm2(c)?,
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "model type `{other}` is not Falcon-H1, GraniteMoeHybrid, Nemotron-H or LFM2"
                )));
            }
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn base(family: Family, c: &Value, hidden: usize, layers: Vec<LayerKind>) -> Hybrid2Config {
        Hybrid2Config {
            family,
            hidden,
            vocab: uget(c, &["vocab_size"]).unwrap_or(0) as usize,
            layers,
            heads: 1,
            kv_heads: 1,
            head_dim: 1,
            ffn: 0,
            eps: 1e-5,
            act: Act::Silu,
            rope_theta: None,
            context: uget(c, &["max_position_embeddings"]).unwrap_or(4096).max(1) as usize,
            mamba: None,
            attn_bias: bget(c, "attention_bias", false),
            mlp_bias: bget(c, "mlp_bias", false),
            mamba_bias: false,
            mul: Multipliers::default(),
            qk_norm: false,
            conv_l: 0,
            conv_bias: false,
            moe: None,
        }
    }

    fn falcon(c: &Value) -> Result<Hybrid2Config, FamilyError> {
        if !bget(c, "mamba_rms_norm", false) {
            return Err(FamilyError::Unsupported(
                "Falcon-H1 without the gated RMS norm in the Mamba mixer (`mamba_rms_norm` = false) is not implemented".into(),
            ));
        }
        let n = need(c, &["num_hidden_layers"])?;
        if n > MAX_LAYERS {
            return cfg_err(format!("{n} layers is out of range"));
        }
        let hidden = need(c, &["hidden_size"])?;
        let mut cfg = Self::base(Family::FalconH1, c, hidden, vec![LayerKind::Parallel; n]);
        cfg.heads = need(c, &["num_attention_heads"])?;
        cfg.kv_heads = kv_heads_of(c, cfg.heads)?;
        cfg.head_dim = head_split(c, hidden, cfg.heads)?;
        cfg.ffn = need(c, &["intermediate_size"])?;
        cfg.eps = eps_of(c, &["rms_norm_eps"])?;
        cfg.act = Act::parse(sget(c, "hidden_act").unwrap_or("silu"))?;
        cfg.rope_theta = Some(rope_of(c)?);
        cfg.mul.embed = mult(c, "embedding_multiplier")?;
        cfg.mul.logits = mult(c, "lm_head_multiplier")?;
        cfg.mul.key = mult(c, "key_multiplier")?;
        cfg.mul.attn_in = mult(c, "attention_in_multiplier")?;
        cfg.mul.attn_out = mult(c, "attention_out_multiplier")?;
        cfg.mul.ssm_in = mult(c, "ssm_in_multiplier")?;
        cfg.mul.ssm_out = mult(c, "ssm_out_multiplier")?;
        cfg.mul.ssm_mup = mult_list::<5>(c, "ssm_multipliers")?;
        cfg.mul.mlp = mult_list::<2>(c, "mlp_multipliers")?;
        cfg.mamba_bias = bget(c, "mamba_proj_bias", false);
        let d_ssm = match uget(c, &["mamba_d_ssm"]) {
            Some(d) => dim("mamba_d_ssm", d)?,
            None => {
                let e = fget(c, &["mamba_expand"]).unwrap_or(2.0);
                let d = (e * hidden as f64) as u64;
                dim("mamba_expand", d)?
            }
        };
        let n_heads = dim("mamba_n_heads", uget(c, &["mamba_n_heads"]).unwrap_or(128))?;
        let head = mamba_head(c.get("mamba_d_head"), d_ssm, n_heads)?;
        cfg.mamba = Some(Mamba2Config {
            d_model: hidden,
            n_heads,
            head_dim: head,
            d_state: dim("mamba_d_state", uget(c, &["mamba_d_state"]).unwrap_or(256))?,
            n_groups: dim("mamba_n_groups", uget(c, &["mamba_n_groups"]).unwrap_or(1))?,
            d_conv: dim("mamba_d_conv", uget(c, &["mamba_d_conv"]).unwrap_or(4))?,
            conv_bias: bget(c, "mamba_conv_bias", true),
            bias: cfg.mamba_bias,
            norm_eps: cfg.eps,
            norm_before_gate: bget(c, "mamba_norm_before_gate", true),
            chunk_size: dim(
                "mamba_chunk_size",
                uget(c, &["mamba_chunk_size"]).unwrap_or(256),
            )?,
        });
        if n_heads * head != d_ssm {
            return cfg_err(format!(
                "mamba_n_heads × mamba_d_head = {} but mamba_d_ssm = {d_ssm}",
                n_heads * head
            ));
        }
        Ok(cfg)
    }

    fn granite(c: &Value) -> Result<Hybrid2Config, FamilyError> {
        let n = need(c, &["num_hidden_layers"])?;
        if n > MAX_LAYERS {
            return cfg_err(format!("{n} layers is out of range"));
        }
        let hidden = need(c, &["hidden_size"])?;
        let Some(types) = c.get("layer_types").and_then(Value::as_array) else {
            return cfg_err("the model description has no `layer_types`");
        };
        if types.len() != n {
            return cfg_err(format!(
                "layer_types has {} entries for {n} layers",
                types.len()
            ));
        }
        let mut layers = vec![];
        for t in types {
            layers.push(match t.as_str() {
                Some("mamba") => LayerKind::Mamba,
                Some("attention") => LayerKind::Attention,
                _ => return cfg_err("layer_types holds an unknown block type"),
            });
        }
        let mut cfg = Self::base(Family::GraniteMoeHybrid, c, hidden, layers);
        cfg.heads = need(c, &["num_attention_heads"])?;
        cfg.kv_heads = kv_heads_of(c, cfg.heads)?;
        cfg.head_dim = head_split(c, hidden, cfg.heads)?;
        cfg.eps = eps_of(c, &["rms_norm_eps"])?;
        cfg.act = Act::parse(sget(c, "hidden_act").unwrap_or("silu"))?;
        cfg.rope_theta = match sget(c, "position_embedding_type").unwrap_or("rope") {
            "rope" => Some(rope_of(c)?),
            "nope" => None,
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "position embedding type `{other}` is not implemented"
                )));
            }
        };
        cfg.mul.embed = mult(c, "embedding_multiplier")?;
        cfg.mul.residual = mult(c, "residual_multiplier")?;
        cfg.mul.attn_scale = Some(match c.get("attention_multiplier") {
            None | Some(Value::Null) => 1.0,
            Some(_) => mult(c, "attention_multiplier")?,
        });
        let ls = mult(c, "logits_scaling")?;
        if ls == 0.0 {
            return cfg_err("logits_scaling is zero");
        }
        cfg.mul.logits = 1.0 / ls;
        cfg.mamba_bias = bget(c, "mamba_proj_bias", false);
        let shared = uget(c, &["shared_intermediate_size"]).unwrap_or(0) as usize;
        let experts = uget(c, &["num_local_experts"]).unwrap_or(0) as usize;
        if experts > 0 {
            let inter = need(c, &["intermediate_size"])?;
            cfg.moe = Some(MoeConfig {
                experts,
                top_k: dim(
                    "num_experts_per_tok",
                    uget(c, &["num_experts_per_tok"]).unwrap_or(2),
                )?,
                inter,
                shared,
                route: Route::SoftmaxTopK,
            });
        } else if shared == 0 {
            return cfg_err("the model has neither experts nor a shared MLP");
        }
        cfg.ffn = shared;
        if cfg.layers.contains(&LayerKind::Mamba) {
            let d_inner = dim(
                "mamba_expand × hidden_size",
                (fget(c, &["mamba_expand"]).unwrap_or(2.0) * hidden as f64) as u64,
            )?;
            let n_heads = dim("mamba_n_heads", uget(c, &["mamba_n_heads"]).unwrap_or(128))?;
            let head = mamba_head(c.get("mamba_d_head"), d_inner, n_heads)?;
            if n_heads * head != d_inner {
                return cfg_err(format!(
                    "mamba_n_heads × mamba_d_head = {} but mamba_expand × hidden_size = {d_inner}",
                    n_heads * head
                ));
            }
            cfg.mamba = Some(Mamba2Config {
                d_model: hidden,
                n_heads,
                head_dim: head,
                d_state: dim("mamba_d_state", uget(c, &["mamba_d_state"]).unwrap_or(256))?,
                n_groups: dim("mamba_n_groups", uget(c, &["mamba_n_groups"]).unwrap_or(1))?,
                d_conv: dim("mamba_d_conv", uget(c, &["mamba_d_conv"]).unwrap_or(4))?,
                conv_bias: bget(c, "mamba_conv_bias", true),
                bias: cfg.mamba_bias,
                norm_eps: cfg.eps,
                norm_before_gate: false,
                chunk_size: dim(
                    "mamba_chunk_size",
                    uget(c, &["mamba_chunk_size"]).unwrap_or(256),
                )?,
            });
        }
        Ok(cfg)
    }

    fn nemotron(c: &Value) -> Result<Hybrid2Config, FamilyError> {
        let layers = if let Some(p) = sget(c, "hybrid_override_pattern") {
            parse_pattern(p)?
        } else if let Some(a) = c.get("layers_block_type").and_then(Value::as_array) {
            let mut v = vec![];
            for t in a {
                v.push(match t.as_str() {
                    Some("mamba") => LayerKind::Mamba,
                    Some("attention") => LayerKind::Attention,
                    Some("mlp") => LayerKind::Mlp,
                    Some("moe") => LayerKind::Moe,
                    _ => return cfg_err("layers_block_type holds an unknown block type"),
                });
            }
            if v.is_empty() || v.len() > MAX_LAYERS {
                return cfg_err(format!("{} layers is out of range", v.len()));
            }
            v
        } else {
            return cfg_err(
                "the model description has neither `hybrid_override_pattern` nor `layers_block_type`",
            );
        };
        if let Some(n) = uget(c, &["num_hidden_layers"])
            && n as usize != layers.len()
        {
            return cfg_err(format!(
                "the layer pattern has {} blocks for {n} layers",
                layers.len()
            ));
        }
        if c.get("moe_latent_size").is_some_and(|v| !v.is_null()) {
            return Err(FamilyError::Unsupported(
                "Nemotron-H with a latent mixture of experts (`moe_latent_size`) is not implemented"
                    .into(),
            ));
        }
        let hidden = need(c, &["hidden_size"])?;
        let mut cfg = Self::base(Family::NemotronH, c, hidden, layers);
        cfg.heads = need(c, &["num_attention_heads"])?;
        cfg.kv_heads = kv_heads_of(c, cfg.heads)?;
        cfg.head_dim = head_split(c, hidden, cfg.heads)?;
        cfg.eps = eps_of(c, &["layer_norm_epsilon", "rms_norm_eps", "norm_epsilon"])?;
        cfg.act = Act::parse(sget(c, "mlp_hidden_act").unwrap_or("relu2"))?;
        if sget(c, "mamba_hidden_act").unwrap_or("silu") != "silu" {
            return Err(FamilyError::Unsupported(
                "a Mamba activation other than silu is not implemented".into(),
            ));
        }
        cfg.mamba_bias = bget(c, "use_bias", false);
        if cfg.layers.contains(&LayerKind::Mlp) {
            cfg.ffn = need(c, &["intermediate_size"])?;
        }
        if cfg.layers.contains(&LayerKind::Moe) {
            let norm = bget(c, "norm_topk_prob", true);
            let scale = match c.get("routed_scaling_factor") {
                None | Some(Value::Null) => 1.0,
                Some(_) => mult(c, "routed_scaling_factor")?,
            };
            cfg.moe = Some(MoeConfig {
                experts: need(c, &["n_routed_experts"])?,
                top_k: need(c, &["num_experts_per_tok"])?,
                inter: need(c, &["moe_intermediate_size"])?,
                shared: uget(c, &["moe_shared_expert_intermediate_size"]).unwrap_or(0) as usize,
                route: Route::Sigmoid {
                    n_group: uget(c, &["n_group"]).unwrap_or(1).max(1) as usize,
                    topk_group: uget(c, &["topk_group"]).unwrap_or(1).max(1) as usize,
                    norm,
                    scale,
                },
            });
        }
        if cfg.layers.contains(&LayerKind::Mamba) {
            let n_heads = need(c, &["mamba_num_heads"])?;
            let head = need(c, &["mamba_head_dim"])?;
            cfg.mamba = Some(Mamba2Config {
                d_model: hidden,
                n_heads,
                head_dim: head,
                d_state: need(c, &["ssm_state_size", "state_size"])?,
                n_groups: dim("n_groups", uget(c, &["n_groups"]).unwrap_or(8))?,
                d_conv: dim("conv_kernel", uget(c, &["conv_kernel"]).unwrap_or(4))?,
                conv_bias: bget(c, "use_conv_bias", true),
                bias: cfg.mamba_bias,
                norm_eps: cfg.eps,
                norm_before_gate: false,
                chunk_size: dim("chunk_size", uget(c, &["chunk_size"]).unwrap_or(256))?,
            });
        }
        Ok(cfg)
    }

    fn lfm2(c: &Value) -> Result<Hybrid2Config, FamilyError> {
        let n = need(c, &["num_hidden_layers"])?;
        if n > MAX_LAYERS {
            return cfg_err(format!("{n} layers is out of range"));
        }
        let hidden = need(c, &["hidden_size"])?;
        let layers = if let Some(a) = c.get("layer_types").and_then(Value::as_array) {
            if a.len() != n {
                return cfg_err(format!(
                    "layer_types has {} entries for {n} layers",
                    a.len()
                ));
            }
            let mut v = vec![];
            for t in a {
                v.push(match t.as_str() {
                    Some("conv") => LayerKind::Conv,
                    Some("full_attention") => LayerKind::Attention,
                    _ => return cfg_err("layer_types holds an unknown block type"),
                });
            }
            v
        } else if let Some(a) = c.get("full_attn_idxs").and_then(Value::as_array) {
            let mut v = vec![LayerKind::Conv; n];
            for i in a {
                let i = i.as_u64().ok_or_else(|| {
                    FamilyError::Config("full_attn_idxs holds a non-number".into())
                })? as usize;
                if i >= n {
                    return cfg_err(format!("full_attn_idxs names layer {i} of {n}"));
                }
                v[i] = LayerKind::Attention;
            }
            v
        } else {
            return cfg_err("the model description has neither `layer_types` nor `full_attn_idxs`");
        };
        let mut cfg = Self::base(Family::Lfm2, c, hidden, layers);
        cfg.heads = need(c, &["num_attention_heads"])?;
        cfg.kv_heads = kv_heads_of(c, cfg.heads)?;
        cfg.head_dim = head_split(c, hidden, cfg.heads)?;
        cfg.eps = eps_of(c, &["norm_eps", "rms_norm_eps"])?;
        cfg.rope_theta = Some(rope_of(c)?);
        cfg.qk_norm = true;
        cfg.conv_l = dim("conv_L_cache", uget(c, &["conv_L_cache"]).unwrap_or(3))?;
        cfg.conv_bias = bget(c, "conv_bias", false);
        cfg.attn_bias = false;
        cfg.mlp_bias = false;
        Ok(cfg)
    }

    fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn has_attention(&self) -> bool {
        self.layers
            .iter()
            .any(|k| matches!(k, LayerKind::Attention | LayerKind::Parallel))
    }
    fn has_mamba(&self) -> bool {
        self.layers
            .iter()
            .any(|k| matches!(k, LayerKind::Mamba | LayerKind::Parallel))
    }

    fn validate(&self) -> Result<(), FamilyError> {
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return cfg_err(format!("{} layers is out of range", self.layers.len()));
        }
        for (n, v) in [
            ("hidden_size", self.hidden),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
        ] {
            dim(n, v as u64)?;
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return cfg_err("heads is not a multiple of kv_heads");
        }
        if self.rope_theta.is_some() && !self.head_dim.is_multiple_of(2) {
            return cfg_err("head_dim must be even to use rotary embeddings");
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return cfg_err("the norm epsilon is not a valid number");
        }
        if self.has_mamba() {
            let Some(m) = &self.mamba else {
                return cfg_err("the model has Mamba layers but no Mamba settings");
            };
            if m.d_model != self.hidden {
                return cfg_err("the Mamba mixer and the model disagree on the hidden size");
            }
            m.validate()
                .map_err(|e| FamilyError::Config(e.to_string()))?;
        }
        if self.layers.contains(&LayerKind::Conv) {
            dim("conv_L_cache", self.conv_l as u64)?;
        }
        if let Some(m) = &self.moe {
            if m.experts == 0 || m.experts > MAX_EXPERTS || m.top_k == 0 || m.top_k > m.experts {
                return cfg_err(format!(
                    "{} routed experts with {} per token is out of range",
                    m.experts, m.top_k
                ));
            }
            dim("moe_intermediate_size", m.inter as u64)?;
            if let Route::Sigmoid {
                n_group,
                topk_group,
                scale,
                ..
            } = m.route
            {
                if !m.experts.is_multiple_of(n_group) || topk_group > n_group {
                    return cfg_err("n_group / topk_group do not fit the number of experts");
                }
                if !scale.is_finite() {
                    return cfg_err("routed_scaling_factor is not a valid number");
                }
            }
        }
        let big = self
            .hidden
            .checked_mul(self.q_dim().max(self.ffn).max(self.kv_dim()))
            .and_then(|n| n.checked_mul(self.layers.len()));
        if big.is_none_or(|n| n > (1 << 42)) {
            return cfg_err("dimensions are too large");
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------- weights

/// A matrix `rows × cols` (the `nn.Linear` layout) with an optional bias.
struct Lin {
    w: Weight,
    rows: usize,
    cols: usize,
    bias: Option<Vec<f32>>,
}
impl Lin {
    fn dense(w: Vec<f32>, rows: usize, cols: usize) -> Lin {
        Lin {
            w: Weight::Dense(w),
            rows,
            cols,
            bias: None,
        }
    }
    /// `b` rows in, `b` rows out.
    fn apply(&self, x: &[f32], b: usize, nt: usize) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0f32; b * self.rows];
        let mut yt = Vec::new();
        mm(&self.w, self.cols, x, b, &mut out, &mut yt, nt)?;
        if let Some(bias) = &self.bias {
            for row in out.chunks_exact_mut(self.rows) {
                row.iter_mut().zip(bias).for_each(|(o, b)| *o += b);
            }
        }
        Ok(out)
    }
    fn matrix(&self) -> Option<(&[f32], usize)> {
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

struct Attn {
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    rope: Option<f64>,
    scale: f32,
    key_mul: f32,
    in_mul: f32,
    out_mul: f32,
    eps: f32,
}

/// Keys and values of one attention layer, position-major.
#[derive(Clone, Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Attn {
    fn run(
        &self,
        kv: &mut Kv,
        x: &[f32],
        b: usize,
        pos0: usize,
        nt: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let (hd, qd, kd) = (
            self.head_dim,
            self.heads * self.head_dim,
            self.kv_heads * self.head_dim,
        );
        let scaled;
        let xin: &[f32] = if self.in_mul == 1.0 {
            x
        } else {
            scaled = x.iter().map(|v| v * self.in_mul).collect::<Vec<f32>>();
            &scaled
        };
        let mut q = self.wq.apply(xin, b, nt)?;
        let mut k = self.wk.apply(xin, b, nt)?;
        let v = self.wv.apply(xin, b, nt)?;
        if self.key_mul != 1.0 {
            k.iter_mut().for_each(|v| *v *= self.key_mul);
        }
        let mut tmp = vec![0.0f32; hd];
        for (buf, w) in [(&mut q, &self.q_norm), (&mut k, &self.k_norm)] {
            if let Some(w) = w {
                for head in buf.chunks_exact_mut(hd) {
                    rmsnorm(head, w, self.eps, &mut tmp);
                    head.copy_from_slice(&tmp);
                }
            }
        }
        if let Some(theta) = self.rope {
            for t in 0..b {
                let pos = pos0 + t;
                for head in q[t * qd..(t + 1) * qd].chunks_exact_mut(hd) {
                    crate::ops::rope(head, pos, theta);
                }
                for head in k[t * kd..(t + 1) * kd].chunks_exact_mut(hd) {
                    crate::ops::rope(head, pos, theta);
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
        let group = self.heads / self.kv_heads;
        let mut ctx = vec![0.0f32; b * qd];
        let mut scores = Vec::new();
        for t in 0..b {
            let len = pos0 + t + 1;
            for hh in 0..self.heads {
                let g = hh / group;
                let qh = &q[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                scores.clear();
                for p in 0..len {
                    let kh = &kv.k[p * kd + g * hd..p * kd + (g + 1) * hd];
                    scores.push(crate::simd::dot_f32(qh, kh) * self.scale);
                }
                crate::ops::softmax(&mut scores);
                let out = &mut ctx[t * qd + hh * hd..t * qd + (hh + 1) * hd];
                for (p, s) in scores.iter().enumerate() {
                    crate::ops::axpy(*s, &kv.v[p * kd + g * hd..p * kd + (g + 1) * hd], out);
                }
            }
        }
        let mut o = self.wo.apply(&ctx, b, nt)?;
        if self.out_mul != 1.0 {
            o.iter_mut().for_each(|v| *v *= self.out_mul);
        }
        Ok(o)
    }
}

struct MambaOp {
    m: Mamba2,
    out_mul: f32,
}

/// LFM2: `out_proj(C · conv(B · x))` with a causal depthwise convolution of `l` taps.
struct ShortConv {
    in_proj: Lin,
    out_proj: Lin,
    /// `hidden × l`, tap `l-1` meets the newest input.
    w: Vec<f32>,
    bias: Option<Vec<f32>>,
    l: usize,
}

/// Causal depthwise convolution over `b` tokens of `h` channels, continuing from (and updating) the
/// last `l-1` inputs of every channel in `state` (channel-major, oldest first).
fn short_conv(
    w: &[f32],
    bias: Option<&[f32]>,
    l: usize,
    h: usize,
    state: &mut [f32],
    bx: &[f32],
    b: usize,
) -> Vec<f32> {
    let k = l - 1;
    let mut out = vec![0.0f32; b * h];
    let mut ext = vec![0.0f32; k + b];
    for c in 0..h {
        ext[..k].copy_from_slice(&state[c * k..(c + 1) * k]);
        for t in 0..b {
            ext[k + t] = bx[t * h + c];
        }
        for t in 0..b {
            let mut a = bias.map_or(0.0, |bs| bs[c]);
            for j in 0..l {
                a += w[c * l + j] * ext[t + j];
            }
            out[t * h + c] = a;
        }
        state[c * k..(c + 1) * k].copy_from_slice(&ext[b..b + k]);
    }
    out
}

impl ShortConv {
    fn run(&self, st: &mut [f32], x: &[f32], b: usize, nt: usize) -> Result<Vec<f32>, ModelError> {
        let h = self.out_proj.rows;
        let p = self.in_proj.apply(x, b, nt)?;
        // the projection holds `B`, `C` and the value, in this order
        let mut bx = vec![0.0f32; b * h];
        for (t, row) in p.chunks_exact(3 * h).enumerate() {
            for c in 0..h {
                bx[t * h + c] = row[c] * row[2 * h + c];
            }
        }
        let mut y = short_conv(&self.w, self.bias.as_deref(), self.l, h, st, &bx, b);
        for (t, row) in p.chunks_exact(3 * h).enumerate() {
            for c in 0..h {
                y[t * h + c] *= row[h + c];
            }
        }
        self.out_proj.apply(&y, b, nt)
    }
}

struct Mlp {
    /// `None` = plain `act(up(x))`.
    gate: Option<Lin>,
    up: Lin,
    down: Lin,
    act: Act,
    gate_mul: f32,
    down_mul: f32,
}
impl Mlp {
    fn run(&self, x: &[f32], b: usize, nt: usize) -> Result<Vec<f32>, ModelError> {
        let mut u = self.up.apply(x, b, nt)?;
        match &self.gate {
            Some(g) => {
                let gg = g.apply(x, b, nt)?;
                for (u, g) in u.iter_mut().zip(&gg) {
                    *u *= self.act.apply(g * self.gate_mul);
                }
            }
            None => u.iter_mut().for_each(|v| *v = self.act.apply(*v)),
        }
        let mut o = self.down.apply(&u, b, nt)?;
        if self.down_mul != 1.0 {
            o.iter_mut().for_each(|v| *v *= self.down_mul);
        }
        Ok(o)
    }
}

struct Moe {
    router: Lin,
    /// Selection-only bias (Nemotron-H `e_score_correction_bias`); empty = none.
    bias: Vec<f32>,
    experts: Vec<Mlp>,
    top_k: usize,
    route: Route,
}

/// Indices of the `k` largest values, largest first, lower index first among equals.
fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

impl Moe {
    /// The chosen experts and their weights for one token's router logits.
    fn choose(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        match self.route {
            Route::SoftmaxTopK => {
                let idx = top_k(logits, self.top_k);
                let mut w: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
                crate::ops::softmax(&mut w);
                idx.into_iter().zip(w).collect()
            }
            Route::Sigmoid {
                n_group,
                topk_group,
                norm,
                scale,
            } => {
                let scores: Vec<f32> = logits
                    .iter()
                    .map(|&l| 1.0 / (1.0 + crate::simd::rmath::exp(-l)))
                    .collect();
                let mut choice: Vec<f32> = scores
                    .iter()
                    .enumerate()
                    .map(|(i, s)| s + self.bias.get(i).copied().unwrap_or(0.0))
                    .collect();
                if n_group > 1 {
                    let gs = choice.len() / n_group;
                    let gscore: Vec<f32> = choice
                        .chunks_exact(gs)
                        .map(|g| top_k(g, 2).iter().map(|&i| g[i]).sum())
                        .collect();
                    let keep = top_k(&gscore, topk_group);
                    for (g, ch) in choice.chunks_exact_mut(gs).enumerate() {
                        if !keep.contains(&g) {
                            ch.fill(0.0);
                        }
                    }
                }
                let idx = top_k(&choice, self.top_k);
                let mut w: Vec<f32> = idx.iter().map(|&i| scores[i]).collect();
                if norm {
                    let s: f32 = w.iter().sum::<f32>() + 1e-20;
                    w.iter_mut().for_each(|v| *v /= s);
                }
                w.iter_mut().for_each(|v| *v *= scale);
                idx.into_iter().zip(w).collect()
            }
        }
    }

    fn run(&self, x: &[f32], b: usize, h: usize, nt: usize) -> Result<Vec<f32>, ModelError> {
        let ne = self.experts.len();
        let logits = self.router.apply(x, b, nt)?;
        let mut per: Vec<Vec<(usize, f32)>> = vec![vec![]; ne];
        for (t, l) in logits.chunks_exact(ne).enumerate() {
            for (e, w) in self.choose(l) {
                per[e].push((t, w));
            }
        }
        let mut out = vec![0.0f32; b * h];
        for (e, toks) in per.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let mut xs = Vec::with_capacity(toks.len() * h);
            for &(t, _) in toks {
                xs.extend_from_slice(&x[t * h..(t + 1) * h]);
            }
            let ys = self.experts[e].run(&xs, toks.len(), nt)?;
            for (&(t, w), y) in toks.iter().zip(ys.chunks_exact(h)) {
                out[t * h..(t + 1) * h]
                    .iter_mut()
                    .zip(y)
                    .for_each(|(o, y)| *o += w * y);
            }
        }
        Ok(out)
    }
}

enum Op {
    Mamba(MambaOp),
    Attn(Attn),
    Conv(ShortConv),
    Mlp(Mlp),
    Moe(Moe),
}

/// `x += residual · Σ op(norm(x))`.
struct Stage {
    norm: Vec<f32>,
    ops: Vec<Op>,
    residual: f32,
}

struct Layer {
    stages: Vec<Stage>,
}

/// What one layer remembers.
#[derive(Clone, Default)]
struct LayerState {
    kv: Option<Kv>,
    ssm: Option<Mamba2State>,
    conv: Option<Vec<f32>>,
}

pub struct Hybrid2Model {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    cfg: Hybrid2Config,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    /// `None` = tied to the embedding table.
    head: Option<Weight>,
    layers: Vec<Layer>,
    vocab: usize,
    threads: usize,
}

/// Per-conversation state. After an `Err` from a `forward` call the state must be discarded.
#[derive(Clone)]
pub struct Hybrid2State {
    layers: Vec<LayerState>,
    pub pos: usize,
}
impl Hybrid2State {
    /// Bytes held: grows with the context through the attention caches only.
    pub fn bytes(&self) -> usize {
        self.kv_bytes() + self.ssm_bytes()
    }
    pub fn kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.kv.as_ref())
            .map(|k| 4 * (k.k.len() + k.v.len()))
            .sum()
    }
    /// Bytes of the recurrent parts (Mamba states and convolution tails), which never grow.
    pub fn ssm_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.ssm.as_ref().map_or(0, Mamba2State::bytes)
                    + l.conv.as_ref().map_or(0, |c| 4 * c.len())
            })
            .sum()
    }
    /// An independent copy (for branching conversations, beam search).
    pub fn fork(&self) -> Result<Hybrid2State, ModelError> {
        Ok(self.clone())
    }
}

fn load_err(e: impl std::fmt::Display) -> FamilyError {
    FamilyError::Load(e.to_string())
}

fn read_vec(src: &dyn TensorSource, name: &str, want: usize) -> Result<Vec<f32>, FamilyError> {
    let v = src.read(name).map_err(load_err)?;
    if v.len() != want {
        return Err(load_err(format!(
            "{name}: {} values, expected {want}",
            v.len()
        )));
    }
    Ok(v)
}
/// The first of `names` the checkpoint has, else the first one (for the error message).
fn first<'a>(src: &dyn TensorSource, names: &'a [&'a str]) -> &'a str {
    names.iter().find(|n| src.has(n)).unwrap_or(&names[0])
}
fn bias_name(w: &str) -> String {
    format!("{}.bias", w.strip_suffix(".weight").unwrap_or(w))
}
fn read_lin(
    src: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
    bias: bool,
    opts: LoadOptions,
) -> Result<Lin, FamilyError> {
    let w = load_weight(src, name, opts).map_err(load_err)?;
    if w.len() != rows * cols {
        return Err(load_err(format!(
            "{name}: {} values, expected {rows}×{cols}",
            w.len()
        )));
    }
    let bias = if bias {
        Some(read_vec(src, &bias_name(name), rows)?)
    } else {
        None
    };
    Ok(Lin {
        w,
        rows,
        cols,
        bias,
    })
}
/// Like [`read_lin`] with the row count taken from the tensor (it must be a whole number of rows).
fn read_lin_auto(
    src: &dyn TensorSource,
    name: &str,
    cols: usize,
    opts: LoadOptions,
) -> Result<Lin, FamilyError> {
    let w = load_weight(src, name, opts).map_err(load_err)?;
    if w.is_empty() || !w.len().is_multiple_of(cols) {
        return Err(load_err(format!(
            "{name}: {} values is not a whole number of {cols}-wide rows",
            w.len()
        )));
    }
    let rows = w.len() / cols;
    Ok(Lin {
        w,
        rows,
        cols,
        bias: None,
    })
}

/// A Mamba-2 mixer from `{p}in_proj.weight` and friends; `fold` = `(ssm_in, ssm_mup)` is multiplied
/// into the input projection (rows `z`, `x`, `B`, `C`, `dt`).
fn read_mamba(
    src: &dyn TensorSource,
    p: &str,
    mc: &Mamba2Config,
    bias: bool,
    fold: Option<(f32, [f32; 5])>,
) -> Result<Mamba2, FamilyError> {
    let n = |s: &str| format!("{p}{s}");
    let (h, di, nh) = (mc.d_model, mc.d_inner(), mc.n_heads);
    let gs = mc.n_groups * mc.d_state;
    let mut in_proj = read_vec(src, &n("in_proj.weight"), mc.proj_dim() * h)?;
    let mut in_bias = if bias {
        Some(read_vec(src, &n("in_proj.bias"), mc.proj_dim())?)
    } else {
        None
    };
    if let Some((ssm_in, mup)) = fold {
        for (r, row) in in_proj.chunks_exact_mut(h).enumerate() {
            let m = if r < di {
                mup[0]
            } else if r < 2 * di {
                mup[1]
            } else if r < 2 * di + gs {
                mup[2]
            } else if r < 2 * di + 2 * gs {
                mup[3]
            } else {
                mup[4]
            };
            row.iter_mut().for_each(|v| *v *= ssm_in * m);
            if let Some(b) = &mut in_bias {
                b[r] *= m;
            }
        }
    }
    let w = Mamba2Weights {
        in_proj,
        in_bias,
        conv_w: read_vec(src, &n("conv1d.weight"), mc.conv_dim() * mc.d_conv)?,
        conv_b: if mc.conv_bias {
            Some(read_vec(src, &n("conv1d.bias"), mc.conv_dim())?)
        } else {
            None
        },
        dt_bias: read_vec(src, &n("dt_bias"), nh)?,
        a_log: read_vec(src, &n("A_log"), nh)?,
        d: read_vec(src, &n("D"), nh)?,
        norm_w: read_vec(src, &n("norm.weight"), di)?,
        out_proj: read_vec(src, &n("out_proj.weight"), h * di)?,
        out_bias: if bias {
            Some(read_vec(src, &n("out_proj.bias"), h)?)
        } else {
            None
        },
    };
    Mamba2::new(mc.clone(), w).map_err(load_err)
}

/// Gate / up / down at `{p}{gate,up,down}_proj` style names.
#[allow(clippy::too_many_arguments)]
fn read_mlp(
    src: &dyn TensorSource,
    names: [Option<String>; 3],
    inter: usize,
    h: usize,
    bias: bool,
    act: Act,
    mul: [f32; 2],
    opts: LoadOptions,
) -> Result<Mlp, FamilyError> {
    let [g, u, d] = names;
    Ok(Mlp {
        gate: match g {
            Some(g) => Some(read_lin(src, &g, inter, h, bias, opts)?),
            None => None,
        },
        up: read_lin(src, &u.unwrap_or_default(), inter, h, bias, opts)?,
        down: read_lin(src, &d.unwrap_or_default(), h, inter, bias, opts)?,
        act,
        gate_mul: mul[0],
        down_mul: mul[1],
    })
}

/// Rows `[from, from + rows)` of a dense matrix as a matrix of their own.
fn rows_of(v: &[f32], cols: usize, from: usize, rows: usize) -> Lin {
    Lin::dense(v[from * cols..(from + rows) * cols].to_vec(), rows, cols)
}

impl Hybrid2Model {
    /// Load every layer from a Hugging Face style checkpoint.
    pub fn load(
        cfg: Hybrid2Config,
        src: &dyn TensorSource,
        opts: LoadOptions,
    ) -> Result<Hybrid2Model, FamilyError> {
        cfg.validate()?;
        let h = cfg.hidden;
        let fam = cfg.family;
        let (embed_name, norm_name, lp) = match fam {
            Family::FalconH1 => (
                "model.embed_tokens.weight",
                "model.final_layernorm.weight",
                "model.layers",
            ),
            Family::GraniteMoeHybrid => (
                "model.embed_tokens.weight",
                "model.norm.weight",
                "model.layers",
            ),
            Family::NemotronH => (
                first(
                    src,
                    &["backbone.embeddings.weight", "backbone.embed_tokens.weight"],
                ),
                "backbone.norm_f.weight",
                "backbone.layers",
            ),
            Family::Lfm2 => (
                "model.embed_tokens.weight",
                "model.embedding_norm.weight",
                "model.layers",
            ),
        };
        let embed = src.read(embed_name).map_err(load_err)?;
        if embed.is_empty() || !embed.len().is_multiple_of(h) {
            return Err(load_err(
                "the embedding table is not a whole number of rows",
            ));
        }
        let vocab = embed.len() / h;
        if cfg.vocab != 0 && vocab < cfg.vocab {
            return Err(load_err(format!(
                "the embedding table has {vocab} rows but the configuration promises {}",
                cfg.vocab
            )));
        }
        let final_norm = read_vec(src, norm_name, h)?;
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
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, &kind) in cfg.layers.iter().enumerate() {
            let p = format!("{lp}.{i}.");
            let stages = match fam {
                Family::FalconH1 => Self::load_falcon(&cfg, src, &p, opts)?,
                Family::GraniteMoeHybrid => Self::load_granite(&cfg, src, &p, kind, opts)?,
                Family::NemotronH => Self::load_nemotron(&cfg, src, &p, kind, opts)?,
                Family::Lfm2 => Self::load_lfm2(&cfg, src, &p, kind, opts)?,
            };
            layers.push(Layer { stages });
        }
        Ok(Hybrid2Model {
            reg: Default::default(),
            cfg,
            embed,
            final_norm,
            head,
            layers,
            vocab,
            threads: opts.threads,
        })
    }

    fn attn(
        cfg: &Hybrid2Config,
        src: &dyn TensorSource,
        names: [String; 4],
        norms: Option<[String; 2]>,
        opts: LoadOptions,
    ) -> Result<Attn, FamilyError> {
        let h = cfg.hidden;
        let (qd, kd, hd) = (cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let [q, k, v, o] = names;
        let (q_norm, k_norm) = match norms {
            Some([qn, kn]) => (Some(read_vec(src, &qn, hd)?), Some(read_vec(src, &kn, hd)?)),
            None => (None, None),
        };
        let m = &cfg.mul;
        Ok(Attn {
            wq: read_lin(src, &q, qd, h, cfg.attn_bias, opts)?,
            wk: read_lin(src, &k, kd, h, cfg.attn_bias, opts)?,
            wv: read_lin(src, &v, kd, h, cfg.attn_bias, opts)?,
            wo: read_lin(src, &o, h, qd, cfg.attn_bias, opts)?,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: hd,
            q_norm,
            k_norm,
            rope: cfg.rope_theta,
            scale: m.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt()),
            key_mul: m.key,
            in_mul: m.attn_in,
            out_mul: m.attn_out,
            eps: cfg.eps,
        })
    }

    fn load_falcon(
        cfg: &Hybrid2Config,
        src: &dyn TensorSource,
        p: &str,
        opts: LoadOptions,
    ) -> Result<Vec<Stage>, FamilyError> {
        let h = cfg.hidden;
        let n = |s: &str| format!("{p}{s}");
        let Some(mc) = &cfg.mamba else {
            return cfg_err("the model has no Mamba settings");
        };
        let m = &cfg.mul;
        let mamba = read_mamba(
            src,
            &n("mamba."),
            mc,
            cfg.mamba_bias,
            Some((m.ssm_in, m.ssm_mup)),
        )?;
        let attn = Self::attn(
            cfg,
            src,
            [
                n("self_attn.q_proj.weight"),
                n("self_attn.k_proj.weight"),
                n("self_attn.v_proj.weight"),
                n("self_attn.o_proj.weight"),
            ],
            None,
            opts,
        )?;
        let mlp = read_mlp(
            src,
            [
                Some(n("feed_forward.gate_proj.weight")),
                Some(n("feed_forward.up_proj.weight")),
                Some(n("feed_forward.down_proj.weight")),
            ],
            cfg.ffn,
            h,
            cfg.mlp_bias,
            cfg.act,
            m.mlp,
            opts,
        )?;
        Ok(vec![
            Stage {
                norm: read_vec(src, &n("input_layernorm.weight"), h)?,
                ops: vec![
                    Op::Mamba(MambaOp {
                        m: mamba,
                        out_mul: m.ssm_out,
                    }),
                    Op::Attn(attn),
                ],
                residual: 1.0,
            },
            Stage {
                norm: read_vec(src, &n("pre_ff_layernorm.weight"), h)?,
                ops: vec![Op::Mlp(mlp)],
                residual: 1.0,
            },
        ])
    }

    fn load_granite(
        cfg: &Hybrid2Config,
        src: &dyn TensorSource,
        p: &str,
        kind: LayerKind,
        opts: LoadOptions,
    ) -> Result<Vec<Stage>, FamilyError> {
        let h = cfg.hidden;
        let n = |s: &str| format!("{p}{s}");
        let mixer = match kind {
            LayerKind::Mamba => {
                let Some(mc) = &cfg.mamba else {
                    return cfg_err("the model has no Mamba settings");
                };
                Op::Mamba(MambaOp {
                    m: read_mamba(src, &n("mamba."), mc, cfg.mamba_bias, None)?,
                    out_mul: 1.0,
                })
            }
            _ => Op::Attn(Self::attn(
                cfg,
                src,
                [
                    n("self_attn.q_proj.weight"),
                    n("self_attn.k_proj.weight"),
                    n("self_attn.v_proj.weight"),
                    n("self_attn.o_proj.weight"),
                ],
                None,
                opts,
            )?),
        };
        let mut ffn = vec![];
        if let Some(mo) = &cfg.moe {
            let (e, i) = (mo.experts, mo.inter);
            let router = read_lin(
                src,
                &n("block_sparse_moe.router.layer.weight"),
                e,
                h,
                false,
                opts,
            )?;
            let inp = read_vec(
                src,
                &n("block_sparse_moe.input_linear.weight"),
                e * 2 * i * h,
            )?;
            let out = read_vec(src, &n("block_sparse_moe.output_linear.weight"), e * h * i)?;
            let experts = (0..e)
                .map(|x| Mlp {
                    gate: Some(rows_of(&inp, h, x * 2 * i, i)),
                    up: rows_of(&inp, h, x * 2 * i + i, i),
                    down: rows_of(&out, i, x * h, h),
                    act: cfg.act,
                    gate_mul: 1.0,
                    down_mul: 1.0,
                })
                .collect();
            ffn.push(Op::Moe(Moe {
                router,
                bias: vec![],
                experts,
                top_k: mo.top_k,
                route: mo.route,
            }));
        }
        if cfg.ffn > 0 {
            let s = cfg.ffn;
            let inp = read_vec(src, &n("shared_mlp.input_linear.weight"), 2 * s * h)?;
            let out = read_vec(src, &n("shared_mlp.output_linear.weight"), h * s)?;
            ffn.push(Op::Mlp(Mlp {
                gate: Some(rows_of(&inp, h, 0, s)),
                up: rows_of(&inp, h, s, s),
                down: Lin::dense(out, h, s),
                act: cfg.act,
                gate_mul: 1.0,
                down_mul: 1.0,
            }));
        }
        let r = cfg.mul.residual;
        Ok(vec![
            Stage {
                norm: read_vec(src, &n("input_layernorm.weight"), h)?,
                ops: vec![mixer],
                residual: r,
            },
            Stage {
                norm: read_vec(src, &n("post_attention_layernorm.weight"), h)?,
                ops: ffn,
                residual: r,
            },
        ])
    }

    fn load_nemotron(
        cfg: &Hybrid2Config,
        src: &dyn TensorSource,
        p: &str,
        kind: LayerKind,
        opts: LoadOptions,
    ) -> Result<Vec<Stage>, FamilyError> {
        let h = cfg.hidden;
        let n = |s: &str| format!("{p}mixer.{s}");
        let ops = match kind {
            LayerKind::Mamba => {
                let Some(mc) = &cfg.mamba else {
                    return cfg_err("the model has no Mamba settings");
                };
                vec![Op::Mamba(MambaOp {
                    m: read_mamba(src, &n(""), mc, cfg.mamba_bias, None)?,
                    out_mul: 1.0,
                })]
            }
            LayerKind::Attention => vec![Op::Attn(Self::attn(
                cfg,
                src,
                [
                    n("q_proj.weight"),
                    n("k_proj.weight"),
                    n("v_proj.weight"),
                    n("o_proj.weight"),
                ],
                None,
                opts,
            )?)],
            LayerKind::Mlp => vec![Op::Mlp(read_mlp(
                src,
                [None, Some(n("up_proj.weight")), Some(n("down_proj.weight"))],
                cfg.ffn,
                h,
                cfg.mlp_bias,
                cfg.act,
                [1.0; 2],
                opts,
            )?)],
            LayerKind::Moe => {
                let Some(mo) = &cfg.moe else {
                    return cfg_err("the model has MoE layers but no expert settings");
                };
                let router = read_lin(src, &n("gate.weight"), mo.experts, h, false, opts)?;
                let bias = if src.has(&n("gate.e_score_correction_bias")) {
                    read_vec(src, &n("gate.e_score_correction_bias"), mo.experts)?
                } else {
                    vec![]
                };
                let mut experts = vec![];
                for e in 0..mo.experts {
                    experts.push(read_mlp(
                        src,
                        [
                            None,
                            Some(n(&format!("experts.{e}.up_proj.weight"))),
                            Some(n(&format!("experts.{e}.down_proj.weight"))),
                        ],
                        mo.inter,
                        h,
                        cfg.mlp_bias,
                        cfg.act,
                        [1.0; 2],
                        opts,
                    )?);
                }
                let mut ops = vec![Op::Moe(Moe {
                    router,
                    bias,
                    experts,
                    top_k: mo.top_k,
                    route: mo.route,
                })];
                if mo.shared > 0 {
                    ops.push(Op::Mlp(read_mlp(
                        src,
                        [
                            None,
                            Some(n("shared_experts.up_proj.weight")),
                            Some(n("shared_experts.down_proj.weight")),
                        ],
                        mo.shared,
                        h,
                        cfg.mlp_bias,
                        cfg.act,
                        [1.0; 2],
                        opts,
                    )?));
                }
                ops
            }
            _ => return cfg_err("a Nemotron-H layer is Mamba, attention, MLP or MoE"),
        };
        Ok(vec![Stage {
            norm: read_vec(src, &format!("{p}norm.weight"), h)?,
            ops,
            residual: 1.0,
        }])
    }

    fn load_lfm2(
        cfg: &Hybrid2Config,
        src: &dyn TensorSource,
        p: &str,
        kind: LayerKind,
        opts: LoadOptions,
    ) -> Result<Vec<Stage>, FamilyError> {
        let h = cfg.hidden;
        let n = |s: &str| format!("{p}{s}");
        let op = match kind {
            LayerKind::Conv => {
                let l = cfg.conv_l;
                Op::Conv(ShortConv {
                    in_proj: read_lin(src, &n("conv.in_proj.weight"), 3 * h, h, false, opts)?,
                    out_proj: read_lin(src, &n("conv.out_proj.weight"), h, h, false, opts)?,
                    w: read_vec(src, &n("conv.conv.weight"), h * l)?,
                    bias: if cfg.conv_bias {
                        Some(read_vec(src, &n("conv.conv.bias"), h)?)
                    } else {
                        None
                    },
                    l,
                })
            }
            _ => Op::Attn(Self::attn(
                cfg,
                src,
                [
                    n("self_attn.q_proj.weight"),
                    n("self_attn.k_proj.weight"),
                    n("self_attn.v_proj.weight"),
                    n("self_attn.out_proj.weight"),
                ],
                Some([
                    n("self_attn.q_layernorm.weight"),
                    n("self_attn.k_layernorm.weight"),
                ]),
                opts,
            )?),
        };
        let w1 = read_lin_auto(src, &n("feed_forward.w1.weight"), h, opts)?;
        let ff = w1.rows;
        let mlp = Mlp {
            gate: Some(w1),
            up: read_lin(src, &n("feed_forward.w3.weight"), ff, h, false, opts)?,
            down: read_lin(src, &n("feed_forward.w2.weight"), h, ff, false, opts)?,
            act: Act::Silu,
            gate_mul: 1.0,
            down_mul: 1.0,
        };
        Ok(vec![
            Stage {
                norm: read_vec(src, &n("operator_norm.weight"), h)?,
                ops: vec![op],
                residual: 1.0,
            },
            Stage {
                norm: read_vec(src, &n("ffn_norm.weight"), h)?,
                ops: vec![Op::Mlp(mlp)],
                residual: 1.0,
            },
        ])
    }

    pub fn config(&self) -> &Hybrid2Config {
        &self.cfg
    }
    pub fn hidden(&self) -> usize {
        self.cfg.hidden
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn family(&self) -> Family {
        self.cfg.family
    }
    /// The block kind of every layer.
    pub fn layer_kinds(&self) -> &[LayerKind] {
        &self.cfg.layers
    }

    /// Put the big matrices on `be`; never fails — the report says what happened and whatever the
    /// device does not take stays on the CPU. A device that fails while running is switched off and
    /// the products fall back to the CPU (see [`Hybrid2Model::accel_failure`]).
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> crate::accel::AttachReport {
        self.reg = Default::default();
        let mut mats: Vec<(&[f32], usize)> = vec![];
        for l in &self.layers {
            for s in &l.stages {
                for op in &s.ops {
                    op.matrices(&mut mats);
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

    pub fn new_state(&self) -> Hybrid2State {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let mut ls = LayerState::default();
                for op in l.stages.iter().flat_map(|s| &s.ops) {
                    match op {
                        Op::Attn(_) => ls.kv = Some(Kv::default()),
                        Op::Mamba(m) => ls.ssm = Some(m.m.new_state()),
                        Op::Conv(c) => {
                            ls.conv = Some(vec![0.0; c.out_proj.rows * (c.l - 1)]);
                        }
                        Op::Mlp(_) | Op::Moe(_) => {}
                    }
                }
                ls
            })
            .collect();
        Hybrid2State { layers, pos: 0 }
    }

    pub fn forward(&self, st: &mut Hybrid2State, token: usize) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(st, &[token])
    }

    /// Process `tokens` (continuing from `st`) and return the logits of the last one. Equal, within
    /// rounding, to calling [`Hybrid2Model::forward`] for each token.
    pub fn forward_batch(
        &self,
        st: &mut Hybrid2State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.vocab) {
            return Err(ModelError::Token(t));
        }
        if st.layers.len() != self.layers.len() {
            return Err(ModelError::Shape(
                "the state belongs to a different model".into(),
            ));
        }
        if self.cfg.has_attention() && st.pos + tokens.len() > self.cfg.context {
            return Err(ModelError::ContextFull(self.cfg.context));
        }
        let mut last = vec![];
        for c in tokens.chunks(CHUNK) {
            last = self.run_chunk(st, c)?;
        }
        Ok(last)
    }

    fn run_chunk(&self, st: &mut Hybrid2State, toks: &[usize]) -> Result<Vec<f32>, ModelError> {
        let (h, b, nt) = (self.cfg.hidden, toks.len(), self.threads);
        let mut x = vec![0.0f32; b * h];
        for (t, &tok) in toks.iter().enumerate() {
            let e = &self.embed[tok * h..(tok + 1) * h];
            for (o, v) in x[t * h..(t + 1) * h].iter_mut().zip(e) {
                *o = v * self.cfg.mul.embed;
            }
        }
        let pos0 = st.pos;
        let mut normed = vec![0.0f32; b * h];
        for (layer, ls) in self.layers.iter().zip(st.layers.iter_mut()) {
            for stage in &layer.stages {
                for (xr, nr) in x.chunks_exact(h).zip(normed.chunks_exact_mut(h)) {
                    rmsnorm(xr, &stage.norm, self.cfg.eps, nr);
                }
                let mut acc = vec![0.0f32; b * h];
                for op in &stage.ops {
                    let o = op.run(ls, &normed, b, pos0, h, nt)?;
                    acc.iter_mut().zip(&o).for_each(|(a, o)| *a += o);
                }
                x.iter_mut()
                    .zip(&acc)
                    .for_each(|(x, a)| *x += stage.residual * a);
            }
        }
        st.pos += b;
        let mut nx = vec![0.0f32; h];
        rmsnorm(&x[(b - 1) * h..], &self.final_norm, self.cfg.eps, &mut nx);
        let mut logits = vec![0.0f32; self.vocab];
        match &self.head {
            Some(w) => mm(w, h, &nx, 1, &mut logits, &mut Vec::new(), nt)?,
            None => crate::ops::matvec(&self.embed, h, &nx, &mut logits),
        }
        if self.cfg.mul.logits != 1.0 {
            logits.iter_mut().for_each(|v| *v *= self.cfg.mul.logits);
        }
        Ok(logits)
    }
}

impl Op {
    fn matrices<'a>(&'a self, out: &mut Vec<(&'a [f32], usize)>) {
        match self {
            Op::Mamba(m) => out.extend(m.m.matrices()),
            Op::Attn(a) => {
                for l in [&a.wq, &a.wk, &a.wv, &a.wo] {
                    out.extend(l.matrix());
                }
            }
            Op::Conv(c) => {
                out.extend(c.in_proj.matrix());
                out.extend(c.out_proj.matrix());
            }
            Op::Mlp(m) => m.matrices(out),
            Op::Moe(m) => {
                out.extend(m.router.matrix());
                m.experts.iter().for_each(|e| e.matrices(out));
            }
        }
    }

    fn run(
        &self,
        ls: &mut LayerState,
        x: &[f32],
        b: usize,
        pos0: usize,
        h: usize,
        nt: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let missing = || ModelError::Shape("the state belongs to a different model".into());
        match self {
            Op::Mamba(m) => {
                let s = ls.ssm.as_mut().ok_or_else(missing)?;
                let mut o =
                    m.m.prefill(s, x)
                        .map_err(|e| ModelError::Shape(e.to_string()))?;
                if m.out_mul != 1.0 {
                    o.iter_mut().for_each(|v| *v *= m.out_mul);
                }
                Ok(o)
            }
            Op::Attn(a) => a.run(ls.kv.as_mut().ok_or_else(missing)?, x, b, pos0, nt),
            Op::Conv(c) => c.run(ls.conv.as_mut().ok_or_else(missing)?, x, b, nt),
            Op::Mlp(m) => m.run(x, b, nt),
            Op::Moe(m) => m.run(x, b, h, nt),
        }
    }
}

impl Mlp {
    fn matrices<'a>(&'a self, out: &mut Vec<(&'a [f32], usize)>) {
        for l in self.gate.iter().chain([&self.up, &self.down]) {
            out.extend(l.matrix());
        }
    }
}

impl LanguageModel for Hybrid2Model {
    type State = Hybrid2State;
    fn new_state(&self) -> Hybrid2State {
        Hybrid2Model::new_state(self)
    }
    fn forward_batch(
        &self,
        st: &mut Hybrid2State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        Hybrid2Model::forward_batch(self, st, tokens)
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn context(&self) -> usize {
        self.cfg.context
    }
    fn position(&self, st: &Hybrid2State) -> usize {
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
    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }

    const FALCON: &str = r#"{"model_type":"falcon_h1","hidden_size":16,"num_hidden_layers":3,"num_attention_heads":4,
        "num_key_value_heads":2,"head_dim":8,"intermediate_size":24,"vocab_size":20,"max_position_embeddings":160,
        "rms_norm_eps":1e-5,"hidden_act":"silu","rope_theta":10000.0,"mamba_d_ssm":32,"mamba_n_heads":4,"mamba_d_head":8,
        "mamba_n_groups":2,"mamba_d_state":4,"mamba_d_conv":3,"mamba_chunk_size":4,"mamba_conv_bias":true,
        "mamba_norm_before_gate":false,"mamba_rms_norm":true,"embedding_multiplier":1.5,"lm_head_multiplier":0.5,
        "key_multiplier":0.8,"attention_in_multiplier":1.2,"attention_out_multiplier":0.7,"ssm_in_multiplier":0.9,
        "ssm_out_multiplier":0.6,"ssm_multipliers":[0.5,1.1,0.9,1.3,0.7],"mlp_multipliers":[0.8,1.2]}"#;
    const GRANITE: &str = r#"{"model_type":"granitemoehybrid","hidden_size":16,"num_hidden_layers":4,
        "layer_types":["mamba","attention","mamba","attention"],"num_attention_heads":4,"num_key_value_heads":2,
        "intermediate_size":12,"shared_intermediate_size":20,"num_local_experts":4,"num_experts_per_tok":2,
        "vocab_size":20,"max_position_embeddings":160,"rms_norm_eps":1e-5,"hidden_act":"silu",
        "position_embedding_type":"nope","embedding_multiplier":2.0,"attention_multiplier":0.25,
        "residual_multiplier":0.5,"logits_scaling":4.0,"mamba_n_heads":4,"mamba_d_head":8,"mamba_n_groups":1,
        "mamba_d_state":4,"mamba_d_conv":3,"mamba_chunk_size":4,"mamba_expand":2,"mamba_conv_bias":true}"#;
    const NEMO: &str = r#"{"model_type":"nemotron_h","hidden_size":16,"hybrid_override_pattern":"M-*EM",
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":24,"vocab_size":20,
        "max_position_embeddings":160,"layer_norm_epsilon":1e-5,"mlp_hidden_act":"relu2","mamba_num_heads":4,
        "mamba_head_dim":8,"n_groups":2,"ssm_state_size":4,"conv_kernel":3,"chunk_size":4,"use_conv_bias":true,
        "n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":12,"moe_shared_expert_intermediate_size":10,
        "routed_scaling_factor":2.5,"n_group":1,"topk_group":1,"norm_topk_prob":true}"#;
    const LFM2: &str = r#"{"model_type":"lfm2","hidden_size":16,"num_hidden_layers":4,"num_attention_heads":4,
        "num_key_value_heads":2,"layer_types":["conv","conv","full_attention","conv"],"conv_L_cache":3,"conv_bias":false,
        "norm_eps":1e-5,"vocab_size":20,"max_position_embeddings":160,"rope_theta":1000000.0,"intermediate_size":40}"#;
    const ALL: [&str; 4] = [FALCON, GRANITE, NEMO, LFM2];
    const TOKS: [usize; 9] = [3, 7, 1, 12, 5, 9, 19, 0, 4];

    type Map = HashMap<String, Vec<f32>>;

    fn synth_mamba(m: &mut Map, p: &str, mc: &Mamba2Config, s: &mut u64, bias: bool) {
        let h = mc.d_model;
        m.insert(format!("{p}in_proj.weight"), rnd(s, mc.proj_dim() * h, 0.6));
        m.insert(
            format!("{p}conv1d.weight"),
            rnd(s, mc.conv_dim() * mc.d_conv, 0.8),
        );
        if mc.conv_bias {
            m.insert(format!("{p}conv1d.bias"), rnd(s, mc.conv_dim(), 0.2));
        }
        m.insert(format!("{p}dt_bias"), rnd(s, mc.n_heads, 0.6));
        m.insert(format!("{p}A_log"), rnd(s, mc.n_heads, 1.0));
        m.insert(format!("{p}D"), norm_w(s, mc.n_heads));
        m.insert(format!("{p}norm.weight"), norm_w(s, mc.d_inner()));
        m.insert(format!("{p}out_proj.weight"), rnd(s, h * mc.d_inner(), 0.6));
        if bias {
            m.insert(format!("{p}in_proj.bias"), rnd(s, mc.proj_dim(), 0.2));
            m.insert(format!("{p}out_proj.bias"), rnd(s, h, 0.2));
        }
    }
    fn synth_attn(m: &mut Map, p: &str, c: &Hybrid2Config, s: &mut u64, out: &str) {
        let (h, qd, kd) = (c.hidden, c.q_dim(), c.kv_dim());
        m.insert(format!("{p}q_proj.weight"), rnd(s, qd * h, 0.5));
        m.insert(format!("{p}k_proj.weight"), rnd(s, kd * h, 0.5));
        m.insert(format!("{p}v_proj.weight"), rnd(s, kd * h, 0.5));
        m.insert(format!("{p}{out}.weight"), rnd(s, h * qd, 0.5));
    }
    fn put_mlp(m: &mut Map, p: &str, names: [&str; 3], inter: usize, h: usize, s: &mut u64) {
        let [a, b, d] = names;
        for (n, len) in [(a, inter * h), (b, inter * h), (d, h * inter)] {
            if !n.is_empty() {
                m.insert(format!("{p}{n}.weight"), rnd(s, len, 0.5));
            }
        }
    }

    /// A checkpoint with the tensor names of the family; `lm_head` only when `head`.
    fn synth(cfg: &Hybrid2Config, seed: u64, head: bool) -> MapSource {
        let mut s = seed;
        let mut m: Map = HashMap::new();
        let (h, v) = (cfg.hidden, 20usize);
        let (embed, norm, lp) = match cfg.family {
            Family::FalconH1 => (
                "model.embed_tokens.weight",
                "model.final_layernorm.weight",
                "model.layers",
            ),
            Family::GraniteMoeHybrid => (
                "model.embed_tokens.weight",
                "model.norm.weight",
                "model.layers",
            ),
            Family::NemotronH => (
                "backbone.embeddings.weight",
                "backbone.norm_f.weight",
                "backbone.layers",
            ),
            Family::Lfm2 => (
                "model.embed_tokens.weight",
                "model.embedding_norm.weight",
                "model.layers",
            ),
        };
        m.insert(embed.into(), rnd(&mut s, v * h, 0.6));
        m.insert(norm.into(), norm_w(&mut s, h));
        if head {
            m.insert("lm_head.weight".into(), rnd(&mut s, v * h, 0.6));
        }
        for (i, &kind) in cfg.layers.iter().enumerate() {
            let p = format!("{lp}.{i}.");
            match cfg.family {
                Family::FalconH1 => {
                    m.insert(format!("{p}input_layernorm.weight"), norm_w(&mut s, h));
                    m.insert(format!("{p}pre_ff_layernorm.weight"), norm_w(&mut s, h));
                    let mc = cfg.mamba.as_ref().unwrap();
                    synth_mamba(&mut m, &format!("{p}mamba."), mc, &mut s, cfg.mamba_bias);
                    synth_attn(&mut m, &format!("{p}self_attn."), cfg, &mut s, "o_proj");
                    put_mlp(
                        &mut m,
                        &format!("{p}feed_forward."),
                        ["gate_proj", "up_proj", "down_proj"],
                        cfg.ffn,
                        h,
                        &mut s,
                    );
                }
                Family::GraniteMoeHybrid => {
                    m.insert(format!("{p}input_layernorm.weight"), norm_w(&mut s, h));
                    m.insert(
                        format!("{p}post_attention_layernorm.weight"),
                        norm_w(&mut s, h),
                    );
                    if kind == LayerKind::Mamba {
                        let mc = cfg.mamba.as_ref().unwrap();
                        synth_mamba(&mut m, &format!("{p}mamba."), mc, &mut s, cfg.mamba_bias);
                    } else {
                        synth_attn(&mut m, &format!("{p}self_attn."), cfg, &mut s, "o_proj");
                    }
                    let sh = cfg.ffn;
                    m.insert(
                        format!("{p}shared_mlp.input_linear.weight"),
                        rnd(&mut s, 2 * sh * h, 0.5),
                    );
                    m.insert(
                        format!("{p}shared_mlp.output_linear.weight"),
                        rnd(&mut s, h * sh, 0.5),
                    );
                    if let Some(mo) = &cfg.moe {
                        let (e, i) = (mo.experts, mo.inter);
                        m.insert(
                            format!("{p}block_sparse_moe.router.layer.weight"),
                            rnd(&mut s, e * h, 1.5),
                        );
                        m.insert(
                            format!("{p}block_sparse_moe.input_linear.weight"),
                            rnd(&mut s, e * 2 * i * h, 0.5),
                        );
                        m.insert(
                            format!("{p}block_sparse_moe.output_linear.weight"),
                            rnd(&mut s, e * h * i, 0.5),
                        );
                    }
                }
                Family::NemotronH => {
                    m.insert(format!("{p}norm.weight"), norm_w(&mut s, h));
                    let q = format!("{p}mixer.");
                    match kind {
                        LayerKind::Mamba => {
                            let mc = cfg.mamba.as_ref().unwrap();
                            synth_mamba(&mut m, &q, mc, &mut s, cfg.mamba_bias);
                        }
                        LayerKind::Attention => synth_attn(&mut m, &q, cfg, &mut s, "o_proj"),
                        LayerKind::Mlp => {
                            put_mlp(&mut m, &q, ["", "up_proj", "down_proj"], cfg.ffn, h, &mut s)
                        }
                        _ => {
                            let mo = cfg.moe.as_ref().unwrap();
                            m.insert(format!("{q}gate.weight"), rnd(&mut s, mo.experts * h, 1.5));
                            m.insert(
                                format!("{q}gate.e_score_correction_bias"),
                                rnd(&mut s, mo.experts, 0.3),
                            );
                            for e in 0..mo.experts {
                                put_mlp(
                                    &mut m,
                                    &format!("{q}experts.{e}."),
                                    ["", "up_proj", "down_proj"],
                                    mo.inter,
                                    h,
                                    &mut s,
                                );
                            }
                            put_mlp(
                                &mut m,
                                &format!("{q}shared_experts."),
                                ["", "up_proj", "down_proj"],
                                mo.shared,
                                h,
                                &mut s,
                            );
                        }
                    }
                }
                Family::Lfm2 => {
                    m.insert(format!("{p}operator_norm.weight"), norm_w(&mut s, h));
                    m.insert(format!("{p}ffn_norm.weight"), norm_w(&mut s, h));
                    if kind == LayerKind::Conv {
                        m.insert(
                            format!("{p}conv.in_proj.weight"),
                            rnd(&mut s, 3 * h * h, 0.5),
                        );
                        m.insert(format!("{p}conv.out_proj.weight"), rnd(&mut s, h * h, 0.5));
                        m.insert(
                            format!("{p}conv.conv.weight"),
                            rnd(&mut s, h * cfg.conv_l, 0.9),
                        );
                        if cfg.conv_bias {
                            m.insert(format!("{p}conv.conv.bias"), rnd(&mut s, h, 0.2));
                        }
                    } else {
                        synth_attn(&mut m, &format!("{p}self_attn."), cfg, &mut s, "out_proj");
                        let hd = cfg.head_dim;
                        m.insert(
                            format!("{p}self_attn.q_layernorm.weight"),
                            norm_w(&mut s, hd),
                        );
                        m.insert(
                            format!("{p}self_attn.k_layernorm.weight"),
                            norm_w(&mut s, hd),
                        );
                    }
                    put_mlp(
                        &mut m,
                        &format!("{p}feed_forward."),
                        ["w1", "w3", "w2"],
                        24,
                        h,
                        &mut s,
                    );
                }
            }
        }
        MapSource(m)
    }

    fn model_of(json: &str, seed: u64, head: bool) -> Hybrid2Model {
        let cfg = Hybrid2Config::from_hf_config(json).unwrap();
        let src = synth(&cfg, seed, head);
        Hybrid2Model::load(cfg, &src, LoadOptions::default()).unwrap()
    }
    fn model(json: &str, seed: u64) -> Hybrid2Model {
        model_of(json, seed, true)
    }
    /// The model of `json` loaded from a checkpoint whose tensors accepted by `change` are
    /// replaced by other random values.
    fn changed(json: &str, seed: u64, change: impl Fn(&str) -> bool) -> Hybrid2Model {
        let cfg = Hybrid2Config::from_hf_config(json).unwrap();
        let mut src = synth(&cfg, seed, true);
        let mut s = 777u64;
        let mut names: Vec<String> = src.0.keys().filter(|k| change(k)).cloned().collect();
        names.sort();
        assert!(!names.is_empty());
        for k in names {
            let len = src.0[&k].len();
            src.0.insert(k, rnd(&mut s, len, 0.9));
        }
        Hybrid2Model::load(cfg, &src, LoadOptions::default()).unwrap()
    }
    fn logits(m: &Hybrid2Model, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn stepped(m: &Hybrid2Model, toks: &[usize]) -> Vec<f32> {
        let mut st = m.new_state();
        let mut last = vec![];
        for &t in toks {
            last = m.forward(&mut st, t).unwrap();
        }
        last
    }
    fn with(json: &str, from: &str, to: &str) -> String {
        assert!(json.contains(from), "{from}");
        json.replacen(from, to, 1)
    }

    #[test]
    fn the_layer_patterns_are_read() {
        use LayerKind::*;
        assert_eq!(
            parse_pattern("M-*E M").unwrap(),
            [Mamba, Mlp, Attention, Moe, Mamba]
        );
        assert!(parse_pattern("M-X").is_err());
        assert!(parse_pattern("   ").is_err());
        let c = Hybrid2Config::from_hf_config(NEMO).unwrap();
        assert_eq!(c.layers, [Mamba, Mlp, Attention, Moe, Mamba]);
        // the list form of newer configs
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""layers_block_type":["mamba","mlp","attention","moe","mamba"]"#,
        );
        assert_eq!(Hybrid2Config::from_hf_config(&j).unwrap().layers, c.layers);
        let c = Hybrid2Config::from_hf_config(GRANITE).unwrap();
        assert_eq!(c.layers, [Mamba, Attention, Mamba, Attention]);
        assert_eq!(c.rope_theta, None);
        assert!((c.mul.logits - 0.25).abs() < 1e-9);
        let c = Hybrid2Config::from_hf_config(LFM2).unwrap();
        assert_eq!(c.layers, [Conv, Conv, Attention, Conv]);
        let j = with(
            LFM2,
            r#""layer_types":["conv","conv","full_attention","conv"]"#,
            r#""full_attn_idxs":[1,3]"#,
        );
        let c = Hybrid2Config::from_hf_config(&j).unwrap();
        assert_eq!(c.layers, [Conv, Attention, Conv, Attention]);
        let c = Hybrid2Config::from_hf_config(FALCON).unwrap();
        assert!(c.layers.iter().all(|&k| k == Parallel) && c.layers.len() == 3);
        assert_eq!(c.mul.ssm_mup, [0.5, 1.1, 0.9, 1.3, 0.7]);
        assert_eq!(c.mul.mlp, [0.8, 1.2]);
        for j in ALL {
            assert!(Hybrid2Config::handles(
                Hybrid2Config::from_hf_config(j)
                    .map(|_| {
                        let v: Value = serde_json::from_str(j).unwrap();
                        v["model_type"].as_str().unwrap().to_string()
                    })
                    .unwrap()
                    .as_str()
            ));
        }
        assert!(!Hybrid2Config::handles("zamba2"));
    }

    #[test]
    fn every_family_is_finite_deterministic_and_batch_equals_steps() {
        for json in ALL {
            let m = model(json, 5);
            let a = logits(&m, &TOKS);
            assert_eq!(a.len(), 20);
            assert!(a.iter().all(|v| v.is_finite()));
            assert!(a.iter().any(|&v| v != 0.0));
            assert_eq!(a, logits(&model(json, 5), &TOKS), "{:?}", m.family());
            assert_ne!(a, logits(&model(json, 6), &TOKS));
            assert!(close(&a, &stepped(&m, &TOKS), 2e-3), "{:?}", m.family());
            // split across calls
            let mut st = m.new_state();
            m.forward_batch(&mut st, &TOKS[..4]).unwrap();
            let b = m.forward_batch(&mut st, &TOKS[4..]).unwrap();
            assert!(close(&a, &b, 2e-3), "{:?}", m.family());
            assert_eq!(st.pos, TOKS.len());
        }
    }

    #[test]
    fn a_long_prompt_crossing_the_chunk_size_equals_steps() {
        let toks: Vec<usize> = (0..CHUNK + 9).map(|i| (i * 7 + 3) % 20).collect();
        for json in ALL {
            let m = model(json, 8);
            assert!(
                close(&logits(&m, &toks), &stepped(&m, &toks), 3e-3),
                "{:?}",
                m.family()
            );
        }
    }

    #[test]
    fn the_head_may_be_tied_to_the_embedding() {
        for json in ALL {
            let m = model_of(json, 2, false);
            assert!(m.head.is_none());
            let a = logits(&m, &TOKS);
            assert!(a.iter().all(|v| v.is_finite()));
            assert!(close(&a, &stepped(&m, &TOKS), 2e-3));
        }
    }

    // ---------------------------------------------------------------- Falcon-H1

    #[test]
    fn falcon_runs_attention_and_mamba_in_parallel_with_their_multipliers() {
        let attn = |k: &str| k.contains("self_attn.");
        let mamba = |k: &str| k.contains(".mamba.");
        // both branches count
        let base = logits(&model(FALCON, 4), &TOKS);
        assert_ne!(base, logits(&changed(FALCON, 4, attn), &TOKS));
        assert_ne!(base, logits(&changed(FALCON, 4, mamba), &TOKS));
        // attention_out_multiplier = 0 silences the attention branch only
        let j = with(
            FALCON,
            r#""attention_out_multiplier":0.7"#,
            r#""attention_out_multiplier":0.0"#,
        );
        let a = logits(&model(&j, 4), &TOKS);
        assert_ne!(a, base);
        assert_eq!(a, logits(&changed(&j, 4, attn), &TOKS));
        assert_ne!(a, logits(&changed(&j, 4, mamba), &TOKS));
        // ssm_out_multiplier = 0 silences the Mamba branch only
        let j = with(
            FALCON,
            r#""ssm_out_multiplier":0.6"#,
            r#""ssm_out_multiplier":0.0"#,
        );
        let a = logits(&model(&j, 4), &TOKS);
        assert_eq!(a, logits(&changed(&j, 4, mamba), &TOKS));
        assert_ne!(a, logits(&changed(&j, 4, attn), &TOKS));
        // the logit multiplier is a plain scale of the logits
        let j = with(
            FALCON,
            r#""lm_head_multiplier":0.5"#,
            r#""lm_head_multiplier":1.0"#,
        );
        let one = logits(&model(&j, 4), &TOKS);
        let half: Vec<f32> = one.iter().map(|v| v * 0.5).collect();
        assert!(close(&base, &half, 1e-5));
        // the MLP multipliers matter, and a zero down multiplier removes the MLP
        let j = with(
            FALCON,
            r#""mlp_multipliers":[0.8,1.2]"#,
            r#""mlp_multipliers":[0.8,0.0]"#,
        );
        let a = logits(&model(&j, 4), &TOKS);
        assert_eq!(
            a,
            logits(&changed(&j, 4, |k| k.contains("feed_forward.")), &TOKS)
        );
        assert_ne!(a, base);
    }

    #[test]
    fn falcon_folds_the_mup_scalars_into_the_mamba_input_projection() {
        let cfg = Hybrid2Config::from_hf_config(FALCON).unwrap();
        let mc = cfg.mamba.clone().unwrap();
        let mut src = synth(&cfg, 9, true);
        let want = logits(
            &Hybrid2Model::load(cfg.clone(), &synth(&cfg, 9, true), LoadOptions::default())
                .unwrap(),
            &TOKS,
        );
        // the same model written with all scalars 1 and the factors multiplied into the weights
        let ones = with(
            &with(
                FALCON,
                r#""ssm_in_multiplier":0.9"#,
                r#""ssm_in_multiplier":1.0"#,
            ),
            r#""ssm_multipliers":[0.5,1.1,0.9,1.3,0.7]"#,
            r#""ssm_multipliers":[1,1,1,1,1]"#,
        );
        let cfg1 = Hybrid2Config::from_hf_config(&ones).unwrap();
        let (di, gs, h) = (mc.d_inner(), mc.n_groups * mc.d_state, mc.d_model);
        let mup = [0.5f32, 1.1, 0.9, 1.3, 0.7];
        for i in 0..cfg.layers.len() {
            let k = format!("model.layers.{i}.mamba.in_proj.weight");
            let w = src.0.get_mut(&k).unwrap();
            for (r, row) in w.chunks_exact_mut(h).enumerate() {
                let slot = if r < di {
                    0
                } else if r < 2 * di {
                    1
                } else if r < 2 * di + gs {
                    2
                } else if r < 2 * di + 2 * gs {
                    3
                } else {
                    4
                };
                row.iter_mut().for_each(|v| *v *= 0.9 * mup[slot]);
            }
        }
        let m1 = Hybrid2Model::load(cfg1, &src, LoadOptions::default()).unwrap();
        // the checkpoint of `m1` is the scaled one: reload `cfg` unscaled for the reference
        assert!(close(&logits(&m1, &TOKS), &want, 1e-4));
    }

    #[test]
    fn falcon_without_the_gated_norm_is_refused() {
        let j = with(
            FALCON,
            r#""mamba_rms_norm":true"#,
            r#""mamba_rms_norm":false"#,
        );
        assert!(matches!(
            Hybrid2Config::from_hf_config(&j),
            Err(FamilyError::Unsupported(_))
        ));
    }

    #[test]
    fn falcon_attention_uses_rope_but_nemotron_attention_has_no_positions() {
        // with RoPE, swapping two earlier tokens changes the last logits
        let m = model(FALCON, 3);
        assert_ne!(logits(&m, &[3, 7, 1, 12, 5]), logits(&m, &[7, 3, 1, 12, 5]));
        // a Nemotron-H model of one attention layer: the last token sees a set, not a sequence
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""hybrid_override_pattern":"*""#,
        );
        let m = model(&j, 3);
        let a = logits(&m, &[3, 7, 1, 12, 5]);
        let b = logits(&m, &[7, 3, 1, 12, 5]);
        assert!(close(&a, &b, 1e-5));
        assert_ne!(a, logits(&m, &[3, 7, 1, 11, 5]));
        // the same holds for Granite 4 with `nope`, and not for `rope`
        let j = with(
            &with(
                GRANITE,
                r#""num_hidden_layers":4"#,
                r#""num_hidden_layers":1"#,
            ),
            r#""layer_types":["mamba","attention","mamba","attention"]"#,
            r#""layer_types":["attention"]"#,
        );
        let a = logits(&model(&j, 3), &[3, 7, 1, 12, 5]);
        let b = logits(&model(&j, 3), &[7, 3, 1, 12, 5]);
        assert!(close(&a, &b, 1e-5));
        let r = with(&j, r#""nope""#, r#""rope""#);
        assert_ne!(
            logits(&model(&r, 3), &[3, 7, 1, 12, 5]),
            logits(&model(&r, 3), &[7, 3, 1, 12, 5])
        );
    }

    // ---------------------------------------------------------------- Granite

    #[test]
    fn granite_scales_the_residual_branches_and_the_logits() {
        // residual_multiplier 0: the layers do not contribute at all
        let j = with(
            GRANITE,
            r#""residual_multiplier":0.5"#,
            r#""residual_multiplier":0.0"#,
        );
        let a = logits(&model(&j, 4), &TOKS);
        let b = logits(&changed(&j, 4, |k| k.contains(".layers.")), &TOKS);
        assert_eq!(a, b);
        assert_ne!(a, logits(&model(GRANITE, 4), &TOKS));
        // logits_scaling divides the logits
        let one = with(
            GRANITE,
            r#""logits_scaling":4.0"#,
            r#""logits_scaling":1.0"#,
        );
        let x = logits(&model(&one, 4), &TOKS);
        let y = logits(&model(GRANITE, 4), &TOKS);
        let q: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
        assert!(close(&y, &q, 1e-5));
    }

    #[test]
    fn granite_adds_the_routed_experts_to_the_shared_mlp_and_may_be_dense() {
        let with_moe = logits(&model(GRANITE, 4), &TOKS);
        let moe = |k: &str| k.contains("block_sparse_moe.");
        assert_ne!(with_moe, logits(&changed(GRANITE, 4, moe), &TOKS));
        assert_ne!(
            with_moe,
            logits(&changed(GRANITE, 4, |k| k.contains("shared_mlp.")), &TOKS)
        );
        // no experts: only the shared MLP
        let dense = with(
            GRANITE,
            r#""num_local_experts":4"#,
            r#""num_local_experts":0"#,
        );
        let c = Hybrid2Config::from_hf_config(&dense).unwrap();
        assert!(c.moe.is_none());
        let m = model(&dense, 4);
        assert!(logits(&m, &TOKS).iter().all(|v| v.is_finite()));
        assert!(close(&logits(&m, &TOKS), &stepped(&m, &TOKS), 2e-3));
    }

    #[test]
    fn the_granite_router_softmaxes_the_chosen_logits() {
        let moe = Moe {
            router: Lin::dense(vec![0.0; 4], 4, 1),
            bias: vec![],
            experts: vec![],
            top_k: 2,
            route: Route::SoftmaxTopK,
        };
        let r = moe.choose(&[0.1, 2.0, -1.0, 1.0]);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        let e = (2.0f32 - 1.0).exp();
        assert!((r[0].1 - e / (1.0 + e)).abs() < 1e-5);
    }

    // ---------------------------------------------------------------- Nemotron-H

    #[test]
    fn the_nemotron_router_uses_the_bias_for_choosing_only() {
        let route = |norm, scale, bias: Vec<f32>, n_group, topk_group| Moe {
            router: Lin::dense(vec![0.0; 4], 4, 1),
            bias,
            experts: vec![],
            top_k: 2,
            route: Route::Sigmoid {
                n_group,
                topk_group,
                norm,
                scale,
            },
        };
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let logits = [0.0f32, 1.0, 2.0, -1.0];
        // no bias: experts 2 and 1; weights are the raw sigmoids times the scale
        let r = route(false, 2.0, vec![0.0; 4], 1, 1).choose(&logits);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [2, 1]);
        assert!((r[0].1 - 2.0 * sig(2.0)).abs() < 1e-5);
        // a bias pulls expert 0 in, but its weight stays the unbiased sigmoid
        let r = route(false, 1.0, vec![5.0, 0.0, 0.0, 0.0], 1, 1).choose(&logits);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 2]);
        assert!((r[0].1 - sig(0.0)).abs() < 1e-5);
        // normalised weights sum to the scale
        let r = route(true, 2.5, vec![0.0; 4], 1, 1).choose(&logits);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.5).abs() < 1e-4);
        // two groups of two, one group kept: both picks come from the better group
        let r = route(false, 1.0, vec![0.0; 4], 2, 1).choose(&[3.0, 2.5, 0.0, 0.5]);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1]);
        let r = route(false, 1.0, vec![0.0; 4], 2, 1).choose(&[-3.0, -2.5, 0.0, 0.5]);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [3, 2]);
    }

    #[test]
    fn nemotron_blocks_are_independent_and_squared_relu() {
        assert_eq!(Act::Relu2.apply(-3.0), 0.0);
        assert_eq!(Act::Relu2.apply(3.0), 9.0);
        let base = logits(&model(NEMO, 4), &TOKS);
        for part in [
            "mixer.experts.",
            "mixer.shared_experts.",
            "mixer.gate.weight",
            "mixer.up_proj",
            "mixer.q_proj",
            "mixer.in_proj",
        ] {
            assert_ne!(
                base,
                logits(&changed(NEMO, 4, |k| k.contains(part)), &TOKS),
                "{part}"
            );
        }
        // the MLP block `-` is a squared-ReLU MLP: scaling its input scales its hidden layer by
        // the square, so a pattern of one `-` layer gives a finite, input dependent answer
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""hybrid_override_pattern":"-""#,
        );
        let m = model(&j, 1);
        assert_eq!(m.layer_kinds(), [LayerKind::Mlp]);
        assert_ne!(logits(&m, &[1, 2]), logits(&m, &[1, 3]));
        // no experts and no MLP in the pattern: neither is asked for
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""hybrid_override_pattern":"M*""#,
        );
        let c = Hybrid2Config::from_hf_config(&j).unwrap();
        assert!(c.moe.is_none() && c.ffn == 0);
        let m = model(&j, 1);
        assert!(logits(&m, &TOKS).iter().all(|v| v.is_finite()));
        // a state of attention-free layers has no cache
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""hybrid_override_pattern":"M-EM""#,
        );
        let m = model(&j, 1);
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS).unwrap();
        assert_eq!(st.kv_bytes(), 0);
        assert!(st.ssm_bytes() > 0);
        assert_eq!(st.bytes(), st.ssm_bytes());
    }

    #[test]
    fn nemotron_with_a_latent_moe_is_refused() {
        let j = with(NEMO, r#""n_group":1"#, r#""n_group":1,"moe_latent_size":8"#);
        assert!(matches!(
            Hybrid2Config::from_hf_config(&j),
            Err(FamilyError::Unsupported(_))
        ));
    }

    // ---------------------------------------------------------------- LFM2

    #[test]
    fn the_short_convolution_is_causal_and_continues_from_its_state() {
        // one channel, taps [1, 2]: y_t = x_{t-1} + 2 x_t
        let w = [1.0f32, 2.0];
        let mut st = [0.0f32];
        let y = short_conv(&w, None, 2, 1, &mut st, &[1.0, 2.0, 3.0], 3);
        assert_eq!(y, [2.0, 5.0, 8.0]);
        assert_eq!(st, [3.0]);
        let y = short_conv(&w, Some(&[0.5]), 2, 1, &mut st, &[4.0], 1);
        assert_eq!(y, [3.0 + 8.0 + 0.5]);
        // a chunked run equals a single run for three taps and two channels
        let w = [0.5, -1.0, 2.0, 1.5, 0.25, -0.5];
        let x: Vec<f32> = (0..14).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut s1 = [0.0f32; 4];
        let whole = short_conv(&w, None, 3, 2, &mut s1, &x, 7);
        let mut s2 = [0.0f32; 4];
        let mut parts = short_conv(&w, None, 3, 2, &mut s2, &x[..6], 3);
        parts.extend(short_conv(&w, None, 3, 2, &mut s2, &x[6..], 4));
        assert_eq!(whole, parts);
        assert_eq!(s1, s2);
        // one tap needs no state
        let mut none: [f32; 0] = [];
        assert_eq!(
            short_conv(&[2.0, 3.0], None, 1, 2, &mut none, &[1.0, 1.0], 1),
            [2.0, 3.0]
        );
    }

    #[test]
    fn lfm2_conv_layers_only_see_a_short_window_and_keep_their_tail_between_calls() {
        // a model of one conv layer and kernel 3: the last logits depend on the last 3 tokens only
        let j = with(
            LFM2,
            r#""layer_types":["conv","conv","full_attention","conv"]"#,
            r#""layer_types":["conv"]"#,
        );
        let j = with(&j, r#""num_hidden_layers":4"#, r#""num_hidden_layers":1"#);
        let m = model(&j, 6);
        let a = logits(&m, &[3, 7, 1, 12, 5]);
        assert!(close(&a, &logits(&m, &[19, 7, 1, 12, 5]), 1e-5));
        assert!(close(&a, &logits(&m, &[19, 4, 1, 12, 5]), 1e-5));
        assert!(!close(&a, &logits(&m, &[3, 7, 19, 12, 5]), 1e-4));
        // one token at a time, with the state carried between calls
        assert!(close(&a, &stepped(&m, &[3, 7, 1, 12, 5]), 1e-4));
        // the state is the tail of L-1 values per channel and never grows
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS).unwrap();
        let before = st.ssm_bytes();
        assert_eq!(before, 16 * 2 * 4);
        m.forward_batch(&mut st, &TOKS).unwrap();
        assert_eq!(st.ssm_bytes(), before);
        assert_eq!(st.kv_bytes(), 0);
        // every split point of a prompt gives the same answer as one call
        let m = model(LFM2, 6);
        let whole = logits(&m, &TOKS);
        for cut in 1..TOKS.len() {
            let mut st = m.new_state();
            m.forward_batch(&mut st, &TOKS[..cut]).unwrap();
            let b = m.forward_batch(&mut st, &TOKS[cut..]).unwrap();
            assert!(close(&whole, &b, 2e-3), "cut {cut}");
        }
    }

    #[test]
    fn lfm2_takes_the_mlp_width_from_the_checkpoint_and_norms_its_heads() {
        let m = model(LFM2, 2);
        match &m.layers[0].stages[1].ops[0] {
            Op::Mlp(x) => assert_eq!((x.up.rows, x.down.cols), (24, 24)),
            _ => panic!("not an MLP"),
        }
        let base = logits(&m, &TOKS);
        assert_ne!(
            base,
            logits(&changed(LFM2, 2, |k| k.contains("q_layernorm")), &TOKS)
        );
        assert_ne!(
            base,
            logits(&changed(LFM2, 2, |k| k.contains("conv.conv.weight")), &TOKS)
        );
        // the conv bias is read when the configuration says so
        let j = with(LFM2, r#""conv_bias":false"#, r#""conv_bias":true"#);
        let cfg = Hybrid2Config::from_hf_config(&j).unwrap();
        let src = synth(&cfg, 2, true);
        assert!(src.has("model.layers.0.conv.conv.bias"));
        let mb = Hybrid2Model::load(cfg, &src, LoadOptions::default()).unwrap();
        assert!(logits(&mb, &TOKS).iter().all(|v| v.is_finite()));
    }

    // ---------------------------------------------------------------- common

    #[test]
    fn the_accelerator_gives_the_cpu_answer_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        for json in ALL {
            let mut m = model_of(json, 3, false);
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
                "{:?} {rep:?}",
                m.family()
            );
            assert!(m.accel_failure().is_none());
            let on = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert!(close(&on, &cpu, 2e-3), "{:?}", m.family());
            let mut st = m.new_state();
            for (&t, want) in TOKS.iter().zip(&cpu_steps) {
                assert!(close(&m.forward(&mut st, t).unwrap(), want, 2e-3));
            }
            // a device that dies after two products: the CPU finishes the job
            m.attach_backend(crate::slicegpu::testbe::flaky(2, 2));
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
        for json in ALL {
            let m = model(json, 3);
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
    }

    #[test]
    fn the_language_model_trait_agrees_with_the_inherent_methods() {
        let m = model(LFM2, 3);
        let mut st = LanguageModel::new_state(&m);
        let a = LanguageModel::forward_batch(&m, &mut st, &TOKS).unwrap();
        assert_eq!(a, logits(&m, &TOKS));
        assert_eq!(LanguageModel::position(&m, &st), TOKS.len());
        assert_eq!(LanguageModel::vocab_size(&m), 20);
        assert_eq!(LanguageModel::context(&m), 160);
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        for json in ALL {
            let m = model(json, 4);
            let mut st = m.new_state();
            assert_eq!(m.forward_batch(&mut st, &[]), Err(ModelError::NoTokens));
            assert_eq!(
                m.forward_batch(&mut st, &[1, 999]),
                Err(ModelError::Token(999))
            );
            let long: Vec<usize> = vec![1; 161];
            let r = m.forward_batch(&mut m.new_state(), &long);
            if m.config().has_attention() {
                assert_eq!(r, Err(ModelError::ContextFull(160)));
            } else {
                assert!(r.is_ok());
            }
        }
        // a pure-recurrent pattern has no hard context limit
        let j = with(
            NEMO,
            r#""hybrid_override_pattern":"M-*EM""#,
            r#""hybrid_override_pattern":"MM""#,
        );
        let m = model(&j, 4);
        assert!(m.forward_batch(&mut m.new_state(), &vec![1; 200]).is_ok());
        // a state of another model is refused
        let a = model(LFM2, 4);
        let b = model(FALCON, 4);
        let mut st = a.new_state();
        assert!(matches!(b.forward(&mut st, 1), Err(ModelError::Shape(_))));
    }

    #[test]
    fn damaged_checkpoints_and_configurations_are_errors_not_panics() {
        for json in ALL {
            let cfg = Hybrid2Config::from_hf_config(json).unwrap();
            let good = synth(&cfg, 1, true);
            let load = |src: &MapSource| {
                Hybrid2Model::load(cfg.clone(), src, LoadOptions::default()).map(|_| ())
            };
            assert!(load(&good).is_ok());
            let mut names: Vec<&String> = good.0.keys().collect();
            names.sort();
            for n in names {
                // missing
                let mut m = MapSource(good.0.clone());
                m.0.remove(n);
                let r = load(&m);
                // the tied-head tensor is optional; every other tensor is needed unless it is a
                // bias the configuration does not ask for
                if n == "lm_head.weight" || n.ends_with("e_score_correction_bias") {
                    assert!(r.is_ok(), "{n}");
                } else {
                    assert!(matches!(r, Err(FamilyError::Load(_))), "{n}: {r:?}");
                }
                // wrong size
                let mut m = MapSource(good.0.clone());
                m.0.get_mut(n).unwrap().push(0.0);
                assert!(matches!(load(&m), Err(FamilyError::Load(_))), "{n}");
            }
        }
        for bad in [
            "",
            "[]",
            r#"{"model_type":"llama"}"#,
            r#"{"model_type":"falcon_h1"}"#,
            r#"{"model_type":"lfm2","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":4}"#,
            r#"{"model_type":"nemotron_h","hidden_size":16}"#,
            r#"{"model_type":"granitemoehybrid","hidden_size":16,"num_hidden_layers":2}"#,
        ] {
            assert!(Hybrid2Config::from_hf_config(bad).is_err(), "{bad}");
        }
        for (json, from, to) in [
            (
                GRANITE,
                r#""num_hidden_layers":4"#,
                r#""num_hidden_layers":3"#,
            ),
            (GRANITE, r#""mamba_n_heads":4"#, r#""mamba_n_heads":5"#),
            (
                GRANITE,
                r#""num_experts_per_tok":2"#,
                r#""num_experts_per_tok":9"#,
            ),
            (
                GRANITE,
                r#""position_embedding_type":"nope""#,
                r#""position_embedding_type":"alibi""#,
            ),
            (
                GRANITE,
                r#""logits_scaling":4.0"#,
                r#""logits_scaling":0.0"#,
            ),
            (
                FALCON,
                r#""num_key_value_heads":2"#,
                r#""num_key_value_heads":3"#,
            ),
            (FALCON, r#""hidden_act":"silu""#, r#""hidden_act":"gelu""#),
            (FALCON, r#""mamba_d_ssm":32"#, r#""mamba_d_ssm":33"#),
            (
                FALCON,
                r#""mlp_multipliers":[0.8,1.2]"#,
                r#""mlp_multipliers":[0.8]"#,
            ),
            (
                NEMO,
                r#""hybrid_override_pattern":"M-*EM""#,
                r#""hybrid_override_pattern":"M-?""#,
            ),
            (NEMO, r#""n_group":1"#, r#""n_group":3"#),
            (
                NEMO,
                r#""max_position_embeddings":160"#,
                r#""num_hidden_layers":2,"max_position_embeddings":160"#,
            ),
            (
                LFM2,
                r#""layer_types":["conv","conv","full_attention","conv"]"#,
                r#""layer_types":["conv","mamba","full_attention","conv"]"#,
            ),
            (
                LFM2,
                r#""layer_types":["conv","conv","full_attention","conv"]"#,
                r#""full_attn_idxs":[9]"#,
            ),
            (LFM2, r#""conv_L_cache":3"#, r#""conv_L_cache":0"#),
        ] {
            assert!(
                Hybrid2Config::from_hf_config(&with(json, from, to)).is_err(),
                "{to}"
            );
        }
    }
}
