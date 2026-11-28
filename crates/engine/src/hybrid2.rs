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
//! The per-conversation state is a KV cache per attention layer, a convolution tail and a recurrent state per Mamba layer
//! and the last `L-1` inputs of the short convolution per LFM2 conv layer. A recurrent state cannot
//! be truncated, so there is no prefix reuse: start a new state.
//!
//! **GGUF** files of the four families are read as well ([`Hybrid2Config::from_gguf`], tensor and key
//! names of the llama.cpp conversions: `falcon-h1`, `granitehybrid`, `nemotron_h`, `nemotron_h_moe`,
//! `lfm2`, `lfm2moe`); the layer kinds are taken from the tensors a block has, and the conversions'
//! reshapes (`ssm_a` = `-exp(A_log)`, 2-D convolution kernels, the per-group norm) are undone on load.
//!
//! Also handled: Falcon-H1 without the Mamba RMS norm (`mamba_rms_norm = false`: the mixer output is
//! only gated), Nemotron-H with a latent mixture of experts (`moe_latent_size`), LFM2-MoE, exact GELU,
//! the ungrouped gated norm of Granite's Mamba mixer, stacked (fused) expert tensors, and quantised
//! Mamba / expert weights. Routed experts are never expanded up front when the model is loaded with
//! [`Hybrid2Model::load_shared`]: they are sliced out of the stacked tensors (or read one tensor at a
//! time) when a token needs them, kept quantised, and held in a per-layer LRU cache with a device copy
//! when an accelerator is attached.
//!
//! Provenance: configuration keys, tensor names and formulas are written from the public Hugging Face
//! layouts and the published GGUF conversions and were checked only against synthetic checkpoints made
//! with the same names; no real checkpoint of these families was available.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, mv_res, weight_bytes};
use crate::backend::Backend;
use crate::family::{FamilyError, LanguageModel};
use crate::gguf::{Gguf, Value as GVal};
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight, unpermute_weight};
use crate::model::{ModelError, Weight};
use crate::ops::rmsnorm;
use crate::ssm::Mamba2Config;
use serde_json::Value;
use std::collections::HashMap;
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
    /// Exact GELU, `x · Φ(x)`.
    Gelu,
}

/// `erf` to full `f32` accuracy: the Maclaurin series for small arguments, a continued fraction
/// for the tail.
fn erf64(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 2.5 {
        let (mut term, mut sum) = (a, a);
        for n in 1..80 {
            term *= -a * a / n as f64;
            let t = term / (2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else if a > 6.0 {
        1.0
    } else {
        // erfc(a) = exp(-a²) / √π · 1 / (a + ½ / (a + 1 / (a + 3⁄2 / (a + 2 / …))))
        let mut f = a;
        for k in (1..=60).rev() {
            f = a + (k as f64 / 2.0) / f;
        }
        1.0 - crate::simd::rmath::exp64(-a * a) / (std::f64::consts::PI.sqrt() * f)
    };
    r.copysign(x)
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
            Act::Gelu => {
                let x = f64::from(x);
                (0.5 * x * (1.0 + erf64(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
            }
        }
    }
    fn parse(s: &str) -> Result<Act, FamilyError> {
        match s {
            "silu" | "swish" => Ok(Act::Silu),
            "relu" => Ok(Act::Relu),
            "relu2" | "squared_relu" | "relu_squared" | "sqrelu" => Ok(Act::Relu2),
            "gelu" => Ok(Act::Gelu),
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
    /// Width the routed experts work in when the layer has a latent projection (Nemotron-H
    /// `moe_latent_size`); 0 = the hidden size.
    pub latent: usize,
    /// Added to the sum before the chosen weights are normalised.
    pub norm_eps: f32,
    /// `false` = the experts have no gate (`act(up x)`, Nemotron-H).
    pub gated: bool,
}

/// How the gated norm in front of the Mamba output projection is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MambaNorm {
    /// No norm: the output is `y · silu(z)` (Falcon-H1 with `mamba_rms_norm = false`).
    None,
    /// One RMS norm over the whole inner width (Granite's Hugging Face modelling).
    Full,
    /// One RMS norm per group of the inner width (Falcon-H1, Nemotron-H).
    Grouped,
}

/// Where the tensor names come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    /// Hugging Face `safetensors`.
    Hf,
    /// The llama.cpp GGUF conversions.
    Gguf,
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
    pub mamba_norm: MambaNorm,
    pub names: Names,
    /// LFM2-MoE: which layers have routed experts (the first ones are dense); empty = none do.
    pub moe_layers: Vec<bool>,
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
            "falcon_h1"
                | "granitemoehybrid"
                | "granite_moe_hybrid"
                | "nemotron_h"
                | "lfm2"
                | "lfm2_moe"
                | "lfm2moe"
        )
    }

    /// Does this GGUF `general.architecture` belong here?
    pub fn handles_gguf(arch: &str) -> bool {
        matches!(
            arch,
            "falcon-h1" | "granitehybrid" | "nemotron_h" | "nemotron_h_moe" | "lfm2" | "lfm2moe"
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
            "lfm2" | "lfm2_moe" | "lfm2moe" => Self::lfm2(c)?,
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
            mamba_norm: MambaNorm::Grouped,
            names: Names::Hf,
            moe_layers: vec![],
        }
    }

    fn falcon(c: &Value) -> Result<Hybrid2Config, FamilyError> {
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
        cfg.mamba_norm = if bget(c, "mamba_rms_norm", false) {
            MambaNorm::Grouped
        } else {
            MambaNorm::None
        };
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
                latent: 0,
                norm_eps: 0.0,
                gated: true,
            });
        } else if shared == 0 {
            return cfg_err("the model has neither experts nor a shared MLP");
        }
        cfg.ffn = shared;
        cfg.mamba_norm = MambaNorm::Full;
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
        let latent = match c.get("moe_latent_size") {
            None | Some(Value::Null) => 0,
            Some(v) => dim("moe_latent_size", v.as_u64().unwrap_or(0))?,
        };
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
                latent,
                norm_eps: 1e-20,
                gated: false,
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
        if let Some(e) = uget(c, &["num_experts"]).filter(|&e| e > 0) {
            // LFM2-MoE: the first `num_dense_layers` blocks keep the dense MLP
            let dense = uget(c, &["num_dense_layers"]).unwrap_or(0) as usize;
            cfg.moe_layers = (0..n).map(|i| i >= dense).collect();
            let scale = match c.get("routed_scaling_factor") {
                None | Some(Value::Null) => 1.0,
                Some(_) => mult(c, "routed_scaling_factor")?,
            };
            cfg.moe = Some(MoeConfig {
                experts: dim("num_experts", e)?,
                top_k: need(c, &["num_experts_per_tok"])?,
                inter: need(c, &["moe_intermediate_size"])?,
                shared: 0,
                route: Route::Sigmoid {
                    n_group: 1,
                    topk_group: 1,
                    norm: bget(c, "norm_topk_prob", true),
                    scale,
                },
                latent: 0,
                norm_eps: 1e-6,
                gated: true,
            });
        }
        Ok(cfg)
    }

    /// Does layer `i` have routed experts?
    pub fn moe_at(&self, i: usize) -> bool {
        match self.family {
            Family::FalconH1 => false,
            Family::GraniteMoeHybrid => self.moe.is_some(),
            Family::NemotronH => self.layers.get(i) == Some(&LayerKind::Moe),
            Family::Lfm2 => self.moe.is_some() && self.moe_layers.get(i).copied().unwrap_or(false),
        }
    }

    /// From the metadata and tensor table of a GGUF file of one of the four families. The kind of
    /// every block is read off the tensors it has (`ssm_in`, `attn_q`, `shortconv.in_proj`,
    /// `ffn_gate_inp`, ...), which is how the conversions tell them apart too; the sizes come from
    /// the tensor shapes where they are there and from the metadata otherwise.
    pub fn from_gguf(g: &Gguf) -> Result<Hybrid2Config, FamilyError> {
        let arch = g
            .architecture()
            .ok_or_else(|| FamilyError::Config("general.architecture is missing".into()))?;
        let family = match arch {
            "falcon-h1" => Family::FalconH1,
            "granitehybrid" => Family::GraniteMoeHybrid,
            "nemotron_h" | "nemotron_h_moe" => Family::NemotronH,
            "lfm2" | "lfm2moe" => Family::Lfm2,
            other => {
                return Err(FamilyError::Unsupported(format!(
                    "architecture `{other}` is not falcon-h1, granitehybrid, nemotron_h, lfm2 or their MoE forms"
                )));
            }
        };
        let info: HashMap<&str, &crate::gguf::TensorInfo> =
            g.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let has = |i: usize, s: &str| info.contains_key(format!("blk.{i}.{s}").as_str());
        let dims = |i: usize, s: &str| info.get(format!("blk.{i}.{s}").as_str()).map(|t| &t.dims);
        // rows of a matrix (GGUF lists the row length first)
        let rows = |i: usize, s: &str| dims(i, s).filter(|d| d.len() >= 2).map(|d| d[1] as usize);
        let uk = |k: &str| g.get_u64(k).filter(|&v| v > 0);
        let fk = |k: &str| g.get_f64(k).filter(|v| v.is_finite());
        let bk = |k: &str| match g.meta.get(&format!("{arch}.{k}")) {
            Some(GVal::Bool(b)) => Some(*b),
            _ => None,
        };
        let n = dim("block_count", uk("block_count").unwrap_or(0))?;
        if n > MAX_LAYERS {
            return cfg_err(format!("{n} layers is out of range"));
        }
        let hidden = dim("embedding_length", uk("embedding_length").unwrap_or(0))?;
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let mamba = has(i, "ssm_in.weight");
            let attn = has(i, "attn_q.weight");
            layers.push(match family {
                Family::FalconH1 if mamba && attn => LayerKind::Parallel,
                Family::GraniteMoeHybrid | Family::NemotronH if mamba => LayerKind::Mamba,
                Family::GraniteMoeHybrid | Family::NemotronH | Family::Lfm2 if attn => {
                    LayerKind::Attention
                }
                Family::NemotronH if has(i, "ffn_gate_inp.weight") => LayerKind::Moe,
                Family::NemotronH if has(i, "ffn_up.weight") => LayerKind::Mlp,
                Family::Lfm2 if has(i, "shortconv.in_proj.weight") => LayerKind::Conv,
                _ => {
                    return cfg_err(format!(
                        "block {i} has none of the tensors a {arch} block is made of"
                    ));
                }
            });
        }
        let base_json = Value::Null;
        let mut cfg = Self::base(family, &base_json, hidden, layers);
        cfg.names = Names::Gguf;
        cfg.context = uk("context_length").unwrap_or(4096) as usize;
        cfg.eps = fk("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        if cfg.eps.is_nan() || cfg.eps < 0.0 {
            return cfg_err("the norm epsilon is not a valid number");
        }
        cfg.act = if family == Family::NemotronH {
            Act::Relu2
        } else {
            Act::Silu
        };
        // attention geometry: the first block that has attention tells (the metadata of these
        // models may be a per-layer list in which the other blocks hold 0)
        let list = |k: &str| -> Option<u64> {
            match g.meta.get(&format!("{arch}.{k}"))? {
                GVal::Array(a) => a.iter().filter_map(GVal::as_u64).find(|&v| v > 0),
                v => v.as_u64().filter(|&v| v > 0),
            }
        };
        if let Some(i) = cfg
            .layers
            .iter()
            .position(|k| matches!(k, LayerKind::Attention | LayerKind::Parallel))
        {
            let qr = rows(i, "attn_q.weight")
                .ok_or_else(|| FamilyError::Config("attn_q has no shape".into()))?;
            let kr = rows(i, "attn_k.weight")
                .ok_or_else(|| FamilyError::Config("attn_k has no shape".into()))?;
            let (heads, hd) = match uk("attention.key_length") {
                Some(hd) if qr.is_multiple_of(hd as usize) => (qr / hd as usize, hd as usize),
                _ => {
                    let heads = list("attention.head_count").ok_or_else(|| {
                        FamilyError::Config(format!("{arch}.attention.head_count is missing"))
                    })? as usize;
                    if !qr.is_multiple_of(heads) {
                        return cfg_err("attn_q is not a whole number of heads");
                    }
                    (heads, qr / heads)
                }
            };
            if !kr.is_multiple_of(hd) {
                return cfg_err("attn_k is not a whole number of heads");
            }
            cfg.heads = dim("head_count", heads as u64)?;
            cfg.head_dim = dim("key_length", hd as u64)?;
            cfg.kv_heads = dim("head_count_kv", (kr / hd) as u64)?;
        }
        let (head_dim, attends) = (cfg.head_dim, cfg.has_attention());
        let rope = |default: bool| -> Result<Option<f64>, FamilyError> {
            let theta = fk("rope.freq_base").filter(|v| *v > 0.0);
            let rdc = uk("rope.dimension_count");
            let on = match (theta, g.get_u64("rope.dimension_count")) {
                (_, Some(0)) => false,
                (Some(_), _) => true,
                (None, _) => default,
            };
            if on
                && let Some(r) = rdc
                && r as usize != head_dim
                && attends
            {
                return cfg_err("partial rotary embeddings are not supported");
            }
            Ok(on.then(|| theta.unwrap_or(10_000.0)))
        };
        // the Mamba-2 mixer
        if cfg
            .layers
            .iter()
            .any(|k| matches!(k, LayerKind::Mamba | LayerKind::Parallel))
        {
            let inner = dim("ssm.inner_size", uk("ssm.inner_size").unwrap_or(0))?;
            let heads = dim("ssm.time_step_rank", uk("ssm.time_step_rank").unwrap_or(0))?;
            if !inner.is_multiple_of(heads) {
                return cfg_err("the Mamba inner size is not a multiple of the number of heads");
            }
            // optional tensors: a block that lacks one the others have fails to load
            let any = |s: &str| (0..n).any(|l| has(l, s));
            cfg.mamba_bias = any("ssm_in.bias");
            cfg.mamba = Some(Mamba2Config {
                d_model: hidden,
                n_heads: heads,
                head_dim: inner / heads,
                d_state: dim("ssm.state_size", uk("ssm.state_size").unwrap_or(0))?,
                n_groups: dim("ssm.group_count", uk("ssm.group_count").unwrap_or(1))?,
                d_conv: dim("ssm.conv_kernel", uk("ssm.conv_kernel").unwrap_or(0))?,
                conv_bias: any("ssm_conv1d.bias"),
                bias: cfg.mamba_bias,
                norm_eps: cfg.eps,
                norm_before_gate: false,
                chunk_size: 256,
            });
            cfg.mamba_norm = if !any("ssm_norm.weight") {
                MambaNorm::None
            } else if family == Family::GraniteMoeHybrid {
                MambaNorm::Full
            } else {
                MambaNorm::Grouped
            };
        }
        // routed experts
        let first_moe = (0..n).find(|&i| has(i, "ffn_gate_inp.weight"));
        if let Some(i) = first_moe {
            let up = dims(i, "ffn_up_exps.weight")
                .filter(|d| d.len() == 3)
                .ok_or_else(|| FamilyError::Config("ffn_up_exps is not a stacked tensor".into()))?;
            let experts = uk("expert_count").map_or(up[2] as usize, |v| v as usize);
            let top_k = dim("expert_used_count", uk("expert_used_count").unwrap_or(0))?;
            let sigmoid = !matches!(family, Family::GraniteMoeHybrid);
            if sigmoid && g.get_u64("expert_gating_func") == Some(1) {
                return Err(FamilyError::Unsupported(
                    "softmax expert gating is not implemented for this family".into(),
                ));
            }
            // (the metadata says there is a shared expert even when its tensors are gone: load fails)
            let shared = (0..n)
                .find_map(|l| rows(l, "ffn_up_shexp.weight"))
                .or_else(|| uk("expert_shared_feed_forward_length").map(|v| v as usize))
                .unwrap_or(0);
            cfg.moe = Some(MoeConfig {
                experts: dim("expert_count", experts as u64)?,
                top_k,
                inter: up[1] as usize,
                shared,
                route: if sigmoid {
                    Route::Sigmoid {
                        n_group: uk("expert_group_count").unwrap_or(1) as usize,
                        topk_group: uk("expert_group_used_count").unwrap_or(1) as usize,
                        norm: bk("expert_weights_norm").unwrap_or(true),
                        scale: fk("expert_weights_scale").unwrap_or(1.0) as f32,
                    }
                } else {
                    Route::SoftmaxTopK
                },
                latent: uk("moe_latent_size")
                    .map(|v| v as usize)
                    .or_else(|| rows(i, "ffn_latent_in.weight"))
                    .unwrap_or(0),
                norm_eps: match family {
                    Family::NemotronH => 1e-20,
                    Family::Lfm2 => 1e-6,
                    _ => 0.0,
                },
                gated: family != Family::NemotronH,
            });
            if family == Family::Lfm2 {
                cfg.moe_layers = (0..n).map(|l| has(l, "ffn_gate_inp.weight")).collect();
            }
        }
        match family {
            Family::FalconH1 => {
                cfg.rope_theta = rope(true)?;
                cfg.ffn = rows(0, "ffn_up.weight")
                    .ok_or_else(|| FamilyError::Config("blk.0 has no ffn_up".into()))?;
            }
            Family::GraniteMoeHybrid => {
                cfg.rope_theta = rope(false)?;
                let m = |k: &str, d: f64| fk(k).filter(|v| *v > 0.0).unwrap_or(d) as f32;
                cfg.mul.embed = m("embedding_scale", 1.0);
                cfg.mul.residual = m("residual_scale", 1.0);
                cfg.mul.attn_scale = fk("attention.scale").filter(|v| *v > 0.0).map(|v| v as f32);
                cfg.mul.logits = 1.0 / m("logit_scale", 1.0);
                cfg.ffn = match &cfg.moe {
                    Some(mo) => mo.shared,
                    None => rows(0, "ffn_up.weight")
                        .or_else(|| rows(0, "ffn_up_shexp.weight"))
                        .ok_or_else(|| FamilyError::Config("blk.0 has no ffn_up".into()))?,
                };
            }
            Family::NemotronH => {
                if let Some(i) = cfg.layers.iter().position(|&k| k == LayerKind::Mlp) {
                    cfg.ffn = rows(i, "ffn_up.weight").unwrap_or(0);
                }
            }
            Family::Lfm2 => {
                cfg.rope_theta = rope(true)?;
                cfg.qk_norm = true;
                cfg.conv_l = dim("shortconv.l_cache", uk("shortconv.l_cache").unwrap_or(3))?;
                cfg.conv_bias = (0..n).any(|i| has(i, "shortconv.conv.bias"));
            }
        }
        cfg.validate()?;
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
            if m.latent != 0 {
                dim("moe_latent_size", m.latent as u64)?;
            }
            if !m.norm_eps.is_finite() || m.norm_eps < 0.0 {
                return cfg_err("the expert weight epsilon is not a valid number");
            }
            if !self.moe_layers.is_empty() && self.moe_layers.len() != self.layers.len() {
                return cfg_err("the list of expert layers does not match the layer count");
            }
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
    #[cfg(test)]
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

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        crate::simd::rmath::ln64(1.0 + f64::from(crate::simd::rmath::exp(x))) as f32
    }
}

/// The Mamba-2 mixer: projections, causal convolution, selective scan, gated norm. The scan runs
/// token by token (the projections are batched), so any prompt split gives the same state. The
/// projections may be quantised; the muP scalars of Falcon-H1 are applied to the projected rows.
struct Mixer {
    c: Mamba2Config,
    norm: MambaNorm,
    in_proj: Lin,
    in_bias: Option<Vec<f32>>,
    /// `ssm_in_multiplier` and the multiplier of every row of the input projection.
    fold: Option<(f32, Vec<f32>)>,
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    dt_bias: Vec<f32>,
    /// `-exp(A_log)`: negative.
    a: Vec<f32>,
    d: Vec<f32>,
    norm_w: Vec<f32>,
    out_proj: Lin,
}

/// The recurrent state of one Mamba layer: the convolution tail and the SSM state.
#[derive(Clone, Debug, PartialEq)]
struct MixState {
    conv: Vec<f32>,
    h: Vec<f32>,
}
impl MixState {
    fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.h.len())
    }
}

impl Mixer {
    fn new_state(&self) -> MixState {
        let c = &self.c;
        MixState {
            conv: vec![0.0; c.conv_dim() * (c.d_conv - 1)],
            h: vec![0.0; c.n_heads * c.head_dim * c.d_state],
        }
    }

    fn run(
        &self,
        st: &mut MixState,
        x: &[f32],
        b: usize,
        nt: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.c;
        let (di, cd, nh, hd, ds, g) = (
            c.d_inner(),
            c.conv_dim(),
            c.n_heads,
            c.head_dim,
            c.d_state,
            c.n_groups,
        );
        let pd = c.proj_dim();
        let mut p = self.in_proj.apply(x, b, nt)?;
        if self.fold.is_some() || self.in_bias.is_some() {
            for row in p.chunks_exact_mut(pd) {
                for (r, v) in row.iter_mut().enumerate() {
                    let (s, m) = match &self.fold {
                        Some((s, rows)) => (*s, rows[r]),
                        None => (1.0, 1.0),
                    };
                    *v = *v * s * m + self.in_bias.as_ref().map_or(0.0, |bs| bs[r] * m);
                }
            }
        }
        let (mut zs, mut bx, mut dts) = (
            Vec::with_capacity(b * di),
            Vec::with_capacity(b * cd),
            Vec::with_capacity(b * nh),
        );
        for row in p.chunks_exact(pd) {
            zs.extend_from_slice(&row[..di]);
            bx.extend_from_slice(&row[di..di + cd]);
            dts.extend_from_slice(&row[di + cd..]);
        }
        let mut xbc = short_conv(
            &self.conv_w,
            self.conv_b.as_deref(),
            c.d_conv,
            cd,
            &mut st.conv,
            &bx,
            b,
        );
        xbc.iter_mut().for_each(|v| *v = crate::ops::silu(*v));
        let per_group = nh / g;
        let mut ys = vec![0.0f32; b * di];
        for t in 0..b {
            let (xs, bc) = xbc[t * cd..(t + 1) * cd].split_at(di);
            let (bs, cs) = bc.split_at(g * ds);
            for h in 0..nh {
                let dth = softplus(dts[t * nh + h] + self.dt_bias[h]);
                let da = crate::simd::rmath::exp(dth * self.a[h]);
                let grp = h / per_group;
                let (bg, cg) = (&bs[grp * ds..(grp + 1) * ds], &cs[grp * ds..(grp + 1) * ds]);
                for q in 0..hd {
                    let xv = xs[h * hd + q];
                    let dx = dth * xv;
                    let hs = &mut st.h[(h * hd + q) * ds..(h * hd + q + 1) * ds];
                    let mut acc = 0.0f32;
                    for s in 0..ds {
                        hs[s] = da * hs[s] + dx * bg[s];
                        acc += hs[s] * cg[s];
                    }
                    ys[t * di + h * hd + q] = acc + self.d[h] * xv;
                }
            }
        }
        for (y, z) in ys.chunks_exact_mut(di).zip(zs.chunks_exact(di)) {
            self.gate_norm(y, z);
        }
        self.out_proj.apply(&ys, b, nt)
    }

    /// `y ← norm(y · silu(z))` (or `norm(y) · silu(z)`, or just `y · silu(z)`), in place.
    fn gate_norm(&self, y: &mut [f32], z: &[f32]) {
        let c = &self.c;
        let groups = match self.norm {
            MambaNorm::None => {
                y.iter_mut()
                    .zip(z)
                    .for_each(|(v, z)| *v *= crate::ops::silu(*z));
                return;
            }
            MambaNorm::Full => 1,
            MambaNorm::Grouped => c.n_groups,
        };
        let gs = y.len() / groups;
        let norm = |t: &mut [f32]| {
            for (g, s) in t.chunks_exact_mut(gs).enumerate() {
                let k =
                    1.0 / (s.iter().map(|v| v * v).sum::<f32>() / gs as f32 + c.norm_eps).sqrt();
                for (i, v) in s.iter_mut().enumerate() {
                    *v *= k * self.norm_w[g * gs + i];
                }
            }
        };
        if c.norm_before_gate {
            norm(y);
            y.iter_mut()
                .zip(z)
                .for_each(|(v, z)| *v *= crate::ops::silu(*z));
        } else {
            y.iter_mut()
                .zip(z)
                .for_each(|(v, z)| *v *= crate::ops::silu(*z));
            norm(y);
        }
    }
}

struct MambaOp {
    m: Mixer,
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

/// One routed expert: `down(act(gate x) · up x)`, or `down(act(up x))` without a gate.
struct Ex {
    gate: Option<Weight>,
    up: Weight,
    down: Weight,
    /// Device copies of gate, up, down (released, and given back to the device, with the expert).
    dev: [Option<Resident>; 3],
}

/// Where the weights of the routed experts of one layer are.
enum Layout {
    /// `[E, ff, in]` tensors of their own for gate (when gated), up and down `[E, in, ff]` (GGUF).
    Stacked {
        gate: Option<String>,
        up: String,
        down: String,
    },
    /// `[E, 2 ff, in]` with the gate rows first, and `[E, in, ff]` (Granite, fused checkpoints).
    Fused { gate_up: String, down: String },
    /// One tensor per expert and role (Hugging Face): gate, up, down.
    PerExpert(Vec<[Option<String>; 3]>),
}

/// Reads experts out of the model file one at a time.
struct Bank {
    src: Arc<dyn WeightFile>,
    layout: Layout,
    /// Width the experts work in (hidden size, or the latent size).
    ed: usize,
    ff: usize,
    opts: LoadOptions,
}
impl Bank {
    fn get(&self, e: usize) -> Result<Ex, String> {
        let (ed, ff) = (self.ed, self.ff);
        let mmap = self.opts.mmap;
        let slice = |n: &str, start: usize, rows: usize, cols: usize| {
            slice_weight(&self.src, n, start, rows, cols, mmap)
        };
        let whole = |n: &str, rows: usize, cols: usize| {
            whole_weight(self.src.as_ref(), n, rows, cols, self.opts)
        };
        let (gate, up, down) = match &self.layout {
            Layout::Stacked { gate, up, down } => (
                match gate {
                    Some(g) => Some(slice(g, e * ff * ed, ff, ed)?),
                    None => None,
                },
                slice(up, e * ff * ed, ff, ed)?,
                slice(down, e * ed * ff, ed, ff)?,
            ),
            Layout::Fused { gate_up, down } => (
                Some(slice(gate_up, e * 2 * ff * ed, ff, ed)?),
                slice(gate_up, e * 2 * ff * ed + ff * ed, ff, ed)?,
                slice(down, e * ed * ff, ed, ff)?,
            ),
            Layout::PerExpert(names) => {
                let [g, u, d] = names
                    .get(e)
                    .ok_or_else(|| format!("expert {e} is out of range"))?;
                (
                    match g {
                        Some(g) => Some(whole(g, ff, ed)?),
                        None => None,
                    },
                    whole(u.as_deref().unwrap_or_default(), ff, ed)?,
                    whole(d.as_deref().unwrap_or_default(), ed, ff)?,
                )
            }
        };
        Ok(Ex {
            gate,
            up,
            down,
            dev: [None, None, None],
        })
    }
}

enum Store {
    /// Every expert read when the model was loaded.
    Eager(Vec<Ex>),
    /// Experts read when a token needs them; `cache` keeps some (capacity 0 = read every time).
    Lazy { bank: Bank, cache: LruCache<Ex> },
}

struct Moe {
    router: Lin,
    /// Selection-only bias (Nemotron-H `e_score_correction_bias`); empty = none.
    bias: Vec<f32>,
    store: Store,
    experts: usize,
    top_k: usize,
    route: Route,
    norm_eps: f32,
    /// Latent projections in and out of the width the experts work in.
    latent: Option<(Lin, Lin)>,
    /// Width the experts work in, and their inner width.
    ed: usize,
    ff: usize,
    act: Act,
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
                    let s: f32 = w.iter().sum::<f32>() + self.norm_eps;
                    w.iter_mut().for_each(|v| *v /= s);
                }
                w.iter_mut().for_each(|v| *v *= scale);
                idx.into_iter().zip(w).collect()
            }
        }
    }

    /// `n` rows of width `ed` through one expert.
    fn apply(
        &self,
        ex: &Ex,
        xs: &[f32],
        n: usize,
        ac: Option<&Accel>,
        nt: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let (ed, ff) = (self.ed, self.ff);
        let mut u = vec![0.0f32; n * ff];
        let mut d = vec![0.0f32; n * ed];
        if ac.is_some() && ex.dev.iter().any(Option::is_some) {
            let mut g = vec![0.0f32; ff];
            for t in 0..n {
                let x = &xs[t * ed..(t + 1) * ed];
                let ut = &mut u[t * ff..(t + 1) * ff];
                mv_res(ac, &ex.up, ex.dev[1].as_ref(), ed, x, ut)?;
                match &ex.gate {
                    Some(gw) => {
                        mv_res(ac, gw, ex.dev[0].as_ref(), ed, x, &mut g)?;
                        ut.iter_mut()
                            .zip(&g)
                            .for_each(|(u, g)| *u *= self.act.apply(*g));
                    }
                    None => ut.iter_mut().for_each(|v| *v = self.act.apply(*v)),
                }
                mv_res(
                    ac,
                    &ex.down,
                    ex.dev[2].as_ref(),
                    ff,
                    ut,
                    &mut d[t * ed..(t + 1) * ed],
                )?;
            }
            return Ok(d);
        }
        let mut yt = Vec::new();
        mm(&ex.up, ed, xs, n, &mut u, &mut yt, nt)?;
        match &ex.gate {
            Some(gw) => {
                let mut g = vec![0.0f32; n * ff];
                mm(gw, ed, xs, n, &mut g, &mut yt, nt)?;
                u.iter_mut()
                    .zip(&g)
                    .for_each(|(u, g)| *u *= self.act.apply(*g));
            }
            None => u.iter_mut().for_each(|v| *v = self.act.apply(*v)),
        }
        mm(&ex.down, ff, &u, n, &mut d, &mut yt, nt)?;
        Ok(d)
    }

    fn run(
        &self,
        x: &[f32],
        b: usize,
        h: usize,
        nt: usize,
        ac: Option<&Accel>,
    ) -> Result<Vec<f32>, ModelError> {
        let ne = self.experts;
        let logits = self.router.apply(x, b, nt)?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut per: Vec<Vec<(usize, f32)>> = vec![vec![]; ne];
        for (t, l) in logits.chunks_exact(ne).enumerate() {
            for (e, w) in self.choose(l) {
                per[e].push((t, w));
            }
        }
        let latent;
        let (xin, ed): (&[f32], usize) = match &self.latent {
            Some((fc1, _)) => {
                latent = fc1.apply(x, b, nt)?;
                (&latent, fc1.rows)
            }
            None => (x, h),
        };
        let mut out = vec![0.0f32; b * ed];
        for (e, toks) in per.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let mut xs = Vec::with_capacity(toks.len() * ed);
            for &(t, _) in toks {
                xs.extend_from_slice(&xin[t * ed..(t + 1) * ed]);
            }
            let ys = match &self.store {
                Store::Eager(v) => self.apply(&v[e], &xs, toks.len(), ac, nt)?,
                Store::Lazy { bank, cache } => {
                    let ex = cache
                        .get_or_load(e, || {
                            let mut ex = bank.get(e)?;
                            if let Some(a) = ac.filter(|_| cache.cap() > 0) {
                                ex.dev = [
                                    ex.gate.as_ref().and_then(|g| a.upload(g, self.ed)),
                                    a.upload(&ex.up, self.ed),
                                    a.upload(&ex.down, self.ff),
                                ];
                            }
                            Ok::<_, String>(ex)
                        })
                        .map_err(ModelError::Experts)?;
                    self.apply(&ex, &xs, toks.len(), ac, nt)?
                }
            };
            for (&(t, w), y) in toks.iter().zip(ys.chunks_exact(ed)) {
                out[t * ed..(t + 1) * ed]
                    .iter_mut()
                    .zip(y)
                    .for_each(|(o, y)| *o += w * y);
            }
        }
        match &self.latent {
            Some((_, fc2)) => fc2.apply(&out, b, nt),
            None => Ok(out),
        }
    }

    fn lazy(&self) -> Option<(&Bank, &LruCache<Ex>)> {
        match &self.store {
            Store::Lazy { bank, cache } => Some((bank, cache)),
            Store::Eager(_) => None,
        }
    }
}

#[allow(clippy::large_enum_variant)]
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
    ssm: Option<MixState>,
    conv: Option<Vec<f32>>,
}

pub struct Hybrid2Model {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    /// The device the routed experts are uploaded to while the model runs (lazy experts only).
    accel: Option<Accel>,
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
                l.ssm.as_ref().map_or(0, MixState::bytes)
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

/// Tensor names of one Mamba-2 mixer.
struct MNames {
    in_proj: String,
    conv_w: String,
    dt_bias: String,
    a: String,
    d: String,
    norm: String,
    out_proj: String,
    /// `true`: `a` holds `A_log` (Hugging Face); `false`: it holds `-exp(A_log)` (GGUF).
    a_log: bool,
}
impl MNames {
    /// `p` is the prefix of the mixer's tensors, including the last dot.
    fn hf(p: &str) -> MNames {
        let n = |s: &str| format!("{p}{s}");
        MNames {
            in_proj: n("in_proj.weight"),
            conv_w: n("conv1d.weight"),
            dt_bias: n("dt_bias"),
            a: n("A_log"),
            d: n("D"),
            norm: n("norm.weight"),
            out_proj: n("out_proj.weight"),
            a_log: true,
        }
    }
    /// `p` is `blk.N.`.
    fn gguf(p: &str) -> MNames {
        let n = |s: &str| format!("{p}{s}");
        MNames {
            in_proj: n("ssm_in.weight"),
            conv_w: n("ssm_conv1d.weight"),
            dt_bias: n("ssm_dt.bias"),
            a: n("ssm_a"),
            d: n("ssm_d"),
            norm: n("ssm_norm.weight"),
            out_proj: n("ssm_out.weight"),
            a_log: false,
        }
    }
}

/// Everything the loaders need besides the layer's own names.
struct Ctx<'a> {
    src: &'a dyn TensorSource,
    /// The same file as an `Arc` when experts may be read lazily.
    files: Option<&'a Arc<dyn WeightFile>>,
    opts: LoadOptions,
    /// Element counts of the tensors, when the source can tell.
    sizes: HashMap<String, u64>,
}

/// A Mamba-2 mixer; `fold` = `(ssm_in, ssm_mup)` is multiplied into the rows `z`, `x`, `B`, `C`, `dt`
/// of the input projection (after the product, so the matrix may stay quantised).
fn read_mixer(
    cx: &Ctx,
    nm: &MNames,
    mc: &Mamba2Config,
    bias: bool,
    norm: MambaNorm,
    fold: Option<(f32, [f32; 5])>,
) -> Result<Mixer, FamilyError> {
    let (src, opts) = (cx.src, cx.opts);
    let (h, di, nh) = (mc.d_model, mc.d_inner(), mc.n_heads);
    let gs = mc.n_groups * mc.d_state;
    let pd = mc.proj_dim();
    let in_proj = read_lin(src, &nm.in_proj, pd, h, false, opts)?;
    let in_bias = if bias {
        Some(read_vec(src, &bias_name(&nm.in_proj), pd)?)
    } else {
        None
    };
    let fold = fold.map(|(s, mup)| {
        let rows = (0..pd)
            .map(|r| {
                mup[if r < di {
                    0
                } else if r < 2 * di {
                    1
                } else if r < 2 * di + gs {
                    2
                } else if r < 2 * di + 2 * gs {
                    3
                } else {
                    4
                }]
            })
            .collect();
        (s, rows)
    });
    let mut a = read_vec(src, &nm.a, nh)?;
    for v in &mut a {
        if nm.a_log {
            *v = -crate::simd::rmath::exp(*v);
        } else if v.is_nan() || *v >= 0.0 {
            return Err(load_err(format!(
                "{}: the values must be negative (A = -exp(A_log))",
                nm.a
            )));
        }
    }
    Ok(Mixer {
        c: mc.clone(),
        norm,
        in_proj,
        in_bias,
        fold,
        conv_w: read_vec(src, &nm.conv_w, mc.conv_dim() * mc.d_conv)?,
        conv_b: if mc.conv_bias {
            Some(read_vec(src, &bias_name(&nm.conv_w), mc.conv_dim())?)
        } else {
            None
        },
        dt_bias: read_vec(src, &nm.dt_bias, nh)?,
        a,
        d: read_vec(src, &nm.d, nh)?,
        norm_w: if norm == MambaNorm::None {
            vec![]
        } else {
            read_vec(src, &nm.norm, di)?
        },
        out_proj: read_lin(src, &nm.out_proj, h, di, bias, opts)?,
    })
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

/// The tensors of one MoE layer besides the experts' own.
struct MoeNames {
    router: String,
    bias: String,
    layout: Layout,
    latent: Option<[String; 2]>,
}

/// One tensor as a [`Weight`] of the given shape (kept quantised when the options say so).
fn whole_weight(
    src: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
    opts: LoadOptions,
) -> Result<Weight, String> {
    let w = load_weight(src, name, opts).map_err(|e| e.to_string())?;
    if w.len() != rows * cols {
        return Err(format!(
            "{name}: {} values, expected {rows} × {cols}",
            w.len()
        ));
    }
    Ok(w)
}

/// The routed experts of one layer: read now (no `files`), or on demand.
fn moe_store(cx: &Ctx, layout: Layout, ed: usize, mo: &MoeConfig) -> Result<Store, FamilyError> {
    let (e, ff) = (mo.experts, mo.inter);
    let (src, opts) = (cx.src, cx.opts);
    let sizes: Vec<(&str, usize)> = match &layout {
        Layout::Stacked { gate, up, down } => gate
            .iter()
            .map(|g| (g.as_str(), e * ff * ed))
            .chain([(up.as_str(), e * ff * ed), (down.as_str(), e * ed * ff)])
            .collect(),
        Layout::Fused { gate_up, down } => {
            vec![
                (gate_up.as_str(), e * 2 * ff * ed),
                (down.as_str(), e * ed * ff),
            ]
        }
        Layout::PerExpert(_) => vec![],
    };
    for (name, want) in sizes {
        if !src.has(name) {
            return Err(load_err(format!("the model has no tensor `{name}`")));
        }
        if let Some(&n) = cx.sizes.get(name)
            && n != want as u64
        {
            return Err(load_err(format!("{name}: {n} values, expected {want}")));
        }
    }
    if let Some(files) = cx.files {
        let bank = Bank {
            src: files.clone(),
            layout,
            ed,
            ff,
            opts,
        };
        // the first and the last expert: a short or damaged tensor fails now, not mid-sentence
        for k in [0, e - 1] {
            bank.get(k).map_err(load_err)?;
        }
        return Ok(Store::Lazy {
            bank,
            cache: LruCache::default(),
        });
    }
    let dense = |name: &str, want: usize| read_vec(src, name, want);
    let cut = |v: &[f32], from: usize, len: usize| Weight::Dense(v[from..from + len].to_vec());
    let experts = match &layout {
        Layout::Stacked { gate, up, down } => {
            let g = match gate {
                Some(n) => Some(dense(n, e * ff * ed)?),
                None => None,
            };
            let (u, d) = (dense(up, e * ff * ed)?, dense(down, e * ed * ff)?);
            (0..e)
                .map(|x| Ex {
                    gate: g.as_ref().map(|g| cut(g, x * ff * ed, ff * ed)),
                    up: cut(&u, x * ff * ed, ff * ed),
                    down: cut(&d, x * ed * ff, ed * ff),
                    dev: [None, None, None],
                })
                .collect()
        }
        Layout::Fused { gate_up, down } => {
            let gu = dense(gate_up, e * 2 * ff * ed)?;
            let d = dense(down, e * ed * ff)?;
            (0..e)
                .map(|x| Ex {
                    gate: Some(cut(&gu, x * 2 * ff * ed, ff * ed)),
                    up: cut(&gu, x * 2 * ff * ed + ff * ed, ff * ed),
                    down: cut(&d, x * ed * ff, ed * ff),
                    dev: [None, None, None],
                })
                .collect()
        }
        Layout::PerExpert(names) => {
            let mut v = Vec::with_capacity(e);
            for [g, u, d] in names {
                let w = |n: &Option<String>, rows, cols| {
                    whole_weight(src, n.as_deref().unwrap_or_default(), rows, cols, opts)
                        .map_err(load_err)
                };
                v.push(Ex {
                    gate: match g {
                        Some(_) => Some(w(g, ff, ed)?),
                        None => None,
                    },
                    up: w(u, ff, ed)?,
                    down: w(d, ed, ff)?,
                    dev: [None, None, None],
                });
            }
            v
        }
    };
    Ok(Store::Eager(experts))
}

fn names_of(p: &str, parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| format!("{p}{s}")).collect()
}
/// The first of `names` the checkpoint has, else the first one.
fn first_of(src: &dyn TensorSource, names: Vec<String>) -> String {
    names
        .iter()
        .find(|n| src.has(n))
        .unwrap_or(&names[0])
        .clone()
}

impl Hybrid2Model {
    /// Load every layer from a Hugging Face or GGUF checkpoint, reading all routed experts now.
    /// Use [`Hybrid2Model::load_shared`] to keep them on disk (and quantised) until they are needed.
    pub fn load(
        cfg: Hybrid2Config,
        src: &dyn TensorSource,
        opts: LoadOptions,
    ) -> Result<Hybrid2Model, FamilyError> {
        Self::load_impl(cfg, src, None, opts)
    }

    /// Like [`Hybrid2Model::load`], but the routed experts are not read: they are sliced out of the
    /// stacked tensors (or read one tensor at a time) when a token needs them, kept in the stored
    /// quantised form when the file has one, and held in a per-layer cache (see
    /// [`Hybrid2Model::set_expert_cache`], and [`Hybrid2Model::attach_backend`] for the device).
    pub fn load_shared(
        cfg: Hybrid2Config,
        src: Arc<dyn WeightFile>,
        opts: LoadOptions,
    ) -> Result<Hybrid2Model, FamilyError> {
        let s: &dyn TensorSource = src.as_ref();
        Self::load_impl(cfg, s, Some(&src), opts)
    }

    fn load_impl(
        cfg: Hybrid2Config,
        src: &dyn TensorSource,
        files: Option<&Arc<dyn WeightFile>>,
        opts: LoadOptions,
    ) -> Result<Hybrid2Model, FamilyError> {
        cfg.validate()?;
        let h = cfg.hidden;
        let fam = cfg.family;
        let gguf = cfg.names == Names::Gguf;
        let (embed_name, norm_name, head_name, lp) = if gguf {
            (
                "token_embd.weight",
                if fam == Family::Lfm2 {
                    first(src, &["token_embd_norm.weight", "output_norm.weight"])
                } else {
                    "output_norm.weight"
                },
                "output.weight",
                "blk",
            )
        } else {
            match fam {
                Family::FalconH1 => (
                    "model.embed_tokens.weight",
                    "model.final_layernorm.weight",
                    "lm_head.weight",
                    "model.layers",
                ),
                Family::GraniteMoeHybrid => (
                    "model.embed_tokens.weight",
                    "model.norm.weight",
                    "lm_head.weight",
                    "model.layers",
                ),
                Family::NemotronH => (
                    first(
                        src,
                        &["backbone.embeddings.weight", "backbone.embed_tokens.weight"],
                    ),
                    "backbone.norm_f.weight",
                    "lm_head.weight",
                    "backbone.layers",
                ),
                Family::Lfm2 => (
                    "model.embed_tokens.weight",
                    "model.embedding_norm.weight",
                    "lm_head.weight",
                    "model.layers",
                ),
            }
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
        let head = if src.has(head_name) {
            let w = load_weight(src, head_name, opts).map_err(load_err)?;
            if w.len() != vocab * h {
                return Err(load_err(format!(
                    "{head_name}: {} values, expected {vocab}×{h}",
                    w.len()
                )));
            }
            Some(w)
        } else {
            None
        };
        let sizes = if cfg.moe.is_some() && files.is_some() {
            src.infos()
                .into_iter()
                .filter_map(|t| Some((t.name.clone(), t.elements()?)))
                .collect()
        } else {
            HashMap::new()
        };
        let cx = Ctx {
            src,
            files,
            opts,
            sizes,
        };
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (i, &kind) in cfg.layers.iter().enumerate() {
            let p = if gguf {
                format!("blk.{i}.")
            } else {
                format!("{lp}.{i}.")
            };
            let stages = match fam {
                Family::FalconH1 => Self::load_falcon(&cfg, &cx, &p)?,
                Family::GraniteMoeHybrid => Self::load_granite(&cfg, &cx, &p, kind)?,
                Family::NemotronH => Self::load_nemotron(&cfg, &cx, &p, kind)?,
                Family::Lfm2 => Self::load_lfm2(&cfg, &cx, &p, i, kind)?,
            };
            layers.push(Layer { stages });
        }
        Ok(Hybrid2Model {
            reg: Default::default(),
            accel: None,
            cfg,
            embed,
            final_norm,
            head,
            layers,
            vocab,
            threads: opts.threads,
        })
    }

    /// `names` = q, k, v, output; `unperm` undoes the row shuffle of the llama.cpp conversion.
    fn attn(
        cfg: &Hybrid2Config,
        cx: &Ctx,
        names: [String; 4],
        norms: Option<[String; 2]>,
        unperm: bool,
    ) -> Result<Attn, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let (qd, kd, hd) = (cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let [q, k, v, o] = names;
        let (q_norm, k_norm) = match norms {
            Some([qn, kn]) => (Some(read_vec(src, &qn, hd)?), Some(read_vec(src, &kn, hd)?)),
            None => (None, None),
        };
        let m = &cfg.mul;
        let (mut wq, mut wk) = (
            read_lin(src, &q, qd, h, cfg.attn_bias, opts)?,
            read_lin(src, &k, kd, h, cfg.attn_bias, opts)?,
        );
        if unperm {
            let w = std::mem::replace(&mut wq.w, Weight::Dense(vec![]));
            wq.w = unpermute_weight(w, qd, h, cfg.heads);
            let w = std::mem::replace(&mut wk.w, Weight::Dense(vec![]));
            wk.w = unpermute_weight(w, kd, h, cfg.kv_heads);
        }
        Ok(Attn {
            wq,
            wk,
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

    /// The routed experts of a layer and, when given, the shared MLP that is added to them.
    fn moe_ops(
        cfg: &Hybrid2Config,
        cx: &Ctx,
        nm: MoeNames,
        mo: &MoeConfig,
        shared: Option<Mlp>,
    ) -> Result<Vec<Op>, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let ed = if mo.latent > 0 { mo.latent } else { h };
        let router = read_lin(src, &nm.router, mo.experts, h, false, opts)?;
        let bias = if src.has(&nm.bias) {
            read_vec(src, &nm.bias, mo.experts)?
        } else {
            vec![]
        };
        let latent = match &nm.latent {
            Some([a, b]) if mo.latent > 0 => Some((
                read_lin(src, a, mo.latent, h, false, opts)?,
                read_lin(src, b, h, mo.latent, false, opts)?,
            )),
            _ => None,
        };
        let store = moe_store(cx, nm.layout, ed, mo)?;
        let mut ops = vec![Op::Moe(Moe {
            router,
            bias,
            store,
            experts: mo.experts,
            top_k: mo.top_k,
            route: mo.route,
            norm_eps: mo.norm_eps,
            latent,
            ed,
            ff: mo.inter,
            act: cfg.act,
        })];
        ops.extend(shared.map(Op::Mlp));
        Ok(ops)
    }

    fn load_falcon(cfg: &Hybrid2Config, cx: &Ctx, p: &str) -> Result<Vec<Stage>, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let g = cfg.names == Names::Gguf;
        let n = |s: &str| format!("{p}{s}");
        let Some(mc) = &cfg.mamba else {
            return cfg_err("the model has no Mamba settings");
        };
        let m = &cfg.mul;
        let mamba = read_mixer(
            cx,
            &if g {
                MNames::gguf(p)
            } else {
                MNames::hf(&n("mamba."))
            },
            mc,
            cfg.mamba_bias,
            cfg.mamba_norm,
            // the conversions to GGUF have the scalars multiplied into the weights already
            (!g).then_some((m.ssm_in, m.ssm_mup)),
        )?;
        let attn = Self::attn(
            cfg,
            cx,
            if g {
                [
                    n("attn_q.weight"),
                    n("attn_k.weight"),
                    n("attn_v.weight"),
                    n("attn_output.weight"),
                ]
            } else {
                [
                    n("self_attn.q_proj.weight"),
                    n("self_attn.k_proj.weight"),
                    n("self_attn.v_proj.weight"),
                    n("self_attn.o_proj.weight"),
                ]
            },
            None,
            false,
        )?;
        let mlp = read_mlp(
            src,
            if g {
                [
                    Some(n("ffn_gate.weight")),
                    Some(n("ffn_up.weight")),
                    Some(n("ffn_down.weight")),
                ]
            } else {
                [
                    Some(n("feed_forward.gate_proj.weight")),
                    Some(n("feed_forward.up_proj.weight")),
                    Some(n("feed_forward.down_proj.weight")),
                ]
            },
            cfg.ffn,
            h,
            cfg.mlp_bias,
            cfg.act,
            m.mlp,
            opts,
        )?;
        let (n1, n2) = if g {
            ("attn_norm.weight", "ffn_norm.weight")
        } else {
            ("input_layernorm.weight", "pre_ff_layernorm.weight")
        };
        Ok(vec![
            Stage {
                norm: read_vec(src, &n(n1), h)?,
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
                norm: read_vec(src, &n(n2), h)?,
                ops: vec![Op::Mlp(mlp)],
                residual: 1.0,
            },
        ])
    }

    fn load_granite(
        cfg: &Hybrid2Config,
        cx: &Ctx,
        p: &str,
        kind: LayerKind,
    ) -> Result<Vec<Stage>, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let g = cfg.names == Names::Gguf;
        let n = |s: &str| format!("{p}{s}");
        let mixer = match kind {
            LayerKind::Mamba => {
                let Some(mc) = &cfg.mamba else {
                    return cfg_err("the model has no Mamba settings");
                };
                Op::Mamba(MambaOp {
                    m: read_mixer(
                        cx,
                        &if g {
                            MNames::gguf(p)
                        } else {
                            MNames::hf(&n("mamba."))
                        },
                        mc,
                        cfg.mamba_bias,
                        cfg.mamba_norm,
                        None,
                    )?,
                    out_mul: 1.0,
                })
            }
            _ => Op::Attn(Self::attn(
                cfg,
                cx,
                if g {
                    [
                        n("attn_q.weight"),
                        n("attn_k.weight"),
                        n("attn_v.weight"),
                        n("attn_output.weight"),
                    ]
                } else {
                    [
                        n("self_attn.q_proj.weight"),
                        n("self_attn.k_proj.weight"),
                        n("self_attn.v_proj.weight"),
                        n("self_attn.o_proj.weight"),
                    ]
                },
                None,
                // the llama.cpp conversion shuffles the rows of q and k (it matters with RoPE only)
                g && cfg.rope_theta.is_some(),
            )?),
        };
        let shared = if cfg.ffn == 0 {
            None
        } else {
            let s = cfg.ffn;
            let (gate, up, down) = if g {
                let pick = |a: &str, b: &str| first_of(src, names_of(p, &[a, b]));
                (
                    Some(pick("ffn_gate.weight", "ffn_gate_shexp.weight")),
                    Some(pick("ffn_up.weight", "ffn_up_shexp.weight")),
                    pick("ffn_down.weight", "ffn_down_shexp.weight"),
                )
            } else {
                (None, None, n("shared_mlp.output_linear.weight"))
            };
            let (gate, up) = match (gate, up) {
                (Some(gn), Some(un)) => (
                    read_lin(src, &gn, s, h, false, opts)?,
                    read_lin(src, &un, s, h, false, opts)?,
                ),
                _ => {
                    let name = n("shared_mlp.input_linear.weight");
                    let w = load_weight(src, &name, opts).map_err(load_err)?;
                    if w.len() != 2 * s * h {
                        return Err(load_err(format!(
                            "{name}: {} values, expected {}",
                            w.len(),
                            2 * s * h
                        )));
                    }
                    let mut parts = crate::loader::split_weight(w, h, &[s, s])
                        .ok_or_else(|| load_err(format!("{name} cannot be split")))?;
                    let up = parts.pop().unwrap_or(Weight::Dense(vec![]));
                    let gate = parts.pop().unwrap_or(Weight::Dense(vec![]));
                    let lin = |w| Lin {
                        w,
                        rows: s,
                        cols: h,
                        bias: None,
                    };
                    (lin(gate), lin(up))
                }
            };
            Some(Mlp {
                gate: Some(gate),
                up,
                down: read_lin(src, &down, h, s, false, opts)?,
                act: cfg.act,
                gate_mul: 1.0,
                down_mul: 1.0,
            })
        };
        let mut ffn = vec![];
        if let Some(mo) = &cfg.moe {
            let nm = if g {
                MoeNames {
                    router: n("ffn_gate_inp.weight"),
                    bias: n("exp_probs_b.bias"),
                    layout: Layout::Stacked {
                        gate: Some(n("ffn_gate_exps.weight")),
                        up: n("ffn_up_exps.weight"),
                        down: n("ffn_down_exps.weight"),
                    },
                    latent: None,
                }
            } else {
                MoeNames {
                    router: n("block_sparse_moe.router.layer.weight"),
                    bias: n("block_sparse_moe.none"),
                    layout: Layout::Fused {
                        gate_up: first_of(
                            src,
                            names_of(
                                p,
                                &[
                                    "block_sparse_moe.input_linear.weight",
                                    "block_sparse_moe.experts.gate_up_proj",
                                    "block_sparse_moe.experts.gate_up_proj.weight",
                                ],
                            ),
                        ),
                        down: first_of(
                            src,
                            names_of(
                                p,
                                &[
                                    "block_sparse_moe.output_linear.weight",
                                    "block_sparse_moe.experts.down_proj",
                                    "block_sparse_moe.experts.down_proj.weight",
                                ],
                            ),
                        ),
                    },
                    latent: None,
                }
            };
            ffn = Self::moe_ops(cfg, cx, nm, mo, shared)?;
        } else if let Some(s) = shared {
            ffn.push(Op::Mlp(s));
        }
        let r = cfg.mul.residual;
        let (n1, n2) = if g {
            ("attn_norm.weight", "ffn_norm.weight")
        } else {
            ("input_layernorm.weight", "post_attention_layernorm.weight")
        };
        Ok(vec![
            Stage {
                norm: read_vec(src, &n(n1), h)?,
                ops: vec![mixer],
                residual: r,
            },
            Stage {
                norm: read_vec(src, &n(n2), h)?,
                ops: ffn,
                residual: r,
            },
        ])
    }

    fn load_nemotron(
        cfg: &Hybrid2Config,
        cx: &Ctx,
        p: &str,
        kind: LayerKind,
    ) -> Result<Vec<Stage>, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let g = cfg.names == Names::Gguf;
        let n = |s: &str| format!("{p}mixer.{s}");
        let ops = match kind {
            LayerKind::Mamba => {
                let Some(mc) = &cfg.mamba else {
                    return cfg_err("the model has no Mamba settings");
                };
                vec![Op::Mamba(MambaOp {
                    m: read_mixer(
                        cx,
                        &if g {
                            MNames::gguf(p)
                        } else {
                            MNames::hf(&n(""))
                        },
                        mc,
                        cfg.mamba_bias,
                        cfg.mamba_norm,
                        None,
                    )?,
                    out_mul: 1.0,
                })]
            }
            LayerKind::Attention => vec![Op::Attn(Self::attn(
                cfg,
                cx,
                if g {
                    [
                        format!("{p}attn_q.weight"),
                        format!("{p}attn_k.weight"),
                        format!("{p}attn_v.weight"),
                        format!("{p}attn_output.weight"),
                    ]
                } else {
                    [
                        n("q_proj.weight"),
                        n("k_proj.weight"),
                        n("v_proj.weight"),
                        n("o_proj.weight"),
                    ]
                },
                None,
                false,
            )?)],
            LayerKind::Mlp => vec![Op::Mlp(read_mlp(
                src,
                if g {
                    [
                        None,
                        Some(format!("{p}ffn_up.weight")),
                        Some(format!("{p}ffn_down.weight")),
                    ]
                } else {
                    [None, Some(n("up_proj.weight")), Some(n("down_proj.weight"))]
                },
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
                let shared = if mo.shared > 0 {
                    Some(read_mlp(
                        src,
                        if g {
                            [
                                None,
                                Some(format!("{p}ffn_up_shexp.weight")),
                                Some(format!("{p}ffn_down_shexp.weight")),
                            ]
                        } else {
                            [
                                None,
                                Some(n("shared_experts.up_proj.weight")),
                                Some(n("shared_experts.down_proj.weight")),
                            ]
                        },
                        mo.shared,
                        h,
                        cfg.mlp_bias,
                        cfg.act,
                        [1.0; 2],
                        opts,
                    )?)
                } else {
                    None
                };
                let nm = if g {
                    MoeNames {
                        router: format!("{p}ffn_gate_inp.weight"),
                        bias: format!("{p}exp_probs_b.bias"),
                        layout: Layout::Stacked {
                            gate: None,
                            up: format!("{p}ffn_up_exps.weight"),
                            down: format!("{p}ffn_down_exps.weight"),
                        },
                        latent: (mo.latent > 0).then(|| {
                            [
                                format!("{p}ffn_latent_in.weight"),
                                format!("{p}ffn_latent_out.weight"),
                            ]
                        }),
                    }
                } else {
                    let stacked = |role: &str| {
                        [
                            n(&format!("experts.{role}")),
                            n(&format!("experts.{role}.weight")),
                        ]
                        .into_iter()
                        .find(|x| src.has(x))
                    };
                    let layout = match (stacked("up_proj"), stacked("down_proj")) {
                        (Some(up), Some(down)) => Layout::Stacked {
                            gate: None,
                            up,
                            down,
                        },
                        _ => {
                            if src.has(&n("experts.0.up_proj.bias")) {
                                return Err(FamilyError::Unsupported(
                                    "routed experts with biases are not implemented".into(),
                                ));
                            }
                            Layout::PerExpert(
                                (0..mo.experts)
                                    .map(|e| {
                                        [
                                            None,
                                            Some(n(&format!("experts.{e}.up_proj.weight"))),
                                            Some(n(&format!("experts.{e}.down_proj.weight"))),
                                        ]
                                    })
                                    .collect(),
                            )
                        }
                    };
                    MoeNames {
                        router: n("gate.weight"),
                        bias: n("gate.e_score_correction_bias"),
                        layout,
                        latent: (mo.latent > 0)
                            .then(|| [n("fc1_latent_proj.weight"), n("fc2_latent_proj.weight")]),
                    }
                };
                Self::moe_ops(cfg, cx, nm, mo, shared)?
            }
            _ => return cfg_err("a Nemotron-H layer is Mamba, attention, MLP or MoE"),
        };
        Ok(vec![Stage {
            norm: read_vec(
                src,
                &if g {
                    format!("{p}attn_norm.weight")
                } else {
                    format!("{p}norm.weight")
                },
                h,
            )?,
            ops,
            residual: 1.0,
        }])
    }

    fn load_lfm2(
        cfg: &Hybrid2Config,
        cx: &Ctx,
        p: &str,
        layer: usize,
        kind: LayerKind,
    ) -> Result<Vec<Stage>, FamilyError> {
        let (src, opts) = (cx.src, cx.opts);
        let h = cfg.hidden;
        let g = cfg.names == Names::Gguf;
        let n = |s: &str| format!("{p}{s}");
        let op = match kind {
            LayerKind::Conv => {
                let l = cfg.conv_l;
                let (inp, w, out) = if g {
                    (
                        n("shortconv.in_proj.weight"),
                        n("shortconv.conv.weight"),
                        n("shortconv.out_proj.weight"),
                    )
                } else {
                    (
                        n("conv.in_proj.weight"),
                        n("conv.conv.weight"),
                        n("conv.out_proj.weight"),
                    )
                };
                Op::Conv(ShortConv {
                    in_proj: read_lin(src, &inp, 3 * h, h, false, opts)?,
                    out_proj: read_lin(src, &out, h, h, false, opts)?,
                    w: read_vec(src, &w, h * l)?,
                    bias: if cfg.conv_bias {
                        Some(read_vec(src, &bias_name(&w), h)?)
                    } else {
                        None
                    },
                    l,
                })
            }
            _ => Op::Attn(Self::attn(
                cfg,
                cx,
                if g {
                    [
                        n("attn_q.weight"),
                        n("attn_k.weight"),
                        n("attn_v.weight"),
                        n("attn_output.weight"),
                    ]
                } else {
                    [
                        n("self_attn.q_proj.weight"),
                        n("self_attn.k_proj.weight"),
                        n("self_attn.v_proj.weight"),
                        n("self_attn.out_proj.weight"),
                    ]
                },
                Some(if g {
                    [n("attn_q_norm.weight"), n("attn_k_norm.weight")]
                } else {
                    [
                        n("self_attn.q_layernorm.weight"),
                        n("self_attn.k_layernorm.weight"),
                    ]
                }),
                false,
            )?),
        };
        let ffn = match &cfg.moe {
            Some(mo) if cfg.moe_at(layer) => {
                let nm = if g {
                    MoeNames {
                        router: n("ffn_gate_inp.weight"),
                        bias: n("exp_probs_b.bias"),
                        layout: Layout::Stacked {
                            gate: Some(n("ffn_gate_exps.weight")),
                            up: n("ffn_up_exps.weight"),
                            down: n("ffn_down_exps.weight"),
                        },
                        latent: None,
                    }
                } else {
                    let layout = if src.has(&n("feed_forward.experts.0.w1.weight")) {
                        Layout::PerExpert(
                            (0..mo.experts)
                                .map(|e| {
                                    let w = |k: &str| {
                                        Some(n(&format!("feed_forward.experts.{e}.{k}.weight")))
                                    };
                                    [w("w1"), w("w3"), w("w2")]
                                })
                                .collect(),
                        )
                    } else {
                        Layout::Fused {
                            gate_up: first_of(
                                src,
                                names_of(
                                    p,
                                    &[
                                        "feed_forward.experts.gate_up_proj",
                                        "feed_forward.experts.gate_up_proj.weight",
                                    ],
                                ),
                            ),
                            down: first_of(
                                src,
                                names_of(
                                    p,
                                    &[
                                        "feed_forward.experts.down_proj",
                                        "feed_forward.experts.down_proj.weight",
                                    ],
                                ),
                            ),
                        }
                    };
                    MoeNames {
                        router: n("feed_forward.gate.weight"),
                        bias: n("feed_forward.expert_bias"),
                        layout,
                        latent: None,
                    }
                };
                Self::moe_ops(cfg, cx, nm, mo, None)?
            }
            _ => {
                let (w1, w3, w2) = if g {
                    (
                        n("ffn_gate.weight"),
                        n("ffn_up.weight"),
                        n("ffn_down.weight"),
                    )
                } else {
                    (
                        n("feed_forward.w1.weight"),
                        n("feed_forward.w3.weight"),
                        n("feed_forward.w2.weight"),
                    )
                };
                let w1 = read_lin_auto(src, &w1, h, opts)?;
                let ff = w1.rows;
                vec![Op::Mlp(Mlp {
                    gate: Some(w1),
                    up: read_lin(src, &w3, ff, h, false, opts)?,
                    down: read_lin(src, &w2, h, ff, false, opts)?,
                    act: Act::Silu,
                    gate_mul: 1.0,
                    down_mul: 1.0,
                })]
            }
        };
        let (n1, n2) = if g {
            ("attn_norm.weight", "ffn_norm.weight")
        } else {
            ("operator_norm.weight", "ffn_norm.weight")
        };
        Ok(vec![
            Stage {
                norm: read_vec(src, &n(n1), h)?,
                ops: vec![op],
                residual: 1.0,
            },
            Stage {
                norm: read_vec(src, &n(n2), h)?,
                ops: ffn,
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

    fn moes(&self) -> impl Iterator<Item = &Moe> {
        self.layers
            .iter()
            .flat_map(|l| &l.stages)
            .flat_map(|s| &s.ops)
            .filter_map(|o| match o {
                Op::Moe(m) => Some(m),
                _ => None,
            })
    }

    /// Are the routed experts read on demand ([`Hybrid2Model::load_shared`])?
    pub fn lazy_experts(&self) -> bool {
        self.moes().any(|m| m.lazy().is_some())
    }

    /// Keep up to `cap` routed experts per layer between tokens (lazy experts only; 0 = read them
    /// every time, which costs little when the file is memory-mapped). Replaces what was cached.
    pub fn set_expert_cache(&self, cap: usize) {
        for m in self.moes() {
            if let Some((_, c)) = m.lazy() {
                c.reset(cap);
            }
        }
    }

    /// Experts held by the caches now and the device bytes they use (for tests and reports).
    pub fn resident_experts(&self) -> (usize, u64) {
        (
            self.moes()
                .filter_map(|m| m.lazy())
                .map(|(_, c)| c.len())
                .sum(),
            self.accel.as_ref().map_or(0, Accel::resident_bytes),
        )
    }

    /// Put the big matrices on `be`; never fails — the report says what happened and whatever the
    /// device does not take stays on the CPU. Lazily read routed experts follow into the memory
    /// that is left (a bounded per-layer cache, uploaded when first used and released when
    /// evicted). A device that fails while running is switched off and the products fall back to
    /// the CPU (see [`Hybrid2Model::accel_failure`]).
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.reg = Default::default();
        self.accel = None;
        self.set_expert_cache(0);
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
        let (reg, mut rep) = crate::slicegpu::register(be.clone(), &mats);
        let accel = self
            .moes()
            .find_map(|m| m.lazy().map(|(b, _)| (m, b)))
            .and_then(|(m, bank)| {
                let ex = bank.get(0).ok()?;
                let mut items = vec![Item::new(&ex.up, m.ed, false)];
                items.extend(ex.gate.iter().map(|g| Item::new(g, m.ed, false)));
                items.push(Item::new(&ex.down, m.ff, false));
                let bytes = items
                    .iter()
                    .map(|i| weight_bytes(i.w, i.cols))
                    .sum::<Option<u64>>()?;
                let (acc, r) = Accel::build(be.clone(), &items);
                let a = acc?;
                let moe_layers = self.moes().filter(|m| m.lazy().is_some()).count();
                let cap = a.expert_cap(bytes, moe_layers, m.experts, m.top_k);
                Some((a, cap, r))
            });
        // (the borrow of `self` by `mats` and `accel` ends here)
        self.reg = reg;
        if let Some((a, cap, r)) = accel {
            self.set_expert_cache(cap);
            self.accel = Some(a);
            if cap > 0 {
                let n = format!("up to {cap} routed experts per layer are kept on the device");
                rep.note = if rep.note.is_empty() {
                    n
                } else {
                    format!("{}; {n}", rep.note)
                };
            }
            rep.active |= r.active && cap > 0;
        }
        rep
    }

    /// Why the accelerator was switched off while running, if it was.
    pub fn accel_failure(&self) -> Option<String> {
        crate::slicegpu::failure().or_else(|| self.accel.as_ref().and_then(Accel::failure))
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
        let ac = self.accel.as_ref();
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
                    let o = op.run(ls, &normed, b, pos0, h, nt, ac)?;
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
            Op::Mamba(m) => {
                out.extend(m.m.in_proj.matrix());
                out.extend(m.m.out_proj.matrix());
            }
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
                if let Some((a, b)) = &m.latent {
                    out.extend(a.matrix());
                    out.extend(b.matrix());
                }
                if let Store::Eager(ex) = &m.store {
                    for e in ex {
                        if let Some(Weight::Dense(g)) = &e.gate {
                            out.push((g, m.ed));
                        }
                        if let Weight::Dense(u) = &e.up {
                            out.push((u, m.ed));
                        }
                        if let Weight::Dense(d) = &e.down {
                            out.push((d, m.ff));
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        ls: &mut LayerState,
        x: &[f32],
        b: usize,
        pos0: usize,
        h: usize,
        nt: usize,
        ac: Option<&Accel>,
    ) -> Result<Vec<f32>, ModelError> {
        let missing = || ModelError::Shape("the state belongs to a different model".into());
        match self {
            Op::Mamba(m) => {
                let s = ls.ssm.as_mut().ok_or_else(missing)?;
                let mut o = m.m.run(s, x, b, nt)?;
                if m.out_mul != 1.0 {
                    o.iter_mut().for_each(|v| *v *= m.out_mul);
                }
                Ok(o)
            }
            Op::Attn(a) => a.run(ls.kv.as_mut().ok_or_else(missing)?, x, b, pos0, nt),
            Op::Conv(c) => c.run(ls.conv.as_mut().ok_or_else(missing)?, x, b, nt),
            Op::Mlp(m) => m.run(x, b, nt),
            Op::Moe(m) => m.run(x, b, h, nt, ac),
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
    const LFM2MOE: &str = r#"{"model_type":"lfm2_moe","hidden_size":16,"num_hidden_layers":4,"num_attention_heads":4,
        "num_key_value_heads":2,"layer_types":["conv","conv","full_attention","conv"],"conv_L_cache":3,"conv_bias":false,
        "norm_eps":1e-5,"vocab_size":20,"max_position_embeddings":160,"rope_theta":1000000.0,"intermediate_size":40,
        "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":12,"num_dense_layers":1,"norm_topk_prob":true,
        "routed_scaling_factor":1.5}"#;
    /// Nemotron-H whose routed experts work in a latent space of 8 values.
    const NEMOLAT: &str = r#"{"model_type":"nemotron_h","hidden_size":16,"hybrid_override_pattern":"M-*EM",
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":24,"vocab_size":20,
        "max_position_embeddings":160,"layer_norm_epsilon":1e-5,"mlp_hidden_act":"relu2","mamba_num_heads":4,
        "mamba_head_dim":8,"n_groups":2,"ssm_state_size":4,"conv_kernel":3,"chunk_size":4,"use_conv_bias":true,
        "n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":12,"moe_shared_expert_intermediate_size":10,
        "routed_scaling_factor":2.5,"n_group":1,"topk_group":1,"norm_topk_prob":true,"moe_latent_size":8}"#;
    const ALL: [&str; 6] = [FALCON, GRANITE, NEMO, LFM2, LFM2MOE, NEMOLAT];
    const TOKS: [usize; 9] = [3, 7, 1, 12, 5, 9, 19, 0, 4];

    type Map = HashMap<String, Vec<f32>>;

    /// A layer that can only choose experts.
    fn router_only(bias: Vec<f32>, top_k: usize, route: Route) -> Moe {
        Moe {
            router: Lin::dense(vec![0.0; 4], 4, 1),
            bias,
            store: Store::Eager(vec![]),
            experts: 4,
            top_k,
            route,
            norm_eps: 1e-20,
            latent: None,
            ed: 1,
            ff: 1,
            act: Act::Silu,
        }
    }

    fn synth_mamba(m: &mut Map, p: &str, mc: &Mamba2Config, s: &mut u64, bias: bool, norm: bool) {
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
        if norm {
            m.insert(format!("{p}norm.weight"), norm_w(s, mc.d_inner()));
        }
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
                    synth_mamba(
                        &mut m,
                        &format!("{p}mamba."),
                        mc,
                        &mut s,
                        cfg.mamba_bias,
                        cfg.mamba_norm != MambaNorm::None,
                    );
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
                        synth_mamba(
                            &mut m,
                            &format!("{p}mamba."),
                            mc,
                            &mut s,
                            cfg.mamba_bias,
                            cfg.mamba_norm != MambaNorm::None,
                        );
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
                            synth_mamba(&mut m, &q, mc, &mut s, cfg.mamba_bias, true);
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
                            let ed = if mo.latent > 0 { mo.latent } else { h };
                            for e in 0..mo.experts {
                                put_mlp(
                                    &mut m,
                                    &format!("{q}experts.{e}."),
                                    ["", "up_proj", "down_proj"],
                                    mo.inter,
                                    ed,
                                    &mut s,
                                );
                            }
                            if mo.latent > 0 {
                                m.insert(
                                    format!("{q}fc1_latent_proj.weight"),
                                    rnd(&mut s, mo.latent * h, 0.5),
                                );
                                m.insert(
                                    format!("{q}fc2_latent_proj.weight"),
                                    rnd(&mut s, h * mo.latent, 0.5),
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
                    if let (true, Some(mo)) = (cfg.moe_at(i), &cfg.moe) {
                        let q = format!("{p}feed_forward.");
                        m.insert(format!("{q}gate.weight"), rnd(&mut s, mo.experts * h, 1.5));
                        m.insert(format!("{q}expert_bias"), rnd(&mut s, mo.experts, 0.3));
                        for e in 0..mo.experts {
                            put_mlp(
                                &mut m,
                                &format!("{q}experts.{e}."),
                                ["w1", "w3", "w2"],
                                mo.inter,
                                h,
                                &mut s,
                            );
                        }
                    } else {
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
        let moe = router_only(vec![], 2, Route::SoftmaxTopK);
        let r = moe.choose(&[0.1, 2.0, -1.0, 1.0]);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        let e = (2.0f32 - 1.0).exp();
        assert!((r[0].1 - e / (1.0 + e)).abs() < 1e-5);
    }

    // ---------------------------------------------------------------- Nemotron-H

    #[test]
    fn the_nemotron_router_uses_the_bias_for_choosing_only() {
        let route = |norm, scale, bias: Vec<f32>, n_group, topk_group| {
            router_only(
                bias,
                2,
                Route::Sigmoid {
                    n_group,
                    topk_group,
                    norm,
                    scale,
                },
            )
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
                if n == "lm_head.weight"
                    || n.ends_with("e_score_correction_bias")
                    || n.ends_with("expert_bias")
                {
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
            (FALCON, r#""hidden_act":"silu""#, r#""hidden_act":"mish""#),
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

    // ------------------------------------------------------------ new: shared test machinery

    use crate::gguf_write::{GgufWriter, MetaValue as M, TensorDesc};
    use crate::loader::GgufFile;
    use crate::moe::{MoeError, RangeSource};
    use crate::quant::DType;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A directory under the system temp dir, removed when dropped.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new(tag: &str) -> Tmp {
            static N: AtomicU32 = AtomicU32::new(0);
            let d = std::env::temp_dir().join(format!(
                "hybrid2-{tag}-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&d).unwrap();
            Tmp(d)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl RangeSource for MapSource {
        fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, MoeError> {
            let v = self
                .0
                .get(name)
                .ok_or_else(|| MoeError::Missing(name.into()))?;
            v.get(start..start + len)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| MoeError::Shape(format!("{name}: range past the end")))
        }
    }

    fn shared_model(cfg: Hybrid2Config, src: MapSource) -> Hybrid2Model {
        let a: Arc<dyn WeightFile> = Arc::new(src);
        Hybrid2Model::load_shared(cfg, a, LoadOptions::default()).unwrap()
    }
    fn clone_src(m: &MapSource) -> MapSource {
        MapSource(m.0.clone())
    }
    fn eager_of(json: &str, seed: u64) -> (Hybrid2Config, MapSource) {
        let cfg = Hybrid2Config::from_hf_config(json).unwrap();
        let src = synth(&cfg, seed, true);
        (cfg, src)
    }

    // ------------------------------------------------------------ exact GELU, Mamba mixer

    #[test]
    fn exact_gelu_is_the_error_function_form() {
        for (x, want) in [
            (0.0f32, 0.0f32),
            (1.0, 0.841_344_8),
            (-1.0, -0.158_655_25),
            (0.5, 0.345_731_4),
            (-2.0, -0.045_500_26),
            (3.0, 2.995_950_3),
            (-6.5, 0.0),
        ] {
            assert!((Act::Gelu.apply(x) - want).abs() < 2e-6, "{x}");
        }
        // it is not the tanh form
        assert!((Act::Gelu.apply(1.0) - Act::GeluTanh.apply(1.0)).abs() > 1e-5);
        assert_eq!(Act::parse("gelu").unwrap(), Act::Gelu);
        assert_eq!(Act::parse("gelu_new").unwrap(), Act::GeluTanh);
        // the series and the continued fraction meet
        assert!((erf64(2.49999) - erf64(2.50001)).abs() < 1e-5);
        assert!((erf64(2.5) - 0.999_593_047_982_555).abs() < 1e-12);
        let j = with(FALCON, r#""hidden_act":"silu""#, r#""hidden_act":"gelu""#);
        let cfg = Hybrid2Config::from_hf_config(&j).unwrap();
        assert_eq!(cfg.act, Act::Gelu);
        let m = model(&j, 3);
        assert_ne!(logits(&m, &TOKS), logits(&model(FALCON, 3), &TOKS));
    }

    fn mamba_cfg(groups: usize, before: bool) -> Mamba2Config {
        Mamba2Config {
            d_model: 16,
            n_heads: 4,
            head_dim: 4,
            d_state: 4,
            n_groups: groups,
            d_conv: 3,
            conv_bias: true,
            bias: true,
            norm_eps: 1e-5,
            norm_before_gate: before,
            chunk_size: 4,
        }
    }
    struct Raw {
        in_proj: Vec<f32>,
        in_bias: Vec<f32>,
        conv_w: Vec<f32>,
        conv_b: Vec<f32>,
        dt_bias: Vec<f32>,
        a_log: Vec<f32>,
        d: Vec<f32>,
        norm_w: Vec<f32>,
        out_proj: Vec<f32>,
        out_bias: Vec<f32>,
    }
    fn raw_mixer(mc: &Mamba2Config, seed: u64, identity_out: bool) -> Raw {
        let mut s = seed;
        let (h, di) = (mc.d_model, mc.d_inner());
        let out_proj = if identity_out {
            assert_eq!(h, di);
            (0..h * h).map(|i| f32::from(i / h == i % h)).collect()
        } else {
            rnd(&mut s, h * di, 0.6)
        };
        Raw {
            in_proj: rnd(&mut s, mc.proj_dim() * h, 0.6),
            in_bias: rnd(&mut s, mc.proj_dim(), 0.2),
            conv_w: rnd(&mut s, mc.conv_dim() * mc.d_conv, 0.8),
            conv_b: rnd(&mut s, mc.conv_dim(), 0.2),
            dt_bias: rnd(&mut s, mc.n_heads, 0.6),
            a_log: rnd(&mut s, mc.n_heads, 1.0),
            d: norm_w(&mut s, mc.n_heads),
            norm_w: norm_w(&mut s, di),
            out_proj,
            out_bias: if identity_out {
                vec![0.0; h]
            } else {
                rnd(&mut s, h, 0.2)
            },
        }
    }
    fn mixer_from(mc: &Mamba2Config, r: &Raw, norm: MambaNorm) -> Mixer {
        Mixer {
            c: mc.clone(),
            norm,
            in_proj: Lin::dense(r.in_proj.clone(), mc.proj_dim(), mc.d_model),
            in_bias: Some(r.in_bias.clone()),
            fold: None,
            conv_w: r.conv_w.clone(),
            conv_b: Some(r.conv_b.clone()),
            dt_bias: r.dt_bias.clone(),
            a: r.a_log
                .iter()
                .map(|l| -crate::simd::rmath::exp(*l))
                .collect(),
            d: r.d.clone(),
            norm_w: r.norm_w.clone(),
            out_proj: Lin {
                w: Weight::Dense(r.out_proj.clone()),
                rows: mc.d_model,
                cols: mc.d_inner(),
                bias: Some(r.out_bias.clone()),
            },
        }
    }

    #[test]
    fn the_mixer_equals_the_chunked_mamba2_reference_for_both_norm_orders() {
        use crate::ssm::{Mamba2, Mamba2Weights};
        let mut s = 21u64;
        let xs = rnd(&mut s, 9 * 16, 2.0);
        for (groups, before) in [(1, false), (2, false), (2, true), (4, true)] {
            let mc = mamba_cfg(groups, before);
            let r = raw_mixer(&mc, 5, false);
            let reference = Mamba2::new(
                mc.clone(),
                Mamba2Weights {
                    in_proj: r.in_proj.clone(),
                    in_bias: Some(r.in_bias.clone()),
                    conv_w: r.conv_w.clone(),
                    conv_b: Some(r.conv_b.clone()),
                    dt_bias: r.dt_bias.clone(),
                    a_log: r.a_log.clone(),
                    d: r.d.clone(),
                    norm_w: r.norm_w.clone(),
                    out_proj: r.out_proj.clone(),
                    out_bias: Some(r.out_bias.clone()),
                },
            )
            .unwrap();
            let want = reference.prefill(&mut reference.new_state(), &xs).unwrap();
            let mx = mixer_from(&mc, &r, MambaNorm::Grouped);
            let got = mx.run(&mut mx.new_state(), &xs, 9, 0).unwrap();
            assert!(close(&got, &want, 2e-3), "groups {groups} before {before}");
            // any split of the prompt gives the same answer
            let mut st = mx.new_state();
            let mut parts = mx.run(&mut st, &xs[..4 * 16], 4, 0).unwrap();
            parts.extend(mx.run(&mut st, &xs[4 * 16..], 5, 0).unwrap());
            assert!(close(&got, &parts, 1e-4));
            assert_eq!(st.bytes(), mx.new_state().bytes());
        }
    }

    /// `RMS`-normalise `y` per group of `gs` values with weights `w`.
    fn norm_ref(y: &[f32], gs: usize, w: &[f32], eps: f32) -> Vec<f32> {
        y.chunks_exact(gs)
            .enumerate()
            .flat_map(|(g, c)| {
                let k = 1.0 / (c.iter().map(|v| v * v).sum::<f32>() / gs as f32 + eps).sqrt();
                c.iter()
                    .enumerate()
                    .map(|(i, v)| v * k * w[g * gs + i])
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn the_gated_norm_may_be_absent_ungrouped_or_per_group() {
        let mut s = 8u64;
        let xs = rnd(&mut s, 5 * 16, 2.0);
        let mc = mamba_cfg(2, false);
        let mut r = raw_mixer(&mc, 9, true);
        // with an identity output projection the mixer returns the gated (and normed) scan output
        let none = mixer_from(&mc, &r, MambaNorm::None);
        let y = none.run(&mut none.new_state(), &xs, 5, 0).unwrap();
        assert!(y.iter().all(|v| v.is_finite()) && y.iter().any(|v| *v != 0.0));
        let full = mixer_from(&mc, &r, MambaNorm::Full);
        let grouped = mixer_from(&mc, &r, MambaNorm::Grouped);
        let (yf, yg) = (
            full.run(&mut full.new_state(), &xs, 5, 0).unwrap(),
            grouped.run(&mut grouped.new_state(), &xs, 5, 0).unwrap(),
        );
        // norm(y · silu(z)) where `y` is what the unnormed mixer returned: the norm comes after the gate
        for (t, row) in y.chunks_exact(16).enumerate() {
            assert!(close(
                &yf[t * 16..(t + 1) * 16],
                &norm_ref(row, 16, &r.norm_w, 1e-5),
                1e-4
            ));
            assert!(close(
                &yg[t * 16..(t + 1) * 16],
                &norm_ref(row, 8, &r.norm_w, 1e-5),
                1e-4
            ));
        }
        assert!(!close(&yf, &yg, 1e-3));
        // with one group the two agree
        let mc1 = mamba_cfg(1, false);
        r = raw_mixer(&mc1, 9, true);
        let (a, b) = (
            mixer_from(&mc1, &r, MambaNorm::Full),
            mixer_from(&mc1, &r, MambaNorm::Grouped),
        );
        assert_eq!(
            a.run(&mut a.new_state(), &xs, 5, 0).unwrap(),
            b.run(&mut b.new_state(), &xs, 5, 0).unwrap()
        );
        // the families pick their norm
        let f = |j: &str| Hybrid2Config::from_hf_config(j).unwrap().mamba_norm;
        assert_eq!(f(FALCON), MambaNorm::Grouped);
        assert_eq!(
            f(&with(
                FALCON,
                r#""mamba_rms_norm":true"#,
                r#""mamba_rms_norm":false"#
            )),
            MambaNorm::None
        );
        assert_eq!(
            f(&with(
                GRANITE,
                r#""mamba_n_groups":1"#,
                r#""mamba_n_groups":2"#
            )),
            MambaNorm::Full
        );
        assert_eq!(f(NEMO), MambaNorm::Grouped);
    }

    #[test]
    fn falcon_without_the_mamba_norm_loads_without_its_weights_and_only_gates() {
        let j = with(
            FALCON,
            r#""mamba_rms_norm":true"#,
            r#""mamba_rms_norm":false"#,
        );
        let cfg = Hybrid2Config::from_hf_config(&j).unwrap();
        assert_eq!(cfg.mamba_norm, MambaNorm::None);
        let src = synth(&cfg, 6, true);
        assert!(!src.has("model.layers.0.mamba.norm.weight"));
        let m = Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
        let a = logits(&m, &TOKS);
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(close(&a, &stepped(&m, &TOKS), 2e-3));
        assert_ne!(a, logits(&model(FALCON, 6), &TOKS));
        // a checkpoint that still carries the (unused) weights loads the same
        let mut with_norm = clone_src(&src);
        let mc = cfg.mamba.as_ref().unwrap();
        for i in 0..cfg.layers.len() {
            with_norm.0.insert(
                format!("model.layers.{i}.mamba.norm.weight"),
                vec![3.0; mc.d_inner()],
            );
        }
        let m2 = Hybrid2Model::load(cfg, &with_norm, LoadOptions::default()).unwrap();
        assert_eq!(a, logits(&m2, &TOKS));
    }

    // ------------------------------------------------------------ latent MoE, stacked experts

    #[test]
    fn nemotron_latent_experts_work_in_the_latent_space() {
        let m = model(NEMOLAT, 4);
        let a = logits(&m, &TOKS);
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(close(&a, &stepped(&m, &TOKS), 2e-3));
        for part in ["fc1_latent_proj", "fc2_latent_proj", "mixer.experts."] {
            assert_ne!(
                a,
                logits(&changed(NEMOLAT, 4, |k| k.contains(part)), &TOKS),
                "{part}"
            );
        }
        // a latent as wide as the model with identity projections is the plain model
        let j = with(
            NEMO,
            r#""n_group":1"#,
            r#""n_group":1,"moe_latent_size":16"#,
        );
        let cfg = Hybrid2Config::from_hf_config(&j).unwrap();
        assert_eq!(cfg.moe.as_ref().unwrap().latent, 16);
        let plain = model(NEMO, 3);
        let ident: Vec<f32> = (0..256).map(|i| f32::from(i / 16 == i % 16)).collect();
        let base = synth(&Hybrid2Config::from_hf_config(NEMO).unwrap(), 3, true);
        let mut src = clone_src(&base);
        for k in ["fc1_latent_proj", "fc2_latent_proj"] {
            src.0
                .insert(format!("backbone.layers.3.mixer.{k}.weight"), ident.clone());
        }
        let lat = Hybrid2Model::load(cfg, &src, LoadOptions::default()).unwrap();
        assert!(close(&logits(&lat, &TOKS), &logits(&plain, &TOKS), 1e-4));
        // a missing projection is an error
        let (cfg, good) = eager_of(NEMOLAT, 4);
        let mut bad = clone_src(&good);
        bad.0
            .remove("backbone.layers.3.mixer.fc2_latent_proj.weight");
        assert!(matches!(
            Hybrid2Model::load(cfg, &bad, LoadOptions::default()),
            Err(FamilyError::Load(_))
        ));
    }

    /// The same weights with the per-expert tensors replaced by stacked ones.
    fn stacked_nemotron(src: &MapSource, cfg: &Hybrid2Config) -> MapSource {
        let mut out = clone_src(src);
        let mo = cfg.moe.as_ref().unwrap();
        for (i, &k) in cfg.layers.iter().enumerate() {
            if k != LayerKind::Moe {
                continue;
            }
            for (role, suffix) in [("up_proj", ""), ("down_proj", ".weight")] {
                let mut all = vec![];
                for e in 0..mo.experts {
                    let n = format!("backbone.layers.{i}.mixer.experts.{e}.{role}.weight");
                    all.extend(out.0.remove(&n).unwrap());
                }
                out.0.insert(
                    format!("backbone.layers.{i}.mixer.experts.{role}{suffix}"),
                    all,
                );
            }
        }
        out
    }

    #[test]
    fn stacked_expert_tensors_equal_per_expert_tensors_eager_and_lazy() {
        // Nemotron-H
        for json in [NEMO, NEMOLAT] {
            let (cfg, src) = eager_of(json, 7);
            let want = logits(
                &Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap(),
                &TOKS,
            );
            let st = stacked_nemotron(&src, &cfg);
            let eager = Hybrid2Model::load(cfg.clone(), &st, LoadOptions::default()).unwrap();
            assert!(close(&logits(&eager, &TOKS), &want, 1e-5));
            let lazy = shared_model(cfg.clone(), st);
            assert!(lazy.lazy_experts() && !eager.lazy_experts());
            assert!(close(&logits(&lazy, &TOKS), &want, 1e-5));
        }
        // LFM2-MoE: gate and up of every expert fused, the other layers untouched
        let (cfg, src) = eager_of(LFM2MOE, 7);
        let want = logits(
            &Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap(),
            &TOKS,
        );
        let mut st = clone_src(&src);
        let mo = cfg.moe.as_ref().unwrap();
        for i in (0..cfg.layers.len()).filter(|&i| cfg.moe_at(i)) {
            let q = format!("model.layers.{i}.feed_forward.experts.");
            let (mut gu, mut dn) = (vec![], vec![]);
            for e in 0..mo.experts {
                gu.extend(st.0.remove(&format!("{q}{e}.w1.weight")).unwrap());
                gu.extend(st.0.remove(&format!("{q}{e}.w3.weight")).unwrap());
                dn.extend(st.0.remove(&format!("{q}{e}.w2.weight")).unwrap());
            }
            st.0.insert(format!("{q}gate_up_proj"), gu);
            st.0.insert(format!("{q}down_proj"), dn);
        }
        let eager = Hybrid2Model::load(cfg.clone(), &st, LoadOptions::default()).unwrap();
        assert!(close(&logits(&eager, &TOKS), &want, 1e-5));
        let lazy = shared_model(cfg, st);
        assert!(close(&logits(&lazy, &TOKS), &want, 1e-5));
        // Granite: the fused tensors under their alternative names
        let (cfg, src) = eager_of(GRANITE, 7);
        let want = logits(
            &Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap(),
            &TOKS,
        );
        let mut alt = clone_src(&src);
        for i in 0..cfg.layers.len() {
            let q = format!("model.layers.{i}.block_sparse_moe.");
            let a = alt.0.remove(&format!("{q}input_linear.weight")).unwrap();
            let b = alt.0.remove(&format!("{q}output_linear.weight")).unwrap();
            alt.0.insert(format!("{q}experts.gate_up_proj"), a);
            alt.0.insert(format!("{q}experts.down_proj.weight"), b);
        }
        let m = Hybrid2Model::load(cfg.clone(), &alt, LoadOptions::default()).unwrap();
        assert!(close(&logits(&m, &TOKS), &want, 1e-5));
        assert!(close(&logits(&shared_model(cfg, alt), &TOKS), &want, 1e-5));
    }

    #[test]
    fn lazy_experts_equal_eager_experts_and_the_cache_keeps_some() {
        for json in [GRANITE, NEMO, NEMOLAT, LFM2MOE] {
            let (cfg, src) = eager_of(json, 9);
            let eager = Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
            let lazy = shared_model(cfg.clone(), src);
            assert!(lazy.lazy_experts() && !eager.lazy_experts(), "{json}");
            let want = logits(&eager, &TOKS);
            assert!(close(&logits(&lazy, &TOKS), &want, 1e-5), "{json}");
            assert_eq!(lazy.resident_experts().0, 0);
            lazy.set_expert_cache(3);
            let a = logits(&lazy, &TOKS);
            assert!(close(&a, &want, 1e-5), "{json}");
            let (held, _) = lazy.resident_experts();
            assert!(held > 0 && held <= 3 * cfg.layers.len(), "{json}: {held}");
            // the cache changes nothing
            assert_eq!(a, logits(&lazy, &TOKS));
            assert!(close(&a, &stepped(&lazy, &TOKS), 2e-3));
            lazy.set_expert_cache(0);
            assert_eq!(lazy.resident_experts().0, 0);
        }
    }

    #[test]
    fn the_accelerator_serves_lazy_experts_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        for json in [GRANITE, NEMOLAT, LFM2MOE] {
            let (cfg, src) = eager_of(json, 4);
            let mut m = shared_model(cfg, src);
            let cpu = logits(&m, &TOKS);
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(rep.active, "{rep:?}");
            assert!(rep.note.contains("routed experts"), "{rep:?}");
            assert!(m.accel_failure().is_none());
            let on = logits(&m, &TOKS);
            assert!(close(&on, &cpu, 2e-3), "{json}");
            let (held, bytes) = m.resident_experts();
            assert!(held > 0 && bytes > 0, "{json}: {held} {bytes}");
            assert!(close(&stepped(&m, &TOKS), &cpu, 2e-3));
            // a device that dies after a few products
            let rep = m.attach_backend(crate::slicegpu::testbe::flaky(3, 3));
            let _ = rep;
            let on = logits(&m, &TOKS);
            assert!(close(&on, &cpu, 2e-3), "{json}");
            assert!(m.accel_failure().is_some());
            // a device without memory keeps nothing
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, Some(0)));
            assert!(!rep.active, "{rep:?}");
            assert_eq!(m.resident_experts(), (0, 0));
            assert!(close(&logits(&m, &TOKS), &cpu, 2e-3));
            // and back
            m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(m.accel_failure().is_none());
            assert!(close(&logits(&m, &TOKS), &cpu, 2e-3));
        }
    }

    // ------------------------------------------------------------ GGUF

    struct Row {
        name: String,
        shape: Vec<usize>,
        dtype: DType,
        bytes: Vec<u8>,
    }
    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn f16b(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| crate::quant::testenc::f32_to_f16(*x).to_le_bytes())
            .collect()
    }
    fn scaled(v: &[f32], k: f32) -> Vec<f32> {
        v.iter().map(|x| x * k).collect()
    }
    struct Gg<'a> {
        hf: &'a Map,
        rows: Vec<Row>,
        /// experts as half-precision tensors
        f16: bool,
    }
    impl Gg<'_> {
        fn get(&self, n: &str) -> Vec<f32> {
            self.hf.get(n).unwrap_or_else(|| panic!("{n}")).clone()
        }
        fn put(&mut self, name: &str, shape: &[usize], data: &[f32]) {
            assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
            self.rows.push(Row {
                name: name.into(),
                shape: shape.to_vec(),
                dtype: DType::F32,
                bytes: f32b(data),
            });
        }
        fn put_expert(&mut self, name: &str, shape: &[usize], data: &[f32]) {
            if self.f16 {
                assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
                self.rows.push(Row {
                    name: name.into(),
                    shape: shape.to_vec(),
                    dtype: DType::F16,
                    bytes: f16b(data),
                });
            } else {
                self.put(name, shape, data);
            }
        }
        /// The tensors of one Mamba-2 mixer (`fold`: Falcon's multipliers baked into the weights).
        fn mixer(
            &mut self,
            cfg: &Hybrid2Config,
            hfp: &str,
            gp: &str,
            fold: Option<(f32, [f32; 5], f32)>,
        ) {
            let mc = cfg.mamba.as_ref().unwrap();
            let (h, di, gs, pd) = (
                mc.d_model,
                mc.d_inner(),
                mc.n_groups * mc.d_state,
                mc.proj_dim(),
            );
            let (ssm_in, mup, ssm_out) = fold.unwrap_or((1.0, [1.0; 5], 1.0));
            let slot = |r: usize| {
                if r < di {
                    0
                } else if r < 2 * di {
                    1
                } else if r < 2 * di + gs {
                    2
                } else if r < 2 * di + 2 * gs {
                    3
                } else {
                    4
                }
            };
            let mut w = self.get(&format!("{hfp}in_proj.weight"));
            for (r, row) in w.chunks_exact_mut(h).enumerate() {
                row.iter_mut().for_each(|v| *v *= ssm_in * mup[slot(r)]);
            }
            self.put(&format!("{gp}ssm_in.weight"), &[pd, h], &w);
            if mc.bias {
                let mut b = self.get(&format!("{hfp}in_proj.bias"));
                b.iter_mut()
                    .enumerate()
                    .for_each(|(r, v)| *v *= mup[slot(r)]);
                self.put(&format!("{gp}ssm_in.bias"), &[pd], &b);
                let ob = self.get(&format!("{hfp}out_proj.bias"));
                self.put(&format!("{gp}ssm_out.bias"), &[h], &ob);
            }
            let cw = self.get(&format!("{hfp}conv1d.weight"));
            self.put(
                &format!("{gp}ssm_conv1d.weight"),
                &[mc.conv_dim(), mc.d_conv],
                &cw,
            );
            if mc.conv_bias {
                let cb = self.get(&format!("{hfp}conv1d.bias"));
                self.put(&format!("{gp}ssm_conv1d.bias"), &[mc.conv_dim()], &cb);
            }
            let nh = mc.n_heads;
            let dt = self.get(&format!("{hfp}dt_bias"));
            self.put(&format!("{gp}ssm_dt.bias"), &[nh], &dt);
            // the conversion stores -exp(A_log)
            let a: Vec<f32> = self
                .get(&format!("{hfp}A_log"))
                .iter()
                .map(|l| -l.exp())
                .collect();
            self.put(&format!("{gp}ssm_a"), &[nh, 1], &a);
            let d = self.get(&format!("{hfp}D"));
            self.put(&format!("{gp}ssm_d"), &[nh, 1], &d);
            if self.hf.contains_key(&format!("{hfp}norm.weight")) {
                let nw = self.get(&format!("{hfp}norm.weight"));
                self.put(
                    &format!("{gp}ssm_norm.weight"),
                    &[mc.n_groups, di / mc.n_groups],
                    &nw,
                );
            }
            let ow = scaled(&self.get(&format!("{hfp}out_proj.weight")), ssm_out);
            self.put(&format!("{gp}ssm_out.weight"), &[h, di], &ow);
        }
        fn attn(
            &mut self,
            cfg: &Hybrid2Config,
            hfp: &str,
            gp: &str,
            out: &str,
            mul: (f32, f32, f32),
            permute: bool,
        ) {
            let (h, qd, kd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim());
            let (inm, key, outm) = mul;
            let mut q = scaled(&self.get(&format!("{hfp}q_proj.weight")), inm);
            let mut k = scaled(&self.get(&format!("{hfp}k_proj.weight")), inm * key);
            if permute {
                q = crate::quantize::permute_rows(&q, qd, h, cfg.heads);
                k = crate::quantize::permute_rows(&k, kd, h, cfg.kv_heads);
            }
            let v = scaled(&self.get(&format!("{hfp}v_proj.weight")), inm);
            let o = scaled(&self.get(&format!("{hfp}{out}.weight")), outm);
            self.put(&format!("{gp}attn_q.weight"), &[qd, h], &q);
            self.put(&format!("{gp}attn_k.weight"), &[kd, h], &k);
            self.put(&format!("{gp}attn_v.weight"), &[kd, h], &v);
            self.put(&format!("{gp}attn_output.weight"), &[h, qd], &o);
        }
    }

    /// A GGUF the way the llama.cpp conversions lay the same weights out.
    fn gguf_of(
        cfg: &Hybrid2Config,
        hf: &Map,
        f16: bool,
        drop: &[&str],
    ) -> (Vec<(String, M)>, Vec<Row>) {
        let mut g = Gg {
            hf,
            rows: vec![],
            f16,
        };
        let (h, ff_dense) = (cfg.hidden, cfg.ffn);
        let m = &cfg.mul;
        let fam = cfg.family;
        let (embed, norm, lp) = match fam {
            Family::NemotronH => (
                "backbone.embeddings.weight",
                "backbone.norm_f.weight",
                "backbone.layers",
            ),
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
            Family::Lfm2 => (
                "model.embed_tokens.weight",
                "model.embedding_norm.weight",
                "model.layers",
            ),
        };
        let emb = g.get(embed);
        let v = emb.len() / h;
        // Falcon-H1: the conversion multiplies the embedding scale into the table, and the head scale
        // into the output matrix (writing one when the model had none)
        let falcon = fam == Family::FalconH1;
        g.put(
            "token_embd.weight",
            &[v, h],
            &scaled(&emb, if falcon { m.embed } else { 1.0 }),
        );
        let nw = g.get(norm);
        g.put(
            if fam == Family::Lfm2 {
                "token_embd_norm.weight"
            } else {
                "output_norm.weight"
            },
            &[h],
            &nw,
        );
        if hf.contains_key("lm_head.weight") {
            let w = g.get("lm_head.weight");
            g.put(
                "output.weight",
                &[v, h],
                &scaled(&w, if falcon { m.logits } else { 1.0 }),
            );
        } else if falcon && m.logits != 1.0 {
            g.put("output.weight", &[v, h], &scaled(&emb, m.logits));
        }
        let mo = cfg.moe.clone();
        for (i, &kind) in cfg.layers.iter().enumerate() {
            let hp = format!("{lp}.{i}.");
            let gp = format!("blk.{i}.");
            match fam {
                Family::FalconH1 => {
                    let n1 = g.get(&format!("{hp}input_layernorm.weight"));
                    g.put(&format!("{gp}attn_norm.weight"), &[h], &n1);
                    let n2 = g.get(&format!("{hp}pre_ff_layernorm.weight"));
                    g.put(&format!("{gp}ffn_norm.weight"), &[h], &n2);
                    g.mixer(
                        cfg,
                        &format!("{hp}mamba."),
                        &gp,
                        Some((m.ssm_in, m.ssm_mup, m.ssm_out)),
                    );
                    g.attn(
                        cfg,
                        &format!("{hp}self_attn."),
                        &gp,
                        "o_proj",
                        (m.attn_in, m.key, m.attn_out),
                        false,
                    );
                    for (role, ours, k) in [
                        ("gate_proj", "ffn_gate", m.mlp[0]),
                        ("up_proj", "ffn_up", 1.0),
                        ("down_proj", "ffn_down", m.mlp[1]),
                    ] {
                        let w = scaled(&g.get(&format!("{hp}feed_forward.{role}.weight")), k);
                        let shape = if role == "down_proj" {
                            [h, ff_dense]
                        } else {
                            [ff_dense, h]
                        };
                        g.put(&format!("{gp}{ours}.weight"), &shape, &w);
                    }
                }
                Family::GraniteMoeHybrid => {
                    let n1 = g.get(&format!("{hp}input_layernorm.weight"));
                    g.put(&format!("{gp}attn_norm.weight"), &[h], &n1);
                    let n2 = g.get(&format!("{hp}post_attention_layernorm.weight"));
                    g.put(&format!("{gp}ffn_norm.weight"), &[h], &n2);
                    if kind == LayerKind::Mamba {
                        g.mixer(cfg, &format!("{hp}mamba."), &gp, None);
                    } else {
                        g.attn(
                            cfg,
                            &format!("{hp}self_attn."),
                            &gp,
                            "o_proj",
                            (1.0, 1.0, 1.0),
                            cfg.rope_theta.is_some(),
                        );
                    }
                    let s = cfg.ffn;
                    let sin = g.get(&format!("{hp}shared_mlp.input_linear.weight"));
                    let sout = g.get(&format!("{hp}shared_mlp.output_linear.weight"));
                    let (sg, su, sd) = if mo.is_some() {
                        ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
                    } else {
                        ("ffn_gate", "ffn_up", "ffn_down")
                    };
                    g.put(&format!("{gp}{sg}.weight"), &[s, h], &sin[..s * h]);
                    g.put(&format!("{gp}{su}.weight"), &[s, h], &sin[s * h..]);
                    g.put(&format!("{gp}{sd}.weight"), &[h, s], &sout);
                    if let Some(mo) = &mo {
                        let (e, f) = (mo.experts, mo.inter);
                        let r = g.get(&format!("{hp}block_sparse_moe.router.layer.weight"));
                        g.put(&format!("{gp}ffn_gate_inp.weight"), &[e, h], &r);
                        let gu = g.get(&format!("{hp}block_sparse_moe.input_linear.weight"));
                        let (mut gate, mut up) = (vec![], vec![]);
                        for x in 0..e {
                            let b = &gu[x * 2 * f * h..(x + 1) * 2 * f * h];
                            gate.extend_from_slice(&b[..f * h]);
                            up.extend_from_slice(&b[f * h..]);
                        }
                        let down = g.get(&format!("{hp}block_sparse_moe.output_linear.weight"));
                        g.put_expert(&format!("{gp}ffn_gate_exps.weight"), &[e, f, h], &gate);
                        g.put_expert(&format!("{gp}ffn_up_exps.weight"), &[e, f, h], &up);
                        g.put_expert(&format!("{gp}ffn_down_exps.weight"), &[e, h, f], &down);
                    }
                }
                Family::NemotronH => {
                    let n1 = g.get(&format!("{hp}norm.weight"));
                    g.put(&format!("{gp}attn_norm.weight"), &[h], &n1);
                    let q = format!("{hp}mixer.");
                    match kind {
                        LayerKind::Mamba => g.mixer(cfg, &q, &gp, None),
                        LayerKind::Attention => {
                            g.attn(cfg, &q, &gp, "o_proj", (1.0, 1.0, 1.0), false)
                        }
                        LayerKind::Mlp => {
                            let up = g.get(&format!("{q}up_proj.weight"));
                            let dn = g.get(&format!("{q}down_proj.weight"));
                            g.put(&format!("{gp}ffn_up.weight"), &[ff_dense, h], &up);
                            g.put(&format!("{gp}ffn_down.weight"), &[h, ff_dense], &dn);
                        }
                        _ => {
                            let mo = mo.as_ref().unwrap();
                            let (e, f) = (mo.experts, mo.inter);
                            let ed = if mo.latent > 0 { mo.latent } else { h };
                            let r = g.get(&format!("{q}gate.weight"));
                            g.put(&format!("{gp}ffn_gate_inp.weight"), &[e, h], &r);
                            let b = g.get(&format!("{q}gate.e_score_correction_bias"));
                            g.put(&format!("{gp}exp_probs_b.bias"), &[e], &b);
                            let (mut up, mut down) = (vec![], vec![]);
                            for x in 0..e {
                                up.extend(g.get(&format!("{q}experts.{x}.up_proj.weight")));
                                down.extend(g.get(&format!("{q}experts.{x}.down_proj.weight")));
                            }
                            g.put_expert(&format!("{gp}ffn_up_exps.weight"), &[e, f, ed], &up);
                            g.put_expert(&format!("{gp}ffn_down_exps.weight"), &[e, ed, f], &down);
                            let (su, sd) = (
                                g.get(&format!("{q}shared_experts.up_proj.weight")),
                                g.get(&format!("{q}shared_experts.down_proj.weight")),
                            );
                            g.put(&format!("{gp}ffn_up_shexp.weight"), &[mo.shared, h], &su);
                            g.put(&format!("{gp}ffn_down_shexp.weight"), &[h, mo.shared], &sd);
                            if mo.latent > 0 {
                                let a = g.get(&format!("{q}fc1_latent_proj.weight"));
                                let b = g.get(&format!("{q}fc2_latent_proj.weight"));
                                g.put(&format!("{gp}ffn_latent_in.weight"), &[mo.latent, h], &a);
                                g.put(&format!("{gp}ffn_latent_out.weight"), &[h, mo.latent], &b);
                            }
                        }
                    }
                }
                Family::Lfm2 => {
                    let n1 = g.get(&format!("{hp}operator_norm.weight"));
                    g.put(&format!("{gp}attn_norm.weight"), &[h], &n1);
                    let n2 = g.get(&format!("{hp}ffn_norm.weight"));
                    g.put(&format!("{gp}ffn_norm.weight"), &[h], &n2);
                    if kind == LayerKind::Conv {
                        let a = g.get(&format!("{hp}conv.in_proj.weight"));
                        g.put(&format!("{gp}shortconv.in_proj.weight"), &[3 * h, h], &a);
                        let c = g.get(&format!("{hp}conv.conv.weight"));
                        g.put(&format!("{gp}shortconv.conv.weight"), &[h, cfg.conv_l], &c);
                        if cfg.conv_bias {
                            let b = g.get(&format!("{hp}conv.conv.bias"));
                            g.put(&format!("{gp}shortconv.conv.bias"), &[h], &b);
                        }
                        let o = g.get(&format!("{hp}conv.out_proj.weight"));
                        g.put(&format!("{gp}shortconv.out_proj.weight"), &[h, h], &o);
                    } else {
                        g.attn(
                            cfg,
                            &format!("{hp}self_attn."),
                            &gp,
                            "out_proj",
                            (1.0, 1.0, 1.0),
                            false,
                        );
                        let a = g.get(&format!("{hp}self_attn.q_layernorm.weight"));
                        g.put(&format!("{gp}attn_q_norm.weight"), &[cfg.head_dim], &a);
                        let b = g.get(&format!("{hp}self_attn.k_layernorm.weight"));
                        g.put(&format!("{gp}attn_k_norm.weight"), &[cfg.head_dim], &b);
                    }
                    let q = format!("{hp}feed_forward.");
                    if let (true, Some(mo)) = (cfg.moe_at(i), &mo) {
                        let (e, f) = (mo.experts, mo.inter);
                        let r = g.get(&format!("{q}gate.weight"));
                        g.put(&format!("{gp}ffn_gate_inp.weight"), &[e, h], &r);
                        let b = g.get(&format!("{q}expert_bias"));
                        g.put(&format!("{gp}exp_probs_b.bias"), &[e], &b);
                        let (mut w1, mut w3, mut w2) = (vec![], vec![], vec![]);
                        for x in 0..e {
                            w1.extend(g.get(&format!("{q}experts.{x}.w1.weight")));
                            w3.extend(g.get(&format!("{q}experts.{x}.w3.weight")));
                            w2.extend(g.get(&format!("{q}experts.{x}.w2.weight")));
                        }
                        g.put_expert(&format!("{gp}ffn_gate_exps.weight"), &[e, f, h], &w1);
                        g.put_expert(&format!("{gp}ffn_up_exps.weight"), &[e, f, h], &w3);
                        g.put_expert(&format!("{gp}ffn_down_exps.weight"), &[e, h, f], &w2);
                    } else {
                        let w1 = g.get(&format!("{q}w1.weight"));
                        let ff = w1.len() / h;
                        g.put(&format!("{gp}ffn_gate.weight"), &[ff, h], &w1);
                        let w3 = g.get(&format!("{q}w3.weight"));
                        g.put(&format!("{gp}ffn_up.weight"), &[ff, h], &w3);
                        let w2 = g.get(&format!("{q}w2.weight"));
                        g.put(&format!("{gp}ffn_down.weight"), &[h, ff], &w2);
                    }
                }
            }
        }
        // metadata
        let arch = match fam {
            Family::FalconH1 => "falcon-h1",
            Family::GraniteMoeHybrid => "granitehybrid",
            Family::NemotronH if mo.is_some() => "nemotron_h_moe",
            Family::NemotronH => "nemotron_h",
            Family::Lfm2 if mo.is_some() => "lfm2moe",
            Family::Lfm2 => "lfm2",
        };
        let mut meta: Vec<(String, M)> = vec![("general.architecture".into(), M::str(arch))];
        let mut push = |k: &str, v: M| meta.push((format!("{arch}.{k}"), v));
        let u = |x: usize| M::U32(x as u32);
        push("block_count", u(cfg.layers.len()));
        push("context_length", u(cfg.context));
        push("embedding_length", u(h));
        push("attention.layer_norm_rms_epsilon", M::F32(cfg.eps));
        if cfg.has_attention() {
            push("attention.key_length", u(cfg.head_dim));
            if fam == Family::FalconH1 {
                push("attention.head_count", u(cfg.heads));
                push("attention.head_count_kv", u(cfg.kv_heads));
            } else {
                // a list with 0 for the blocks that have no attention
                let arr = |n: usize| {
                    M::Array(
                        cfg.layers
                            .iter()
                            .map(|k| u(if *k == LayerKind::Attention { n } else { 0 }))
                            .collect(),
                    )
                };
                push("attention.head_count", arr(cfg.heads));
                push("attention.head_count_kv", arr(cfg.kv_heads));
            }
        }
        if let Some(t) = cfg.rope_theta {
            push("rope.freq_base", M::F32(t as f32));
        }
        if let Some(mc) = &cfg.mamba {
            push("ssm.conv_kernel", u(mc.d_conv));
            push("ssm.inner_size", u(mc.d_inner()));
            push("ssm.state_size", u(mc.d_state));
            push("ssm.time_step_rank", u(mc.n_heads));
            push("ssm.group_count", u(mc.n_groups));
        }
        if let Some(mo) = &mo {
            push("expert_count", u(mo.experts));
            push("expert_used_count", u(mo.top_k));
            push("expert_feed_forward_length", u(mo.inter));
            if mo.shared > 0 {
                push("expert_shared_feed_forward_length", u(mo.shared));
            }
            if let Route::Sigmoid {
                n_group,
                topk_group,
                norm,
                scale,
            } = mo.route
            {
                push("expert_gating_func", u(2));
                push("expert_weights_norm", M::Bool(norm));
                push("expert_weights_scale", M::F32(scale));
                push("expert_group_count", u(n_group));
                push("expert_group_used_count", u(topk_group));
            }
            if mo.latent > 0 {
                push("moe_latent_size", u(mo.latent));
            }
        }
        match fam {
            Family::GraniteMoeHybrid => {
                push("embedding_scale", M::F32(m.embed));
                push("residual_scale", M::F32(m.residual));
                push("attention.scale", M::F32(m.attn_scale.unwrap()));
                push("logit_scale", M::F32(1.0 / m.logits));
            }
            Family::Lfm2 => push("shortconv.l_cache", u(cfg.conv_l)),
            _ => {}
        }
        g.rows.retain(|r| !drop.iter().any(|d| r.name.ends_with(d)));
        (meta, g.rows)
    }

    fn write_gguf(path: &std::path::Path, meta: &[(String, M)], rows: &[Row]) {
        let descs = rows
            .iter()
            .map(|r| {
                TensorDesc::new(
                    r.name.clone(),
                    &r.shape.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                    r.dtype,
                )
            })
            .collect();
        let f = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(f, meta, descs, |i, _| Ok(rows[i].bytes.clone())).unwrap();
    }

    /// The GGUF of the weights `src` (made for `cfg`), read back: the configuration and both the
    /// eager and the lazy model.
    fn via_gguf(
        t: &Tmp,
        tag: &str,
        cfg: &Hybrid2Config,
        src: &MapSource,
        f16: bool,
    ) -> (Hybrid2Config, Hybrid2Model, Hybrid2Model) {
        let (meta, rows) = gguf_of(cfg, &src.0, f16, &[]);
        let p = t.0.join(format!("{tag}.gguf"));
        write_gguf(&p, &meta, &rows);
        let f = GgufFile::open(&p).unwrap();
        let c = Hybrid2Config::from_gguf(&f.gguf).unwrap();
        let eager = Hybrid2Model::load(c.clone(), &f, LoadOptions::default()).unwrap();
        let a: Arc<dyn WeightFile> = Arc::new(GgufFile::open(&p).unwrap());
        let opts = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        let lazy = Hybrid2Model::load_shared(c.clone(), a, opts).unwrap();
        (c, eager, lazy)
    }

    /// Round the expert tensors through half precision (what an F16 GGUF stores).
    fn round_experts(src: &mut MapSource) {
        for (k, v) in src.0.iter_mut() {
            if k.contains("experts.")
                || k.contains("block_sparse_moe.input_linear")
                || k.contains("block_sparse_moe.output_linear")
            {
                v.iter_mut()
                    .for_each(|x| *x = crate::quant::testenc::r16(*x));
            }
        }
    }

    fn variants() -> Vec<(&'static str, String)> {
        vec![
            ("falcon", FALCON.into()),
            (
                "falcon-nonorm",
                with(
                    FALCON,
                    r#""mamba_rms_norm":true"#,
                    r#""mamba_rms_norm":false"#,
                ),
            ),
            ("granite", GRANITE.into()),
            (
                "granite-rope",
                with(
                    GRANITE,
                    r#""position_embedding_type":"nope""#,
                    r#""position_embedding_type":"rope""#,
                ),
            ),
            (
                "granite-groups",
                with(GRANITE, r#""mamba_n_groups":1"#, r#""mamba_n_groups":2"#),
            ),
            (
                "granite-dense",
                with(
                    GRANITE,
                    r#""num_local_experts":4"#,
                    r#""num_local_experts":0"#,
                ),
            ),
            ("nemotron", NEMO.into()),
            ("nemotron-latent", NEMOLAT.into()),
            ("lfm2", LFM2.into()),
            ("lfm2-moe", LFM2MOE.into()),
        ]
    }

    #[test]
    fn a_gguf_gives_the_logits_of_the_same_weights_as_safetensors_for_every_family() {
        let t = Tmp::new("eq");
        for (tag, json) in variants() {
            for head in [true, false] {
                let cfg = Hybrid2Config::from_hf_config(&json).unwrap();
                let src = synth(&cfg, 11, head);
                let want_m = Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap();
                let want = logits(&want_m, &TOKS);
                let (c, eager, lazy) = via_gguf(&t, &format!("{tag}{head}"), &cfg, &src, false);
                // what the file says is what the configuration said
                assert_eq!(c.names, Names::Gguf);
                assert_eq!(c.family, cfg.family, "{tag}");
                assert_eq!(c.layers, cfg.layers, "{tag}");
                assert_eq!(
                    (c.hidden, c.heads, c.kv_heads, c.head_dim, c.context),
                    (
                        cfg.hidden,
                        cfg.heads,
                        cfg.kv_heads,
                        cfg.head_dim,
                        cfg.context
                    ),
                    "{tag}"
                );
                assert_eq!(c.mamba_norm, cfg.mamba_norm, "{tag}");
                assert_eq!(c.rope_theta.is_some(), cfg.rope_theta.is_some(), "{tag}");
                assert_eq!(
                    c.moe_layers.iter().filter(|b| **b).count(),
                    cfg.moe_layers.iter().filter(|b| **b).count()
                );
                if let (Some(a), Some(b)) = (&c.mamba, &cfg.mamba) {
                    assert_eq!(
                        (
                            a.n_heads,
                            a.head_dim,
                            a.d_state,
                            a.n_groups,
                            a.d_conv,
                            a.conv_bias,
                            a.bias
                        ),
                        (
                            b.n_heads,
                            b.head_dim,
                            b.d_state,
                            b.n_groups,
                            b.d_conv,
                            b.conv_bias,
                            b.bias
                        ),
                        "{tag}"
                    );
                }
                if let (Some(a), Some(b)) = (&c.moe, &cfg.moe) {
                    assert_eq!(
                        (
                            a.experts, a.top_k, a.inter, a.shared, a.latent, a.gated, a.route
                        ),
                        (
                            b.experts, b.top_k, b.inter, b.shared, b.latent, b.gated, b.route
                        ),
                        "{tag}"
                    );
                }
                for (m, what) in [(&eager, "eager"), (&lazy, "lazy")] {
                    let got = logits(m, &TOKS);
                    assert!(got.iter().all(|v| v.is_finite()));
                    assert!(close(&got, &want, 3e-4), "{tag} head {head} {what}");
                    assert!(close(&got, &stepped(m, &TOKS), 2e-3), "{tag} {what}");
                }
                assert_eq!(lazy.lazy_experts(), cfg.moe.is_some(), "{tag}");
                assert!(!eager.lazy_experts());
            }
        }
    }

    #[test]
    fn gguf_experts_stay_half_precision_and_are_cut_out_of_the_stacked_tensors() {
        let t = Tmp::new("f16");
        for json in [GRANITE, NEMOLAT, LFM2MOE] {
            let cfg = Hybrid2Config::from_hf_config(json).unwrap();
            let mut src = synth(&cfg, 13, true);
            round_experts(&mut src);
            let want = logits(
                &Hybrid2Model::load(cfg.clone(), &src, LoadOptions::default()).unwrap(),
                &TOKS,
            );
            let (_, eager, lazy) = via_gguf(&t, "x", &cfg, &src, true);
            assert!(close(&logits(&eager, &TOKS), &want, 3e-4));
            assert!(close(&logits(&lazy, &TOKS), &want, 3e-4));
            // the lazily read expert is a quantised weight, not an f32 copy
            let m = lazy.moes().next().unwrap();
            let (bank, _) = m.lazy().unwrap();
            let ex = bank.get(m.experts - 1).unwrap();
            assert!(matches!(ex.up, Weight::Quant(_)));
            assert!(matches!(ex.down, Weight::Quant(_)));
            assert!(matches!(ex.gate, None | Some(Weight::Quant(_))));
            // with a cache and a device the answers do not move
            lazy.set_expert_cache(2);
            assert!(close(&logits(&lazy, &TOKS), &want, 3e-4));
            assert!(lazy.resident_experts().0 > 0);
        }
    }

    #[test]
    fn a_damaged_or_foreign_gguf_is_an_error_not_a_panic() {
        let t = Tmp::new("bad");
        for json in [FALCON, GRANITE, NEMO, LFM2MOE] {
            let cfg = Hybrid2Config::from_hf_config(json).unwrap();
            let src = synth(&cfg, 2, true);
            let (meta, rows) = gguf_of(&cfg, &src.0, false, &[]);
            for (k, victim) in rows.iter().enumerate() {
                // the optional tensors
                let optional = ["output.weight", "exp_probs_b.bias"];
                if optional.iter().any(|o| victim.name.ends_with(o)) {
                    continue;
                }
                let kept: Vec<Row> = rows
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != k)
                    .map(|(_, r)| Row {
                        name: r.name.clone(),
                        shape: r.shape.clone(),
                        dtype: r.dtype,
                        bytes: r.bytes.clone(),
                    })
                    .collect();
                let p = t.0.join("d.gguf");
                write_gguf(&p, &meta, &kept);
                let f = GgufFile::open(&p).unwrap();
                // either the configuration (a block that lost its kind) or the load refuses it
                let r = Hybrid2Config::from_gguf(&f.gguf)
                    .and_then(|c| Hybrid2Model::load(c, &f, LoadOptions::default()).map(|_| ()));
                assert!(r.is_err(), "{json}: without {}", victim.name);
                let a: Arc<dyn WeightFile> = Arc::new(GgufFile::open(&p).unwrap());
                let r = Hybrid2Config::from_gguf(&f.gguf).and_then(|c| {
                    Hybrid2Model::load_shared(c, a, LoadOptions::default()).map(|_| ())
                });
                assert!(r.is_err(), "{json}: lazily without {}", victim.name);
            }
        }
        // another architecture
        let cfg = Hybrid2Config::from_hf_config(LFM2).unwrap();
        let src = synth(&cfg, 2, true);
        let (mut meta, rows) = gguf_of(&cfg, &src.0, false, &[]);
        meta[0].1 = M::str("llama");
        let p = t.0.join("o.gguf");
        write_gguf(&p, &meta, &rows);
        let f = GgufFile::open(&p).unwrap();
        assert!(matches!(
            Hybrid2Config::from_gguf(&f.gguf),
            Err(FamilyError::Unsupported(_))
        ));
        assert!(Hybrid2Config::handles_gguf("lfm2moe") && !Hybrid2Config::handles_gguf("llama"));
        // a positive `ssm_a` (not `-exp(A_log)`) is refused
        let cfg = Hybrid2Config::from_hf_config(NEMO).unwrap();
        let src = synth(&cfg, 2, true);
        let (meta, mut rows) = gguf_of(&cfg, &src.0, false, &[]);
        let a = rows.iter_mut().find(|r| r.name.ends_with("ssm_a")).unwrap();
        a.bytes = f32b(&vec![0.5; a.bytes.len() / 4]);
        let p = t.0.join("a.gguf");
        write_gguf(&p, &meta, &rows);
        let f = GgufFile::open(&p).unwrap();
        let c = Hybrid2Config::from_gguf(&f.gguf).unwrap();
        assert!(matches!(
            Hybrid2Model::load(c, &f, LoadOptions::default()),
            Err(FamilyError::Load(_))
        ));
    }
}
