//! The mixture-of-experts families that need only a thin layer over the shared pieces: OLMoE,
//! Snowflake Arctic, GraniteMoE (and the shared-expert variant) and GLM-4.5 / GLM-4.5-Air, run
//! from a GGUF file or straight from a Hugging Face safetensors folder.
//!
//! One decoder ([`MiscModel`]) is parameterised by [`Flavor`] through [`MiscConfig`]:
//!
//! * **OLMoE** (`olmoe`): the query and key are RMS-normalised over the *whole* projection
//!   (`n_heads * head_dim` values, not per head) before the rotation, an optional `clip_qkv` clamp,
//!   a softmax router over 64 experts that keeps the top 8 and renormalises only when
//!   `norm_topk_prob` says so, no shared expert.
//! * **Snowflake Arctic** (`arctic`): every layer adds a dense residual MLP and a 128-expert top-2
//!   MoE *in parallel* to the attention output (`x + mlp(norm1 x) + moe(norm2 x)`); the two
//!   branches have their own norms.
//! * **GraniteMoE** (`granitemoe`, `granitemoeshared`): softmax top-k routing with renormalised
//!   weights, optional shared MLP, and the Granite multipliers (embedding, attention score,
//!   residual branches, logits divisor). The Hugging Face checkpoint keeps the experts fused
//!   (`input_linear` `[E, 2*ff, h]` with gate first, `output_linear` `[E, h, ff]`); the file is read
//!   range by range, one expert at a time.
//! * **GLM-4.5** (`glm4moe` / `glm4_moe`): partial rotary embedding on the first `rot` values of a
//!   head, optional per-head q/k norm *before* the rotation, q/k/v biases, `first_k_dense_replace`
//!   dense lead layers, sigmoid routing with an `e_score_correction_bias` that only steers the
//!   choice, optional group-limited selection, `routed_scaling_factor`, and one always-on shared
//!   expert. The trailing next-token-prediction (MTP / "nextn") blocks are not run; their small
//!   tensors are read and exposed through [`MiscModel::nextn`], unused. GLM-4.5V checkpoints (text
//!   tower under `model.language_model.`) load too ([`Names::HfVl`]).
//!
//! The routing function is [`crate::deepseek::route`]; experts are read with
//! [`crate::gptoss::slice_weight`] (stacked or fused tensors) or one tensor per expert (Hugging Face
//! `experts.N.*`), kept in the per-layer [`LruCache`] with device copies when an accelerator is
//! attached, and multiplied with [`mv_res`]. Every big matrix goes through [`Accel`] with a CPU
//! fall-back; the model owns its state and cache.
//!
//! GGUF q/k row order: llama.cpp's converters permute the q/k rows of Arctic and GraniteMoE for
//! interleaved ("normal", `LLAMA_ROPE_TYPE_NORM`) rotary pairs, while OLMoE and GLM-4.5 stay in the
//! NeoX order (`LLAMA_ROPE_TYPE_NEOX`) and every Hugging Face folder rotates the two halves of the
//! rotated span. [`MiscConfig::from_gguf`] decides `interleaved` in this order: the environment
//! variable `CORBUL_ROPE_INTERLEAVED=0|1`; then the optional boolean `{arch}.rope.interleaved`
//! (not a llama.cpp key: an extension for files written by this project's tools or by converters
//! that leave the rows unpermuted); then llama.cpp's per-architecture convention
//! ([`rope_interleaved_default`]).
//!
//! Rope scaling (`linear`, `dynamic`, `yarn`, `llama3`, `longrope`, `rope_freqs.weight`) comes from
//! [`crate::ropescale`]. Arctic's `moe_layer_frequency > 1` (experts on every k-th layer, a plain
//! dense MLP elsewhere) is honoured; in a GGUF a layer without a router tensor is dense.
//!
//! Written from the published architectures. Checked on small synthetic models (GGUF and
//! safetensors written from the same weights give the same logits); **not** compared with a real
//! OLMoE, Arctic, Granite or GLM file, and not run on a GPU.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::backend::Backend;
use crate::deepseek::{Gate, Gating, route};
use crate::gguf::{Gguf, Value};
use crate::gptoss::slice_weight;
use crate::hunyuan::{rms, rope_pairs};
use crate::loader::{LoadOptions, SafeTensors, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight, rope_apply};
use crate::ropescale::{RopeSpec, RopeTable};
use serde_json::Value as J;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug)]
pub enum MiscError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for MiscError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MiscError::Config(s) | MiscError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for MiscError {}
fn load_err(e: impl std::fmt::Display) -> MiscError {
    MiscError::Load(e.to_string())
}
fn cfg_err<T>(s: impl Into<String>) -> Result<T, MiscError> {
    Err(MiscError::Config(s.into()))
}

/// Which family a [`MiscModel`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    Olmoe,
    Arctic,
    GraniteMoe,
    Glm4Moe,
}
impl Flavor {
    /// The family of a GGUF architecture name or a Hugging Face `model_type`.
    pub fn from_arch(arch: &str) -> Option<Flavor> {
        match arch {
            "olmoe" => Some(Flavor::Olmoe),
            "arctic" => Some(Flavor::Arctic),
            "granitemoe" | "granitemoeshared" | "granite_moe" | "granite_moe_shared" => {
                Some(Flavor::GraniteMoe)
            }
            "glm4moe" | "glm4_moe" | "glm4_moe_text" | "glm4v_moe" | "glm4v_moe_text" => {
                Some(Flavor::Glm4Moe)
            }
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Flavor::Olmoe => "OLMoE",
            Flavor::Arctic => "Arctic",
            Flavor::GraniteMoe => "GraniteMoE",
            Flavor::Glm4Moe => "GLM-4.5",
        }
    }
}

/// GGUF architecture names (and Hugging Face `model_type`s) this module runs.
pub fn handles(arch: &str) -> bool {
    Flavor::from_arch(arch).is_some()
}
/// Hugging Face `model_type`s [`MiscConfig::from_hf_config`] accepts (the same set as [`handles`]).
pub fn handles_hf(model_type: &str) -> bool {
    handles(model_type)
}

/// How the query and key are normalised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkNorm {
    None,
    /// one RMSNorm per head, weight of `head_dim` values (GLM-4.5)
    PerHead,
    /// one RMSNorm over the whole projection, weight of `heads * head_dim` values (OLMoE)
    Whole,
}

/// Which tensor names the weight source serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Names {
    Gguf,
    Hf,
    /// Hugging Face with the text tower under `model.language_model.` (GLM-4.5V)
    HfVl,
}
impl Names {
    pub fn is_hf(self) -> bool {
        self != Names::Gguf
    }
}

/// llama.cpp's rotary convention per architecture: are the q/k rows of its GGUF permuted for
/// adjacent-pair ("normal") rotation? True for Arctic and GraniteMoE, false for OLMoE and GLM-4.5.
pub fn rope_interleaved_default(flavor: Flavor) -> bool {
    matches!(flavor, Flavor::Arctic | Flavor::GraniteMoe)
}

/// Parse `CORBUL_ROPE_INTERLEAVED`: `Some(true)` for `1`, `Some(false)` for `0`, `None` for unset,
/// empty or `auto`.
pub fn parse_interleaved_override(v: Option<&str>) -> Result<Option<bool>, MiscError> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => Ok(None),
        Some("1" | "true" | "yes" | "on" | "pairs" | "norm") => Ok(Some(true)),
        Some("0" | "false" | "no" | "off" | "halves" | "neox") => Ok(Some(false)),
        Some(o) => cfg_err(format!("CORBUL_ROPE_INTERLEAVED={o}: expected 0 or 1")),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MiscConfig {
    pub flavor: Flavor,
    pub names: Names,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// leading values of a head that are rotated (partial rotary); even, `<= head_dim`
    pub rot: usize,
    /// rope scaling (plain RoPE when there is none)
    pub rope: RopeSpec,
    pub context: usize,
    pub eps: f32,
    pub theta: f64,
    /// rotate adjacent pairs (`2i`, `2i + 1`) instead of the two halves of the rotated span
    pub interleaved: bool,
    pub qk_norm: QkNorm,
    /// clamp q, k and v to `[-clamp, clamp]` after the norm (OLMoE `clip_qkv`); 0 = off
    pub clamp: f32,
    pub experts: usize,
    /// width of one routed expert when the file does not say (the tensor table wins)
    pub ff_exp: usize,
    /// routing: gating function, renormalisation, scale, groups, experts used
    pub gate: Gate,
    /// the first `dense_lead` layers have a dense MLP instead of experts (GLM-4.5)
    pub dense_lead: usize,
    /// Arctic: experts on every `moe_every`-th layer (`(i + 1) % moe_every == 0`), a plain dense MLP
    /// on the others; 1 = every layer
    pub moe_every: usize,
    /// GLM-4.5: trailing next-token-prediction blocks the file carries (not part of `layers`)
    pub nextn: usize,
    /// Granite: multiplier on the embeddings; 1 = none
    pub embed_scale: f32,
    /// Granite: attention score multiplier replacing `1/sqrt(head_dim)`; 0 = the usual one
    pub attn_scale: f32,
    /// Granite: multiplier on what attention and the feed-forward add to the stream; 1 = none
    pub residual_scale: f32,
    /// Granite: the logits are divided by this; 1 = none
    pub logit_scale: f32,
}

impl MiscConfig {
    fn check(self) -> Result<MiscConfig, MiscError> {
        let c = &self;
        if c.layers == 0 || c.layers > 512 || c.hidden == 0 || c.hidden > 1 << 16 {
            return cfg_err("implausible model size");
        }
        if c.heads == 0 || c.heads > 1 << 10 || c.experts == 0 || c.experts > 4096 {
            return cfg_err("implausible head or expert count");
        }
        if c.kv_heads == 0 || !c.heads.is_multiple_of(c.kv_heads) {
            return cfg_err(format!(
                "{} heads do not fit {} key/value heads",
                c.heads, c.kv_heads
            ));
        }
        if c.head_dim == 0 || c.rot == 0 || c.rot > c.head_dim || !c.rot.is_multiple_of(2) {
            return cfg_err(format!(
                "head size {} with {} rotated values does not fit",
                c.head_dim, c.rot
            ));
        }
        if c.gate.used == 0 || c.gate.used > c.experts {
            return cfg_err("the number of experts used is zero or exceeds the experts");
        }
        if c.moe_every == 0 {
            return cfg_err("moe_layer_frequency must be at least 1");
        }
        c.rope.fits(c.rot / 2).map_err(MiscError::Config)?;
        if c.dense_lead > c.layers {
            return cfg_err("more dense lead layers than layers");
        }
        for (v, n) in [
            (c.embed_scale, "embedding"),
            (c.residual_scale, "residual"),
            (c.logit_scale, "logit"),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return cfg_err(format!("the {n} multiplier must be positive"));
            }
        }
        if !c.attn_scale.is_finite() || c.attn_scale < 0.0 {
            return cfg_err("the attention multiplier must not be negative");
        }
        Ok(self)
    }

    /// Experts used per token.
    pub fn used(&self) -> usize {
        self.gate.used
    }

    /// Configuration of an `olmoe`, `arctic`, `granitemoe`, `granitemoeshared` or `glm4moe` GGUF.
    pub fn from_gguf(g: &Gguf) -> Result<MiscConfig, MiscError> {
        let env = std::env::var("CORBUL_ROPE_INTERLEAVED").ok();
        MiscConfig::from_gguf_with(g, env.as_deref())
    }

    /// [`MiscConfig::from_gguf`] with the value of `CORBUL_ROPE_INTERLEAVED` given explicitly.
    pub fn from_gguf_with(
        g: &Gguf,
        interleaved_env: Option<&str>,
    ) -> Result<MiscConfig, MiscError> {
        let arch = g
            .architecture()
            .ok_or_else(|| MiscError::Config("general.architecture is missing".into()))?;
        let flavor = Flavor::from_arch(arch)
            .ok_or_else(|| MiscError::Config(format!("`{arch}` is not handled here")))?;
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| MiscError::Config(format!("{arch}.{k} is missing")))
        };
        let mut layers = need("block_count")? as usize;
        let mut nextn = 0;
        if flavor == Flavor::Glm4Moe {
            // the next-token-prediction blocks at the end are not part of the decoder
            nextn = (g.get_u64("nextn_predict_layers").unwrap_or(0) as usize).min(layers);
            layers -= nextn;
        }
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let experts = need("expert_count")? as usize;
        let used = need("expert_used_count")? as usize;
        let kv_heads = g
            .get_u64("attention.head_count_kv")
            .filter(|v| *v > 0)
            .map_or(heads, |v| v as usize);
        let head_dim = g
            .get_u64("attention.key_length")
            .filter(|v| *v > 0)
            .map_or(hidden / heads, |v| v as usize);
        let rot = g
            .get_u64("rope.dimension_count")
            .filter(|v| *v > 0)
            .map_or(head_dim, |v| v as usize);
        let context = g.get_u64("context_length").unwrap_or(4096) as usize;
        let rope = RopeSpec::from_gguf(g, arch, context).map_err(MiscError::Config)?;
        let interleaved = match parse_interleaved_override(interleaved_env)? {
            Some(v) => v,
            None => match g.meta.get(&format!("{arch}.rope.interleaved")) {
                Some(Value::Bool(b)) => *b,
                _ => rope_interleaved_default(flavor),
            },
        };
        let flag = |k: &str| match g.meta.get(&format!("{arch}.{k}")) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        };
        let gating = match (g.get_u64("expert_gating_func"), flavor) {
            (Some(2), _) | (None, Flavor::Glm4Moe) => Gating::Sigmoid,
            _ => Gating::Softmax,
        };
        let (groups, groups_used) = match (
            g.get_u64("expert_group_count"),
            g.get_u64("expert_group_used_count"),
        ) {
            (Some(n), Some(k)) if n > 1 && k > 0 => (n as usize, k as usize),
            _ => (0, 0),
        };
        let pos = |k: &str, d: f64| {
            g.get_f64(k)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(d) as f32
        };
        let granite = flavor == Flavor::GraniteMoe;
        let qk_norm = match flavor {
            Flavor::Olmoe => QkNorm::Whole,
            Flavor::Glm4Moe
                if g.tensors
                    .iter()
                    .any(|t| t.name.ends_with("attn_q_norm.weight")) =>
            {
                QkNorm::PerHead
            }
            _ => QkNorm::None,
        };
        MiscConfig {
            flavor,
            names: Names::Gguf,
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            rot,
            rope,
            context,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5) as f32,
            theta: g.get_f64("rope.freq_base").unwrap_or(10_000.0),
            interleaved,
            qk_norm,
            clamp: if flavor == Flavor::Olmoe {
                pos("attention.clamp_kqv", 0.0)
            } else {
                0.0
            },
            experts,
            ff_exp: g
                .get_u64("expert_feed_forward_length")
                .or_else(|| g.get_u64("feed_forward_length"))
                .map_or(0, |v| v as usize),
            gate: Gate {
                gating,
                norm: flag("expert_weights_norm").unwrap_or(flavor != Flavor::Olmoe),
                scale: pos("expert_weights_scale", 1.0),
                used,
                groups,
                groups_used,
            },
            dense_lead: if flavor == Flavor::Glm4Moe {
                g.get_u64("leading_dense_block_count").unwrap_or(0) as usize
            } else {
                0
            },
            // llama.cpp's Arctic has experts in every layer; a layer without a router is dense
            moe_every: 1,
            nextn,
            embed_scale: if granite {
                pos("embedding_scale", 1.0)
            } else {
                1.0
            },
            attn_scale: if granite {
                pos("attention.scale", 0.0)
            } else {
                0.0
            },
            residual_scale: if granite {
                pos("residual_scale", 1.0)
            } else {
                1.0
            },
            logit_scale: if granite {
                pos("logit_scale", 1.0)
            } else {
                1.0
            },
        }
        .check()
    }

    /// Configuration from the `config.json` of a Hugging Face folder (`olmoe`, `arctic`,
    /// `granitemoe`, `granitemoeshared`, `glm4_moe`); the weights are then read under their
    /// Hugging Face names.
    pub fn from_hf_config(json: &str) -> Result<MiscConfig, MiscError> {
        let top: J = serde_json::from_str(json)
            .map_err(|e| MiscError::Config(format!("config.json: {e}")))?;
        if !top.is_object() {
            return cfg_err("config.json is not a JSON object");
        }
        let mt = top
            .get("model_type")
            .and_then(J::as_str)
            .ok_or_else(|| MiscError::Config("config.json has no model_type".into()))?;
        let flavor = Flavor::from_arch(mt)
            .ok_or_else(|| MiscError::Config(format!("model_type `{mt}` is not handled here")))?;
        let c = top
            .get("text_config")
            .filter(|t| t.is_object())
            .unwrap_or(&top);
        let u = |k: &str| c.get(k).and_then(J::as_u64).filter(|v| *v > 0);
        let f = |k: &str| c.get(k).and_then(J::as_f64);
        let need =
            |k: &str| u(k).ok_or_else(|| MiscError::Config(format!("config.json has no `{k}`")));
        let hidden = need("hidden_size")? as usize;
        let heads = need("num_attention_heads")? as usize;
        let head_dim = u("head_dim").map_or(hidden / heads, |v| v as usize);
        let (experts_key, ff_key) = match flavor {
            Flavor::Olmoe => ("num_experts", "intermediate_size"),
            Flavor::Arctic | Flavor::GraniteMoe => ("num_local_experts", "intermediate_size"),
            Flavor::Glm4Moe => ("n_routed_experts", "moe_intermediate_size"),
        };
        let rope_obj = c.get("rope_parameters").filter(|v| v.is_object());
        let context = u("max_position_embeddings").unwrap_or(4096) as usize;
        let rope = RopeSpec::from_hf(c, &top, context).map_err(MiscError::Config)?;
        let theta = f("rope_theta")
            .or_else(|| {
                rope_obj
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(J::as_f64)
            })
            .unwrap_or(10_000.0);
        let b = |k: &str, d: bool| c.get(k).and_then(J::as_bool).unwrap_or(d);
        let one = |k: &str| f(k).filter(|v| *v > 0.0).unwrap_or(1.0) as f32;
        let granite = flavor == Flavor::GraniteMoe;
        let glm = flavor == Flavor::Glm4Moe;
        let rot = if glm {
            let r = (head_dim as f64 * f("partial_rotary_factor").unwrap_or(0.5)) as usize;
            r - r % 2
        } else {
            head_dim
        };
        MiscConfig {
            flavor,
            names: if mt.starts_with("glm4v") {
                Names::HfVl
            } else {
                Names::Hf
            },
            layers: need("num_hidden_layers")? as usize,
            hidden,
            heads,
            kv_heads: u("num_key_value_heads").map_or(heads, |v| v as usize),
            head_dim,
            rot,
            rope,
            context,
            eps: f("rms_norm_eps").unwrap_or(1e-5) as f32,
            theta,
            interleaved: false,
            qk_norm: match flavor {
                Flavor::Olmoe => QkNorm::Whole,
                Flavor::Glm4Moe if b("use_qk_norm", false) => QkNorm::PerHead,
                _ => QkNorm::None,
            },
            clamp: if flavor == Flavor::Olmoe {
                f("clip_qkv").filter(|v| *v > 0.0).unwrap_or(0.0) as f32
            } else {
                0.0
            },
            experts: need(experts_key)? as usize,
            ff_exp: u(ff_key).map_or(0, |v| v as usize),
            gate: Gate {
                gating: if glm {
                    Gating::Sigmoid
                } else {
                    Gating::Softmax
                },
                norm: match flavor {
                    Flavor::Olmoe => b("norm_topk_prob", false),
                    Flavor::Glm4Moe => b("norm_topk_prob", true),
                    _ => true,
                },
                scale: if glm {
                    one("routed_scaling_factor")
                } else {
                    1.0
                },
                used: need("num_experts_per_tok")? as usize,
                groups: if glm {
                    u("n_group").map_or(0, |v| v as usize)
                } else {
                    0
                },
                groups_used: if glm {
                    u("topk_group").map_or(0, |v| v as usize)
                } else {
                    0
                },
            },
            dense_lead: if glm {
                c.get("first_k_dense_replace")
                    .and_then(J::as_u64)
                    .unwrap_or(0) as usize
            } else {
                0
            },
            moe_every: if flavor == Flavor::Arctic {
                c.get("moe_layer_frequency")
                    .and_then(J::as_u64)
                    .unwrap_or(1) as usize
            } else {
                1
            },
            nextn: if glm {
                c.get("num_nextn_predict_layers")
                    .and_then(J::as_u64)
                    .unwrap_or(0) as usize
            } else {
                0
            },
            embed_scale: if granite {
                one("embedding_multiplier")
            } else {
                1.0
            },
            // the Hugging Face default of `attention_multiplier` is 1.0
            attn_scale: if granite {
                one("attention_multiplier")
            } else {
                0.0
            },
            residual_scale: if granite {
                one("residual_multiplier")
            } else {
                1.0
            },
            logit_scale: if granite { one("logits_scaling") } else { 1.0 },
        }
        .check()
    }

    /// Does layer `i` hold routed experts (by configuration; a GGUF Arctic layer without a router
    /// tensor is also dense, see [`MiscModel::load`])?
    pub fn layer_has_experts(&self, i: usize) -> bool {
        i >= self.dense_lead && (i + 1).is_multiple_of(self.moe_every.max(1))
    }

    /// The directory of the Hugging Face tensors of layers, e.g. `model.layers.` or
    /// `model.language_model.layers.`.
    fn hf_root(&self) -> &'static str {
        if self.names == Names::HfVl {
            "model.language_model."
        } else {
            "model."
        }
    }
}

// ------------------------------------------------------------------------------ tensor names

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    AttnNorm,
    Q,
    K,
    V,
    O,
    Qb,
    Kb,
    Vb,
    Ob,
    QNorm,
    KNorm,
    /// the norm in front of the dense MLP, or of the experts when the layer has no dense MLP
    FfnNorm,
    /// second spelling of the same norm in GGUF files of GLM-4.5
    FfnNormAlt,
    /// Arctic: the norm in front of the experts
    MoeNorm,
    /// the norm in front of a plain dense MLP (Arctic layers without experts)
    DenseNorm,
    Router,
    Corr,
    /// sigmoid gate of the shared expert, when the checkpoint has one
    SharedGate,
}

fn gguf_role(r: Role) -> &'static str {
    match r {
        Role::AttnNorm => "attn_norm.weight",
        Role::Q => "attn_q.weight",
        Role::K => "attn_k.weight",
        Role::V => "attn_v.weight",
        Role::O => "attn_output.weight",
        Role::Qb => "attn_q.bias",
        Role::Kb => "attn_k.bias",
        Role::Vb => "attn_v.bias",
        Role::Ob => "attn_output.bias",
        Role::QNorm => "attn_q_norm.weight",
        Role::KNorm => "attn_k_norm.weight",
        Role::FfnNorm => "ffn_norm.weight",
        Role::FfnNormAlt => "post_attention_norm.weight",
        Role::MoeNorm => "ffn_norm_exps.weight",
        Role::DenseNorm => "ffn_norm.weight",
        Role::Router => "ffn_gate_inp.weight",
        Role::Corr => "exp_probs_b.bias",
        Role::SharedGate => "ffn_gate_inp_shexp.weight",
    }
}

/// `model.layers.{i}` (or `model.language_model.layers.{i}`) of a Hugging Face folder.
fn hf_layer(c: &MiscConfig, i: usize) -> String {
    format!("{}layers.{i}", c.hf_root())
}

fn tname(c: &MiscConfig, i: usize, r: Role) -> String {
    if c.names == Names::Gguf {
        return format!("blk.{i}.{}", gguf_role(r));
    }
    let p = hf_layer(c, i);
    let s = match r {
        Role::AttnNorm => "input_layernorm.weight",
        Role::Q => "self_attn.q_proj.weight",
        Role::K => "self_attn.k_proj.weight",
        Role::V => "self_attn.v_proj.weight",
        Role::O => "self_attn.o_proj.weight",
        Role::Qb => "self_attn.q_proj.bias",
        Role::Kb => "self_attn.k_proj.bias",
        Role::Vb => "self_attn.v_proj.bias",
        Role::Ob => "self_attn.o_proj.bias",
        Role::QNorm => "self_attn.q_norm.weight",
        Role::KNorm => "self_attn.k_norm.weight",
        Role::FfnNorm | Role::FfnNormAlt => match c.flavor {
            Flavor::Arctic => "residual_layernorm.weight",
            _ => "post_attention_layernorm.weight",
        },
        Role::MoeNorm | Role::DenseNorm => "post_attention_layernorm.weight",
        Role::SharedGate => "mlp.shared_expert_gate.weight",
        Role::Router => match c.flavor {
            Flavor::Arctic => "block_sparse_moe.gate.weight",
            Flavor::GraniteMoe => "block_sparse_moe.router.layer.weight",
            _ => "mlp.gate.weight",
        },
        Role::Corr => "mlp.gate.e_score_correction_bias",
    };
    format!("{p}.{s}")
}

/// Where the weights of one gated MLP are.
enum MlpSrc {
    /// gate, up, down
    Three([String; 3]),
    /// gate then up stacked in one `[2 * ff, h]` tensor, and down
    Fused { gate_up: String, down: String },
}

/// The dense MLP of layer `i` (GLM-4.5 lead layers, Arctic's residual MLP), when the family has one.
fn dense_src(c: &MiscConfig, i: usize) -> Option<MlpSrc> {
    let t = |a: &str, b: &str, d: &str| {
        MlpSrc::Three([a, b, d].map(|s| format!("{}{s}", dense_prefix(c, i))))
    };
    match (c.flavor, c.names.is_hf()) {
        (Flavor::Glm4Moe | Flavor::Arctic, false) => {
            Some(t("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"))
        }
        (Flavor::Glm4Moe, true) => {
            Some(t("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
        }
        (Flavor::Arctic, true) => Some(t("w1.weight", "w3.weight", "w2.weight")),
        _ => None,
    }
}
fn dense_prefix(c: &MiscConfig, i: usize) -> String {
    match (c.flavor, c.names.is_hf()) {
        (_, false) => format!("blk.{i}."),
        (Flavor::Arctic, true) => format!("{}.residual_mlp.", hf_layer(c, i)),
        _ => format!("{}.mlp.", hf_layer(c, i)),
    }
}
/// Arctic: the MLP of a layer without experts (`mlp.w1` ..., not the parallel `residual_mlp`).
fn arctic_dense_only_src(c: &MiscConfig, i: usize) -> MlpSrc {
    if c.names.is_hf() {
        let p = format!("{}.mlp.", hf_layer(c, i));
        MlpSrc::Three(["w1.weight", "w3.weight", "w2.weight"].map(|s| format!("{p}{s}")))
    } else {
        MlpSrc::Three(
            ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].map(|s| format!("blk.{i}.{s}")),
        )
    }
}

/// The shared expert of layer `i`, when the family has one.
fn shared_src(c: &MiscConfig, i: usize) -> Option<MlpSrc> {
    let t =
        |p: String, a: &str, b: &str, d: &str| MlpSrc::Three([a, b, d].map(|s| format!("{p}{s}")));
    match (c.flavor, c.names.is_hf()) {
        (Flavor::Glm4Moe | Flavor::GraniteMoe, false) => Some(t(
            format!("blk.{i}."),
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        )),
        (Flavor::Glm4Moe, true) => Some(t(
            format!("{}.mlp.shared_experts.", hf_layer(c, i)),
            "gate_proj.weight",
            "up_proj.weight",
            "down_proj.weight",
        )),
        (Flavor::GraniteMoe, true) => Some(MlpSrc::Fused {
            gate_up: format!("{}.shared_mlp.input_linear.weight", hf_layer(c, i)),
            down: format!("{}.shared_mlp.output_linear.weight", hf_layer(c, i)),
        }),
        _ => None,
    }
}

/// How the routed experts of layer `i` are stored.
enum Layout {
    /// `[E, ff, h]`, `[E, ff, h]`, `[E, h, ff]` stacked tensors (GGUF)
    Stacked {
        gate: String,
        up: String,
        down: String,
    },
    /// `[E, 2 * ff, h]` (gate rows first, then up) and `[E, h, ff]` (GraniteMoE safetensors)
    Fused { gate_up: String, down: String },
    /// `{prefix}.{e}.{gate}.weight`, ... (Hugging Face)
    PerExpert {
        prefix: String,
        names: [&'static str; 3],
    },
}
fn layout(c: &MiscConfig, i: usize) -> Layout {
    let l = hf_layer(c, i);
    match (c.names, c.flavor) {
        (Names::Gguf, _) => Layout::Stacked {
            gate: format!("blk.{i}.ffn_gate_exps.weight"),
            up: format!("blk.{i}.ffn_up_exps.weight"),
            down: format!("blk.{i}.ffn_down_exps.weight"),
        },
        (_, Flavor::GraniteMoe) => Layout::Fused {
            gate_up: format!("{l}.block_sparse_moe.input_linear.weight"),
            down: format!("{l}.block_sparse_moe.output_linear.weight"),
        },
        (_, Flavor::Arctic) => Layout::PerExpert {
            prefix: format!("{l}.block_sparse_moe.experts"),
            names: ["w1", "w3", "w2"],
        },
        (_, _) => Layout::PerExpert {
            prefix: format!("{l}.mlp.experts"),
            names: ["gate_proj", "up_proj", "down_proj"],
        },
    }
}

// ---------------------------------------------------------------------------------- weights

/// One gated feed-forward (`down(silu(gate x) * up x)`): a dense layer or a shared expert.
struct Mlp {
    gate: Weight,
    up: Weight,
    down: Weight,
    ff: usize,
}

struct Bank {
    src: Arc<dyn WeightFile>,
    layout: Layout,
    hidden: usize,
    ff: usize,
    opts: LoadOptions,
}
struct Expert {
    gate: Weight,
    up: Weight,
    down: Weight,
    /// device copies of gate, up, down (dropped, and freed on the device, with the expert)
    dev: [Option<Resident>; 3],
}
impl Bank {
    fn get(&self, e: usize) -> Result<Expert, MiscError> {
        let (h, ff) = (self.hidden, self.ff);
        let mmap = self.opts.mmap;
        let slice = |n: &str, start, rows, cols| {
            slice_weight(&self.src, n, start, rows, cols, mmap).map_err(MiscError::Load)
        };
        let whole = |prefix: &str, k: &str, rows: usize, cols: usize| {
            let n = format!("{prefix}.{e}.{k}.weight");
            let s: &dyn TensorSource = self.src.as_ref();
            let w = load_weight(s, &n, self.opts).map_err(load_err)?;
            if w.len() != rows * cols {
                return Err(MiscError::Load(format!(
                    "{n}: {} values, expected {rows} x {cols}",
                    w.len()
                )));
            }
            Ok(w)
        };
        let (gate, up, down) = match &self.layout {
            Layout::Stacked { gate, up, down } => (
                slice(gate, e * ff * h, ff, h)?,
                slice(up, e * ff * h, ff, h)?,
                slice(down, e * h * ff, h, ff)?,
            ),
            Layout::Fused { gate_up, down } => (
                slice(gate_up, e * 2 * ff * h, ff, h)?,
                slice(gate_up, e * 2 * ff * h + ff * h, ff, h)?,
                slice(down, e * h * ff, h, ff)?,
            ),
            Layout::PerExpert { prefix, names } => (
                whole(prefix, names[0], ff, h)?,
                whole(prefix, names[1], ff, h)?,
                whole(prefix, names[2], h, ff)?,
            ),
        };
        Ok(Expert {
            gate,
            up,
            down,
            dev: [None, None, None],
        })
    }
}

struct Moe {
    router: Vec<f32>,
    /// `e_score_correction_bias`: added to the scores that choose the experts, never to the weights
    corr: Option<Vec<f32>>,
    bank: Bank,
    shared: Option<Mlp>,
    /// sigmoid gate on the shared expert (`h` values), for the checkpoints that have one; GLM-4.5,
    /// Granite and OLMoE have none, the shared expert is then always on at weight 1
    shared_gate: Option<Vec<f32>>,
    /// experts kept between tokens while a device holds them (capacity 0 = read per token)
    cache: LruCache<Expert>,
}
#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense(Mlp),
    Moe(Moe),
    /// Arctic: `dense(norm1 x) + moe(norm2 x)` added to the stream together
    Parallel {
        dense: Mlp,
        moe: Moe,
        moe_norm: Vec<f32>,
    },
}
impl Ffn {
    fn moe(&self) -> Option<&Moe> {
        match self {
            Ffn::Dense(_) => None,
            Ffn::Moe(m) | Ffn::Parallel { moe: m, .. } => Some(m),
        }
    }
    fn mlps(&self) -> Vec<&Mlp> {
        match self {
            Ffn::Dense(m) => vec![m],
            Ffn::Moe(m) => m.shared.iter().collect(),
            Ffn::Parallel { dense, moe, .. } => {
                std::iter::once(dense).chain(moe.shared.iter()).collect()
            }
        }
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    bo: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

pub struct MiscModel {
    cfg: MiscConfig,
    embed: Weight,
    head: Option<Weight>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    vocab: usize,
    rope: RopeTable,
    nextn: Vec<NextN>,
    accel: Option<Accel>,
}

/// The tensors of one trailing next-token-prediction (MTP) block of GLM-4.5, read and kept but
/// never run (speculative drafting from them is not implemented). The block's own decoder layer is
/// not loaded.
pub struct NextN {
    /// index of the block in the file (`>=` the decoder's layer count)
    pub layer: usize,
    /// `[hidden, 2 * hidden]`: mixes the embedding and the hidden state
    pub eh_proj: Weight,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub shared_head_norm: Option<Vec<f32>>,
    /// `[vocab, hidden]`
    pub shared_head: Option<Weight>,
    /// `[vocab, hidden]`
    pub embed: Option<Weight>,
}

#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
pub struct MiscState {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl MiscState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, MiscError> {
    let v = src
        .read(name)
        .map_err(|_| MiscError::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(MiscError::Load(format!(
            "{name}: {} values, expected {n}",
            v.len()
        )));
    }
    Ok(v)
}
fn opt1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Option<Vec<f32>>, MiscError> {
    if src.has(name) {
        vec1(src, name, n).map(Some)
    } else {
        Ok(None)
    }
}
fn mat(
    src: &dyn TensorSource,
    name: &str,
    rows: Option<usize>,
    cols: usize,
    o: LoadOptions,
) -> Result<(Weight, usize), MiscError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(MiscError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(MiscError::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}

/// Element counts of every tensor the source lists (empty when it lists none).
type Elems = HashMap<String, u64>;

fn load_mlp(
    src: &Arc<dyn WeightFile>,
    m: &MlpSrc,
    elems: &Elems,
    h: usize,
    o: LoadOptions,
) -> Result<Mlp, MiscError> {
    let s: &dyn TensorSource = src.as_ref();
    match m {
        MlpSrc::Three(n) => {
            let (gate, ff) = mat(s, &n[0], None, h, o)?;
            let up = mat(s, &n[1], Some(ff), h, o)?.0;
            let down = mat(s, &n[2], Some(h), ff, o)?.0;
            Ok(Mlp { gate, up, down, ff })
        }
        MlpSrc::Fused { gate_up, down } => {
            let total = elems
                .get(gate_up)
                .copied()
                .ok_or_else(|| MiscError::Load(format!("{gate_up} is missing")))?
                as usize;
            if total == 0 || !total.is_multiple_of(2 * h) {
                return Err(MiscError::Load(format!(
                    "{gate_up}: {total} values do not split into gate and up rows of {h}"
                )));
            }
            let ff = total / (2 * h);
            let sl =
                |start| slice_weight(src, gate_up, start, ff, h, o.mmap).map_err(MiscError::Load);
            let (gate, up) = (sl(0)?, sl(ff * h)?);
            let down = mat(s, down, Some(h), ff, o)?.0;
            Ok(Mlp { gate, up, down, ff })
        }
    }
}

fn load_moe(
    c: &MiscConfig,
    src: &Arc<dyn WeightFile>,
    elems: &Elems,
    i: usize,
    o: LoadOptions,
) -> Result<Moe, MiscError> {
    let s: &dyn TensorSource = src.as_ref();
    let (h, e) = (c.hidden, c.experts);
    let router = tname(c, i, Role::Router);
    if !s.has(&router) {
        return Err(MiscError::Load(format!(
            "layer {i} should hold experts but has no {router}"
        )));
    }
    let lay = layout(c, i);
    let (probe, per) = match &lay {
        Layout::Stacked { gate, .. } => (gate.clone(), e),
        Layout::Fused { gate_up, .. } => (gate_up.clone(), 2 * e),
        Layout::PerExpert { prefix, names } => (format!("{prefix}.0.{}.weight", names[0]), 1),
    };
    let ff = match elems.get(&probe) {
        Some(&n) => {
            let d = (per * h) as u64;
            if n == 0 || n % d != 0 {
                return Err(MiscError::Load(format!(
                    "{probe}: {n} values do not fit {e} experts of width {h}"
                )));
            }
            (n / d) as usize
        }
        None => c.ff_exp,
    };
    if ff == 0 {
        return Err(MiscError::Config("expert width is unknown".into()));
    }
    let missing = match &lay {
        Layout::Stacked { gate, up, down } => {
            [gate, up, down].into_iter().find(|n| !s.has(n)).cloned()
        }
        Layout::Fused { gate_up, down } => [gate_up, down].into_iter().find(|n| !s.has(n)).cloned(),
        Layout::PerExpert { prefix, names } => (0..e)
            .step_by((e - 1).max(1))
            .flat_map(|x| names.map(|k| format!("{prefix}.{x}.{k}.weight")))
            .find(|n| !s.has(n)),
    };
    if let Some(n) = missing {
        return Err(MiscError::Load(format!("the model has no tensor `{n}`")));
    }
    Ok(Moe {
        router: vec1(s, &router, e * h)?,
        corr: if c.flavor == Flavor::Glm4Moe {
            opt1(s, &tname(c, i, Role::Corr), e)?
        } else {
            None
        },
        bank: Bank {
            src: src.clone(),
            layout: lay,
            hidden: h,
            ff,
            opts: o,
        },
        shared: match shared_src(c, i) {
            Some(m) if shared_present(s, &m) => Some(load_mlp(src, &m, elems, h, o)?),
            _ => None,
        },
        shared_gate: if c.flavor == Flavor::Glm4Moe {
            opt1(s, &tname(c, i, Role::SharedGate), h)?
        } else {
            None
        },
        cache: LruCache::default(),
    })
}
fn shared_present(s: &dyn TensorSource, m: &MlpSrc) -> bool {
    match m {
        MlpSrc::Three(n) => s.has(&n[0]),
        MlpSrc::Fused { gate_up, .. } => s.has(gate_up),
    }
}

/// The next-token-prediction blocks the file carries, best effort: they are never run, so a block
/// that is missing or malformed is skipped instead of failing the load.
fn load_nextn(c: &MiscConfig, s: &dyn TensorSource, vocab: usize, o: LoadOptions) -> Vec<NextN> {
    let h = c.hidden;
    let mut out = vec![];
    for j in 0..c.nextn {
        let layer = c.layers + j;
        let n = |gguf: &str, hf: &str| {
            if c.names == Names::Gguf {
                format!("blk.{layer}.nextn.{gguf}")
            } else {
                format!("{}.{hf}", hf_layer(c, layer))
            }
        };
        let get = |name: String, rows: usize| -> Option<Weight> {
            s.has(&name)
                .then(|| mat(s, &name, Some(rows), h, o).ok())
                .flatten()
                .map(|w| w.0)
        };
        let vec = |name: String| -> Option<Vec<f32>> { vec1(s, &name, h).ok() };
        let eh = n("eh_proj.weight", "eh_proj.weight");
        let Some(eh_proj) = s
            .has(&eh)
            .then(|| mat(s, &eh, Some(h), 2 * h, o).ok())
            .flatten()
            .map(|w| w.0)
        else {
            continue;
        };
        let (Some(enorm), Some(hnorm)) = (
            vec(n("enorm.weight", "enorm.weight")),
            vec(n("hnorm.weight", "hnorm.weight")),
        ) else {
            continue;
        };
        out.push(NextN {
            layer,
            eh_proj,
            enorm,
            hnorm,
            shared_head_norm: vec(n("shared_head_norm.weight", "shared_head.norm.weight")),
            shared_head: get(
                n("shared_head_head.weight", "shared_head.head.weight"),
                vocab,
            ),
            embed: get(n("embed_tokens.weight", "embed_tokens.weight"), vocab),
        });
    }
    out
}

/// The first of `names` the source has (the first one when none is there, for the error message).
fn first_has(s: &dyn TensorSource, names: &[String]) -> String {
    names.iter().find(|n| s.has(n)).unwrap_or(&names[0]).clone()
}

impl MiscModel {
    /// Build the model from `cfg` and a weight source that serves the names `cfg.names` asks for
    /// (a GGUF file, or a [`SafeTensors`] folder for [`MiscConfig::from_hf_config`]).
    pub fn load(
        cfg: MiscConfig,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<MiscModel, MiscError> {
        let s: &dyn TensorSource = src.as_ref();
        let h = cfg.hidden;
        let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let mut cfg = cfg;
        // GLM-4.5V: the text tower sits under `model.language_model.` even when the config was not
        // recognised as a vision-language one
        if cfg.names == Names::Hf
            && !s.has("model.embed_tokens.weight")
            && s.has("model.language_model.embed_tokens.weight")
        {
            cfg.names = Names::HfVl;
        }
        let root = cfg.hf_root();
        let (en, nn, hn) = match cfg.names {
            Names::Gguf => (
                "token_embd.weight".to_string(),
                "output_norm.weight".to_string(),
                "output.weight".to_string(),
            ),
            _ => (
                format!("{root}embed_tokens.weight"),
                format!("{root}norm.weight"),
                "lm_head.weight".to_string(),
            ),
        };
        let (en, nn, hn) = (en.as_str(), nn.as_str(), hn.as_str());
        let (embed, vocab) = mat(s, en, None, h, o)?;
        let head = if s.has(hn) {
            Some(mat(s, hn, Some(vocab), h, o)?.0)
        } else {
            None
        };
        let final_norm = vec1(s, nn, h)?;
        let elems: Elems = s
            .infos()
            .into_iter()
            .filter_map(|t| t.elements().map(|n| (t.name, n)))
            .collect();
        let (qn, kn) = match cfg.qk_norm {
            QkNorm::None => (0, 0),
            QkNorm::PerHead => (cfg.head_dim, cfg.head_dim),
            QkNorm::Whole => (qd, kd),
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |r: Role| tname(&cfg, i, r);
            let ffn_norm_name = first_has(s, &[n(Role::FfnNorm), n(Role::FfnNormAlt)]);
            let dense_names = dense_src(&cfg, i);
            // Arctic with `moe_layer_frequency > 1` (or a GGUF layer without a router): plain MLP
            let plain_arctic = cfg.flavor == Flavor::Arctic
                && i >= cfg.dense_lead
                && if cfg.names.is_hf() {
                    !cfg.layer_has_experts(i)
                } else {
                    !s.has(&n(Role::Router))
                };
            let (ffn, ffn_norm) = if plain_arctic {
                let m = arctic_dense_only_src(&cfg, i);
                (
                    Ffn::Dense(load_mlp(src, &m, &elems, h, o)?),
                    vec1(s, &n(Role::DenseNorm), h)?,
                )
            } else if i < cfg.dense_lead {
                let m = dense_names.as_ref().ok_or_else(|| {
                    MiscError::Config(format!("{} has no dense layers", cfg.flavor.name()))
                })?;
                (
                    Ffn::Dense(load_mlp(src, m, &elems, h, o)?),
                    vec1(s, &ffn_norm_name, h)?,
                )
            } else {
                let moe = load_moe(&cfg, src, &elems, i, o)?;
                let dense = match &dense_names {
                    // Arctic: the residual MLP is there in every layer of the checkpoint, but a
                    // layer without it is just a mixture of experts behind its own norm
                    Some(m) if cfg.flavor == Flavor::Arctic => {
                        let MlpSrc::Three(t) = m else { unreachable!() };
                        if s.has(&t[0]) {
                            Some(load_mlp(src, m, &elems, h, o)?)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                match dense {
                    Some(dense) => (
                        Ffn::Parallel {
                            dense,
                            moe,
                            moe_norm: vec1(s, &n(Role::MoeNorm), h)?,
                        },
                        vec1(s, &ffn_norm_name, h)?,
                    ),
                    None => {
                        let nm = if cfg.flavor == Flavor::Arctic && s.has(&n(Role::MoeNorm)) {
                            n(Role::MoeNorm)
                        } else {
                            ffn_norm_name
                        };
                        (Ffn::Moe(moe), vec1(s, &nm, h)?)
                    }
                }
            };
            let (q_norm, k_norm) = if cfg.qk_norm == QkNorm::None {
                (None, None)
            } else {
                (
                    Some(vec1(s, &n(Role::QNorm), qn)?),
                    Some(vec1(s, &n(Role::KNorm), kn)?),
                )
            };
            layers.push(Layer {
                attn_norm: vec1(s, &n(Role::AttnNorm), h)?,
                wq: mat(s, &n(Role::Q), Some(qd), h, o)?.0,
                wk: mat(s, &n(Role::K), Some(kd), h, o)?.0,
                wv: mat(s, &n(Role::V), Some(kd), h, o)?.0,
                wo: mat(s, &n(Role::O), Some(h), qd, o)?.0,
                bq: opt1(s, &n(Role::Qb), qd)?,
                bk: opt1(s, &n(Role::Kb), kd)?,
                bv: opt1(s, &n(Role::Vb), kd)?,
                bo: opt1(s, &n(Role::Ob), h)?,
                q_norm,
                k_norm,
                ffn_norm,
                ffn,
            });
        }
        let mut spec = cfg.rope.clone();
        if cfg.names == Names::Gguf {
            spec.attach_tensors(s, cfg.rot / 2)
                .map_err(MiscError::Config)?;
        }
        let rope = RopeTable::new(spec, cfg.theta, cfg.rot).map_err(MiscError::Config)?;
        let nextn = load_nextn(&cfg, s, vocab, o);
        Ok(MiscModel {
            cfg,
            embed,
            head,
            final_norm,
            layers,
            vocab,
            rope,
            nextn,
            accel: None,
        })
    }

    /// Open a Hugging Face safetensors folder (or file) together with its `config.json` text.
    pub fn load_hf(
        st: SafeTensors,
        config_json: &str,
        o: LoadOptions,
    ) -> Result<MiscModel, MiscError> {
        let cfg = MiscConfig::from_hf_config(config_json)?;
        let src: Arc<dyn WeightFile> = Arc::new(st);
        MiscModel::load(cfg, &src, o)
    }

    pub fn config(&self) -> &MiscConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// Which layers hold routed experts (the rest are dense).
    pub fn moe_layers(&self) -> Vec<bool> {
        self.layers.iter().map(|l| l.ffn.moe().is_some()).collect()
    }
    /// The next-token-prediction blocks of a GLM-4.5 file, loaded but unused.
    pub fn nextn(&self) -> &[NextN] {
        &self.nextn
    }
    pub fn new_state(&self) -> MiscState {
        MiscState {
            caches: vec![Cache::default(); self.cfg.layers],
            pos: 0,
        }
    }

    /// `out = W · x` on the device when the matrix lives there and it still works, else on the CPU.
    fn mv(&self, w: &Weight, cols: usize, x: &[f32], out: &mut [f32]) -> Result<(), ModelError> {
        if let Some(a) = &self.accel {
            let head = self.head.as_ref().unwrap_or(&self.embed);
            if a.try_matvec(key_of(w), std::ptr::eq(w, head), cols, x, out) {
                return Ok(());
            }
        }
        w.matvec(cols, x, out)
    }

    /// Why the accelerator was switched off while running, if it was.
    pub fn accel_failure(&self) -> Option<String> {
        self.accel.as_ref().and_then(Accel::failure)
    }

    /// Put the attention matrices, dense and shared MLPs and the output head on `be`, and let the
    /// routed experts follow into the memory that is left (a bounded per-layer cache, uploaded
    /// when first used and released when evicted). Never fails: without a usable device, or for
    /// what does not fit, the CPU keeps running.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        self.reset_caches(0);
        let (h, qd) = (self.cfg.hidden, self.cfg.heads * self.cfg.head_dim);
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let mut items = vec![Item::new(head, h, true)];
        for l in &self.layers {
            items.extend([
                Item::new(&l.wq, h, false),
                Item::new(&l.wk, h, false),
                Item::new(&l.wv, h, false),
                Item::new(&l.wo, qd, false),
            ]);
            for m in l.ffn.mlps() {
                items.extend([
                    Item::new(&m.gate, h, false),
                    Item::new(&m.up, h, false),
                    Item::new(&m.down, m.ff, false),
                ]);
            }
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        let first = self.layers.iter().find_map(|l| l.ffn.moe());
        if let (Some(a), Some(m)) = (&self.accel, first)
            && let Ok(ex) = m.bank.get(0)
        {
            let ff = m.bank.ff;
            let bytes = [(&ex.gate, h), (&ex.up, h), (&ex.down, ff)]
                .iter()
                .map(|(w, c)| weight_bytes(w, *c))
                .sum::<Option<u64>>()
                .unwrap_or(0);
            let moe_layers = self.moe_layers().iter().filter(|b| **b).count();
            let cap = a.expert_cap(bytes, moe_layers, self.cfg.experts, self.cfg.used());
            self.reset_caches(cap);
            if cap > 0 {
                let n = format!("up to {cap} routed experts per layer are kept on the device");
                rep.note = if rep.note.is_empty() {
                    n
                } else {
                    format!("{}; {n}", rep.note)
                };
            }
        }
        rep
    }
    fn reset_caches(&self, cap: usize) {
        for m in self.layers.iter().filter_map(|l| l.ffn.moe()) {
            m.cache.reset(cap);
        }
    }

    /// Experts held by the caches now and the device bytes they use (for tests and reports).
    pub fn resident_experts(&self) -> (usize, u64) {
        (
            self.layers
                .iter()
                .filter_map(|l| l.ffn.moe())
                .map(|m| m.cache.len())
                .sum(),
            self.accel.as_ref().map_or(0, Accel::resident_bytes),
        )
    }

    fn mlp(&self, m: &Mlp, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (h, ff) = (self.cfg.hidden, m.ff);
        let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
        self.mv(&m.gate, h, x, &mut g)?;
        self.mv(&m.up, h, x, &mut u)?;
        crate::ops::silu_mul(&mut g, &u);
        self.mv(&m.down, ff, &g, &mut d)?;
        Ok(d)
    }

    fn moe(&self, m: &Moe, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (h, ff) = (self.cfg.hidden, m.bank.ff);
        let logits: Vec<f32> = m
            .router
            .chunks_exact(h)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut out = vec![0.0f32; h];
        for (e, w) in route(&logits, m.corr.as_deref(), &self.cfg.gate) {
            let ex = m
                .cache
                .get_or_load(e, || {
                    let mut ex = m.bank.get(e)?;
                    if let Some(a) = self.accel.as_ref().filter(|_| m.cache.cap() > 0) {
                        ex.dev = [
                            a.upload(&ex.gate, h),
                            a.upload(&ex.up, h),
                            a.upload(&ex.down, ff),
                        ];
                    }
                    Ok::<_, MiscError>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.gate, ex.dev[0].as_ref(), h, x, &mut g)?;
            mv_res(ac, &ex.up, ex.dev[1].as_ref(), h, x, &mut u)?;
            crate::ops::silu_mul(&mut g, &u);
            mv_res(ac, &ex.down, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += w * d);
        }
        if let Some(sh) = &m.shared {
            let d = self.mlp(sh, x)?;
            let g = m.shared_gate.as_ref().map_or(1.0, |w| {
                let z: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + (-z).exp())
            });
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += g * d);
        }
        Ok(out)
    }

    /// Rotate the first `rot` values of each of `heads` heads of `t`.
    #[cfg(test)]
    fn rotate(&self, t: &mut [f32], heads: usize, pos: usize) {
        let table = self.rope.at(pos + 1);
        self.rotate_with(t, heads, pos, &table);
    }
    fn rotate_with(&self, t: &mut [f32], heads: usize, pos: usize, table: &(Vec<f64>, f64)) {
        let (hd, rot) = (self.cfg.head_dim, self.cfg.rot);
        for hh in 0..heads {
            let s = &mut t[hh * hd..hh * hd + rot];
            if self.cfg.interleaved {
                rope_pairs(s, pos, table);
            } else {
                rope_apply(s, pos, table);
            }
        }
    }

    fn step(&self, st: &mut MiscState, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, nkv, hd, eps, pos) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.eps, st.pos);
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= c.context {
            return Err(ModelError::Shape(format!(
                "position {pos} is past the context of {}",
                c.context
            )));
        }
        let mut x = vec![0.0; h];
        let mut tmp = vec![];
        self.embed.row_into(token, h, &mut x, &mut tmp)?;
        if c.embed_scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= c.embed_scale);
        }
        let group = nh / nkv;
        let scale = if c.attn_scale > 0.0 {
            c.attn_scale
        } else {
            1.0 / (hd as f32).sqrt()
        };
        let rs = c.residual_scale;
        let table = self.rope.at(pos + 1);
        for (li, l) in self.layers.iter().enumerate() {
            let a = rms(&x, &l.attn_norm, eps);
            let (mut q, mut k, mut v) =
                (vec![0.0; nh * hd], vec![0.0; nkv * hd], vec![0.0; nkv * hd]);
            self.mv(&l.wq, h, &a, &mut q)?;
            self.mv(&l.wk, h, &a, &mut k)?;
            self.mv(&l.wv, h, &a, &mut v)?;
            for (t, b) in [(&mut q, &l.bq), (&mut k, &l.bk), (&mut v, &l.bv)] {
                if let Some(b) = b {
                    t.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                }
            }
            // the norm comes before the rotation (OLMoE: over the whole projection)
            if let (Some(qw), Some(kw)) = (&l.q_norm, &l.k_norm) {
                qk_normalise(c.qk_norm, &mut q, nh, hd, qw, eps);
                qk_normalise(c.qk_norm, &mut k, nkv, hd, kw, eps);
            }
            if c.clamp > 0.0 {
                for t in [&mut q, &mut k, &mut v] {
                    t.iter_mut().for_each(|a| *a = a.clamp(-c.clamp, c.clamp));
                }
            }
            self.rotate_with(&mut q, nh, pos, &table);
            self.rotate_with(&mut k, nkv, pos, &table);
            let cache = &mut st.caches[li];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let stored = cache.k.len() / (nkv * hd);
            let mut att = vec![0.0f32; nh * hd];
            let mut sc = vec![0.0f32; stored];
            for head in 0..nh {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, s) in sc.iter_mut().enumerate() {
                    let kk = &cache.k[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    *s = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - m).exp();
                    z += *s;
                }
                let o = &mut att[head * hd..(head + 1) * hd];
                for (t, s) in sc.iter().enumerate() {
                    let vv = &cache.v[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let w = s / z;
                    o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
                }
            }
            let mut proj = vec![0.0; h];
            self.mv(&l.wo, nh * hd, &att, &mut proj)?;
            if let Some(b) = &l.bo {
                proj.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += rs * b);
            let xn = rms(&x, &l.ffn_norm, eps);
            let f = match &l.ffn {
                Ffn::Dense(m) => self.mlp(m, &xn)?,
                Ffn::Moe(m) => self.moe(m, &xn)?,
                Ffn::Parallel {
                    dense,
                    moe,
                    moe_norm,
                } => {
                    let mut d = self.mlp(dense, &xn)?;
                    let e = self.moe(moe, &rms(&x, moe_norm, eps))?;
                    d.iter_mut().zip(&e).for_each(|(a, b)| *a += b);
                    d
                }
            };
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += rs * b);
        }
        st.pos += 1;
        if !want {
            return Ok(vec![]);
        }
        let xn = rms(&x, &self.final_norm, eps);
        let mut logits = vec![0.0; self.vocab];
        self.mv(
            self.head.as_ref().unwrap_or(&self.embed),
            h,
            &xn,
            &mut logits,
        )?;
        if c.logit_scale != 1.0 {
            logits.iter_mut().for_each(|v| *v /= c.logit_scale);
        }
        Ok(logits)
    }

    /// Feed `tokens`, return the logits of the last one. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut MiscState,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Shape("no tokens".into()));
        }
        let mut out = vec![];
        for (i, t) in tokens.iter().enumerate() {
            out = self.step(st, *t, i + 1 == tokens.len())?;
        }
        Ok(out)
    }
}

/// RMS-normalise `t` (`heads` heads of `hd` values) with weight `w`: over the whole projection or
/// head by head.
fn qk_normalise(kind: QkNorm, t: &mut [f32], heads: usize, hd: usize, w: &[f32], eps: f32) {
    match kind {
        QkNorm::None => {}
        QkNorm::Whole => {
            let n = rms(t, w, eps);
            t.copy_from_slice(&n);
        }
        QkNorm::PerHead => {
            for s in t.chunks_exact_mut(hd).take(heads) {
                let n = rms(s, w, eps);
                s.copy_from_slice(&n);
            }
        }
    }
}

// ------------------------------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::testbe::Odd;
    use crate::gguf_write::{GgufWriter, MetaValue as M, TensorDesc};
    use crate::loader::GgufFile;
    use crate::quant::DType;
    use crate::ropescale::RopeSpec;
    use serde_json::json;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 8;
    const QD: usize = NH * HD;
    const KD: usize = NKV * HD;
    const E: usize = 8;
    const FF: usize = 32;
    const DFF: usize = 40;
    const SFF: usize = 16;
    const V: usize = 30;
    const L: usize = 4;
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

    struct Rng(u64);
    impl Rng {
        /// a stream of its own for every tensor name, so that switching one tensor on or off never
        /// changes the others
        fn named(n: &str) -> Rng {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in n.bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            Rng(h | 1)
        }
        fn mat(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 ^= self.0 << 13;
                    self.0 ^= self.0 >> 7;
                    self.0 ^= self.0 << 17;
                    ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * s
                })
                .collect()
        }
    }

    type Tensor = (String, Vec<usize>, Vec<f32>);

    #[derive(Clone)]
    struct Kit {
        flavor: Flavor,
        tied: bool,
        mxfp4: bool,
        /// Arctic: the residual MLP (in every layer)
        dense: bool,
        /// GLM-4.5, Granite: a shared expert
        shared: bool,
        /// value of the q/k norm weights
        qk_w: f32,
        /// GLM-4.5: per-head q/k norm
        glm_qk: bool,
        norm_topk: bool,
        lead: usize,
        corr: Option<f32>,
        groups: Option<(u32, u32)>,
        scale: f32,
        sigmoid: bool,
        rot: usize,
        /// Granite: embedding, attention, residual, logits
        mult: [f32; 4],
        clip: f32,
        /// rope scaling
        sc: Option<Sc>,
        /// Arctic: `moe_layer_frequency`
        every: usize,
        /// GLM-4.5: trailing next-token-prediction blocks
        nextn: usize,
        /// GLM-4.5: a sigmoid gate on the shared expert
        shared_gate: bool,
        /// GLM-4.5V: the folder keeps the text tower under `model.language_model.`
        vl: bool,
        /// GLM-4.5V: and says so in its config (`glm4v_moe` with a `text_config`)
        vl_cfg: bool,
        /// the GGUF rows are not permuted although the family usually is
        unpermuted: bool,
        /// the GGUF key `{arch}.rope.interleaved`
        ilv_meta: Option<bool>,
        /// GGUF architecture name when it is not the canonical one
        arch_name: Option<&'static str>,
    }

    /// A rope scaling as the config of a checkpoint would state it.
    #[derive(Clone, Debug)]
    enum Sc {
        Linear(f64),
        /// factor, original window
        Dynamic(f64, usize),
        /// factor, original window, final attention factor
        Yarn(f64, usize, Option<f64>),
        /// factor, low, high, original window (baked into `rope_freqs.weight` in the GGUF)
        Llama3(f64, f64, f64, usize),
        /// original window, final attention factor
        LongRope(usize, Option<f64>),
    }
    impl Sc {
        fn all() -> Vec<Sc> {
            vec![
                Sc::Linear(4.0),
                Sc::Dynamic(4.0, 4),
                Sc::Yarn(8.0, 8, None),
                Sc::Yarn(4.0, 8, Some(1.6)),
                Sc::Llama3(8.0, 1.0, 4.0, 8),
                Sc::LongRope(8, None),
                Sc::LongRope(8, Some(1.4)),
            ]
        }
        fn short(pairs: usize) -> Vec<f64> {
            (0..pairs).map(|i| 1.0 + 0.25 * i as f64).collect()
        }
        fn long(pairs: usize) -> Vec<f64> {
            (0..pairs).map(|i| 2.0 + 1.5 * i as f64).collect()
        }
    }
    impl Kit {
        fn new(flavor: Flavor) -> Kit {
            Kit {
                flavor,
                tied: false,
                mxfp4: false,
                dense: true,
                shared: matches!(flavor, Flavor::Glm4Moe),
                qk_w: 1.0,
                glm_qk: true,
                norm_topk: false,
                lead: if flavor == Flavor::Glm4Moe { 1 } else { 0 },
                corr: None,
                groups: None,
                scale: 1.0,
                sigmoid: true,
                rot: if flavor == Flavor::Glm4Moe { 4 } else { HD },
                mult: [1.0, 0.0, 1.0, 1.0],
                clip: 0.0,
                sc: None,
                every: 1,
                nextn: 0,
                shared_gate: false,
                vl: false,
                vl_cfg: false,
                unpermuted: false,
                ilv_meta: None,
                arch_name: None,
            }
        }
        fn arch(&self) -> &'static str {
            if let Some(a) = self.arch_name {
                return a;
            }
            match self.flavor {
                Flavor::Olmoe => "olmoe",
                Flavor::Arctic => "arctic",
                Flavor::GraniteMoe => "granitemoe",
                Flavor::Glm4Moe => "glm4moe",
            }
        }
        fn permuted(&self) -> bool {
            matches!(self.flavor, Flavor::Arctic | Flavor::GraniteMoe) && !self.unpermuted
        }
        fn has_dense(&self, i: usize) -> bool {
            match self.flavor {
                Flavor::Glm4Moe => i < self.lead,
                Flavor::Arctic => !(i + 1).is_multiple_of(self.every),
                _ => false,
            }
        }
        fn pairs(&self) -> usize {
            self.rot / 2
        }
    }

    /// The weights of `k` under their GGUF names, row-major, experts stacked.
    fn tensors(k: &Kit) -> Vec<Tensor> {
        let mut t: Vec<Tensor> = vec![];
        let mut extra: Vec<Tensor> = vec![];
        let mut f = |n: &str, s: &[usize], norm: bool| {
            let len = s.iter().product::<usize>();
            let mut r = Rng::named(n);
            let d = if norm {
                r.mat(len, 0.4).iter().map(|v| 1.0 + v).collect()
            } else if n.ends_with("gate_inp.weight") {
                r.mat(len, 1.0)
            } else if n.ends_with(".bias") {
                r.mat(len, 0.2)
            } else {
                r.mat(len, 0.6)
            };
            t.push((n.into(), s.to_vec(), d));
        };
        f("token_embd.weight", &[V, H], false);
        f("output_norm.weight", &[H], true);
        if !k.tied {
            f("output.weight", &[V, H], false);
        }
        for i in 0..L {
            let n = |p: &str| format!("blk.{i}.{p}");
            f(&n("attn_norm.weight"), &[H], true);
            f(&n("attn_q.weight"), &[QD, H], false);
            f(&n("attn_k.weight"), &[KD, H], false);
            f(&n("attn_v.weight"), &[KD, H], false);
            f(&n("attn_output.weight"), &[H, QD], false);
            if k.flavor == Flavor::Glm4Moe {
                f(&n("attn_q.bias"), &[QD], false);
                f(&n("attn_k.bias"), &[KD], false);
                f(&n("attn_v.bias"), &[KD], false);
            }
            let (qn, kn) = match k.flavor {
                Flavor::Olmoe => (QD, KD),
                Flavor::Glm4Moe if k.glm_qk => (HD, HD),
                _ => (0, 0),
            };
            let mut tail: Vec<Tensor> = vec![];
            if qn > 0 {
                tail.push((n("attn_q_norm.weight"), vec![qn], vec![k.qk_w; qn]));
                tail.push((n("attn_k_norm.weight"), vec![kn], vec![k.qk_w; kn]));
            }
            let norm_name = if k.flavor == Flavor::Glm4Moe {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            };
            f(&n(norm_name), &[H], true);
            if k.has_dense(i) || (k.flavor == Flavor::Arctic && k.dense) {
                f(&n("ffn_gate.weight"), &[DFF, H], false);
                f(&n("ffn_up.weight"), &[DFF, H], false);
                f(&n("ffn_down.weight"), &[H, DFF], false);
            }
            if k.flavor == Flavor::Arctic && !k.has_dense(i) {
                f(&n("ffn_norm_exps.weight"), &[H], true);
            }
            if !k.has_dense(i) {
                f(&n("ffn_gate_inp.weight"), &[E, H], false);
                if let (Some(b), Flavor::Glm4Moe) = (k.corr, k.flavor) {
                    let d = Rng::named(&n("corr")).mat(E, b);
                    extra.push((n("exp_probs_b.bias"), vec![E], d));
                }
                f(&n("ffn_gate_exps.weight"), &[E, FF, H], false);
                f(&n("ffn_up_exps.weight"), &[E, FF, H], false);
                f(&n("ffn_down_exps.weight"), &[E, H, FF], false);
                if k.shared_gate {
                    f(&n("ffn_gate_inp_shexp.weight"), &[H], false);
                }
                if k.shared {
                    f(&n("ffn_gate_shexp.weight"), &[SFF, H], false);
                    f(&n("ffn_up_shexp.weight"), &[SFF, H], false);
                    f(&n("ffn_down_shexp.weight"), &[H, SFF], false);
                }
            }
            extra.extend(tail);
        }
        // the blocks after the decoder: MTP tensors and a junk layer that must not be read
        for j in 0..k.nextn {
            let n = |p: &str| format!("blk.{}.{p}", L + j);
            f(&n("attn_norm.weight"), &[H], true);
            f(&n("nextn.eh_proj.weight"), &[H, 2 * H], false);
            f(&n("nextn.enorm.weight"), &[H], true);
            f(&n("nextn.hnorm.weight"), &[H], true);
            f(&n("nextn.shared_head_norm.weight"), &[H], true);
            f(&n("nextn.shared_head_head.weight"), &[V, H], false);
            f(&n("nextn.embed_tokens.weight"), &[V, H], false);
        }
        // scaling tensors
        let pairs = k.pairs();
        match &k.sc {
            Some(Sc::Llama3(fa, lo, hi, om)) => {
                let mut sp = RopeSpec::none();
                sp.kind = crate::ropescale::Kind::Llama3;
                (
                    sp.factor,
                    sp.low_freq_factor,
                    sp.high_freq_factor,
                    sp.orig_max,
                ) = (*fa, *lo, *hi, *om as f64);
                let scaled = sp.table(10_000.0, k.rot, 1).0;
                let plain = RopeSpec::none().table(10_000.0, k.rot, 1).0;
                let fr = (0..pairs).map(|i| (plain[i] / scaled[i]) as f32).collect();
                t.push(("rope_freqs.weight".into(), vec![pairs], fr));
            }
            Some(Sc::LongRope(..)) => {
                for (nm, l) in [
                    ("rope_factors_long.weight", Sc::long(pairs)),
                    ("rope_factors_short.weight", Sc::short(pairs)),
                ] {
                    t.push((
                        nm.into(),
                        vec![pairs],
                        l.iter().map(|v| *v as f32).collect(),
                    ));
                }
            }
            _ => {}
        }
        t.extend(extra);
        t
    }

    fn get<'a>(t: &'a [Tensor], n: &str) -> Option<&'a Vec<f32>> {
        t.iter().find(|x| x.0 == n).map(|x| &x.2)
    }

    /// The rows of one head as llama.cpp's converter stores them for interleaved rotary pairs.
    fn permute(d: &[f32], cols: usize, heads: usize) -> Vec<f32> {
        let mut o = vec![0.0; d.len()];
        for h in 0..heads {
            for i in 0..HD / 2 {
                for (j, r) in [i, i + HD / 2].into_iter().enumerate() {
                    let (dst, src) = (h * HD + 2 * i + j, h * HD + r);
                    o[dst * cols..(dst + 1) * cols]
                        .copy_from_slice(&d[src * cols..(src + 1) * cols]);
                }
            }
        }
        o
    }

    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn tmp(tag: &str) -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "moemisc-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Write `k` as a GGUF. `drop` lists tensor names left out.
    fn write_gguf(path: &Path, k: &Kit, drop: &[&str]) {
        let mut rows: Vec<(String, Vec<usize>, DType, Vec<u8>)> = vec![];
        for (n, s, d) in tensors(k) {
            if drop.iter().any(|x| n.ends_with(x)) {
                continue;
            }
            let d = if k.permuted() && n.ends_with("attn_q.weight") {
                permute(&d, H, NH)
            } else if k.permuted() && n.ends_with("attn_k.weight") {
                permute(&d, H, NKV)
            } else {
                d
            };
            let big = n.ends_with("_exps.weight");
            let (dt, b) = if k.mxfp4 && big {
                (DType::MXFP4, crate::quant::enc_mxfp4(&d))
            } else {
                (DType::F32, f32b(&d))
            };
            rows.push((n, s, dt, b));
        }
        let a = k.arch();
        let mut meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32((L + k.nextn) as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(NKV as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.feed_forward_length"), M::U32(DFF as u32)),
            (format!("{a}.expert_count"), M::U32(E as u32)),
            (format!("{a}.expert_used_count"), M::U32(2)),
            (format!("{a}.rope.freq_base"), M::F32(10000.0)),
            (format!("{a}.rope.dimension_count"), M::U32(k.rot as u32)),
        ];
        let mut push = |key: &str, v: M| meta.push((format!("{a}.{key}"), v));
        match k.flavor {
            Flavor::Olmoe => {
                push("expert_weights_norm", M::Bool(k.norm_topk));
                if k.clip > 0.0 {
                    push("attention.clamp_kqv", M::F32(k.clip));
                }
            }
            Flavor::GraniteMoe => {
                push("embedding_scale", M::F32(k.mult[0]));
                if k.mult[1] > 0.0 {
                    push("attention.scale", M::F32(k.mult[1]));
                }
                push("residual_scale", M::F32(k.mult[2]));
                push("logit_scale", M::F32(k.mult[3]));
            }
            Flavor::Glm4Moe => {
                push("leading_dense_block_count", M::U32(k.lead as u32));
                push("expert_gating_func", M::U32(if k.sigmoid { 2 } else { 1 }));
                push("expert_weights_norm", M::Bool(true));
                push("expert_weights_scale", M::F32(k.scale));
                push("expert_shared_count", M::U32(k.shared as u32));
                push("expert_feed_forward_length", M::U32(FF as u32));
                // a trailing block that is not part of the decoder
                push("nextn_predict_layers", M::U32(k.nextn as u32));
                if let Some((n, u)) = k.groups {
                    push("expert_group_count", M::U32(n));
                    push("expert_group_used_count", M::U32(u));
                }
            }
            Flavor::Arctic => {}
        }
        if let Some(b) = k.ilv_meta {
            push("rope.interleaved", M::Bool(b));
        }
        match &k.sc {
            None | Some(Sc::Llama3(..)) => {}
            Some(Sc::Linear(f)) => {
                push("rope.scaling.type", M::str("linear"));
                push("rope.scaling.factor", M::F32(*f as f32));
            }
            Some(Sc::Dynamic(f, o)) => {
                push("rope.scaling.type", M::str("dynamic"));
                push("rope.scaling.factor", M::F32(*f as f32));
                push("rope.scaling.original_context_length", M::U32(*o as u32));
            }
            Some(Sc::Yarn(f, o, at)) => {
                push("rope.scaling.type", M::str("yarn"));
                push("rope.scaling.factor", M::F32(*f as f32));
                push("rope.scaling.original_context_length", M::U32(*o as u32));
                if let Some(at) = at {
                    // llama.cpp multiplies the attention factor with 0.1 ln(factor) + 1
                    let v = at / crate::ropescale::yarn_mscale(*f);
                    push("rope.scaling.attn_factor", M::F32(v as f32));
                }
            }
            Some(Sc::LongRope(o, at)) => {
                push("rope.scaling.type", M::str("longrope"));
                push("rope.scaling.original_context_length", M::U32(*o as u32));
                if let Some(at) = at {
                    push("rope.scaling.attn_factor", M::F32(*at as f32));
                }
            }
        }
        let descs: Vec<TensorDesc> = rows
            .iter()
            .map(|(n, s, d, _)| {
                TensorDesc::new(
                    n.clone(),
                    &s.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                    *d,
                )
            })
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(rows[i].3.clone())).unwrap();
    }

    fn open_gguf(k: &Kit) -> MiscModel {
        open_gguf_env(k, None)
    }
    /// `env` stands for the value of `CORBUL_ROPE_INTERLEAVED` (the environment itself is never touched)
    fn open_gguf_env(k: &Kit, env: Option<&str>) -> MiscModel {
        let d = tmp("g");
        let p = d.join("m.gguf");
        write_gguf(&p, k, &[]);
        let f = GgufFile::open(&p).unwrap();
        let c = MiscConfig::from_gguf_with(&f.gguf, env).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let o = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        MiscModel::load(c, &src, o).unwrap()
    }

    /// The same weights as a Hugging Face folder, with the names written out by hand.
    fn write_hf(dir: &Path, k: &Kit) {
        let t = tensors(k);
        let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = vec![];
        let mut put = |n: String, s: &[usize], d: Vec<f32>| out.push((n, s.to_vec(), d));
        let g = |n: &str| get(&t, n).unwrap().clone();
        put(
            "model.embed_tokens.weight".into(),
            &[V, H],
            g("token_embd.weight"),
        );
        put("model.norm.weight".into(), &[H], g("output_norm.weight"));
        if !k.tied {
            put("lm_head.weight".into(), &[V, H], g("output.weight"));
        }
        for i in 0..L {
            let p = format!("model.layers.{i}");
            let b = |s: &str| format!("blk.{i}.{s}");
            put(
                format!("{p}.input_layernorm.weight"),
                &[H],
                g(&b("attn_norm.weight")),
            );
            for (hf, gg, r) in [("q", "q", QD), ("k", "k", KD), ("v", "v", KD)] {
                put(
                    format!("{p}.self_attn.{hf}_proj.weight"),
                    &[r, H],
                    g(&b(&format!("attn_{gg}.weight"))),
                );
                if let Some(bias) = get(&t, &b(&format!("attn_{gg}.bias"))) {
                    put(format!("{p}.self_attn.{hf}_proj.bias"), &[r], bias.clone());
                }
            }
            put(
                format!("{p}.self_attn.o_proj.weight"),
                &[H, QD],
                g(&b("attn_output.weight")),
            );
            for w in ["q", "k"] {
                if let Some(d) = get(&t, &b(&format!("attn_{w}_norm.weight"))) {
                    put(
                        format!("{p}.self_attn.{w}_norm.weight"),
                        &[d.len()],
                        d.clone(),
                    );
                }
            }
            let (ffn_norm, dense_prefix, router, exp_prefix) = match k.flavor {
                Flavor::Olmoe => (
                    ("post_attention_layernorm", "ffn_norm"),
                    "",
                    "mlp.gate.weight",
                    "mlp.experts",
                ),
                Flavor::Arctic => (
                    ("residual_layernorm", "ffn_norm"),
                    "residual_mlp",
                    "block_sparse_moe.gate.weight",
                    "block_sparse_moe.experts",
                ),
                Flavor::GraniteMoe => (
                    ("post_attention_layernorm", "ffn_norm"),
                    "",
                    "block_sparse_moe.router.layer.weight",
                    "",
                ),
                Flavor::Glm4Moe => (
                    ("post_attention_layernorm", "post_attention_norm"),
                    "mlp",
                    "mlp.gate.weight",
                    "mlp.experts",
                ),
            };
            let plain = k.flavor == Flavor::Arctic && k.has_dense(i);
            let (ffn_norm, dense_prefix) = if plain {
                (("post_attention_layernorm", ffn_norm.1), "mlp")
            } else {
                (ffn_norm, dense_prefix)
            };
            put(
                format!("{p}.{}.weight", ffn_norm.0),
                &[H],
                g(&b(&format!("{}.weight", ffn_norm.1))),
            );
            if k.flavor == Flavor::Arctic && !plain {
                put(
                    format!("{p}.post_attention_layernorm.weight"),
                    &[H],
                    g(&b("ffn_norm_exps.weight")),
                );
            }
            if let Some(gate) = get(&t, &b("ffn_gate.weight")) {
                let names = if k.flavor == Flavor::Arctic {
                    ["w1", "w3", "w2"]
                } else {
                    ["gate_proj", "up_proj", "down_proj"]
                };
                let sh = [[DFF, H], [DFF, H], [H, DFF]];
                for (j, (nm, gg)) in names.iter().zip(["gate", "up", "down"]).enumerate() {
                    let d = if j == 0 {
                        gate.clone()
                    } else {
                        g(&b(&format!("ffn_{gg}.weight")))
                    };
                    put(format!("{p}.{dense_prefix}.{nm}.weight"), &sh[j], d);
                }
            }
            let Some(rt) = get(&t, &b("ffn_gate_inp.weight")) else {
                continue;
            };
            put(format!("{p}.{router}"), &[E, H], rt.clone());
            if let Some(c) = get(&t, &b("exp_probs_b.bias")) {
                put(
                    format!("{p}.mlp.gate.e_score_correction_bias"),
                    &[E],
                    c.clone(),
                );
            }
            let (ge, ue, de) = (
                g(&b("ffn_gate_exps.weight")),
                g(&b("ffn_up_exps.weight")),
                g(&b("ffn_down_exps.weight")),
            );
            if k.flavor == Flavor::GraniteMoe {
                let mut gu = vec![];
                for e in 0..E {
                    gu.extend(&ge[e * FF * H..(e + 1) * FF * H]);
                    gu.extend(&ue[e * FF * H..(e + 1) * FF * H]);
                }
                put(
                    format!("{p}.block_sparse_moe.input_linear.weight"),
                    &[E, 2 * FF, H],
                    gu,
                );
                put(
                    format!("{p}.block_sparse_moe.output_linear.weight"),
                    &[E, H, FF],
                    de,
                );
                if let Some(sg) = get(&t, &b("ffn_gate_shexp.weight")) {
                    let mut gu = sg.clone();
                    gu.extend(g(&b("ffn_up_shexp.weight")));
                    put(
                        format!("{p}.shared_mlp.input_linear.weight"),
                        &[2 * SFF, H],
                        gu,
                    );
                    put(
                        format!("{p}.shared_mlp.output_linear.weight"),
                        &[H, SFF],
                        g(&b("ffn_down_shexp.weight")),
                    );
                }
            } else {
                let names = if k.flavor == Flavor::Arctic {
                    ["w1", "w3", "w2"]
                } else {
                    ["gate_proj", "up_proj", "down_proj"]
                };
                for e in 0..E {
                    let r = FF * H;
                    put(
                        format!("{p}.{exp_prefix}.{e}.{}.weight", names[0]),
                        &[FF, H],
                        ge[e * r..(e + 1) * r].to_vec(),
                    );
                    put(
                        format!("{p}.{exp_prefix}.{e}.{}.weight", names[1]),
                        &[FF, H],
                        ue[e * r..(e + 1) * r].to_vec(),
                    );
                    put(
                        format!("{p}.{exp_prefix}.{e}.{}.weight", names[2]),
                        &[H, FF],
                        de[e * r..(e + 1) * r].to_vec(),
                    );
                }
                if let Some(gt) = get(&t, &b("ffn_gate_inp_shexp.weight")) {
                    put(
                        format!("{p}.mlp.shared_expert_gate.weight"),
                        &[1, H],
                        gt.clone(),
                    );
                }
                if let Some(sg) = get(&t, &b("ffn_gate_shexp.weight")) {
                    let sp = format!("{p}.mlp.shared_experts");
                    put(format!("{sp}.gate_proj.weight"), &[SFF, H], sg.clone());
                    put(
                        format!("{sp}.up_proj.weight"),
                        &[SFF, H],
                        g(&b("ffn_up_shexp.weight")),
                    );
                    put(
                        format!("{sp}.down_proj.weight"),
                        &[H, SFF],
                        g(&b("ffn_down_shexp.weight")),
                    );
                }
            }
        }
        for j in 0..k.nextn {
            let p = format!("model.layers.{}", L + j);
            let b = |s: &str| format!("blk.{}.nextn.{s}", L + j);
            put(
                format!("{p}.eh_proj.weight"),
                &[H, 2 * H],
                g(&b("eh_proj.weight")),
            );
            put(format!("{p}.enorm.weight"), &[H], g(&b("enorm.weight")));
            put(format!("{p}.hnorm.weight"), &[H], g(&b("hnorm.weight")));
            put(
                format!("{p}.shared_head.norm.weight"),
                &[H],
                g(&b("shared_head_norm.weight")),
            );
            put(
                format!("{p}.shared_head.head.weight"),
                &[V, H],
                g(&b("shared_head_head.weight")),
            );
            put(
                format!("{p}.embed_tokens.weight"),
                &[V, H],
                g(&b("embed_tokens.weight")),
            );
        }
        if k.vl {
            for o in out.iter_mut() {
                if o.0.starts_with("model.") {
                    o.0 = o.0.replacen("model.", "model.language_model.", 1);
                }
            }
        }
        // safetensors file
        let mut hdr = serde_json::Map::new();
        let mut data = vec![];
        for (n, s, d) in &out {
            let start = data.len();
            data.extend(f32b(d));
            hdr.insert(
                n.clone(),
                serde_json::json!({"dtype": "F32", "shape": s, "data_offsets": [start, data.len()]}),
            );
        }
        let h = serde_json::to_vec(&hdr).unwrap();
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend(h);
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        std::fs::write(dir.join("config.json"), hf_config(k)).unwrap();
    }

    fn hf_config(k: &Kit) -> String {
        let mut c = serde_json::json!({
            "model_type": match k.flavor {
                Flavor::Olmoe => "olmoe",
                Flavor::Arctic => "arctic",
                Flavor::GraniteMoe => "granitemoe",
                Flavor::Glm4Moe => "glm4_moe",
            },
            "hidden_size": H,
            "num_hidden_layers": L,
            "num_attention_heads": NH,
            "num_key_value_heads": NKV,
            "head_dim": HD,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "num_experts_per_tok": 2,
            "intermediate_size": FF,
        });
        let o = c.as_object_mut().unwrap();
        let mut set = |key: &str, v: serde_json::Value| {
            o.insert(key.into(), v);
        };
        let pairs = k.pairs();
        match &k.sc {
            None => {}
            Some(Sc::Linear(f)) => set("rope_scaling", json!({"rope_type":"linear","factor":f})),
            Some(Sc::Dynamic(f, o)) => set(
                "rope_scaling",
                json!({"rope_type":"dynamic","factor":f,"original_max_position_embeddings":o}),
            ),
            Some(Sc::Yarn(f, o, at)) => {
                let mut r = json!({"rope_type":"yarn","factor":f,
                    "original_max_position_embeddings":o});
                if let Some(at) = at {
                    r["attention_factor"] = (*at).into();
                }
                set("rope_scaling", r)
            }
            Some(Sc::Llama3(f, lo, hi, o)) => set(
                "rope_scaling",
                json!({"rope_type":"llama3","factor":f,"low_freq_factor":lo,
                    "high_freq_factor":hi,"original_max_position_embeddings":o}),
            ),
            Some(Sc::LongRope(o, at)) => {
                set("original_max_position_embeddings", (*o).into());
                let mut r = json!({"rope_type":"longrope","short_factor":Sc::short(pairs),
                    "long_factor":Sc::long(pairs)});
                if let Some(at) = at {
                    r["attention_factor"] = (*at).into();
                }
                set("rope_scaling", r)
            }
        }
        match k.flavor {
            Flavor::Olmoe => {
                set("num_experts", E.into());
                set("norm_topk_prob", k.norm_topk.into());
                if k.clip > 0.0 {
                    set("clip_qkv", k.clip.into());
                }
            }
            Flavor::Arctic => {
                set("num_local_experts", E.into());
                set("moe_layer_frequency", k.every.into());
            }
            Flavor::GraniteMoe => {
                set("num_local_experts", E.into());
                set("embedding_multiplier", k.mult[0].into());
                set(
                    "attention_multiplier",
                    if k.mult[1] > 0.0 {
                        k.mult[1]
                    } else {
                        1.0 / (HD as f32).sqrt()
                    }
                    .into(),
                );
                set("residual_multiplier", k.mult[2].into());
                set("logits_scaling", k.mult[3].into());
            }
            Flavor::Glm4Moe => {
                set("n_routed_experts", E.into());
                set("moe_intermediate_size", FF.into());
                set("intermediate_size", DFF.into());
                set("first_k_dense_replace", k.lead.into());
                set("use_qk_norm", k.glm_qk.into());
                set("partial_rotary_factor", (k.rot as f64 / HD as f64).into());
                set("routed_scaling_factor", k.scale.into());
                set("norm_topk_prob", true.into());
                set("num_nextn_predict_layers", k.nextn.into());
                if let Some((n, u)) = k.groups {
                    set("n_group", n.into());
                    set("topk_group", u.into());
                }
            }
        }
        if k.vl_cfg {
            let mut text = c;
            text["model_type"] = "glm4v_moe_text".into();
            return json!({"model_type":"glm4v_moe","text_config":text}).to_string();
        }
        c.to_string()
    }

    fn open_hf(k: &Kit) -> MiscModel {
        open_hf_cfg(k, |_| {})
    }
    /// A Hugging Face folder whose `config.json` is edited by `edit` first.
    fn open_hf_cfg(k: &Kit, edit: impl Fn(&mut serde_json::Value)) -> MiscModel {
        let d = tmp("h");
        write_hf(&d, k);
        let st = SafeTensors::open(&d).unwrap();
        let mut cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.join("config.json")).unwrap()).unwrap();
        edit(&mut cfg);
        MiscModel::load_hf(st, &cfg.to_string(), LoadOptions::default()).unwrap()
    }

    fn run(m: &MiscModel, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    fn differs(a: &Kit, b: &Kit) -> bool {
        maxdiff(&run(&open_gguf(a), &TOKS), &run(&open_gguf(b), &TOKS)) > 1e-4
    }

    const FLAVORS: [Flavor; 4] = [
        Flavor::Olmoe,
        Flavor::Arctic,
        Flavor::GraniteMoe,
        Flavor::Glm4Moe,
    ];

    fn basics(m: &MiscModel) {
        let a = run(m, &TOKS);
        assert_eq!(a.len(), V);
        assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-4));
        assert_eq!(a, run(m, &TOKS));
        let mut st = m.new_state();
        let mut last = vec![];
        for t in TOKS {
            last = m.forward_batch(&mut st, &[t]).unwrap();
        }
        assert_eq!(a, last);
        assert_eq!(st.pos, TOKS.len());
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS[..4]).unwrap();
        assert_eq!(m.forward_batch(&mut st, &TOKS[4..]).unwrap(), a);
        assert!(st.bytes() > 0);
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
    }

    #[test]
    fn every_family_runs_finite_deterministic_and_batch_equals_steps() {
        for f in FLAVORS {
            basics(&open_gguf(&Kit::new(f)));
            basics(&open_hf(&Kit::new(f)));
        }
    }

    #[test]
    fn gguf_and_safetensors_give_the_same_logits() {
        // the GGUF of Arctic and Granite is written with permuted q/k rows (interleaved rotary),
        // the folder with the Hugging Face row order and rotate-half: same numbers
        let mut kits = vec![];
        for f in FLAVORS {
            kits.push(Kit::new(f));
        }
        kits.push(Kit {
            shared: true,
            mult: [2.0, 0.3, 0.5, 4.0],
            ..Kit::new(Flavor::GraniteMoe)
        });
        kits.push(Kit {
            tied: true,
            corr: Some(0.5),
            groups: Some((4, 2)),
            scale: 2.5,
            ..Kit::new(Flavor::Glm4Moe)
        });
        kits.push(Kit {
            norm_topk: true,
            clip: 0.3,
            ..Kit::new(Flavor::Olmoe)
        });
        kits.push(Kit {
            dense: false,
            ..Kit::new(Flavor::Arctic)
        });
        for k in kits {
            let g = open_gguf(&k);
            assert_eq!(g.config().interleaved, k.permuted());
            let h = open_hf(&k);
            assert!(!h.config().interleaved);
            assert_eq!(g.moe_layers(), h.moe_layers());
            let (a, b) = (run(&g, &TOKS), run(&h, &TOKS));
            assert!(maxdiff(&a, &b) < 1e-4, "{:?} {}", k.flavor, maxdiff(&a, &b));
        }
    }

    #[test]
    fn olmoe_normalises_the_whole_projection_and_does_not_renormalise_the_router() {
        // the helper: whole-projection norm sees all heads at once, per-head norm each on its own
        let w = vec![1.0f32; 2 * HD];
        let mut t: Vec<f32> = (0..2 * HD)
            .map(|i| if i < HD { 10.0 } else { 0.1 })
            .collect();
        let mut per = t.clone();
        qk_normalise(QkNorm::Whole, &mut t, 2, HD, &w, 0.0);
        qk_normalise(QkNorm::PerHead, &mut per, 2, HD, &[1.0; HD], 0.0);
        assert!((per[HD] - 1.0).abs() < 1e-5, "{}", per[HD]);
        assert!(t[HD] < 0.02 && t[0] > 1.3, "{} {}", t[HD], t[0]);
        // weights that differ along the projection matter (they could not with one weight per head)
        let m = open_gguf(&Kit::new(Flavor::Olmoe));
        assert_eq!(m.config().qk_norm, QkNorm::Whole);
        assert_eq!(m.layers[0].q_norm.as_ref().unwrap().len(), QD);
        assert_eq!(m.layers[0].k_norm.as_ref().unwrap().len(), KD);
        assert!(!m.config().gate.norm);
        assert!(differs(
            &Kit::new(Flavor::Olmoe),
            &Kit {
                qk_w: 2.5,
                ..Kit::new(Flavor::Olmoe)
            }
        ));
        // `norm_topk_prob` changes the mixing weights, and it is off unless the file says so
        assert!(differs(
            &Kit::new(Flavor::Olmoe),
            &Kit {
                norm_topk: true,
                ..Kit::new(Flavor::Olmoe)
            }
        ));
        let on = open_gguf(&Kit {
            norm_topk: true,
            ..Kit::new(Flavor::Olmoe)
        });
        assert!(on.config().gate.norm);
        let logits = [0.3, 1.2, -0.4, 0.9, 0.0, -1.0, 0.5, 0.2];
        let r = route(&logits, None, &m.config().gate);
        assert_eq!(r.len(), 2);
        assert!(r.iter().map(|x| x.1).sum::<f32>() < 0.99);
        let r = route(&logits, None, &on.config().gate);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5);
        // clip_qkv clamps q, k and v
        assert!(differs(
            &Kit::new(Flavor::Olmoe),
            &Kit {
                clip: 0.05,
                ..Kit::new(Flavor::Olmoe)
            }
        ));
    }

    #[test]
    fn arctic_runs_the_dense_residual_in_parallel_with_the_experts() {
        let with = Kit::new(Flavor::Arctic);
        let without = Kit {
            dense: false,
            ..with.clone()
        };
        let m = open_gguf(&with);
        assert!(
            m.layers
                .iter()
                .all(|l| matches!(l.ffn, Ffn::Parallel { .. }))
        );
        assert_eq!(m.moe_layers(), vec![true; L]);
        assert!(m.config().gate.norm && m.config().interleaved);
        let n = open_gguf(&without);
        assert!(n.layers.iter().all(|l| matches!(l.ffn, Ffn::Moe(_))));
        assert!(differs(&with, &without));
        // the two branches have their own norms
        let mut a = Kit::new(Flavor::Arctic);
        a.dense = true;
        let (x, y) = (open_gguf(&a), open_gguf(&a));
        assert_eq!(run(&x, &TOKS), run(&y, &TOKS));
        // a layer's dense branch is x + dense(norm1 x) + moe(norm2 x): check against the pieces
        let l = &x.layers[0];
        let Ffn::Parallel {
            dense,
            moe,
            moe_norm,
        } = &l.ffn
        else {
            panic!()
        };
        let xs: Vec<f32> = (0..H).map(|i| (i as f32 * 0.37).sin()).collect();
        let d = x.mlp(dense, &rms(&xs, &l.ffn_norm, 1e-5)).unwrap();
        let e = x.moe(moe, &rms(&xs, moe_norm, 1e-5)).unwrap();
        assert!(d.iter().any(|v| v.abs() > 1e-3) && e.iter().any(|v| v.abs() > 1e-3));
        // top-2 of 8 with renormalised weights
        assert_eq!(x.config().used(), 2);
        // a checkpoint whose layers lack the residual MLP loads as plain experts
        let d = tmp("ad");
        let p = d.join("m.gguf");
        write_gguf(
            &p,
            &with,
            &["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"],
        );
        let f = GgufFile::open(&p).unwrap();
        let c = MiscConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let m = MiscModel::load(c, &src, LoadOptions::default()).unwrap();
        assert!(m.layers.iter().all(|l| matches!(l.ffn, Ffn::Moe(_))));
        // its experts sit behind the experts' own norm, as in `without`
        close(&run(&m, &TOKS), &run(&n, &TOKS));
    }

    #[test]
    fn granite_multipliers_act_as_documented() {
        let base = Kit::new(Flavor::GraniteMoe);
        let a = run(&open_gguf(&base), &TOKS);
        // the logits divisor is exact
        let b = run(
            &open_gguf(&Kit {
                mult: [1.0, 0.0, 1.0, 4.0],
                ..base.clone()
            }),
            &TOKS,
        );
        for (x, y) in a.iter().zip(&b) {
            assert!((x / 4.0 - y).abs() < 1e-5);
        }
        // an attention multiplier of 1/sqrt(head_dim) is the default
        let c = run(
            &open_gguf(&Kit {
                mult: [1.0, 1.0 / (HD as f32).sqrt(), 1.0, 1.0],
                ..base.clone()
            }),
            &TOKS,
        );
        close(&a, &c);
        // the others change the model
        for mult in [
            [3.0, 0.0, 1.0, 1.0],
            [1.0, 0.9, 1.0, 1.0],
            [1.0, 0.0, 0.4, 1.0],
        ] {
            assert!(
                differs(
                    &base,
                    &Kit {
                        mult,
                        ..base.clone()
                    }
                ),
                "{mult:?}"
            );
        }
        let m = open_gguf(&Kit {
            mult: [3.0, 0.5, 0.25, 8.0],
            ..base.clone()
        });
        let c = m.config();
        assert_eq!(
            (c.embed_scale, c.attn_scale, c.residual_scale, c.logit_scale),
            (3.0, 0.5, 0.25, 8.0)
        );
        // plain files keep the neutral multipliers; the shared expert is optional
        assert_eq!(open_gguf(&base).config().attn_scale, 0.0);
        let sh = Kit {
            shared: true,
            ..base.clone()
        };
        assert!(differs(&base, &sh));
        assert!(open_gguf(&sh).layers[0].ffn.mlps().len() == 1);
        // the Hugging Face default of attention_multiplier is 1.0, the other three also 1.0
        let hf = MiscConfig::from_hf_config(
            r#"{"model_type":"granitemoe","hidden_size":32,"num_hidden_layers":2,
            "num_attention_heads":4,"num_local_experts":4,"num_experts_per_tok":2,
            "intermediate_size":16}"#,
        )
        .unwrap();
        assert_eq!(
            (
                hf.embed_scale,
                hf.attn_scale,
                hf.residual_scale,
                hf.logit_scale
            ),
            (1.0, 1.0, 1.0, 1.0)
        );
    }

    #[test]
    fn glm_has_dense_lead_layers_sigmoid_routing_shared_expert_and_partial_rotary() {
        let k = Kit::new(Flavor::Glm4Moe);
        let m = open_gguf(&k);
        assert_eq!(m.moe_layers(), vec![false, true, true, true]);
        let c = m.config();
        assert_eq!(c.gate.gating, Gating::Sigmoid);
        assert_eq!(
            (c.rot, c.head_dim, c.qk_norm, c.dense_lead),
            (4, HD, QkNorm::PerHead, 1)
        );
        assert!(!c.interleaved);
        assert!(m.layers[1].bq.is_some() && m.layers[1].q_norm.as_ref().unwrap().len() == HD);
        assert!(matches!(m.layers[0].ffn, Ffn::Dense(_)));
        // each of these switches something real
        for other in [
            Kit {
                shared: false,
                ..k.clone()
            },
            Kit {
                sigmoid: false,
                ..k.clone()
            },
            Kit {
                scale: 2.5,
                ..k.clone()
            },
            Kit {
                lead: 2,
                ..k.clone()
            },
            Kit {
                rot: HD,
                ..k.clone()
            },
            Kit {
                glm_qk: false,
                ..k.clone()
            },
            Kit {
                qk_w: 3.0,
                ..k.clone()
            },
            Kit {
                corr: Some(4.0),
                ..k.clone()
            },
            Kit {
                groups: Some((4, 1)),
                ..k.clone()
            },
        ] {
            assert!(differs(&k, &other));
        }
        // a correction bias steers the choice but a constant one changes nothing
        let e = Kit {
            corr: Some(0.0),
            ..k.clone()
        };
        close(&run(&open_gguf(&k), &TOKS), &run(&open_gguf(&e), &TOKS));
        // routing: sigmoid scores, bias only for the choice, groups, normalisation and scale
        let g = Gate {
            gating: Gating::Sigmoid,
            norm: true,
            scale: 2.0,
            used: 2,
            groups: 4,
            groups_used: 2,
        };
        let logits = [3.0f32, 2.5, -1.0, -2.0, 0.5, 0.4, 0.3, 0.2];
        let r = route(&logits, None, &g);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.0).abs() < 1e-4);
        let bias = [0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0];
        let rb = route(&logits, Some(&bias), &g);
        assert_eq!(rb.iter().map(|x| x.0).collect::<Vec<_>>(), [4, 5]);
        let s4 = 1.0 / (1.0 + (-0.5f32).exp());
        let s5 = 1.0 / (1.0 + (-0.4f32).exp());
        assert!((rb[0].1 - 2.0 * s4 / (s4 + s5)).abs() < 1e-4);
        // partial rotary: values past `rot` are not rotated, those before are
        let mut t = vec![1.0f32; 2 * HD];
        m.rotate(&mut t, 2, 5);
        for h in 0..2 {
            assert!(t[h * HD + 4..(h + 1) * HD].iter().all(|v| *v == 1.0));
            assert!(
                t[h * HD..h * HD + 4]
                    .iter()
                    .any(|v| (*v - 1.0).abs() > 1e-3)
            );
        }
        // the trailing multi-token-prediction block is not run
        let d = tmp("nx");
        let p = d.join("m.gguf");
        write_gguf(&p, &k, &[]);
        let mut f = GgufFile::open(&p).unwrap();
        f.gguf
            .meta
            .insert("glm4moe.nextn_predict_layers".into(), Value::U64(1));
        assert_eq!(MiscConfig::from_gguf(&f.gguf).unwrap().layers, L - 1);
    }

    #[test]
    fn quantised_experts_and_tied_embeddings_work() {
        for f in FLAVORS {
            let k = Kit {
                tied: true,
                ..Kit::new(f)
            };
            assert!(run(&open_gguf(&k), &TOKS).iter().all(|v| v.is_finite()));
            let q = run(
                &open_gguf(&Kit {
                    mxfp4: true,
                    ..Kit::new(f)
                }),
                &TOKS,
            );
            let r = run(&open_gguf(&Kit::new(f)), &TOKS);
            let scale = r.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
            assert!(q.iter().all(|v| v.is_finite()));
            assert!(maxdiff(&q, &r) < 0.7 * scale, "{f:?} {}", maxdiff(&q, &r));
        }
    }

    #[test]
    fn missing_or_wrong_tensors_and_bad_configs_are_errors() {
        let load = |k: &Kit, drop: &[&str]| {
            let d = tmp("e");
            let p = d.join("m.gguf");
            write_gguf(&p, k, drop);
            let f = GgufFile::open(&p).unwrap();
            let c = MiscConfig::from_gguf(&f.gguf)?;
            let src: Arc<dyn WeightFile> = Arc::new(f);
            MiscModel::load(c, &src, LoadOptions::default()).map(|_| ())
        };
        for f in FLAVORS {
            let k = Kit::new(f);
            assert!(load(&k, &[]).is_ok(), "{f:?}");
            assert!(load(&k, &["attn_v.weight"]).is_err());
            assert!(load(&k, &["output_norm.weight"]).is_err());
            assert!(load(&k, &["ffn_down_exps.weight"]).is_err());
            if f == Flavor::Arctic {
                // a layer of Arctic without a router is a plain dense layer (moe_layer_frequency > 1)
                assert!(load(&k, &["ffn_gate_inp.weight"]).is_ok());
                continue;
            }
            let e = load(&k, &["ffn_gate_inp.weight"]).unwrap_err().to_string();
            assert!(e.contains("ffn_gate_inp"), "{e}");
        }
        assert!(load(&Kit::new(Flavor::Olmoe), &["attn_q_norm.weight"]).is_err());
        assert!(
            load(
                &Kit {
                    glm_qk: true,
                    ..Kit::new(Flavor::Glm4Moe)
                },
                &["attn_k_norm.weight"]
            )
            .is_err()
        );
        assert!(load(&Kit::new(Flavor::Glm4Moe), &["ffn_gate.weight"]).is_err());
        // metadata
        let d = tmp("m");
        let p = d.join("m.gguf");
        write_gguf(&p, &Kit::new(Flavor::Olmoe), &[]);
        for (key, v) in [
            ("expert_used_count", 99u64),
            ("expert_used_count", 0),
            ("attention.head_count", 3),
            ("rope.dimension_count", 5),
            ("expert_count", 0),
        ] {
            let mut g = GgufFile::open(&p).unwrap().gguf;
            g.meta.insert(format!("olmoe.{key}"), Value::U64(v));
            assert!(MiscConfig::from_gguf(&g).is_err(), "{key}={v}");
        }
        let mut g = GgufFile::open(&p).unwrap().gguf;
        g.meta
            .insert("olmoe.rope.scaling.type".into(), Value::Str("weird".into()));
        assert!(MiscConfig::from_gguf(&g).is_err());
        let mut g = GgufFile::open(&p).unwrap().gguf;
        g.meta
            .insert("general.architecture".into(), Value::Str("llama".into()));
        assert!(MiscConfig::from_gguf(&g).is_err());
        assert!(
            !handles("llama") && handles("olmoe") && handles("glm4moe") && handles_hf("glm4_moe")
        );
        // Hugging Face configs
        for bad in [
            "{",
            "[]",
            "{}",
            r#"{"model_type":"llama"}"#,
            r#"{"model_type":"olmoe"}"#,
            r#"{"model_type":"olmoe","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_experts":4,"num_experts_per_tok":9}"#,
            r#"{"model_type":"olmoe","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_experts":4,"num_experts_per_tok":2,"rope_scaling":{"rope_type":"weird"}}"#,
            r#"{"model_type":"arctic","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"num_local_experts":4,"num_experts_per_tok":2,"moe_layer_frequency":0}"#,
        ] {
            assert!(MiscConfig::from_hf_config(bad).is_err(), "{bad}");
        }
        // a Hugging Face folder with a wrong tensor or without a router
        let k = Kit::new(Flavor::GraniteMoe);
        let dir = tmp("hb");
        write_hf(&dir, &k);
        let cfg = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let wrong = cfg.replace("\"num_local_experts\":8", "\"num_local_experts\":6");
        assert_ne!(wrong, cfg);
        let st = SafeTensors::open(&dir).unwrap();
        assert!(MiscModel::load_hf(st, &wrong, LoadOptions::default()).is_err());
    }

    #[test]
    fn expert_width_comes_from_the_tensors() {
        // the metadata says nothing (Arctic, Granite) or something wrong: the tensor table decides
        for f in [Flavor::Arctic, Flavor::GraniteMoe, Flavor::Olmoe] {
            let m = open_gguf(&Kit::new(f));
            assert_eq!(m.config().ff_exp, DFF);
            assert_eq!(m.layers[0].ffn.moe().unwrap().bank.ff, FF);
            let h = open_hf(&Kit::new(f));
            assert_eq!(h.layers[0].ffn.moe().unwrap().bank.ff, FF);
        }
    }

    /// Accelerator suite: every big matrix runs through a device that is the CPU backend with
    /// whatever the test breaks, and the answer never changes.
    fn accel_suite(mk: impl Fn() -> MiscModel) {
        let mut m = mk();
        let cpu = run(&m, &TOKS);
        let be = Odd::new(usize::MAX, 1.0, None);
        let rep = m.attach_backend(be.clone());
        assert!(rep.active && rep.matrices > 4, "{rep:?}");
        assert!(rep.note.contains("routed experts"), "{rep:?}");
        let before = be.calls.load(Ordering::Relaxed);
        close(&run(&m, &TOKS), &cpu);
        let (n, bytes) = m.resident_experts();
        assert!(n > 0 && bytes > 0, "{n} {bytes}");
        close(&run(&m, &TOKS), &cpu);
        assert_eq!(m.resident_experts(), (n, bytes));
        assert!(be.calls.load(Ordering::Relaxed) - before > TOKS.len() * L);
        assert!(m.accel_failure().is_none());
        // attaching again drops every device copy
        m.attach_backend(Odd::new(usize::MAX, 1.5, None));
        assert_eq!(m.resident_experts(), (0, 0));
        assert_eq!(run(&m, &TOKS), cpu);
        // the device dies midway: same answer from the CPU
        for ok in [3, 20, 60, 150] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            close(&run(&m, &TOKS), &cpu);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
            close(&run(&m, &TOKS), &cpu);
        }
        // a device whose self-check fails is not used
        assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
        // little memory: fewer experts
        let all = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        close(&run(&m, &TOKS), &cpu);
        let (_, b_all) = m.resident_experts();
        let part = m.attach_backend(Odd::new(usize::MAX, 1.0, Some(all.bytes + b_all / 2)));
        assert!(part.active);
        close(&run(&m, &TOKS), &cpu);
        assert!(m.resident_experts().1 <= b_all / 2);
        m.attach_backend(Odd::new(usize::MAX, 1.0, Some(all.bytes)));
        close(&run(&m, &TOKS), &cpu);
        assert_eq!(m.resident_experts().1, 0);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back() {
        for f in FLAVORS {
            accel_suite(|| open_gguf(&Kit::new(f)));
        }
        // fused and per-expert Hugging Face experts take the same road
        accel_suite(|| open_hf(&Kit::new(Flavor::GraniteMoe)));
        accel_suite(|| open_hf(&Kit::new(Flavor::Glm4Moe)));
    }

    // ------------------------------------------------------------------- rope scaling

    #[test]
    fn every_scaling_runs_batch_equals_steps_and_changes_the_model() {
        for sc in Sc::all() {
            for f in FLAVORS {
                let k = Kit {
                    sc: Some(sc.clone()),
                    ..Kit::new(f)
                };
                let m = open_gguf(&k);
                // (the divisors of a baked llama3 arrive with the tensors, at load)
                assert!(!m.rope.spec().is_plain(), "{sc:?}");
                basics(&m);
                basics(&open_hf(&k));
                assert!(differs(&k, &Kit::new(f)), "{f:?} {sc:?} changes nothing");
            }
        }
    }

    #[test]
    fn gguf_and_safetensors_agree_with_every_scaling() {
        // llama3 is baked into rope_freqs.weight in the GGUF and a rope_scaling object in the
        // folder; longrope has its lists as tensors in one and in the config in the other
        for sc in Sc::all() {
            for f in FLAVORS {
                let k = Kit {
                    sc: Some(sc.clone()),
                    ..Kit::new(f)
                };
                let (g, h) = (open_gguf(&k), open_hf(&k));
                let (a, b) = (run(&g, &TOKS), run(&h, &TOKS));
                assert!(maxdiff(&a, &b) < 2e-4, "{f:?} {sc:?} {}", maxdiff(&a, &b));
                // the two tables describe the same rotation (the GGUF one in f32 precision)
                let rot = k.rot;
                for seq in [1, 5, 9] {
                    let (x, y) = (g.rope.at(seq), h.rope.at(seq));
                    assert!((x.1 - y.1).abs() < 1e-5, "{sc:?} {} {}", x.1, y.1);
                    for (p, q) in x.0.iter().zip(&y.0) {
                        assert!((p - q).abs() <= 1e-6 * q.abs(), "{sc:?} {rot}: {p} {q}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_rotation_follows_the_closed_forms() {
        let th = 10_000.0f64;
        let rot = HD;
        let pairs = rot / 2;
        let plain = |i: usize| th.powf(-(2.0 * i as f64) / rot as f64);
        let probe = |k: &Kit, pos: usize| {
            let m = open_gguf(k);
            let mut t = vec![0.0f32; HD];
            for i in 0..pairs {
                (t[i], t[i + pairs]) = (1.0, 0.5);
            }
            m.rotate(&mut t, 1, pos);
            t
        };
        let expect = |inv: &[f64], mscale: f64, pos: usize| {
            let mut t = vec![0.0f32; HD];
            for (i, f) in inv.iter().enumerate() {
                let (s, c) = (pos as f64 * f).sin_cos();
                t[i] = (mscale * (c - 0.5 * s)) as f32;
                t[i + pairs] = (mscale * (s + 0.5 * c)) as f32;
            }
            t
        };
        let olm = |sc| Kit {
            sc: Some(sc),
            ..Kit::new(Flavor::Olmoe)
        };
        for pos in [0usize, 3, 7] {
            // linear
            let inv: Vec<f64> = (0..pairs).map(|i| plain(i) / 4.0).collect();
            close(&probe(&olm(Sc::Linear(4.0)), pos), &expect(&inv, 1.0, pos));
            // yarn: the attention factor scales the whole rotated pair
            let y = probe(&olm(Sc::Yarn(8.0, 8, None)), pos);
            let ms = 1.0 + 0.1 * 8f64.ln();
            let want = |inv: &[f64]| expect(inv, ms, pos);
            let (lo, hi) = (
                (8.0f64 * (8.0 / (32.0 * 2.0 * std::f64::consts::PI)).ln() / (2.0 * th.ln()))
                    .floor()
                    .max(0.0),
                (8.0f64 * (8.0 / (2.0 * std::f64::consts::PI)).ln() / (2.0 * th.ln()))
                    .ceil()
                    .min(7.0),
            );
            let inv: Vec<f64> = (0..pairs)
                .map(|i| {
                    let r = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                    plain(i) / 8.0 * r + plain(i) * (1.0 - r)
                })
                .collect();
            close(&y, &want(&inv));
            // dynamic: nothing changes inside the original window of 4, then the base grows
            let d = probe(&olm(Sc::Dynamic(4.0, 4)), pos);
            let n = (pos + 1) as f64;
            let base = if n > 4.0 {
                th * (4.0 * n / 4.0 - 3.0).powf(rot as f64 / (rot as f64 - 2.0))
            } else {
                th
            };
            let inv: Vec<f64> = (0..pairs)
                .map(|i| base.powf(-(2.0 * i as f64) / rot as f64))
                .collect();
            close(&d, &expect(&inv, 1.0, pos));
        }
        // longrope: 1 / (list_i * theta^(2i/d)) with the long list (window 64 > original 8)
        let l = probe(&olm(Sc::LongRope(8, None)), 5);
        let inv: Vec<f64> = (0..pairs)
            .map(|i| 1.0 / (Sc::long(pairs)[i] * th.powf(2.0 * i as f64 / rot as f64)))
            .collect();
        close(&l, &expect(&inv, 2f64.sqrt(), 5));
        // partial rotary (GLM): scaling acts on the rotated span only
        let g = Kit {
            sc: Some(Sc::Linear(4.0)),
            ..Kit::new(Flavor::Glm4Moe)
        };
        let m = open_gguf(&g);
        assert_eq!(m.config().rot, 4);
        assert_eq!(m.rope.at(1).0.len(), 2);
        let a = m.rope.at(1).0.clone();
        let b = open_gguf(&Kit::new(Flavor::Glm4Moe)).rope.at(1).0.clone();
        assert!((a[1] * 4.0 - b[1]).abs() < 1e-15);
        // the dynamic table is asked for per token, the others are fixed
        let dm = open_gguf(&olm(Sc::Dynamic(4.0, 4)));
        assert_ne!(dm.rope.at(3).0, dm.rope.at(30).0);
        let lm = open_gguf(&olm(Sc::Linear(4.0)));
        assert_eq!(lm.rope.at(3).0, lm.rope.at(30).0);
    }

    #[test]
    fn scaling_is_consistent_between_prefill_and_decode_and_with_the_cpu() {
        // prefill in two pieces equals one piece equals token by token, for every scaling
        for sc in Sc::all() {
            let m = open_gguf(&Kit {
                sc: Some(sc.clone()),
                ..Kit::new(Flavor::Olmoe)
            });
            let a = run(&m, &TOKS);
            let mut st = m.new_state();
            m.forward_batch(&mut st, &TOKS[..3]).unwrap();
            assert_eq!(m.forward_batch(&mut st, &TOKS[3..]).unwrap(), a, "{sc:?}");
        }
        for (f, sc) in [
            (Flavor::Olmoe, Sc::Yarn(8.0, 8, None)),
            (Flavor::GraniteMoe, Sc::Dynamic(4.0, 4)),
            (Flavor::Glm4Moe, Sc::Llama3(8.0, 1.0, 4.0, 8)),
            (Flavor::Arctic, Sc::LongRope(8, None)),
        ] {
            accel_suite(|| {
                open_gguf(&Kit {
                    sc: Some(sc.clone()),
                    ..Kit::new(f)
                })
            });
        }
        accel_suite(|| {
            open_hf(&Kit {
                sc: Some(Sc::Yarn(8.0, 8, Some(1.3))),
                ..Kit::new(Flavor::GraniteMoe)
            })
        });
    }

    #[test]
    fn bad_scaling_is_a_clean_error() {
        // longrope declared in a GGUF whose lists are missing
        let k = Kit {
            sc: Some(Sc::LongRope(8, None)),
            ..Kit::new(Flavor::Olmoe)
        };
        let d = tmp("lr");
        let p = d.join("m.gguf");
        write_gguf(&p, &k, &["rope_factors_long.weight"]);
        let f = GgufFile::open(&p).unwrap();
        let c = MiscConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let e = MiscModel::load(c, &src, LoadOptions::default())
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("rope_factors"), "{e}");
        // a rope_freqs.weight of the wrong length
        let d = tmp("rf");
        let p = d.join("m.gguf");
        write_gguf(
            &p,
            &Kit {
                sc: Some(Sc::Llama3(8.0, 1.0, 4.0, 8)),
                ..Kit::new(Flavor::Olmoe)
            },
            &[],
        );
        let mut f = GgufFile::open(&p).unwrap();
        f.gguf
            .meta
            .insert("olmoe.rope.dimension_count".into(), Value::U64(4));
        let c = MiscConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        assert!(MiscModel::load(c, &src, LoadOptions::default()).is_err());
        // Hugging Face: lists of the wrong length for the rotated width
        let bad = r#"{"model_type":"olmoe","hidden_size":32,"num_hidden_layers":2,
            "num_attention_heads":4,"num_experts":4,"num_experts_per_tok":2,
            "rope_scaling":{"rope_type":"longrope","short_factor":[1.0],"long_factor":[1.0],
            "original_max_position_embeddings":16}}"#;
        assert!(MiscConfig::from_hf_config(bad).is_err());
        // parsed settings reach the configuration
        let good = bad.replace("[1.0]", "[1.0,1.0,1.0,1.0]");
        let c = MiscConfig::from_hf_config(
            &good.replace("\"num_experts\"", "\"head_dim\":8,\"num_experts\""),
        )
        .unwrap();
        assert_eq!(c.rope.kind, crate::ropescale::Kind::LongRope);
    }

    // -------------------------------------------------------------- rotary row order

    #[test]
    fn interleaving_is_detected_from_the_architecture_and_can_be_overridden() {
        for (f, want) in [
            (Flavor::Olmoe, false),
            (Flavor::Arctic, true),
            (Flavor::GraniteMoe, true),
            (Flavor::Glm4Moe, false),
        ] {
            assert_eq!(rope_interleaved_default(f), want);
            let k = Kit::new(f);
            assert_eq!(open_gguf(&k).config().interleaved, want, "{f:?}");
            // the environment value wins over everything
            assert!(open_gguf_env(&k, Some("1")).config().interleaved);
            assert!(!open_gguf_env(&k, Some("0")).config().interleaved);
            assert_eq!(open_gguf_env(&k, Some("auto")).config().interleaved, want);
            assert_eq!(open_gguf_env(&k, Some("")).config().interleaved, want);
            // the metadata key beats the architecture's convention, the environment beats the key
            let k = Kit {
                ilv_meta: Some(!want),
                ..k
            };
            assert_eq!(open_gguf(&k).config().interleaved, !want);
            assert_eq!(
                open_gguf_env(&k, Some(if want { "1" } else { "0" }))
                    .config()
                    .interleaved,
                want
            );
        }
        assert_eq!(parse_interleaved_override(None).unwrap(), None);
        assert_eq!(
            parse_interleaved_override(Some(" TRUE ")).unwrap(),
            Some(true)
        );
        assert_eq!(
            parse_interleaved_override(Some("neox")).unwrap(),
            Some(false)
        );
        assert!(parse_interleaved_override(Some("2")).is_err());
        let d = tmp("ev");
        let p = d.join("m.gguf");
        write_gguf(&p, &Kit::new(Flavor::Arctic), &[]);
        let f = GgufFile::open(&p).unwrap();
        assert!(MiscConfig::from_gguf_with(&f.gguf, Some("maybe")).is_err());
    }

    #[test]
    fn a_gguf_with_unpermuted_rows_runs_right_with_the_override() {
        // a converter that left the rows alone: auto-detection assumes llama.cpp's permutation and is
        // wrong, `CORBUL_ROPE_INTERLEAVED=0` (or the metadata key) repairs it
        for f in [Flavor::Arctic, Flavor::GraniteMoe] {
            let k = Kit {
                unpermuted: true,
                ..Kit::new(f)
            };
            let hf = run(&open_hf(&k), &TOKS);
            let auto = run(&open_gguf(&k), &TOKS);
            assert!(
                maxdiff(&auto, &hf) > 1e-4,
                "{f:?} auto-detection cannot know"
            );
            let fixed = run(&open_gguf_env(&k, Some("0")), &TOKS);
            assert!(maxdiff(&fixed, &hf) < 1e-4, "{f:?}");
            let keyed = run(
                &open_gguf(&Kit {
                    ilv_meta: Some(false),
                    ..k.clone()
                }),
                &TOKS,
            );
            assert!(maxdiff(&keyed, &hf) < 1e-4);
        }
        // and the other way round: forcing pairs on an OLMoE file written with permuted rows
        // (the rows are only permuted for the families that rotate pairs, so build one by hand)
        let k = Kit::new(Flavor::Olmoe);
        assert!(differs_env(&k, "1"));
    }
    fn differs_env(k: &Kit, env: &str) -> bool {
        maxdiff(
            &run(&open_gguf(k), &TOKS),
            &run(&open_gguf_env(k, Some(env)), &TOKS),
        ) > 1e-4
    }

    // -------------------------------------------------------- Arctic, GLM, aliases, Granite

    #[test]
    fn arctic_with_moe_layer_frequency_uses_dense_mlps_between_the_expert_layers() {
        for dense in [true, false] {
            let k = Kit {
                every: 2,
                dense,
                ..Kit::new(Flavor::Arctic)
            };
            let (g, h) = (open_gguf(&k), open_hf(&k));
            assert_eq!(g.moe_layers(), vec![false, true, false, true]);
            assert_eq!(h.moe_layers(), g.moe_layers());
            assert!(matches!(g.layers[0].ffn, Ffn::Dense(_)));
            assert!(matches!(h.layers[2].ffn, Ffn::Dense(_)));
            assert_eq!(h.config().moe_every, 2);
            assert!(h.config().layer_has_experts(1));
            assert!(!h.config().layer_has_experts(2));
            let (a, b) = (run(&g, &TOKS), run(&h, &TOKS));
            assert!(maxdiff(&a, &b) < 1e-4, "{}", maxdiff(&a, &b));
            basics(&g);
            basics(&h);
            assert!(differs(
                &k,
                &Kit {
                    every: 1,
                    ..k.clone()
                }
            ));
        }
        // frequency 3: the experts sit on layer 2 only
        let k = Kit {
            every: 3,
            ..Kit::new(Flavor::Arctic)
        };
        assert_eq!(open_hf(&k).moe_layers(), vec![false, false, true, false]);
        assert_eq!(open_gguf(&k).moe_layers(), vec![false, false, true, false]);
        // the experts of dense layers are never read: the device holds only the MoE layers
        accel_suite(|| {
            open_gguf(&Kit {
                every: 2,
                ..Kit::new(Flavor::Arctic)
            })
        });
    }

    #[test]
    fn glm_next_token_blocks_are_parsed_exposed_and_never_run() {
        let plain = Kit::new(Flavor::Glm4Moe);
        let k = Kit {
            nextn: 1,
            ..plain.clone()
        };
        let (g, h) = (open_gguf(&k), open_hf(&k));
        for m in [&g, &h] {
            assert_eq!((m.config().layers, m.config().nextn), (L, 1));
            assert_eq!(m.nextn().len(), 1);
            let n = &m.nextn()[0];
            assert_eq!(n.layer, L);
            assert_eq!(n.eh_proj.len(), H * 2 * H);
            assert_eq!((n.enorm.len(), n.hnorm.len()), (H, H));
            assert_eq!(n.shared_head_norm.as_ref().unwrap().len(), H);
            assert_eq!(n.shared_head.as_ref().unwrap().len(), V * H);
            assert_eq!(n.embed.as_ref().unwrap().len(), V * H);
            basics(m);
        }
        // the logits are those of the model without the blocks
        close(&run(&g, &TOKS), &run(&open_gguf(&plain), &TOKS));
        close(&run(&h, &TOKS), &run(&open_hf(&plain), &TOKS));
        assert!(open_gguf(&plain).nextn().is_empty());
        // a block with a missing or wrong tensor is skipped, the model still loads
        let d = tmp("nn");
        let p = d.join("m.gguf");
        write_gguf(&p, &k, &["nextn.eh_proj.weight"]);
        let f = GgufFile::open(&p).unwrap();
        let c = MiscConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let m = MiscModel::load(c, &src, LoadOptions::default()).unwrap();
        assert!(m.nextn().is_empty());
        close(&run(&m, &TOKS), &run(&open_gguf(&plain), &TOKS));
        // a bigger count than the file holds does not break anything
        let d = tmp("n2");
        let p = d.join("m.gguf");
        write_gguf(&p, &plain, &[]);
        let mut f = GgufFile::open(&p).unwrap();
        f.gguf
            .meta
            .insert("glm4moe.nextn_predict_layers".into(), Value::U64(1));
        f.gguf
            .meta
            .insert("glm4moe.block_count".into(), Value::U64(L as u64 + 1));
        let c = MiscConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let m = MiscModel::load(c, &src, LoadOptions::default()).unwrap();
        assert!(m.nextn().is_empty() && m.config().layers == L);
    }

    #[test]
    fn glm_shared_expert_gate_is_used_when_the_checkpoint_has_one() {
        // GLM-4.5 itself has none (the shared expert is always on at weight 1); a checkpoint of
        // the family that carries `shared_expert_gate` gets the sigmoid gate
        let plain = Kit::new(Flavor::Glm4Moe);
        let gated = Kit {
            shared_gate: true,
            ..plain.clone()
        };
        let (g, h) = (open_gguf(&gated), open_hf(&gated));
        let moe = g.layers[1].ffn.moe().unwrap();
        assert!(moe.shared.is_some() && moe.shared_gate.is_some());
        assert!(
            open_gguf(&plain).layers[1]
                .ffn
                .moe()
                .unwrap()
                .shared_gate
                .is_none()
        );
        assert!(differs(&plain, &gated));
        assert!(maxdiff(&run(&g, &TOKS), &run(&h, &TOKS)) < 1e-4);
        // the gate multiplies the shared expert: a hugely negative gate silences it
        let xs: Vec<f32> = (0..H).map(|i| (i as f32 * 0.37).sin()).collect();
        let m = g.layers[1].ffn.moe().unwrap();
        let z: f32 = m
            .shared_gate
            .as_ref()
            .unwrap()
            .iter()
            .zip(&xs)
            .map(|(a, b)| a * b)
            .sum();
        let sig = 1.0 / (1.0 + (-z).exp());
        let routed_and_shared = g.moe(m, &xs).unwrap();
        let shared = g.mlp(m.shared.as_ref().unwrap(), &xs).unwrap();
        let off = Moe {
            router: m.router.clone(),
            corr: m.corr.clone(),
            bank: Bank {
                src: m.bank.src.clone(),
                layout: layout(g.config(), 1),
                hidden: H,
                ff: m.bank.ff,
                opts: m.bank.opts,
            },
            shared: None,
            shared_gate: None,
            cache: LruCache::default(),
        };
        let routed = g.moe(&off, &xs).unwrap();
        for i in 0..H {
            assert!((routed_and_shared[i] - routed[i] - sig * shared[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn glm_4_5v_text_tower_naming_and_architecture_aliases() {
        let base = Kit::new(Flavor::Glm4Moe);
        let want = run(&open_gguf(&base), &TOKS);
        // the config says glm4v_moe and nests the text config
        let vl = Kit {
            vl: true,
            vl_cfg: true,
            ..base.clone()
        };
        let m = open_hf(&vl);
        assert_eq!(m.config().names, Names::HfVl);
        close(&run(&m, &TOKS), &want);
        basics(&m);
        // the config looks like plain glm4_moe but the tensors are under model.language_model.
        let m = open_hf(&Kit {
            vl: true,
            ..base.clone()
        });
        assert_eq!(m.config().names, Names::HfVl);
        close(&run(&m, &TOKS), &want);
        // MTP tensors follow the same prefix
        let m = open_hf(&Kit {
            vl: true,
            vl_cfg: true,
            nextn: 1,
            ..base.clone()
        });
        assert_eq!(m.nextn().len(), 1);
        accel_suite(|| {
            open_hf(&Kit {
                vl: true,
                vl_cfg: true,
                ..base.clone()
            })
        });
        // aliases
        for a in [
            "olmoe",
            "arctic",
            "granitemoe",
            "granitemoeshared",
            "granite_moe",
            "glm4moe",
            "glm4_moe",
            "glm4v_moe",
        ] {
            assert!(handles(a) && handles_hf(a), "{a}");
        }
        for a in ["qwen3moe", "llama", "glm4", "granite"] {
            assert!(!handles(a), "{a}");
        }
        // a GGUF under the `granitemoeshared` name (what llama.cpp writes for the shared variant)
        let k = Kit {
            shared: true,
            arch_name: Some("granitemoeshared"),
            ..Kit::new(Flavor::GraniteMoe)
        };
        let m = open_gguf(&k);
        assert_eq!(m.config().flavor, Flavor::GraniteMoe);
        assert_eq!(m.layers[0].ffn.mlps().len(), 1);
        assert!(m.config().interleaved);
        let canon = Kit {
            arch_name: None,
            ..k
        };
        close(&run(&m, &TOKS), &run(&open_gguf(&canon), &TOKS));
    }

    #[test]
    fn granite_attention_multiplier_defaults_differ_between_gguf_and_hugging_face() {
        // llama.cpp: no `attention.scale` key -> the usual 1/sqrt(head_dim);
        // Hugging Face: no `attention_multiplier` key -> 1.0 (the config class default), which is
        // *not* 1/sqrt(head_dim). Converters always write the key, so real files agree; a
        // hand-made config that leaves it out does not.
        let k = Kit::new(Flavor::GraniteMoe);
        let gguf_default = open_gguf(&k);
        assert_eq!(gguf_default.config().attn_scale, 0.0);
        let hf_default = open_hf_cfg(&k, |c| {
            c.as_object_mut().unwrap().remove("attention_multiplier");
        });
        assert_eq!(hf_default.config().attn_scale, 1.0);
        let (a, b) = (run(&gguf_default, &TOKS), run(&hf_default, &TOKS));
        assert!(
            maxdiff(&a, &b) > 1e-4,
            "the two defaults are different models"
        );
        // each default equals the other side with its value written out
        let explicit = Kit {
            mult: [1.0, 1.0, 1.0, 1.0],
            ..k.clone()
        };
        close(&run(&open_gguf(&explicit), &TOKS), &b);
        let hf_inv = open_hf_cfg(&k, |c| {
            c["attention_multiplier"] = (1.0 / (HD as f64).sqrt()).into();
        });
        close(&run(&hf_inv, &TOKS), &a);
        // the shared-expert variant behaves the same
        let sh = Kit {
            shared: true,
            ..k.clone()
        };
        assert_eq!(open_gguf(&sh).config().attn_scale, 0.0);
    }
}
