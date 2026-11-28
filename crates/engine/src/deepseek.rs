//! DeepSeek-V2 / V3 and Kimi-K2 (GGUF architecture `deepseek2`), as an own model.
//!
//! * attention is multi-head latent attention in its absorbed form (see [`crate::mla`], which is
//!   the oracle in the tests): per token only the normalised latent (`kv_lora_rank`) and the
//!   rotated shared rotary key (`qk_rope`) are cached, `W_UK` is folded into the query and `W_UV`
//!   into the output, per head;
//! * the first `leading_dense_block_count` layers have a dense SwiGLU MLP, the following ones a
//!   mixture of experts: always-on shared experts plus routed experts chosen by sigmoid or softmax
//!   gating, an optional selection bias (`exp_probs_b`, used to pick but not to weigh), optional
//!   group-limited selection, optional renormalisation of the chosen weights and a scale;
//! * YaRN rotary embeddings on the rotary part only, adjacent-pair rotation, softmax scale times
//!   `mscale²`; RMSNorm everywhere;
//! * trailing multi-token-prediction layers (`nextn_predict_layers`) are not loaded.
//!
//! Every large matrix (attention projections, per-head absorbed `k_b`/`v_b`, dense MLPs, shared
//! experts, routed experts, the head) goes through [`Accel`] with the CPU as the fall-back; routed
//! experts are read one at a time from the file (kept quantised) and live in a bounded per-layer
//! cache of experts that are also resident on the device while it has memory.
//!
//! Written from the published architecture. Checked on small synthetic models and against
//! `mla.rs`; **not** compared with a real DeepSeek / Kimi file, and not run on a real GPU.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::backend::Backend;
use crate::gguf::{Gguf, Value};
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight};
use crate::ops::{rmsnorm, silu_mul, softmax};
use std::sync::Arc;

#[derive(Debug)]
pub enum DeepSeekError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for DeepSeekError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeepSeekError::Config(s) | DeepSeekError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for DeepSeekError {}
fn load_err(e: impl std::fmt::Display) -> DeepSeekError {
    DeepSeekError::Load(e.to_string())
}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(
        arch,
        "deepseek2" | "deepseek_v2" | "deepseek_v3" | "deepseek3" | "kimi_k2" | "kimi-k2"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    Softmax,
    Sigmoid,
}

/// How the routed experts of one MoE layer are chosen and weighed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    pub gating: Gating,
    /// divide the chosen weights by their sum
    pub norm: bool,
    /// multiply the (normalised) weights by this
    pub scale: f32,
    pub used: usize,
    pub groups: usize,
    pub groups_used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    pub original: f64,
    /// `mscale_all_dim` of the Hugging Face config (llama.cpp: `rope.scaling.yarn_log_multiplier`)
    pub log_mul: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeekConfig {
    /// layers that are run (multi-token-prediction tail layers excluded)
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub q_lora: Option<usize>,
    pub kv_lora: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_head: usize,
    pub context: usize,
    pub eps: f32,
    pub theta: f64,
    pub yarn: Option<Yarn>,
    pub dense_ff: usize,
    pub dense_lead: usize,
    pub experts: usize,
    pub exp_ff: usize,
    pub shared: usize,
    pub gate: Gate,
}

impl DeepSeekConfig {
    pub fn from_gguf(g: &Gguf) -> Result<DeepSeekConfig, DeepSeekError> {
        let arch = g.architecture().unwrap_or("deepseek2").to_string();
        let cfg_err = |k: &str| DeepSeekError::Config(format!("{arch}.{k} is missing"));
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .map(|v| v as usize)
                .ok_or_else(|| cfg_err(k))
        };
        let opt = |k: &str| g.get_u64(k).filter(|v| *v > 0).map(|v| v as usize);
        let flag = |k: &str| {
            g.meta.get(&format!("{arch}.{k}")).map(|v| match v {
                Value::Bool(b) => *b,
                o => o.as_u64().unwrap_or(0) != 0,
            })
        };
        let total = need("block_count")?;
        let hidden = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        let rope = need("rope.dimension_count")?;
        let kv_lora = need("attention.kv_lora_rank")?;
        // newer files store the absorbed key size in key_length and the real one in *_mla
        let kl = opt("attention.key_length_mla")
            .or_else(|| opt("attention.key_length"))
            .ok_or_else(|| cfg_err("attention.key_length"))?;
        let v_head = opt("attention.value_length_mla")
            .or_else(|| opt("attention.value_length"))
            .ok_or_else(|| cfg_err("attention.value_length"))?;
        if kl <= rope || !rope.is_multiple_of(2) {
            return Err(DeepSeekError::Config(format!(
                "key size {kl} / rotary size {rope} do not fit"
            )));
        }
        let nope = kl - rope;
        let nextn = g.get_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let layers = total.saturating_sub(nextn);
        let dense_lead = (g.get_u64("leading_dense_block_count").unwrap_or(0) as usize).min(layers);
        let experts = g.get_u64("expert_count").unwrap_or(0) as usize;
        let used = g.get_u64("expert_used_count").unwrap_or(0) as usize;
        if layers == 0
            || layers > 512
            || hidden > 1 << 16
            || heads > 1 << 10
            || experts > 4096
            || kv_lora > 1 << 14
            || kl > 1 << 12
            || v_head > 1 << 12
        {
            return Err(DeepSeekError::Config("implausible model size".into()));
        }
        let moe_layers = layers > dense_lead;
        if moe_layers && (experts == 0 || used == 0 || used > experts) {
            return Err(DeepSeekError::Config(
                "the model has mixture-of-experts layers but no valid expert counts".into(),
            ));
        }
        let groups = opt("expert_group_count").unwrap_or(1);
        let groups_used = opt("expert_group_used_count").unwrap_or(groups);
        if groups_used > groups || (experts > 0 && groups > 1 && !experts.is_multiple_of(groups)) {
            return Err(DeepSeekError::Config(
                "expert group counts do not fit the number of experts".into(),
            ));
        }
        let gating = match g.get_u64("expert_gating_func") {
            Some(2) => Gating::Sigmoid,
            Some(1) | None => Gating::Softmax,
            Some(o) => {
                return Err(DeepSeekError::Config(format!(
                    "unknown expert gating function {o}"
                )));
            }
        };
        let yarn = g
            .get_f64("rope.scaling.factor")
            .filter(|f| *f > 1.0)
            .filter(|_| {
                g.meta
                    .get(&format!("{arch}.rope.scaling.type"))
                    .and_then(Value::as_str)
                    .is_none_or(|t| t == "yarn")
            })
            .map(|factor| Yarn {
                factor,
                original: g
                    .get_u64("rope.scaling.original_context_length")
                    .unwrap_or(4096)
                    .max(1) as f64,
                log_mul: g.get_f64("rope.scaling.yarn_log_multiplier").unwrap_or(1.0),
            });
        let dense_ff = opt("feed_forward_length").unwrap_or(0);
        if dense_lead > 0 && dense_ff == 0 {
            return Err(cfg_err("feed_forward_length"));
        }
        let exp_ff = opt("expert_feed_forward_length").unwrap_or(0);
        if moe_layers && exp_ff == 0 {
            return Err(cfg_err("expert_feed_forward_length"));
        }
        Ok(DeepSeekConfig {
            layers,
            hidden,
            heads,
            q_lora: opt("attention.q_lora_rank"),
            kv_lora,
            nope,
            rope,
            v_head,
            context: g.get_u64("context_length").unwrap_or(163_840) as usize,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6) as f32,
            theta: g.get_f64("rope.freq_base").unwrap_or(10_000.0),
            yarn,
            dense_ff,
            dense_lead,
            experts,
            exp_ff,
            shared: g.get_u64("expert_shared_count").unwrap_or(0) as usize,
            gate: Gate {
                gating,
                norm: flag("expert_weights_norm").unwrap_or(false),
                scale: g.get_f64("expert_weights_scale").unwrap_or(1.0) as f32,
                used,
                groups,
                groups_used,
            },
        })
    }

    fn q_head(&self) -> usize {
        self.nope + self.rope
    }
}

/// Choose the routed experts for one token: `(expert, weight)` pairs.
///
/// Scores are the sigmoid (or softmax) of the router logits. Selection uses the scores plus the
/// optional `bias`, the weights use the scores alone. With several groups only the best
/// `groups_used` groups compete: a group counts by the sum of its two best selection scores when
/// there is a bias (DeepSeek-V3) and by its best one otherwise (DeepSeek-V2).
pub fn route(logits: &[f32], bias: Option<&[f32]>, g: &Gate) -> Vec<(usize, f32)> {
    let n = logits.len();
    let mut probs = logits.to_vec();
    match g.gating {
        Gating::Sigmoid => probs
            .iter_mut()
            .for_each(|v| *v = 1.0 / (1.0 + (-*v).exp())),
        Gating::Softmax => softmax(&mut probs),
    }
    let sel: Vec<f32> = match bias {
        Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
        None => probs.clone(),
    };
    let mut allowed = vec![true; n];
    if g.groups > 1 && g.groups_used < g.groups && n.is_multiple_of(g.groups) {
        let gs = n / g.groups;
        let score = |gr: usize| {
            let mut s: Vec<f32> = sel[gr * gs..(gr + 1) * gs].to_vec();
            s.sort_by(|a, b| b.total_cmp(a));
            if bias.is_some() && gs >= 2 {
                s[0] + s[1]
            } else {
                s[0]
            }
        };
        let mut order: Vec<usize> = (0..g.groups).collect();
        let sc: Vec<f32> = order.iter().map(|&i| score(i)).collect();
        order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
        allowed = vec![false; n];
        for &gr in order.iter().take(g.groups_used) {
            allowed[gr * gs..(gr + 1) * gs].fill(true);
        }
    }
    let mut idx: Vec<usize> = (0..n).filter(|&i| allowed[i]).collect();
    idx.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
    idx.truncate(g.used);
    let mut w: Vec<f32> = idx.iter().map(|&i| probs[i]).collect();
    if g.norm {
        let z = w.iter().sum::<f32>().max(6.103_515_6e-5);
        w.iter_mut().for_each(|v| *v /= z);
    }
    idx.into_iter()
        .zip(w)
        .map(|(i, w)| (i, w * g.scale))
        .collect()
}

// ------------------------------------------------------------------------------------ weights

struct Mlp {
    gate: Weight,
    up: Weight,
    down: Weight,
    ff: usize,
}
impl Mlp {
    fn items<'a>(&'a self, h: usize, v: &mut Vec<Item<'a>>) {
        v.extend([
            Item::new(&self.gate, h, false),
            Item::new(&self.up, h, false),
            Item::new(&self.down, self.ff, false),
        ]);
    }
}

enum QProj {
    Lora {
        a: Weight,
        norm: Vec<f32>,
        b: Weight,
        rank: usize,
    },
    Full(Weight),
}

struct Attn {
    q: QProj,
    kv_a: Weight,
    kv_a_norm: Vec<f32>,
    /// per head, `kv_lora × nope`: `q_nope → q_absorbed`
    kb: Vec<Weight>,
    /// per head, `v_head × kv_lora`: `context → head output`
    vb: Vec<Weight>,
    o: Weight,
}

struct Bank {
    src: Arc<dyn WeightFile>,
    gate: String,
    up: String,
    down: String,
    hidden: usize,
    ff: usize,
    mmap: bool,
}
impl Bank {
    fn weight(
        &self,
        name: &str,
        start: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Weight, DeepSeekError> {
        slice_weight(&self.src, name, start, rows, cols, self.mmap).map_err(DeepSeekError::Load)
    }
    fn get(&self, e: usize) -> Result<Expert, DeepSeekError> {
        let (h, ff) = (self.hidden, self.ff);
        Ok(Expert {
            gate: self.weight(&self.gate, e * ff * h, ff, h)?,
            up: self.weight(&self.up, e * ff * h, ff, h)?,
            down: self.weight(&self.down, e * h * ff, h, ff)?,
            dev: [None, None, None],
        })
    }
}
struct Expert {
    gate: Weight,
    up: Weight,
    down: Weight,
    dev: [Option<Resident>; 3],
}

struct Moe {
    router: Vec<f32>,
    bias: Option<Vec<f32>>,
    bank: Bank,
    cache: LruCache<Expert>,
    shared: Option<Mlp>,
}
enum Ffn {
    Dense(Mlp),
    Moe(Box<Moe>),
}

struct Layer {
    attn_norm: Vec<f32>,
    attn: Attn,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

pub struct DeepSeekModel {
    cfg: DeepSeekConfig,
    embed: Weight,
    head: Option<Weight>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    vocab: usize,
    freqs: Vec<f64>,
    scale: f32,
    accel: Option<Accel>,
}

#[derive(Default, Clone)]
struct LCache {
    latent: Vec<f32>,
    k_pe: Vec<f32>,
    len: usize,
}
pub struct DeepSeekState {
    caches: Vec<LCache>,
    pub pos: usize,
}
impl DeepSeekState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.latent.len() + c.k_pe.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, DeepSeekError> {
    let v = src
        .read(name)
        .map_err(|_| DeepSeekError::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(DeepSeekError::Load(format!(
            "{name}: {} values, expected {n}",
            v.len()
        )));
    }
    Ok(v)
}
fn mat(
    src: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
    o: LoadOptions,
) -> Result<Weight, DeepSeekError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    if w.len() != rows * cols {
        return Err(DeepSeekError::Load(format!(
            "{name}: {} values, expected {rows} x {cols}",
            w.len()
        )));
    }
    Ok(w)
}
fn mlp(
    s: &dyn TensorSource,
    p: &dyn Fn(&str) -> String,
    sfx: &str,
    h: usize,
    ff: usize,
    o: LoadOptions,
) -> Result<Mlp, DeepSeekError> {
    Ok(Mlp {
        gate: mat(s, &p(&format!("ffn_gate{sfx}.weight")), ff, h, o)?,
        up: mat(s, &p(&format!("ffn_up{sfx}.weight")), ff, h, o)?,
        down: mat(s, &p(&format!("ffn_down{sfx}.weight")), h, ff, o)?,
        ff,
    })
}
/// Element count of a tensor when the file can tell (so slices are checked against the whole).
fn elements(s: &dyn TensorSource, name: &str) -> Option<usize> {
    s.infos()
        .iter()
        .find(|i| i.name == name)
        .and_then(|i| i.elements())
        .map(|e| e as usize)
}

/// Per-head absorbed key and value up-projections of layer `i`. llama.cpp stores `attn_k_b`
/// transposed (per head `kv_lora × nope`) and `attn_v_b` as `v_head × kv_lora`; older files carry
/// the combined Hugging Face `attn_kv_b` (per head `nope + v_head` rows of `kv_lora`).
fn heads(
    src: &Arc<dyn WeightFile>,
    c: &DeepSeekConfig,
    i: usize,
    o: LoadOptions,
) -> Result<(Vec<Weight>, Vec<Weight>), DeepSeekError> {
    let s: &dyn TensorSource = src.as_ref();
    let (nh, kv, n, v) = (c.heads, c.kv_lora, c.nope, c.v_head);
    let (kn, vn, cn) = (
        format!("blk.{i}.attn_k_b.weight"),
        format!("blk.{i}.attn_v_b.weight"),
        format!("blk.{i}.attn_kv_b.weight"),
    );
    if s.has(&kn) && s.has(&vn) {
        for (name, want) in [(&kn, nh * kv * n), (&vn, nh * v * kv)] {
            if elements(s, name).is_some_and(|e| e != want) {
                return Err(DeepSeekError::Load(format!(
                    "{name} does not have {want} values"
                )));
            }
        }
        let mut kb = Vec::with_capacity(nh);
        let mut vb = Vec::with_capacity(nh);
        for h in 0..nh {
            kb.push(
                slice_weight(src, &kn, h * kv * n, kv, n, o.mmap).map_err(DeepSeekError::Load)?,
            );
            vb.push(
                slice_weight(src, &vn, h * v * kv, v, kv, o.mmap).map_err(DeepSeekError::Load)?,
            );
        }
        return Ok((kb, vb));
    }
    let all = load_weight(s, &cn, o).map_err(load_err)?.to_f32();
    let per = n + v;
    if all.len() != nh * per * kv {
        return Err(DeepSeekError::Load(format!(
            "{cn}: {} values, expected {}",
            all.len(),
            nh * per * kv
        )));
    }
    let (mut kb, mut vb) = (Vec::with_capacity(nh), Vec::with_capacity(nh));
    for h in 0..nh {
        let blk = &all[h * per * kv..(h + 1) * per * kv];
        let mut t = vec![0.0f32; kv * n];
        for r in 0..n {
            for j in 0..kv {
                t[j * n + r] = blk[r * kv + j];
            }
        }
        kb.push(Weight::Dense(t));
        vb.push(Weight::Dense(blk[n * kv..].to_vec()));
    }
    Ok((kb, vb))
}

/// Inverse frequencies of the rotating pairs, with YaRN's blend of interpolated and original ones.
fn rope_freqs(cfg: &DeepSeekConfig) -> Vec<f64> {
    use crate::simd::rmath::{ln64, powf64};
    let d = cfg.rope;
    let extra: Vec<f64> = (0..d / 2)
        .map(|i| powf64(cfg.theta, -(2.0 * i as f64) / d as f64))
        .collect();
    let Some(y) = &cfg.yarn else { return extra };
    let corr = |rot: f64| {
        d as f64 * ln64(y.original / (rot * 2.0 * std::f64::consts::PI)) / (2.0 * ln64(cfg.theta))
    };
    let low = corr(32.0).floor().max(0.0);
    let high = corr(1.0).ceil().min(d as f64 - 1.0);
    let high = if (high - low).abs() < f64::EPSILON {
        high + 0.001
    } else {
        high
    };
    (0..d / 2)
        .map(|i| {
            let mask = 1.0 - ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let inter = extra[i] / y.factor;
            inter * (1.0 - mask) + extra[i] * mask
        })
        .collect()
}

impl DeepSeekModel {
    pub fn load(
        cfg: DeepSeekConfig,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<DeepSeekModel, DeepSeekError> {
        let s: &dyn TensorSource = src.as_ref();
        let (h, nh, kv, rp) = (cfg.hidden, cfg.heads, cfg.kv_lora, cfg.rope);
        let embed = load_weight(s, "token_embd.weight", o).map_err(load_err)?;
        if embed.is_empty() || !embed.len().is_multiple_of(h) {
            return Err(DeepSeekError::Load(
                "token_embd.weight does not fill rows of the hidden size".into(),
            ));
        }
        let vocab = embed.len() / h;
        let head = if s.has("output.weight") {
            Some(mat(s, "output.weight", vocab, h, o)?)
        } else {
            None
        };
        let final_norm = vec1(s, "output_norm.weight", h)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| format!("blk.{i}.{p}");
            let q = match cfg.q_lora {
                Some(r) => QProj::Lora {
                    a: mat(s, &n("attn_q_a.weight"), r, h, o)?,
                    norm: vec1(s, &n("attn_q_a_norm.weight"), r)?,
                    b: mat(s, &n("attn_q_b.weight"), nh * cfg.q_head(), r, o)?,
                    rank: r,
                },
                None => QProj::Full(mat(s, &n("attn_q.weight"), nh * cfg.q_head(), h, o)?),
            };
            let (kb, vb) = heads(src, &cfg, i, o)?;
            let attn = Attn {
                q,
                kv_a: mat(s, &n("attn_kv_a_mqa.weight"), kv + rp, h, o)?,
                kv_a_norm: vec1(s, &n("attn_kv_a_norm.weight"), kv)?,
                kb,
                vb,
                o: mat(s, &n("attn_output.weight"), h, nh * cfg.v_head, o)?,
            };
            let ffn = if i < cfg.dense_lead {
                Ffn::Dense(mlp(s, &n, "", h, cfg.dense_ff, o)?)
            } else {
                let bias = ["exp_probs_b.bias", "exp_probs_b"]
                    .iter()
                    .find(|b| s.has(&n(b)))
                    .map(|b| vec1(s, &n(b), cfg.experts))
                    .transpose()?;
                Ffn::Moe(Box::new(Moe {
                    router: vec1(s, &n("ffn_gate_inp.weight"), cfg.experts * h)?,
                    bias,
                    bank: Bank {
                        src: src.clone(),
                        gate: n("ffn_gate_exps.weight"),
                        up: n("ffn_up_exps.weight"),
                        down: n("ffn_down_exps.weight"),
                        hidden: h,
                        ff: cfg.exp_ff,
                        mmap: o.mmap,
                    },
                    cache: LruCache::default(),
                    shared: if cfg.shared > 0 {
                        Some(mlp(s, &n, "_shexp", h, cfg.exp_ff * cfg.shared, o)?)
                    } else {
                        None
                    },
                }))
            };
            layers.push(Layer {
                attn_norm: vec1(s, &n("attn_norm.weight"), h)?,
                attn,
                ffn_norm: vec1(s, &n("ffn_norm.weight"), h)?,
                ffn,
            });
        }
        let mut scale = 1.0 / (cfg.q_head() as f64).sqrt();
        if let Some(y) = &cfg.yarn {
            let m = 1.0 + 0.1 * y.log_mul * crate::simd::rmath::ln64(y.factor);
            scale *= m * m;
        }
        let freqs = rope_freqs(&cfg);
        Ok(DeepSeekModel {
            cfg,
            embed,
            head,
            final_norm,
            layers,
            vocab,
            freqs,
            scale: scale as f32,
            accel: None,
        })
    }

    pub fn config(&self) -> &DeepSeekConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn new_state(&self) -> DeepSeekState {
        DeepSeekState {
            caches: vec![LCache::default(); self.cfg.layers],
            pos: 0,
        }
    }
    /// Bytes the latent cache takes per token, over all layers.
    pub fn cache_bytes_per_token(&self) -> usize {
        self.cfg.layers * (self.cfg.kv_lora + self.cfg.rope) * 4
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

    /// Put every dense matrix (attention, per-head absorbed projections, dense MLPs, shared
    /// experts, head) on `be` as far as it fits, and let the routed experts follow into the memory
    /// that is left (a bounded per-layer cache, uploaded on first use, released when evicted).
    /// Never fails: what does not fit stays on the CPU.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        for l in &self.layers {
            if let Ffn::Moe(m) = &l.ffn {
                m.cache.reset(0);
            }
        }
        let c = &self.cfg;
        let (h, nh, kv) = (c.hidden, c.heads, c.kv_lora);
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let mut items = vec![Item::new(head, h, true)];
        for l in &self.layers {
            let a = &l.attn;
            match &a.q {
                QProj::Lora { a: qa, b, rank, .. } => {
                    items.extend([Item::new(qa, h, false), Item::new(b, *rank, false)])
                }
                QProj::Full(q) => items.push(Item::new(q, h, false)),
            }
            items.push(Item::new(&a.kv_a, h, false));
            items.push(Item::new(&a.o, nh * c.v_head, false));
            items.extend(a.kb.iter().map(|w| Item::new(w, c.nope, false)));
            items.extend(a.vb.iter().map(|w| Item::new(w, kv, false)));
            match &l.ffn {
                Ffn::Dense(m) => m.items(h, &mut items),
                Ffn::Moe(m) => {
                    if let Some(sh) = &m.shared {
                        sh.items(h, &mut items);
                    }
                }
            }
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        let moe: Vec<&Moe> = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Moe(m) => Some(&**m),
                _ => None,
            })
            .collect();
        if let (Some(a), Some(m0)) = (&self.accel, moe.first())
            && let Ok(ex) = m0.bank.get(0)
        {
            let (h, ff) = (c.hidden, c.exp_ff);
            let bytes = [(&ex.gate, h), (&ex.up, h), (&ex.down, ff)]
                .iter()
                .map(|(w, c)| weight_bytes(w, *c))
                .sum::<Option<u64>>()
                .unwrap_or(0);
            let cap = a.expert_cap(bytes, moe.len(), c.experts, c.gate.used);
            for m in &moe {
                m.cache.reset(cap);
            }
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

    /// Experts held by the caches now and the device bytes they use (for tests and reports).
    pub fn resident_experts(&self) -> (usize, u64) {
        let n = self
            .layers
            .iter()
            .map(|l| match &l.ffn {
                Ffn::Moe(m) => m.cache.len(),
                _ => 0,
            })
            .sum();
        (n, self.accel.as_ref().map_or(0, Accel::resident_bytes))
    }

    /// Adjacent-pair rotation of the rotary part (DeepSeek's reference pairing).
    fn rotate(&self, v: &mut [f32], pos: usize) {
        for (i, f) in self.freqs.iter().enumerate() {
            let (s, c) = crate::simd::rmath::sin_cos64(pos as f64 * f);
            let (a, b) = (v[2 * i] as f64, v[2 * i + 1] as f64);
            v[2 * i] = (a * c - b * s) as f32;
            v[2 * i + 1] = (a * s + b * c) as f32;
        }
    }

    /// Absorbed multi-head latent attention for one token; `x` is the normalised layer input.
    fn attend(
        &self,
        a: &Attn,
        cache: &mut LCache,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, kv, rp, nope, vh, qh) = (
            c.hidden,
            c.heads,
            c.kv_lora,
            c.rope,
            c.nope,
            c.v_head,
            c.q_head(),
        );
        let mut q = vec![0.0; nh * qh];
        match &a.q {
            QProj::Lora {
                a: qa,
                norm,
                b,
                rank,
            } => {
                let mut t = vec![0.0; *rank];
                self.mv(qa, h, x, &mut t)?;
                let mut tn = vec![0.0; *rank];
                rmsnorm(&t, norm, c.eps, &mut tn);
                self.mv(b, *rank, &tn, &mut q)?;
            }
            QProj::Full(w) => self.mv(w, h, x, &mut q)?,
        }
        for hq in q.chunks_mut(qh) {
            self.rotate(&mut hq[nope..], pos);
        }
        let mut ka = vec![0.0; kv + rp];
        self.mv(&a.kv_a, h, x, &mut ka)?;
        let mut lat = vec![0.0; kv];
        rmsnorm(&ka[..kv], &a.kv_a_norm, c.eps, &mut lat);
        let mut pe = ka[kv..].to_vec();
        self.rotate(&mut pe, pos);
        cache.latent.extend_from_slice(&lat);
        cache.k_pe.extend_from_slice(&pe);
        cache.len += 1;
        let mut att = vec![0.0f32; nh * vh];
        let (mut qa, mut ctx, mut sc) = (vec![0.0; kv], vec![0.0; kv], vec![0.0; cache.len]);
        for hd in 0..nh {
            let qn = &q[hd * qh..hd * qh + nope];
            let qp = &q[hd * qh + nope..(hd + 1) * qh];
            self.mv(&a.kb[hd], nope, qn, &mut qa)?;
            for (t, s) in sc.iter_mut().enumerate() {
                let l = &cache.latent[t * kv..(t + 1) * kv];
                let k = &cache.k_pe[t * rp..(t + 1) * rp];
                let s1: f32 = qa.iter().zip(l).map(|(a, b)| a * b).sum();
                let s2: f32 = qp.iter().zip(k).map(|(a, b)| a * b).sum();
                *s = (s1 + s2) * self.scale;
            }
            softmax(&mut sc);
            ctx.fill(0.0);
            for (t, p) in sc.iter().enumerate() {
                let l = &cache.latent[t * kv..(t + 1) * kv];
                ctx.iter_mut().zip(l).for_each(|(a, b)| *a += p * b);
            }
            self.mv(&a.vb[hd], kv, &ctx, &mut att[hd * vh..(hd + 1) * vh])?;
        }
        let mut y = vec![0.0; h];
        self.mv(&a.o, nh * vh, &att, &mut y)?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("attention produced a non-number".into()));
        }
        Ok(y)
    }

    fn dense(&self, m: &Mlp, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        let (mut g, mut u, mut d) = (vec![0.0; m.ff], vec![0.0; m.ff], vec![0.0; h]);
        self.mv(&m.gate, h, x, &mut g)?;
        self.mv(&m.up, h, x, &mut u)?;
        silu_mul(&mut g, &u);
        self.mv(&m.down, m.ff, &g, &mut d)?;
        Ok(d)
    }

    fn moe(&self, m: &Moe, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (h, ff) = (self.cfg.hidden, self.cfg.exp_ff);
        let logits: Vec<f32> = m
            .router
            .chunks_exact(h)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut out = vec![0.0f32; h];
        for (e, w) in route(&logits, m.bias.as_deref(), &self.cfg.gate) {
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
                    Ok::<_, DeepSeekError>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.gate, ex.dev[0].as_ref(), h, x, &mut g)?;
            mv_res(ac, &ex.up, ex.dev[1].as_ref(), h, x, &mut u)?;
            silu_mul(&mut g, &u);
            mv_res(ac, &ex.down, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += w * d);
        }
        if let Some(sh) = &m.shared {
            let s = self.dense(sh, x)?;
            out.iter_mut().zip(&s).for_each(|(o, s)| *o += s);
        }
        Ok(out)
    }

    fn step(
        &self,
        st: &mut DeepSeekState,
        token: usize,
        want: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, pos) = (c.hidden, st.pos);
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
        let mut n = vec![0.0; h];
        for (li, l) in self.layers.iter().enumerate() {
            rmsnorm(&x, &l.attn_norm, c.eps, &mut n);
            let y = self.attend(&l.attn, &mut st.caches[li], &n, pos)?;
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            rmsnorm(&x, &l.ffn_norm, c.eps, &mut n);
            let f = match &l.ffn {
                Ffn::Dense(m) => self.dense(m, &n)?,
                Ffn::Moe(m) => self.moe(m, &n)?,
            };
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        st.pos += 1;
        if !want {
            return Ok(vec![]);
        }
        rmsnorm(&x, &self.final_norm, c.eps, &mut n);
        let mut logits = vec![0.0; self.vocab];
        self.mv(
            self.head.as_ref().unwrap_or(&self.embed),
            h,
            &n,
            &mut logits,
        )?;
        Ok(logits)
    }

    /// Feed `tokens`, return the logits of the last one. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut DeepSeekState,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_write::{GgufWriter, MetaValue as M, TensorDesc};
    use crate::loader::GgufFile;
    use crate::mla::{Mla, MlaCache, MlaConfig, MlaWeights, NaiveCache, Yarn as MYarn};
    use crate::quant::DType;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const NH: usize = 4;
    const NOPE: usize = 8;
    const ROPE: usize = 4;
    const VH: usize = 6;
    const KV: usize = 12;
    const QL: usize = 10;
    const E: usize = 8;
    const FFE: usize = 32;
    const FFD: usize = 24;
    const V: usize = 30;
    const L: usize = 4;

    struct Rng(u64);
    impl Rng {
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

    #[derive(Clone, Copy)]
    struct Opt {
        lora: bool,
        combined: bool,
        sigmoid: bool,
        bias: bool,
        norm: bool,
        rscale: f32,
        yarn: bool,
        mxfp4: bool,
        mtp: bool,
        lead: u32,
        groups: u32,
        shared: u32,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                lora: true,
                combined: false,
                sigmoid: false,
                bias: false,
                norm: false,
                rscale: 1.0,
                yarn: true,
                mxfp4: false,
                mtp: false,
                lead: 1,
                groups: 4,
                shared: 1,
            }
        }
    }

    type Tensor = (String, Vec<u64>, DType, Vec<u8>);
    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn put(t: &mut Vec<Tensor>, n: &str, s: &[usize], d: &[f32]) {
        assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
        t.push((
            n.into(),
            s.iter().map(|x| *x as u64).collect(),
            DType::F32,
            f32b(d),
        ));
    }

    /// Writes the model; returns layer 0's attention weights in `mla.rs` layout.
    fn write(path: &std::path::Path, o: Opt, round_trip: bool) -> MlaWeights {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut t: Vec<Tensor> = vec![];
        let sc = 0.6;
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        put(&mut t, "token_embd.weight", &[V, H], &r.mat(V * H, sc));
        put(&mut t, "output_norm.weight", &[H], &norm(&mut r, H));
        put(&mut t, "output.weight", &[V, H], &r.mat(V * H, sc));
        let mut big: Vec<(String, Vec<usize>, Vec<f32>)> = vec![];
        let mut master = MlaWeights::default();
        let qh = NOPE + ROPE;
        for i in 0..L {
            let n = |p: &str| format!("blk.{i}.{p}");
            put(&mut t, &n("attn_norm.weight"), &[H], &norm(&mut r, H));
            let mut w = MlaWeights::default();
            if o.lora {
                w.q_a = r.mat(QL * H, sc);
                w.q_a_norm = norm(&mut r, QL);
                w.q_b = r.mat(NH * qh * QL, sc);
                put(&mut t, &n("attn_q_a.weight"), &[QL, H], &w.q_a);
                put(&mut t, &n("attn_q_a_norm.weight"), &[QL], &w.q_a_norm);
                put(&mut t, &n("attn_q_b.weight"), &[NH * qh, QL], &w.q_b);
            } else {
                w.q_proj = r.mat(NH * qh * H, sc);
                put(&mut t, &n("attn_q.weight"), &[NH * qh, H], &w.q_proj);
            }
            w.kv_a = r.mat((KV + ROPE) * H, sc);
            w.kv_a_norm = norm(&mut r, KV);
            w.kv_b = r.mat(NH * (NOPE + VH) * KV, sc);
            w.o = r.mat(H * NH * VH, sc);
            put(&mut t, &n("attn_kv_a_mqa.weight"), &[KV + ROPE, H], &w.kv_a);
            put(&mut t, &n("attn_kv_a_norm.weight"), &[KV], &w.kv_a_norm);
            if o.combined {
                put(
                    &mut t,
                    &n("attn_kv_b.weight"),
                    &[NH * (NOPE + VH), KV],
                    &w.kv_b,
                );
            } else {
                let per = NOPE + VH;
                let (mut kb, mut vb) = (vec![0.0; NH * KV * NOPE], vec![0.0; NH * VH * KV]);
                for h in 0..NH {
                    for nn in 0..NOPE {
                        for j in 0..KV {
                            kb[(h * KV + j) * NOPE + nn] = w.kv_b[(h * per + nn) * KV + j];
                        }
                    }
                    vb[h * VH * KV..(h + 1) * VH * KV]
                        .copy_from_slice(&w.kv_b[(h * per + NOPE) * KV..(h + 1) * per * KV]);
                }
                put(&mut t, &n("attn_k_b.weight"), &[NH, KV, NOPE], &kb);
                put(&mut t, &n("attn_v_b.weight"), &[NH, VH, KV], &vb);
            }
            put(&mut t, &n("attn_output.weight"), &[H, NH * VH], &w.o);
            put(&mut t, &n("ffn_norm.weight"), &[H], &norm(&mut r, H));
            if i < o.lead as usize {
                for (nm, s) in [
                    ("ffn_gate", [FFD, H]),
                    ("ffn_up", [FFD, H]),
                    ("ffn_down", [H, FFD]),
                ] {
                    put(
                        &mut t,
                        &n(&format!("{nm}.weight")),
                        &s,
                        &r.mat(s[0] * s[1], sc),
                    );
                }
            } else {
                put(
                    &mut t,
                    &n("ffn_gate_inp.weight"),
                    &[E, H],
                    &r.mat(E * H, 1.0),
                );
                if o.bias {
                    put(&mut t, &n("exp_probs_b.bias"), &[E], &r.mat(E, 0.5));
                }
                for (nm, shape) in [
                    ("ffn_gate_exps", vec![E, FFE, H]),
                    ("ffn_up_exps", vec![E, FFE, H]),
                    ("ffn_down_exps", vec![E, H, FFE]),
                ] {
                    let d = r.mat(shape.iter().product(), sc);
                    big.push((n(&format!("{nm}.weight")), shape, d));
                }
                if o.shared > 0 {
                    let f = FFE * o.shared as usize;
                    for (nm, s) in [
                        ("ffn_gate_shexp", [f, H]),
                        ("ffn_up_shexp", [f, H]),
                        ("ffn_down_shexp", [H, f]),
                    ] {
                        put(
                            &mut t,
                            &n(&format!("{nm}.weight")),
                            &s,
                            &r.mat(s[0] * s[1], sc),
                        );
                    }
                }
            }
            if i == 0 {
                master = w;
            }
        }
        if o.mtp {
            put(
                &mut t,
                &format!("blk.{L}.nextn.eh_proj.weight"),
                &[3],
                &[1.0, 2.0, 3.0],
            );
        }
        for (name, shape, d) in big {
            let shp: Vec<u64> = shape.iter().map(|x| *x as u64).collect();
            if o.mxfp4 && !round_trip {
                t.push((name, shp, DType::MXFP4, crate::quant::enc_mxfp4(&d)));
            } else {
                let d = if round_trip && o.mxfp4 {
                    let mut back = vec![];
                    crate::quant::dequantize(
                        DType::MXFP4,
                        &crate::quant::enc_mxfp4(&d),
                        d.len(),
                        &mut back,
                    )
                    .unwrap();
                    back
                } else {
                    d
                };
                t.push((name, shp, DType::F32, f32b(&d)));
            }
        }
        let a = "deepseek2";
        let mut meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(L as u32 + o.mtp as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.feed_forward_length"), M::U32(FFD as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(1)),
            (format!("{a}.attention.kv_lora_rank"), M::U32(KV as u32)),
            (
                format!("{a}.attention.key_length"),
                M::U32((NOPE + ROPE) as u32),
            ),
            (format!("{a}.attention.value_length"), M::U32(VH as u32)),
            (format!("{a}.rope.dimension_count"), M::U32(ROPE as u32)),
            (format!("{a}.rope.freq_base"), M::F32(10000.0)),
            (
                format!("{a}.attention.layer_norm_rms_epsilon"),
                M::F32(1e-6),
            ),
            (format!("{a}.leading_dense_block_count"), M::U32(o.lead)),
            (format!("{a}.expert_count"), M::U32(E as u32)),
            (format!("{a}.expert_used_count"), M::U32(3)),
            (format!("{a}.expert_shared_count"), M::U32(o.shared)),
            (
                format!("{a}.expert_feed_forward_length"),
                M::U32(FFE as u32),
            ),
            (format!("{a}.expert_weights_scale"), M::F32(o.rscale)),
            (format!("{a}.expert_weights_norm"), M::Bool(o.norm)),
            (
                format!("{a}.expert_gating_func"),
                M::U32(if o.sigmoid { 2 } else { 1 }),
            ),
            (format!("{a}.expert_group_count"), M::U32(o.groups)),
            (
                format!("{a}.expert_group_used_count"),
                M::U32(o.groups.div_ceil(2)),
            ),
        ];
        if o.lora {
            meta.push((format!("{a}.attention.q_lora_rank"), M::U32(QL as u32)));
        }
        if o.mtp {
            meta.push((format!("{a}.nextn_predict_layers"), M::U32(1)));
        }
        if o.yarn {
            meta.extend([
                (format!("{a}.rope.scaling.type"), M::str("yarn")),
                (format!("{a}.rope.scaling.factor"), M::F32(4.0)),
                (
                    format!("{a}.rope.scaling.original_context_length"),
                    M::U32(16),
                ),
                (format!("{a}.rope.scaling.yarn_log_multiplier"), M::F32(1.0)),
            ]);
        }
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, d, _)| TensorDesc::new(n.clone(), s, *d))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].3.clone())).unwrap();
        master
    }

    fn open_full(o: Opt, round_trip: bool) -> (DeepSeekModel, MlaWeights) {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "deepseek-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        let master = write(&p, o, round_trip);
        let f = GgufFile::open(&p).unwrap();
        assert!(handles(f.gguf.architecture().unwrap()));
        let cfg = DeepSeekConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let lo = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        let m = DeepSeekModel::load(cfg, &src, lo).unwrap();
        (m, master)
    }
    fn open(o: Opt) -> DeepSeekModel {
        open_full(o, false).0
    }
    fn run(m: &DeepSeekModel, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
    fn differ(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-4)
    }

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        let m = open(Opt::new());
        let a = run(&m, &TOKS);
        assert_eq!(a.len(), V);
        assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-4));
        assert_eq!(a, run(&m, &TOKS));
        let mut st = m.new_state();
        let mut last = vec![];
        for t in TOKS {
            last = m.forward_batch(&mut st, &[t]).unwrap();
        }
        assert_eq!(a, last);
        assert_eq!(st.pos, TOKS.len());
        // the cache is the latent plus the rotary key, nothing per head
        assert_eq!(st.bytes(), TOKS.len() * m.cache_bytes_per_token());
        assert_eq!(m.cache_bytes_per_token(), L * (KV + ROPE) * 4);
        assert_eq!(m.config().nope, NOPE);
        assert_eq!(m.config().dense_lead, 1);
    }

    #[test]
    fn attention_equals_the_mla_module_in_every_configuration() {
        for (lora, yarn, combined) in [
            (true, true, false),
            (false, true, false),
            (true, false, true),
            (false, false, true),
        ] {
            let o = Opt {
                lora,
                yarn,
                combined,
                ..Opt::new()
            };
            let (m, w) = open_full(o, false);
            let cfg = MlaConfig {
                hidden: H,
                heads: NH,
                q_lora_rank: lora.then_some(QL),
                kv_lora_rank: KV,
                qk_nope: NOPE,
                qk_rope: ROPE,
                v_head: VH,
                eps: 1e-6,
                rope_theta: 10_000.0,
                yarn: yarn.then_some(MYarn {
                    factor: 4.0,
                    original_max_position: 16.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    mscale: 1.0,
                    mscale_all_dim: 1.0,
                }),
            };
            let mla = Mla::new(cfg, w).unwrap();
            let (mut mine, mut fast, mut slow) =
                (LCache::default(), MlaCache::new(), NaiveCache::new());
            let mut r = Rng(77);
            for pos in 0..14 {
                let x = r.mat(H, 2.0);
                let y = m.attend(&m.layers[0].attn, &mut mine, &x, pos).unwrap();
                let f = mla.forward(&mut fast, &x, pos).unwrap();
                let s = mla.forward_naive(&mut slow, &x, pos).unwrap();
                for i in 0..H {
                    assert!(
                        (y[i] - f[i]).abs() < 2e-3 && (y[i] - s[i]).abs() < 2e-3,
                        "lora {lora} yarn {yarn} combined {combined} pos {pos}: {} {} {}",
                        y[i],
                        f[i],
                        s[i]
                    );
                }
            }
            assert_eq!(mine.len, 14);
        }
    }

    #[test]
    fn split_and_combined_kv_b_files_give_the_same_logits() {
        let a = run(&open(Opt::new()), &TOKS);
        let b = run(
            &open(Opt {
                combined: true,
                ..Opt::new()
            }),
            &TOKS,
        );
        close(&a, &b);
        // and the full-rank query path runs too
        let c = run(
            &open(Opt {
                lora: false,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(c.iter().all(|v| v.is_finite()) && differ(&a, &c));
    }

    #[test]
    fn multi_token_prediction_layers_are_skipped() {
        let base = run(&open(Opt::new()), &TOKS);
        let m = open(Opt {
            mtp: true,
            ..Opt::new()
        });
        assert_eq!(m.config().layers, L);
        assert_eq!(run(&m, &TOKS), base);
    }

    #[test]
    fn dense_lead_shared_experts_and_gating_change_the_function() {
        let base = run(&open(Opt::new()), &TOKS);
        let variants = [
            Opt {
                lead: 2,
                ..Opt::new()
            },
            Opt {
                lead: 0,
                ..Opt::new()
            },
            Opt {
                shared: 0,
                ..Opt::new()
            },
            Opt {
                sigmoid: true,
                ..Opt::new()
            },
            Opt {
                sigmoid: true,
                bias: true,
                norm: true,
                rscale: 2.5,
                ..Opt::new()
            },
            Opt {
                groups: 1,
                ..Opt::new()
            },
            Opt {
                shared: 2,
                ..Opt::new()
            },
        ];
        for (i, v) in variants.iter().enumerate() {
            let m = open(*v);
            let r = run(&m, &TOKS);
            assert!(r.iter().all(|x| x.is_finite()), "{i}");
            assert!(differ(&base, &r), "variant {i} equals the base");
            assert_eq!(r, run(&m, &TOKS), "{i}");
            let mut st = m.new_state();
            let mut last = vec![];
            for t in TOKS {
                last = m.forward_batch(&mut st, &[t]).unwrap();
            }
            assert_eq!(r, last, "{i}");
        }
    }

    fn gate(gating: Gating) -> Gate {
        Gate {
            gating,
            norm: false,
            scale: 1.0,
            used: 2,
            groups: 1,
            groups_used: 1,
        }
    }

    #[test]
    fn routing_follows_the_published_rules() {
        let lg = [0.1f32, 2.0, -1.0, 1.9, 0.5, 0.0, -0.5, 1.0];
        // softmax over all experts, no renormalisation: the weights do not sum to one
        let r = route(&lg, None, &gate(Gating::Softmax));
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 3]);
        let z: f32 = lg.iter().map(|v| v.exp()).sum();
        assert!((r[0].1 - 2.0f32.exp() / z).abs() < 1e-6);
        assert!(r.iter().map(|p| p.1).sum::<f32>() < 1.0);
        // sigmoid, renormalised and scaled
        let g = Gate {
            norm: true,
            scale: 2.5,
            ..gate(Gating::Sigmoid)
        };
        let r = route(&lg, None, &g);
        assert!((r.iter().map(|p| p.1).sum::<f32>() - 2.5).abs() < 1e-5);
        let (s1, s3) = (1.0 / (1.0 + (-2.0f32).exp()), 1.0 / (1.0 + (-1.9f32).exp()));
        assert!((r[0].1 - 2.5 * s1 / (s1 + s3)).abs() < 1e-5);
        // the bias picks the experts but does not change their weights
        let mut b = [0.0f32; 8];
        b[5] = 5.0;
        let r = route(&lg, Some(&b), &gate(Gating::Sigmoid));
        assert_eq!(r[0].0, 5);
        assert!((r[0].1 - 0.5).abs() < 1e-6, "{}", r[0].1);
        // groups: 4 groups of 2, only the best group competes (V2: by its best member)
        let gg = Gate {
            groups: 4,
            groups_used: 1,
            ..gate(Gating::Softmax)
        };
        let r = route(&lg, None, &gg);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 0]); // group {0,1}
        // two groups allowed: the same two experts as without groups
        let gg2 = Gate {
            groups_used: 2,
            ..gg
        };
        assert_eq!(
            route(&lg, None, &gg2)
                .iter()
                .map(|p| p.0)
                .collect::<Vec<_>>(),
            [1, 3]
        );
        // V3 style: with a bias, a group counts by the sum of its two best selection scores
        let lg2 = [3.0f32, -5.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let gs = Gate {
            groups: 4,
            groups_used: 1,
            ..gate(Gating::Sigmoid)
        };
        let nb = [0.0f32; 8];
        let with_bias = route(&lg2, Some(&nb), &gs);
        assert_eq!(with_bias.iter().map(|p| p.0).collect::<Vec<_>>(), [2, 3]);
        let without = route(&lg2, None, &gs);
        assert_eq!(without.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
        // ties go to the lower index; used larger than the allowed set is clipped
        let tie = route(
            &[1.0; 8],
            None,
            &Gate {
                used: 3,
                ..gate(Gating::Softmax)
            },
        );
        assert_eq!(tie.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1, 2]);
        let clip = route(&lg, None, &Gate { used: 5, ..gg });
        assert_eq!(clip.len(), 2);
    }

    #[test]
    fn yarn_scale_and_frequencies() {
        let m = open(Opt::new());
        let ms = 1.0 + 0.1 * 4f64.ln();
        let want = ms * ms / ((NOPE + ROPE) as f64).sqrt();
        assert!((m.scale as f64 - want).abs() < 1e-6);
        let plain = open(Opt {
            yarn: false,
            ..Opt::new()
        });
        assert!((plain.scale - 1.0 / ((NOPE + ROPE) as f32).sqrt()).abs() < 1e-7);
        assert!(m.freqs.len() == ROPE / 2 && m.freqs.windows(2).all(|w| w[0] >= w[1]));
        let mut v = vec![0.3, -1.0, 2.0, 0.5];
        let o = v.clone();
        m.rotate(&mut v, 0);
        assert_eq!(v, o);
        m.rotate(&mut v, 9);
        let n = |a: &[f32]| a.iter().map(|x| x * x).sum::<f32>();
        assert!((n(&v) - n(&o)).abs() < 1e-4);
    }

    #[test]
    fn mxfp4_experts_equal_their_decoded_twin() {
        let o = Opt {
            mxfp4: true,
            ..Opt::new()
        };
        let q = open_full(o, false).0;
        let twin = open_full(o, true).0;
        let (a, b) = (run(&q, &TOKS), run(&twin, &TOKS));
        let scale = b.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 0.05 * scale, "{x} {y}");
        }
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices > 4, "{rep:?}");
        // head + per layer: q_a, q_b, kv_a, o, 2 per head, dense or shared mlp (3)
        assert_eq!(rep.total, 1 + L * (4 + 2 * NH + 3), "{rep:?}");
        close(&run(&m, &TOKS), &cpu);
        assert!(m.accel_failure().is_none());
        m.attach_backend(Odd::new(8, 1.0, None));
        close(&run(&m, &TOKS), &cpu);
        assert!(m.accel_failure().is_some());
        assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
    }

    #[test]
    fn experts_run_on_the_device_and_match_the_cpu() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let be = Odd::new(usize::MAX, 1.0, None);
        let rep = m.attach_backend(be.clone());
        assert!(rep.active && rep.note.contains("routed experts"), "{rep:?}");
        let before = be.calls.load(Ordering::Relaxed);
        close(&run(&m, &TOKS), &cpu);
        let (n, bytes) = m.resident_experts();
        assert!(n > 0 && bytes > 0, "{n} {bytes}");
        close(&run(&m, &TOKS), &cpu);
        assert_eq!(m.resident_experts(), (n, bytes));
        assert!(be.calls.load(Ordering::Relaxed) - before > TOKS.len() * 9 * 2);
        assert!(m.accel_failure().is_none());
        m.attach_backend(Odd::new(usize::MAX, 1.5, None));
        assert_eq!(m.resident_experts(), (0, 0));
        assert_eq!(run(&m, &TOKS), cpu);
    }

    #[test]
    fn everything_falls_back_when_the_device_dies_midway() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        for ok in [3, 20, 60, 150, 400] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            close(&run(&m, &TOKS), &cpu);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
            close(&run(&m, &TOKS), &cpu);
        }
    }

    #[test]
    fn small_device_memory_keeps_fewer_experts() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let all = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        close(&run(&m, &TOKS), &cpu);
        let (n_all, b_all) = m.resident_experts();
        assert!(n_all > 0);
        let part = m.attach_backend(Odd::new(usize::MAX, 1.0, Some(all.bytes + b_all / 2)));
        assert!(part.active);
        close(&run(&m, &TOKS), &cpu);
        let (_, b_part) = m.resident_experts();
        assert!(b_part <= b_all / 2, "{b_part} {b_all}");
        m.attach_backend(Odd::new(usize::MAX, 1.0, Some(all.bytes)));
        close(&run(&m, &TOKS), &cpu);
        assert_eq!(m.resident_experts().1, 0);
    }

    #[test]
    fn bad_input_and_bad_config_are_errors_not_panics() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
        assert!(handles("deepseek2") && !handles("gpt-oss") && !handles("llama"));
        // a file with the architecture but no attention keys is refused
        let d = std::env::temp_dir().join(format!("deepseek-bad-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("b.gguf");
        let meta = vec![
            ("general.architecture".to_string(), M::str("deepseek2")),
            ("deepseek2.block_count".to_string(), M::U32(2)),
        ];
        let desc = vec![TensorDesc::new("token_embd.weight", &[2, 2], DType::F32)];
        let file = std::fs::File::create(&p).unwrap();
        GgufWriter::write_all(file, &meta, desc, |_, _| Ok(f32b(&[0.0; 4]))).unwrap();
        let f = GgufFile::open(&p).unwrap();
        assert!(DeepSeekConfig::from_gguf(&f.gguf).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
