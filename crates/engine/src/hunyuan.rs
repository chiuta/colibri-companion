//! Tencent Hunyuan-MoE (GGUF architecture `hunyuan-moe`) and, through the same decoder, the
//! Ernie 4.5 family (`ernie.rs`), run from a GGUF file.
//!
//! Both are grouped-query decoders whose feed-forward is a mixture of experts plus an always-on
//! shared expert. What differs is small and is carried by [`MoeConfig`]:
//!
//! * Hunyuan-MoE normalises every attention head of the query and key with an RMSNorm *after* the
//!   rotary embedding, rotates the two halves of a head (`i`, `i + d/2`), routes with a softmax over
//!   all experts, keeps the top-k and renormalises them, and adds one shared expert. Its "dynamic
//!   NTK" rope is a rescaled base frequency that the GGUF converter already folds into
//!   `rope.freq_base`; an explicit `rope.scaling.alpha` is honoured too.
//! * Ernie 4.5 rotates adjacent pairs (`2i`, `2i + 1`), has no QK norm, mixes dense and MoE layers
//!   (`leading_dense_block_count` / `interleave_moe_layer_step`), and selects experts on
//!   `softmax + e_score_correction_bias` while the mixing weights use the plain softmax values
//!   (renormalised over the chosen ones).
//!
//! Every big matrix (attention, dense MLP, shared and routed experts, head) goes through
//! [`Accel`] when a device is attached and falls back to the CPU otherwise. Own model, own cache.
//!
//! Written from the published architectures. Checked on small synthetic models; **not** compared
//! with a real Hunyuan or Ernie file.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::arch::RopeScaling;
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight, rope_apply, rope_inv_freq};
use std::sync::Arc;

#[derive(Debug)]
pub enum HunyuanError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for HunyuanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HunyuanError::Config(s) | HunyuanError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for HunyuanError {}
fn load_err(e: impl std::fmt::Display) -> HunyuanError {
    HunyuanError::Load(e.to_string())
}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(arch, "hunyuan-moe" | "hunyuan_moe" | "hunyuanmoe")
}

/// Everything the decoder needs to know about the model; filled by [`config_from_gguf`] here and
/// by `ernie::config_from_gguf`.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub eps: f32,
    pub theta: f64,
    /// routed experts (0 = a dense model)
    pub experts: usize,
    pub used: usize,
    /// width of one routed expert when the file does not say (it is read from the tensor table)
    pub ff_exp: usize,
    /// per-head RMSNorm of query and key after the rotary embedding (Hunyuan)
    pub qk_norm: bool,
    /// rotate adjacent pairs (Ernie) instead of the two halves of a head (Hunyuan)
    pub interleaved: bool,
    /// first layer that may be a MoE layer, and the step of the pattern: layer `i` is MoE when
    /// `i >= moe_start && (i + 1) % moe_interval == 0` (and the model has experts)
    pub moe_start: usize,
    pub moe_interval: usize,
}

impl MoeConfig {
    pub fn is_moe(&self, layer: usize) -> bool {
        self.experts > 0
            && layer >= self.moe_start
            && (layer + 1).is_multiple_of(self.moe_interval.max(1))
    }

    /// The part of the metadata both families share.
    pub(crate) fn base(g: &Gguf, name: &str, moe: bool) -> Result<MoeConfig, HunyuanError> {
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| HunyuanError::Config(format!("{name}.{k} is missing")))
        };
        let layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let (experts, used) = if moe {
            (
                need("expert_count")? as usize,
                need("expert_used_count")? as usize,
            )
        } else {
            (0, 0)
        };
        if layers > 512 || hidden > 1 << 16 || heads > 1 << 10 || experts > 4096 {
            return Err(HunyuanError::Config("implausible model size".into()));
        }
        let kv_heads = g
            .get_u64("attention.head_count_kv")
            .filter(|v| *v > 0)
            .map_or(heads, |v| v as usize);
        let head_dim = g
            .get_u64("attention.key_length")
            .filter(|v| *v > 0)
            .map_or(hidden / heads, |v| v as usize);
        if !heads.is_multiple_of(kv_heads) || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(HunyuanError::Config(format!(
                "{heads} heads, {kv_heads} key/value heads, head size {head_dim} do not fit"
            )));
        }
        if used > experts {
            return Err(HunyuanError::Config(
                "more experts used than the model has".into(),
            ));
        }
        let mut theta = g.get_f64("rope.freq_base").unwrap_or(10_000.0);
        if let Some(alpha) = g.get_f64("rope.scaling.alpha").filter(|a| *a > 1.0)
            && head_dim > 2
        {
            // dynamic NTK: base' = base * alpha^(d / (d - 2))
            theta *= alpha.powf(head_dim as f64 / (head_dim as f64 - 2.0));
        }
        Ok(MoeConfig {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            context: g.get_u64("context_length").unwrap_or(32_768) as usize,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5) as f32,
            theta,
            experts,
            used,
            ff_exp: g
                .get_u64("expert_feed_forward_length")
                .or_else(|| g.get_u64("feed_forward_length"))
                .map_or(0, |v| v as usize),
            qk_norm: false,
            interleaved: false,
            moe_start: 0,
            moe_interval: 1,
        })
    }
}

/// Configuration of a `hunyuan-moe` GGUF.
pub fn config_from_gguf(g: &Gguf) -> Result<MoeConfig, HunyuanError> {
    let mut c = MoeConfig::base(g, "hunyuan-moe", true)?;
    c.qk_norm = true;
    Ok(c)
}

pub type HunyuanModel = MoeDecoder;
pub type HunyuanState = MoeState;
pub type HunyuanConfig = MoeConfig;

/// One gated feed-forward (`down(silu(gate x) * up x)`): a dense layer or a shared expert.
struct Mlp {
    gate: Weight,
    up: Weight,
    down: Weight,
    ff: usize,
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
struct Expert {
    gate: Weight,
    up: Weight,
    down: Weight,
    /// device copies of gate, up, down (dropped, and freed on the device, with the expert)
    dev: [Option<Resident>; 3],
}
impl Bank {
    fn get(&self, e: usize) -> Result<Expert, HunyuanError> {
        let (h, ff) = (self.hidden, self.ff);
        let w = |n: &str, start, rows, cols| {
            slice_weight(&self.src, n, start, rows, cols, self.mmap).map_err(HunyuanError::Load)
        };
        Ok(Expert {
            gate: w(&self.gate, e * ff * h, ff, h)?,
            up: w(&self.up, e * ff * h, ff, h)?,
            down: w(&self.down, e * h * ff, h, ff)?,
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
    /// experts kept between tokens while a device holds them (capacity 0 = read per token)
    cache: LruCache<Expert>,
}
#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense(Mlp),
    Moe(Moe),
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

pub struct MoeDecoder {
    cfg: MoeConfig,
    embed: Weight,
    head: Option<Weight>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    vocab: usize,
    rope: (Vec<f64>, f64),
    accel: Option<Accel>,
}

#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
pub struct MoeState {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl MoeState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, HunyuanError> {
    let v = src
        .read(name)
        .map_err(|_| HunyuanError::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(HunyuanError::Load(format!(
            "{name}: {} values, expected {n}",
            v.len()
        )));
    }
    Ok(v)
}
fn opt1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Option<Vec<f32>>, HunyuanError> {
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
) -> Result<(Weight, usize), HunyuanError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(HunyuanError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(HunyuanError::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}
fn mlp_load(
    s: &dyn TensorSource,
    names: [String; 3],
    h: usize,
    o: LoadOptions,
) -> Result<Mlp, HunyuanError> {
    let (gate, ff) = mat(s, &names[0], None, h, o)?;
    let up = mat(s, &names[1], Some(ff), h, o)?.0;
    let down = mat(s, &names[2], Some(h), ff, o)?.0;
    Ok(Mlp { gate, up, down, ff })
}

pub(crate) fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// Rotate adjacent pairs `(2i, 2i + 1)` of one head (the layout Ernie 4.5 uses).
pub fn rope_pairs(head: &mut [f32], pos: usize, (inv, mscale): &(Vec<f64>, f64)) {
    for (i, f) in inv.iter().enumerate() {
        let (s, c) = crate::simd::rmath::sin_cos64(pos as f64 * f);
        let (s, c) = (s * mscale, c * mscale);
        let (a, b) = (head[2 * i] as f64, head[2 * i + 1] as f64);
        head[2 * i] = (a * c - b * s) as f32;
        head[2 * i + 1] = (a * s + b * c) as f32;
    }
}

/// Softmax of `logits`.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.into_iter().map(|v| v / z).collect()
}

/// Choose `k` experts on `probs + bias` (the bias only steers the choice), then weight them with
/// the plain `probs`, renormalised so the weights add up to 1.
pub fn route_topk(probs: &[f32], bias: Option<&[f32]>, k: usize) -> Vec<(usize, f32)> {
    let score = |i: usize| probs[i] + bias.map_or(0.0, |b| b[i]);
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
    idx.truncate(k);
    let z = idx.iter().map(|&i| probs[i]).sum::<f32>().max(1e-12);
    idx.into_iter().map(|i| (i, probs[i] / z)).collect()
}

impl MoeDecoder {
    pub fn load(
        cfg: MoeConfig,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<MoeDecoder, HunyuanError> {
        let s: &dyn TensorSource = src.as_ref();
        let h = cfg.hidden;
        let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let (embed, vocab) = mat(s, "token_embd.weight", None, h, o)?;
        let head = if s.has("output.weight") {
            Some(mat(s, "output.weight", Some(vocab), h, o)?.0)
        } else {
            None
        };
        let final_norm = vec1(s, "output_norm.weight", h)?;
        let infos = s.infos();
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| format!("blk.{i}.{p}");
            let ffn_norm = if s.has(&n("post_attention_norm.weight")) {
                vec1(s, &n("post_attention_norm.weight"), h)?
            } else {
                vec1(s, &n("ffn_norm.weight"), h)?
            };
            // the file decides when it disagrees with the layer pattern, but a pattern that wants
            // experts the file does not have is an error
            let routed = s.has(&n("ffn_gate_inp.weight"));
            if cfg.is_moe(i) && !routed {
                return Err(HunyuanError::Load(format!(
                    "layer {i} should be a mixture-of-experts layer but has no ffn_gate_inp.weight"
                )));
            }
            let ffn = if routed {
                if cfg.experts == 0 {
                    return Err(HunyuanError::Config(
                        "experts without an expert count".into(),
                    ));
                }
                let gate = n("ffn_gate_exps.weight");
                let ff = infos
                    .iter()
                    .find(|t| t.name == gate)
                    .and_then(|t| t.dims.get(1).copied())
                    .map_or(cfg.ff_exp, |v| v as usize);
                if ff == 0 {
                    return Err(HunyuanError::Config("expert width is unknown".into()));
                }
                let shared = if s.has(&n("ffn_gate_shexp.weight")) {
                    Some(mlp_load(
                        s,
                        [
                            n("ffn_gate_shexp.weight"),
                            n("ffn_up_shexp.weight"),
                            n("ffn_down_shexp.weight"),
                        ],
                        h,
                        o,
                    )?)
                } else {
                    None
                };
                Ffn::Moe(Moe {
                    router: vec1(s, &n("ffn_gate_inp.weight"), cfg.experts * h)?,
                    corr: opt1(s, &n("exp_probs_b.bias"), cfg.experts)?,
                    bank: Bank {
                        src: src.clone(),
                        gate,
                        up: n("ffn_up_exps.weight"),
                        down: n("ffn_down_exps.weight"),
                        hidden: h,
                        ff,
                        mmap: o.mmap,
                    },
                    shared,
                    cache: LruCache::default(),
                })
            } else {
                Ffn::Dense(mlp_load(
                    s,
                    [
                        n("ffn_gate.weight"),
                        n("ffn_up.weight"),
                        n("ffn_down.weight"),
                    ],
                    h,
                    o,
                )?)
            };
            let hd = cfg.head_dim;
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(vec1(s, &n("attn_q_norm.weight"), hd)?),
                    Some(vec1(s, &n("attn_k_norm.weight"), hd)?),
                )
            } else {
                (None, None)
            };
            layers.push(Layer {
                attn_norm: vec1(s, &n("attn_norm.weight"), h)?,
                wq: mat(s, &n("attn_q.weight"), Some(qd), h, o)?.0,
                wk: mat(s, &n("attn_k.weight"), Some(kd), h, o)?.0,
                wv: mat(s, &n("attn_v.weight"), Some(kd), h, o)?.0,
                wo: mat(s, &n("attn_output.weight"), Some(h), qd, o)?.0,
                bq: opt1(s, &n("attn_q.bias"), qd)?,
                bk: opt1(s, &n("attn_k.bias"), kd)?,
                bv: opt1(s, &n("attn_v.bias"), kd)?,
                bo: opt1(s, &n("attn_output.bias"), h)?,
                q_norm,
                k_norm,
                ffn_norm,
                ffn,
            });
        }
        let rope = rope_inv_freq(cfg.theta, cfg.head_dim, RopeScaling::None);
        Ok(MoeDecoder {
            cfg,
            embed,
            head,
            final_norm,
            layers,
            vocab,
            rope,
            accel: None,
        })
    }

    pub fn config(&self) -> &MoeConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// Which layers hold a mixture of experts (the rest are dense).
    pub fn moe_layers(&self) -> Vec<bool> {
        self.layers
            .iter()
            .map(|l| matches!(l.ffn, Ffn::Moe(_)))
            .collect()
    }
    pub fn new_state(&self) -> MoeState {
        MoeState {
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
            let mlp = match &l.ffn {
                Ffn::Dense(m) => Some(m),
                Ffn::Moe(m) => m.shared.as_ref(),
            };
            if let Some(m) = mlp {
                items.extend([
                    Item::new(&m.gate, h, false),
                    Item::new(&m.up, h, false),
                    Item::new(&m.down, m.ff, false),
                ]);
            }
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        let first = self.layers.iter().find_map(|l| match &l.ffn {
            Ffn::Moe(m) => Some(m),
            _ => None,
        });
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
            let cap = a.expert_cap(bytes, moe_layers, self.cfg.experts, self.cfg.used);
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
        for l in &self.layers {
            if let Ffn::Moe(m) = &l.ffn {
                m.cache.reset(cap);
            }
        }
    }

    /// Experts held by the caches now and the device bytes they use (for tests and reports).
    pub fn resident_experts(&self) -> (usize, u64) {
        (
            self.layers
                .iter()
                .map(|l| match &l.ffn {
                    Ffn::Moe(m) => m.cache.len(),
                    _ => 0,
                })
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
        let probs = softmax(&logits);
        let mut out = vec![0.0f32; h];
        for (e, w) in route_topk(&probs, m.corr.as_deref(), self.cfg.used) {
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
                    Ok::<_, HunyuanError>(ex)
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
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += d);
        }
        Ok(out)
    }

    fn step(&self, st: &mut MoeState, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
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
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let rot = |t: &mut [f32]| {
            if c.interleaved {
                rope_pairs(t, pos, &self.rope)
            } else {
                rope_apply(t, pos, &self.rope)
            }
        };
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
            for (t, n, norm) in [(&mut q, nh, &l.q_norm), (&mut k, nkv, &l.k_norm)] {
                for hh in 0..n {
                    let s = &mut t[hh * hd..(hh + 1) * hd];
                    rot(s);
                    // Hunyuan: per-head RMSNorm of query and key, after the rotation
                    if let Some(w) = norm {
                        s.copy_from_slice(&rms(s, w, eps));
                    }
                }
            }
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
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let xn = rms(&x, &l.ffn_norm, eps);
            let f = match &l.ffn {
                Ffn::Dense(m) => self.mlp(m, &xn)?,
                Ffn::Moe(m) => self.moe(m, &xn)?,
            };
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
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
        Ok(logits)
    }

    /// Feed `tokens`, return the logits of the last one. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut MoeState,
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

/// Synthetic-GGUF writer and shared test bodies for this file and `ernie.rs`.
#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use crate::gguf_write::{GgufWriter, MetaValue as M, TensorDesc};
    use crate::loader::GgufFile;
    use crate::quant::DType;
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const H: usize = 32;
    pub const FF: usize = 32;
    pub const SFF: usize = 16;
    pub const DFF: usize = 40;
    pub const NH: usize = 4;
    pub const NKV: usize = 2;
    pub const HD: usize = 8;
    pub const E: usize = 4;
    pub const V: usize = 30;
    pub const L: usize = 4;
    pub const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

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

    #[derive(Clone)]
    pub struct Kit {
        /// `hunyuan-moe`, `ernie4_5-moe` or `ernie4_5`
        pub arch: &'static str,
        pub qk_norm: bool,
        /// weight of the per-head q/k norms
        pub qk_w: f32,
        /// which layers are MoE (the others get a dense MLP)
        pub moe: Vec<bool>,
        pub shared: bool,
        /// `exp_probs_b.bias` of every MoE layer
        pub corr: Option<Vec<f32>>,
        pub mxfp4: bool,
        /// `(leading_dense_block_count, interleave_moe_layer_step)` metadata (Ernie)
        pub pattern: Option<(u32, u32)>,
        pub tied: bool,
    }
    impl Kit {
        pub fn hunyuan() -> Kit {
            Kit {
                arch: "hunyuan-moe",
                qk_norm: true,
                qk_w: 1.0,
                moe: vec![true; L],
                shared: true,
                corr: None,
                mxfp4: false,
                pattern: None,
                tied: false,
            }
        }
        pub fn ernie() -> Kit {
            Kit {
                arch: "ernie4_5-moe",
                qk_norm: false,
                qk_w: 1.0,
                moe: vec![false, true, true, true],
                shared: true,
                corr: None,
                mxfp4: false,
                pattern: Some((1, 1)),
                tied: false,
            }
        }
    }

    pub fn write(path: &std::path::Path, k: &Kit) {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut r2 = Rng(0x0fed_cba9_8765_4321); // shared experts and biases: independent stream
        let mut t: Vec<(String, Vec<u64>, DType, Vec<u8>)> = vec![];
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((
                n.into(),
                s.iter().map(|x| *x as u64).collect(),
                DType::F32,
                f32b(&d),
            ));
        };
        let sc = 0.6;
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("token_embd.weight", &[V, H], r.mat(V * H, sc));
        f("output_norm.weight", &[H], norm(&mut r, H));
        if !k.tied {
            f("output.weight", &[V, H], r.mat(V * H, sc));
        }
        let mut big: Vec<(String, Vec<usize>, Vec<f32>)> = vec![];
        for i in 0..L {
            let n = |p: &str| format!("blk.{i}.{p}");
            f(&n("attn_norm.weight"), &[H], norm(&mut r, H));
            f(&n("attn_q.weight"), &[NH * HD, H], r.mat(NH * HD * H, sc));
            f(&n("attn_k.weight"), &[NKV * HD, H], r.mat(NKV * HD * H, sc));
            f(&n("attn_v.weight"), &[NKV * HD, H], r.mat(NKV * HD * H, sc));
            f(
                &n("attn_output.weight"),
                &[H, NH * HD],
                r.mat(H * NH * HD, sc),
            );
            if k.qk_norm {
                f(&n("attn_q_norm.weight"), &[HD], vec![k.qk_w; HD]);
                f(&n("attn_k_norm.weight"), &[HD], vec![k.qk_w; HD]);
            }
            f(&n("ffn_norm.weight"), &[H], norm(&mut r, H));
            if k.moe[i] {
                f(&n("ffn_gate_inp.weight"), &[E, H], r.mat(E * H, 1.0));
                if let Some(b) = &k.corr {
                    f(&n("exp_probs_b.bias"), &[E], b.clone());
                }
                for (nm, shape) in [
                    ("ffn_gate_exps", vec![E, FF, H]),
                    ("ffn_up_exps", vec![E, FF, H]),
                    ("ffn_down_exps", vec![E, H, FF]),
                ] {
                    let d = r.mat(shape.iter().product(), sc);
                    big.push((n(&format!("{nm}.weight")), shape, d));
                }
                if k.shared {
                    f(&n("ffn_gate_shexp.weight"), &[SFF, H], r2.mat(SFF * H, sc));
                    f(&n("ffn_up_shexp.weight"), &[SFF, H], r2.mat(SFF * H, sc));
                    f(&n("ffn_down_shexp.weight"), &[H, SFF], r2.mat(H * SFF, sc));
                }
            } else {
                f(&n("ffn_gate.weight"), &[DFF, H], r.mat(DFF * H, sc));
                f(&n("ffn_up.weight"), &[DFF, H], r.mat(DFF * H, sc));
                f(&n("ffn_down.weight"), &[H, DFF], r.mat(H * DFF, sc));
            }
        }
        for (name, shape, d) in big {
            let (dt, bytes) = if k.mxfp4 {
                (DType::MXFP4, crate::quant::enc_mxfp4(&d))
            } else {
                (DType::F32, f32b(&d))
            };
            t.push((name, shape.iter().map(|x| *x as u64).collect(), dt, bytes));
        }
        let a = k.arch;
        let mut meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(L as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(NKV as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.feed_forward_length"), M::U32(DFF as u32)),
            (format!("{a}.rope.freq_base"), M::F32(10000.0)),
        ];
        if k.arch != "ernie4_5" {
            meta.extend([
                (format!("{a}.expert_count"), M::U32(E as u32)),
                (format!("{a}.expert_used_count"), M::U32(2)),
                (format!("{a}.expert_feed_forward_length"), M::U32(FF as u32)),
                (format!("{a}.expert_shared_count"), M::U32(k.shared as u32)),
            ]);
        }
        if let Some((s, i)) = k.pattern {
            meta.push((format!("{a}.leading_dense_block_count"), M::U32(s)));
            meta.push((format!("{a}.interleave_moe_layer_step"), M::U32(i)));
        }
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, d, _)| TensorDesc::new(n.clone(), s, *d))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].3.clone())).unwrap();
    }

    /// Write `k` to a temporary file and load it with `cfg`.
    pub fn open(k: &Kit, cfg: fn(&Gguf) -> Result<MoeConfig, HunyuanError>) -> MoeDecoder {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "moedec-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, k);
        let f = GgufFile::open(&p).unwrap();
        let c = cfg(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let o = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        MoeDecoder::load(c, &src, o).unwrap()
    }

    pub fn run(m: &MoeDecoder, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    pub fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
    pub fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    pub fn basics(m: &MoeDecoder) {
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
        // a prefill split in two equals one pass
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS[..4]).unwrap();
        assert_eq!(m.forward_batch(&mut st, &TOKS[4..]).unwrap(), a);
        assert!(st.bytes() > 0);
        // bad input is an error, not a panic
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
    }

    /// Accelerator suite: `mk` builds a fresh model each time.
    pub fn accel_suite(mk: impl Fn() -> MoeDecoder) {
        use crate::accel::testbe::Odd;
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
        assert!(be.calls.load(Ordering::Relaxed) - before > TOKS.len() * 9 * 2);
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
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        basics(&open(&Kit::hunyuan(), config_from_gguf));
    }

    #[test]
    fn every_layer_is_moe_with_a_shared_expert_that_matters() {
        let m = open(&Kit::hunyuan(), config_from_gguf);
        assert_eq!(m.moe_layers(), vec![true; L]);
        assert!(m.config().qk_norm && !m.config().interleaved);
        let with = run(&m, &TOKS);
        let without = run(
            &open(
                &Kit {
                    shared: false,
                    ..Kit::hunyuan()
                },
                config_from_gguf,
            ),
            &TOKS,
        );
        assert!(maxdiff(&with, &without) > 1e-4);
    }

    #[test]
    fn qk_norm_changes_the_output() {
        let a = run(&open(&Kit::hunyuan(), config_from_gguf), &TOKS);
        let b = run(
            &open(
                &Kit {
                    qk_w: 3.0,
                    ..Kit::hunyuan()
                },
                config_from_gguf,
            ),
            &TOKS,
        );
        assert!(maxdiff(&a, &b) > 1e-4);
    }

    #[test]
    fn missing_qk_norm_tensors_are_an_error() {
        let k = Kit {
            qk_norm: false,
            ..Kit::hunyuan()
        };
        let d = std::env::temp_dir().join(format!("hy-noqk-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, &k);
        let f = crate::loader::GgufFile::open(&p).unwrap();
        let c = config_from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        assert!(MoeDecoder::load(c, &src, LoadOptions::default()).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tied_embeddings_and_mxfp4_experts_work() {
        let m = open(
            &Kit {
                tied: true,
                ..Kit::hunyuan()
            },
            config_from_gguf,
        );
        let a = run(&m, &TOKS);
        assert!(a.iter().all(|v| v.is_finite()));
        // quantised experts stay quantised and stay close to the f32 ones
        let q = run(
            &open(
                &Kit {
                    mxfp4: true,
                    ..Kit::hunyuan()
                },
                config_from_gguf,
            ),
            &TOKS,
        );
        let f = run(&open(&Kit::hunyuan(), config_from_gguf), &TOKS);
        let scale = f.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        assert!(q.iter().all(|v| v.is_finite()));
        assert!(maxdiff(&q, &f) < 0.5 * scale, "{}", maxdiff(&q, &f));
    }

    #[test]
    fn routing_and_rope_follow_the_formulas() {
        let p = softmax(&[0.1, 2.0, -1.0, 1.9]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let r = route_topk(&p, None, 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        // the correction bias changes the choice but not the weights' formula
        let b = [5.0, 0.0, 0.0, 0.0];
        let rb = route_topk(&p, Some(&b), 2);
        assert_eq!(rb.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 1]);
        let z = p[0] + p[1];
        assert!((rb[0].1 - p[0] / z).abs() < 1e-6 && (rb[1].1 - p[1] / z).abs() < 1e-6);
        // a constant bias changes nothing
        assert_eq!(route_topk(&p, Some(&[0.7; 4]), 2), r);
        // pairs vs halves
        let inv = (vec![1.0, 0.5], 1.0);
        let mut a = [1.0f32, 2.0, 3.0, 4.0];
        let mut b2 = a;
        rope_pairs(&mut a, 2, &inv);
        rope_apply(&mut b2, 2, &inv);
        let (s0, c0) = (2.0f64.sin(), 2.0f64.cos());
        assert!((a[0] as f64 - (c0 - 2.0 * s0)).abs() < 1e-5);
        assert!((a[1] as f64 - (s0 + 2.0 * c0)).abs() < 1e-5);
        assert!((b2[0] as f64 - (c0 - 3.0 * s0)).abs() < 1e-5);
        let mut z0 = [1.0f32, 2.0, 3.0, 4.0];
        rope_pairs(&mut z0, 0, &inv);
        assert_eq!(z0, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn the_base_frequency_comes_from_the_file() {
        // without rope.scaling.alpha the base is used as stored
        let k = Kit::hunyuan();
        let d = std::env::temp_dir().join(format!("hy-alpha-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, &k);
        let f = crate::loader::GgufFile::open(&p).unwrap();
        let c = config_from_gguf(&f.gguf).unwrap();
        assert!((c.theta - 10000.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back() {
        accel_suite(|| open(&Kit::hunyuan(), config_from_gguf));
    }
}
