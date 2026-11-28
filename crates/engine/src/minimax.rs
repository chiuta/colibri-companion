//! MiniMax-M2 (GGUF architecture `minimax-m2`), run from a GGUF file.
//!
//! A full-attention grouped-query decoder whose features the shared one in `model.rs` lacks:
//! RMSNorm over the **whole** query and key projections before they are split into heads (the
//! weight has `heads * head_dim` entries, not `head_dim`), rotary embeddings on only the first
//! `rope.dimension_count` entries of each head, and a mixture of experts on every layer with
//! sigmoid routing, a per-expert selection bias (`exp_probs_b`) that decides *which* experts are
//! picked but not how much they weigh, the picked weights renormalised to sum to one, and no
//! shared expert. Own model, own cache, reached through `family::load_any`.
//!
//! Written from the published architecture. Checked on small synthetic models; **not** compared
//! with a real MiniMax-M2 file. The lightning-attention models (MiniMax-Text-01 / M1) are not
//! implemented: their linear-attention decay, gating and layer-scale details are not something
//! this module could get right without a reference.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::arch::RopeScaling;
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight, rope_apply, rope_inv_freq};
use std::sync::Arc;

#[derive(Debug)]
pub enum MiniMaxError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for MiniMaxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MiniMaxError::Config(s) | MiniMaxError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for MiniMaxError {}
fn load_err(e: impl std::fmt::Display) -> MiniMaxError {
    MiniMaxError::Load(e.to_string())
}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(arch, "minimax-m2" | "minimax_m2" | "minimaxm2")
}

#[derive(Clone, Debug, PartialEq)]
pub struct MiniMaxConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// leading entries of each head that are rotated
    pub rot: usize,
    pub context: usize,
    pub eps: f32,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub theta: f64,
    /// sigmoid gating (MiniMax-M2) instead of softmax
    pub sigmoid: bool,
    /// renormalise the picked weights to sum to one
    pub norm_weights: bool,
    pub weight_scale: f32,
}

impl MiniMaxConfig {
    pub fn from_gguf(g: &Gguf) -> Result<MiniMaxConfig, MiniMaxError> {
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| MiniMaxError::Config(format!("minimax-m2.{k} is missing")))
        };
        let layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let experts = need("expert_count")? as usize;
        let used = need("expert_used_count")? as usize;
        if layers > 512 || hidden > 1 << 16 || heads > 1 << 10 || experts > 4096 {
            return Err(MiniMaxError::Config("implausible model size".into()));
        }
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
        if !heads.is_multiple_of(kv_heads) || head_dim == 0 {
            return Err(MiniMaxError::Config(format!(
                "{heads} heads, {kv_heads} key/value heads, head size {head_dim} do not fit"
            )));
        }
        if rot > head_dim || rot == 0 || !rot.is_multiple_of(2) {
            return Err(MiniMaxError::Config(format!(
                "{rot} rotary dimensions do not fit a head of {head_dim}"
            )));
        }
        if used > experts {
            return Err(MiniMaxError::Config(
                "more experts used than the model has".into(),
            ));
        }
        Ok(MiniMaxConfig {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            rot,
            context: g.get_u64("context_length").unwrap_or(196_608) as usize,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6) as f32,
            experts,
            used,
            ff: g
                .get_u64("expert_feed_forward_length")
                .or_else(|| g.get_u64("feed_forward_length"))
                .map_or(hidden, |v| v as usize),
            theta: g.get_f64("rope.freq_base").unwrap_or(5_000_000.0),
            // llama.cpp: 1 = softmax, 2 = sigmoid; MiniMax-M2 is sigmoid
            sigmoid: g.get_u64("expert_gating_func").is_none_or(|v| v != 1),
            norm_weights: g.get_u64("expert_weights_norm").is_none_or(|v| v != 0),
            weight_scale: g.get_f64("expert_weights_scale").unwrap_or(1.0) as f32,
        })
    }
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
    ) -> Result<Weight, MiniMaxError> {
        slice_weight(&self.src, name, start, rows, cols, self.mmap).map_err(MiniMaxError::Load)
    }
    fn get(&self, e: usize) -> Result<Expert, MiniMaxError> {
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
    /// device copies of gate, up, down (freed on the device with the expert)
    dev: [Option<Resident>; 3],
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    /// RMSNorm weights over the whole projection (`heads * head_dim`, `kv_heads * head_dim`)
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    /// selection bias added to the gate scores when choosing experts
    sel_bias: Vec<f32>,
    bank: Bank,
    cache: LruCache<Expert>,
}

pub struct MiniMaxModel {
    cfg: MiniMaxConfig,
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
pub struct MiniMaxState {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl MiniMaxState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, MiniMaxError> {
    let v = src
        .read(name)
        .map_err(|_| MiniMaxError::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(MiniMaxError::Load(format!(
            "{name}: {} values, expected {n}",
            v.len()
        )));
    }
    Ok(v)
}
fn mat(
    src: &dyn TensorSource,
    name: &str,
    rows: Option<usize>,
    cols: usize,
    o: LoadOptions,
) -> Result<(Weight, usize), MiniMaxError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(MiniMaxError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(MiniMaxError::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}

/// RMSNorm over the whole slice `x` with weight `w` (one weight per entry).
pub fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// Rotate the first `rot` entries of one head (pairs `(i, i + rot/2)`); the rest are left alone.
pub fn rope_partial(head: &mut [f32], rot: usize, pos: usize, rope: &(Vec<f64>, f64)) {
    rope_apply(&mut head[..rot], pos, rope);
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Pick `k` experts. Scores are `sigmoid(logit)` (or a softmax over all logits); the experts are
/// *chosen* by `score + bias` (ties go to the lower index), but weighed by the plain score alone,
/// renormalised over the picked ones when `norm` is set, then multiplied by `scale`.
pub fn route(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    sigmoid_gate: bool,
    norm: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let score: Vec<f32> = if sigmoid_gate {
        logits.iter().map(|&l| sigmoid(l)).collect()
    } else {
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|&l| (l - m).exp()).collect();
        let z: f32 = e.iter().sum();
        e.into_iter().map(|e| e / z).collect()
    };
    let choice = |i: usize| score[i] + bias.get(i).copied().unwrap_or(0.0);
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| choice(b).total_cmp(&choice(a)).then(a.cmp(&b)));
    idx.truncate(k);
    let z: f32 = idx.iter().map(|&i| score[i]).sum();
    idx.into_iter()
        .map(|i| {
            let w = if norm {
                score[i] / (z + 1e-20)
            } else {
                score[i]
            };
            (i, w * scale)
        })
        .collect()
}

impl MiniMaxModel {
    pub fn load(
        cfg: MiniMaxConfig,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<MiniMaxModel, MiniMaxError> {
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
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| format!("blk.{i}.{p}");
            let opt = |name: String, len: usize| -> Result<Option<Vec<f32>>, MiniMaxError> {
                if s.has(&name) {
                    vec1(s, &name, len).map(Some)
                } else {
                    Ok(None)
                }
            };
            let sel_bias = match opt(n("exp_probs_b.bias"), cfg.experts)? {
                Some(b) => b,
                None => opt(n("exp_probs_b"), cfg.experts)?.unwrap_or(vec![0.0; cfg.experts]),
            };
            layers.push(Layer {
                attn_norm: vec1(s, &n("attn_norm.weight"), h)?,
                wq: mat(s, &n("attn_q.weight"), Some(qd), h, o)?.0,
                wk: mat(s, &n("attn_k.weight"), Some(kd), h, o)?.0,
                wv: mat(s, &n("attn_v.weight"), Some(kd), h, o)?.0,
                wo: mat(s, &n("attn_output.weight"), Some(h), qd, o)?.0,
                q_norm: opt(n("attn_q_norm.weight"), qd)?,
                k_norm: opt(n("attn_k_norm.weight"), kd)?,
                ffn_norm: vec1(s, &n("ffn_norm.weight"), h)?,
                router: vec1(s, &n("ffn_gate_inp.weight"), cfg.experts * h)?,
                sel_bias,
                bank: Bank {
                    src: src.clone(),
                    gate: n("ffn_gate_exps.weight"),
                    up: n("ffn_up_exps.weight"),
                    down: n("ffn_down_exps.weight"),
                    hidden: h,
                    ff: cfg.ff,
                    mmap: o.mmap,
                },
                cache: LruCache::default(),
            });
        }
        let rope = rope_inv_freq(cfg.theta, cfg.rot, RopeScaling::None);
        Ok(MiniMaxModel {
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

    pub fn config(&self) -> &MiniMaxConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn new_state(&self) -> MiniMaxState {
        MiniMaxState {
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

    /// Put the attention matrices and the output head on `be`, and let the routed experts follow
    /// into the memory that is left (a bounded per-layer cache of experts, uploaded when first
    /// used and released when evicted). Never fails: the CPU stays the fall-back.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        for l in &self.layers {
            l.cache.reset(0);
        }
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
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        if let (Some(a), Some(l0)) = (&self.accel, self.layers.first())
            && let Ok(ex) = l0.bank.get(0)
        {
            let (h, ff) = (self.cfg.hidden, self.cfg.ff);
            let bytes = [(&ex.gate, h), (&ex.up, h), (&ex.down, ff)]
                .iter()
                .map(|(w, c)| weight_bytes(w, *c))
                .sum::<Option<u64>>()
                .unwrap_or(0);
            let cap = a.expert_cap(bytes, self.layers.len(), self.cfg.experts, self.cfg.used);
            for l in &self.layers {
                l.cache.reset(cap);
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
        (
            self.layers.iter().map(|l| l.cache.len()).sum(),
            self.accel.as_ref().map_or(0, Accel::resident_bytes),
        )
    }

    fn experts(&self, l: &Layer, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, ff) = (c.hidden, c.ff);
        let logits: Vec<f32> = l
            .router
            .chunks_exact(h)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut out = vec![0.0f32; h];
        let picked = route(
            &logits,
            &l.sel_bias,
            c.used,
            c.sigmoid,
            c.norm_weights,
            c.weight_scale,
        );
        for (e, w) in picked {
            let ex = l
                .cache
                .get_or_load(e, || {
                    let mut ex = l.bank.get(e)?;
                    if let Some(a) = self.accel.as_ref().filter(|_| l.cache.cap() > 0) {
                        ex.dev = [
                            a.upload(&ex.gate, h),
                            a.upload(&ex.up, h),
                            a.upload(&ex.down, ff),
                        ];
                    }
                    Ok::<_, MiniMaxError>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.gate, ex.dev[0].as_ref(), h, x, &mut g)?;
            mv_res(ac, &ex.up, ex.dev[1].as_ref(), h, x, &mut u)?;
            for i in 0..ff {
                g[i] = g[i] * sigmoid(g[i]) * u[i];
            }
            mv_res(ac, &ex.down, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += w * d);
        }
        Ok(out)
    }

    fn step(
        &self,
        st: &mut MiniMaxState,
        token: usize,
        want: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, nkv, hd, eps, pos) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.eps, st.pos);
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= c.context {
            return Err(ModelError::ContextFull(c.context));
        }
        let mut x = vec![0.0; h];
        let mut tmp = vec![];
        self.embed.row_into(token, h, &mut x, &mut tmp)?;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let a = rms(&x, &l.attn_norm, eps);
            let (mut q, mut k, mut v) =
                (vec![0.0; nh * hd], vec![0.0; nkv * hd], vec![0.0; nkv * hd]);
            self.mv(&l.wq, h, &a, &mut q)?;
            self.mv(&l.wk, h, &a, &mut k)?;
            self.mv(&l.wv, h, &a, &mut v)?;
            // the norm runs over the whole projection, before the split into heads
            if let Some(w) = &l.q_norm {
                q = rms(&q, w, eps);
            }
            if let Some(w) = &l.k_norm {
                k = rms(&k, w, eps);
            }
            for hh in 0..nh {
                rope_partial(&mut q[hh * hd..(hh + 1) * hd], c.rot, pos, &self.rope);
            }
            for hh in 0..nkv {
                rope_partial(&mut k[hh * hd..(hh + 1) * hd], c.rot, pos, &self.rope);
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
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let f = self.experts(l, &rms(&x, &l.ffn_norm, eps))?;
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
        st: &mut MiniMaxState,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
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
    use crate::quant::DType;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const FF: usize = 16;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 8;
    const E: usize = 6;
    const V: usize = 30;
    const L: usize = 3;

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
        qk_norm: bool,
        rot: u32,
        /// added to every selection bias
        bias_shift: f32,
        /// extra selection bias on expert 0
        bias_first: f32,
        /// factor on the query rows of head 0
        head0: f32,
        gating: u32,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                qk_norm: true,
                rot: 4,
                bias_shift: 0.0,
                bias_first: 0.0,
                head0: 1.0,
                gating: 2,
            }
        }
    }

    fn write(path: &std::path::Path, o: Opt) {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut t: Vec<(String, Vec<u64>, DType, Vec<u8>)> = vec![];
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            let b = d.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            t.push((
                n.into(),
                s.iter().map(|x| *x as u64).collect(),
                DType::F32,
                b,
            ));
        };
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("token_embd.weight", &[V, H], r.mat(V * H, 0.6));
        f("output_norm.weight", &[H], norm(&mut r, H));
        f("output.weight", &[V, H], r.mat(V * H, 0.6));
        for i in 0..L {
            let n = |p: &str| format!("blk.{i}.{p}");
            f(&n("attn_norm.weight"), &[H], norm(&mut r, H));
            let mut wq = r.mat(NH * HD * H, 0.6);
            wq[..HD * H].iter_mut().for_each(|v| *v *= o.head0);
            f(&n("attn_q.weight"), &[NH * HD, H], wq);
            f(
                &n("attn_k.weight"),
                &[NKV * HD, H],
                r.mat(NKV * HD * H, 0.6),
            );
            f(
                &n("attn_v.weight"),
                &[NKV * HD, H],
                r.mat(NKV * HD * H, 0.6),
            );
            f(
                &n("attn_output.weight"),
                &[H, NH * HD],
                r.mat(H * NH * HD, 0.6),
            );
            if o.qk_norm {
                f(&n("attn_q_norm.weight"), &[NH * HD], norm(&mut r, NH * HD));
                f(
                    &n("attn_k_norm.weight"),
                    &[NKV * HD],
                    norm(&mut r, NKV * HD),
                );
            }
            f(&n("ffn_norm.weight"), &[H], norm(&mut r, H));
            f(&n("ffn_gate_inp.weight"), &[E, H], r.mat(E * H, 2.0));
            let mut b = r.mat(E, 0.3);
            b.iter_mut().for_each(|v| *v += o.bias_shift);
            b[0] += o.bias_first;
            f(&n("exp_probs_b.bias"), &[E], b);
            f(
                &n("ffn_gate_exps.weight"),
                &[E, FF, H],
                r.mat(E * FF * H, 0.6),
            );
            f(
                &n("ffn_up_exps.weight"),
                &[E, FF, H],
                r.mat(E * FF * H, 0.6),
            );
            f(
                &n("ffn_down_exps.weight"),
                &[E, H, FF],
                r.mat(E * H * FF, 0.6),
            );
        }
        let a = "minimax-m2";
        let meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(L as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(NKV as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.rope.dimension_count"), M::U32(o.rot)),
            (format!("{a}.rope.freq_base"), M::F32(10000.0)),
            (format!("{a}.expert_count"), M::U32(E as u32)),
            (format!("{a}.expert_used_count"), M::U32(2)),
            (format!("{a}.expert_feed_forward_length"), M::U32(FF as u32)),
            (format!("{a}.expert_gating_func"), M::U32(o.gating)),
        ];
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, d, _)| TensorDesc::new(n.clone(), s, *d))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].3.clone())).unwrap();
    }

    fn open(o: Opt) -> MiniMaxModel {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "minimax-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, o);
        let f = GgufFile::open(&p).unwrap();
        assert!(handles(f.gguf.architecture().unwrap()));
        let cfg = MiniMaxConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let opts = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        MiniMaxModel::load(cfg, &src, opts).unwrap()
    }
    fn run(m: &MiniMaxModel, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn spread(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        let m = open(Opt::new());
        assert_eq!(m.config().rot, 4);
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
        assert_eq!(st.bytes(), L * TOKS.len() * NKV * HD * 2 * 4);
    }

    #[test]
    fn the_qk_norm_covers_the_whole_projection_not_each_head() {
        // the function itself: one scale for all entries, not one per head
        let x: Vec<f32> = (0..16)
            .map(|i| (i as f32 - 7.5) * if i < 8 { 3.0 } else { 1.0 })
            .collect();
        let w = vec![1.0; 16];
        let whole = rms(&x, &w, 1e-6);
        let per_head: Vec<f32> = x.chunks(8).flat_map(|c| rms(c, &[1.0; 8], 1e-6)).collect();
        assert!(spread(&whole, &per_head) > 0.1);
        let ms = x.iter().map(|v| v * v).sum::<f32>() / 16.0;
        assert!((whole[3] - x[3] / (ms + 1e-6).sqrt()).abs() < 1e-5);
        // in the model: scaling one head's query rows would change nothing under a per-head norm
        // (it would be normalised away); under a whole-projection norm it changes the answer
        let a = run(&open(Opt::new()), &TOKS);
        let b = run(
            &open(Opt {
                head0: 3.0,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(spread(&a, &b) > 1e-4, "{}", spread(&a, &b));
        // and without the norm tensors the model still runs, with another answer
        let c = run(
            &open(Opt {
                qk_norm: false,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(c.iter().all(|v| v.is_finite()) && spread(&a, &c) > 1e-4);
    }

    #[test]
    fn rotary_touches_only_the_leading_dimensions() {
        let rope = rope_inv_freq(10000.0, 4, RopeScaling::None);
        let orig: Vec<f32> = (1..=8).map(|v| v as f32).collect();
        let mut h = orig.clone();
        rope_partial(&mut h, 4, 5, &rope);
        assert_eq!(h[4..], orig[4..]);
        assert!(h[..4] != orig[..4]);
        // position 0 is the identity
        let mut z = orig.clone();
        rope_partial(&mut z, 4, 0, &rope);
        assert_eq!(z, orig);
        // rotating a pair keeps its length
        let n0 = orig[0].hypot(orig[2]);
        assert!((h[0].hypot(h[2]) - n0).abs() < 1e-5);
        // the model: rotating 8 of 8 dimensions is not the same as rotating 4
        let a = run(&open(Opt::new()), &TOKS);
        let b = run(
            &open(Opt {
                rot: 8,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(spread(&a, &b) > 1e-4);
    }

    #[test]
    fn the_selection_bias_chooses_experts_but_does_not_weigh_them() {
        // scores: sigmoid(2)=.88, sigmoid(1)=.73, sigmoid(0)=.5, sigmoid(-1)=.27
        let logits = [2.0, 1.0, 0.0, -1.0];
        let plain = route(&logits, &[0.0; 4], 2, true, true, 1.0);
        assert_eq!(plain.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
        // a big bias on expert 3 makes it picked in place of expert 1 ...
        let biased = route(&logits, &[0.0, 0.0, 0.0, 5.0], 2, true, true, 1.0);
        assert_eq!(biased.iter().map(|p| p.0).collect::<Vec<_>>(), [3, 0]);
        // ... but its weight is its own score, renormalised, not score + bias
        let (s0, s3) = (sigmoid(2.0), sigmoid(-1.0));
        assert!((biased[0].1 - s3 / (s0 + s3)).abs() < 1e-6);
        assert!((biased[1].1 - s0 / (s0 + s3)).abs() < 1e-6);
        assert!((biased.iter().map(|p| p.1).sum::<f32>() - 1.0).abs() < 1e-6);
        // without renormalising the weights are the raw scores, then scaled
        let raw = route(&logits, &[0.0; 4], 2, true, false, 2.0);
        assert!((raw[0].1 - 2.0 * s0).abs() < 1e-6);
        // softmax gating gives the same picks on these logits
        assert_eq!(route(&logits, &[0.0; 4], 2, false, true, 1.0)[0].0, 0);
        // a bias that is the same for every expert changes nothing in the model; one that favours
        // an expert does
        let a = run(&open(Opt::new()), &TOKS);
        assert_eq!(
            a,
            run(
                &open(Opt {
                    bias_shift: 0.0,
                    ..Opt::new()
                }),
                &TOKS
            )
        );
        let shifted = run(
            &open(Opt {
                bias_shift: 0.5,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(spread(&a, &shifted) < 1e-5, "{}", spread(&a, &shifted));
        let favoured = run(
            &open(Opt {
                bias_first: 9.0,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(spread(&a, &favoured) > 1e-4);
        // the gating function is read from the file
        let soft = run(
            &open(Opt {
                gating: 1,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(soft.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices > 4, "{rep:?}");
        assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        assert!(m.accel_failure().is_none());
        m.attach_backend(Odd::new(8, 1.0, None));
        let r = run(&m, &TOKS);
        assert!(m.accel_failure().is_some());
        assert!(spread(&r, &cpu) < 1e-4);
        assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
    }

    #[test]
    fn experts_run_on_the_device_fall_back_and_respect_memory() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let be = Odd::new(usize::MAX, 1.0, None);
        let all = m.attach_backend(be.clone());
        assert!(all.active && all.note.contains("routed experts"), "{all:?}");
        let before = be.calls.load(Ordering::Relaxed);
        assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        let (n, b_all) = m.resident_experts();
        assert!(n > 0 && b_all > 0, "{n} {b_all}");
        assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        assert_eq!(m.resident_experts(), (n, b_all));
        assert!(be.calls.load(Ordering::Relaxed) - before > TOKS.len() * L * 4);
        m.attach_backend(Odd::new(usize::MAX, 1.5, None));
        assert_eq!(m.resident_experts(), (0, 0));
        assert_eq!(run(&m, &TOKS), cpu);
        // the device dies midway
        for ok in [3, 20, 60, 150] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
            assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        }
        // memory for the attention matrices and half of the experts, then for none
        let full = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        run(&m, &TOKS);
        let (_, b_all) = m.resident_experts();
        let part = m.attach_backend(Odd::new(usize::MAX, 1.0, Some(full.bytes + b_all / 2)));
        assert!(part.active);
        assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        assert!(m.resident_experts().1 <= b_all / 2);
        m.attach_backend(Odd::new(usize::MAX, 1.0, Some(full.bytes)));
        assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        assert_eq!(m.resident_experts().1, 0);
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
        assert!(!handles("minimax") && handles("minimax-m2"));
    }
}
