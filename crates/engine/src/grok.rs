//! Grok-1, run from a GGUF file (architecture `grok`).
//!
//! A grouped-query decoder with rotary embeddings (split-half layout), whose every layer is a
//! mixture of experts, with a few twists compared with the shared Llama decoder in `model.rs`:
//! * four RMS norms per layer: before attention, *after* attention (before the residual add),
//!   before the experts and *after* the experts (before the residual add);
//! * attention scores are soft-capped, `30 · tanh(score / 30)`;
//! * the token embedding is multiplied by 78.38… and the final logits by 0.5773…;
//! * the router is a softmax over all experts, the best `k` (2 of 8) are used with their softmax
//!   probabilities as weights, not renormalised; each expert is `down(gelu(gate x) * up x)` with
//!   the tanh approximation of GELU.
//!
//! Own model, own cache, reached through `family::load_any`. Written from the published
//! architecture. Checked on small synthetic models; **not** compared with a real Grok file.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::arch::RopeScaling;
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight, rope_apply, rope_inv_freq};
use std::sync::Arc;

#[derive(Debug)]
pub enum GrokError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for GrokError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GrokError::Config(s) | GrokError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for GrokError {}
fn load_err(e: impl std::fmt::Display) -> GrokError {
    GrokError::Load(e.to_string())
}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(arch, "grok" | "grok-1" | "grok1")
}

pub const EMBEDDING_MULTIPLIER: f32 = 78.383_67;
pub const OUTPUT_MULTIPLIER: f32 = 0.577_350_26;
pub const ATTN_SOFTCAP: f32 = 30.0;

#[derive(Clone, Debug, PartialEq)]
pub struct GrokConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub eps: f32,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub theta: f64,
    /// Multiplier on the token embeddings.
    pub embed_scale: f32,
    /// Multiplier on the final logits.
    pub logit_scale: f32,
    /// Attention scores are `cap · tanh(score / cap)`; 0 = no cap.
    pub softcap: f32,
    /// Multiplier on `q · k` before the cap.
    pub attn_scale: f32,
}

impl GrokConfig {
    pub fn from_gguf(g: &Gguf) -> Result<GrokConfig, GrokError> {
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| GrokError::Config(format!("grok.{k} is missing")))
        };
        let layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let experts = need("expert_count")? as usize;
        let used = need("expert_used_count")? as usize;
        if layers > 512 || hidden > 1 << 16 || heads > 1 << 10 || experts > 4096 {
            return Err(GrokError::Config("implausible model size".into()));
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
            return Err(GrokError::Config(format!(
                "{heads} heads, {kv_heads} key/value heads, head size {head_dim} do not fit"
            )));
        }
        if used == 0 || used > experts {
            return Err(GrokError::Config(
                "experts used does not fit the expert count".into(),
            ));
        }
        Ok(GrokConfig {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            context: g.get_u64("context_length").unwrap_or(8192) as usize,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5) as f32,
            experts,
            used,
            ff: g
                .get_u64("expert_feed_forward_length")
                .filter(|v| *v > 0)
                .or_else(|| g.get_u64("feed_forward_length"))
                .map_or(hidden, |v| v as usize),
            theta: g.get_f64("rope.freq_base").unwrap_or(10_000.0),
            embed_scale: g
                .get_f64("embedding_scale")
                .map_or(EMBEDDING_MULTIPLIER, |v| v as f32),
            logit_scale: g
                .get_f64("logit_scale")
                .map_or(OUTPUT_MULTIPLIER, |v| v as f32),
            softcap: g
                .get_f64("attn_logit_softcapping")
                .map_or(ATTN_SOFTCAP, |v| v as f32),
            attn_scale: g
                .get_f64("attention.scale")
                .filter(|v| *v > 0.0)
                .map_or(1.0 / (head_dim as f32).sqrt(), |v| v as f32),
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
    fn get(&self, e: usize) -> Result<Expert, GrokError> {
        let (h, ff) = (self.hidden, self.ff);
        let w = |n: &str, s: usize, r: usize, c: usize| {
            slice_weight(&self.src, n, s, r, c, self.mmap).map_err(GrokError::Load)
        };
        Ok(Expert {
            gate: w(&self.gate, e * ff * h, ff, h)?,
            up: w(&self.up, e * ff * h, ff, h)?,
            down: w(&self.down, e * h * ff, h, ff)?,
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
    /// applied to the attention output before it joins the residual stream
    attn_out_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    bank: Bank,
    /// applied to the expert output before it joins the residual stream
    out_norm: Vec<f32>,
    cache: LruCache<Expert>,
}

pub struct GrokModel {
    cfg: GrokConfig,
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
pub struct GrokState {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl GrokState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, GrokError> {
    let v = src
        .read(name)
        .map_err(|_| GrokError::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(GrokError::Load(format!(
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
) -> Result<(Weight, usize), GrokError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(GrokError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(GrokError::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// `cap · tanh(x / cap)`; `cap <= 0` leaves `x` alone.
pub fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}
/// GELU, tanh approximation.
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}
/// Softmax over every logit, then the best `k` with their probabilities (not renormalised).
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let z: f32 = e.iter().sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, e[i] / z)).collect()
}

impl GrokModel {
    pub fn load(
        cfg: GrokConfig,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<GrokModel, GrokError> {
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
            layers.push(Layer {
                attn_norm: vec1(s, &n("attn_norm.weight"), h)?,
                wq: mat(s, &n("attn_q.weight"), Some(qd), h, o)?.0,
                wk: mat(s, &n("attn_k.weight"), Some(kd), h, o)?.0,
                wv: mat(s, &n("attn_v.weight"), Some(kd), h, o)?.0,
                wo: mat(s, &n("attn_output.weight"), Some(h), qd, o)?.0,
                attn_out_norm: vec1(s, &n("attn_out_norm.weight"), h)?,
                ffn_norm: vec1(s, &n("ffn_norm.weight"), h)?,
                router: vec1(s, &n("ffn_gate_inp.weight"), cfg.experts * h)?,
                bank: Bank {
                    src: src.clone(),
                    gate: n("ffn_gate_exps.weight"),
                    up: n("ffn_up_exps.weight"),
                    down: n("ffn_down_exps.weight"),
                    hidden: h,
                    ff: cfg.ff,
                    mmap: o.mmap,
                },
                out_norm: vec1(s, &n("layer_output_norm.weight"), h)?,
                cache: LruCache::default(),
            });
        }
        let rope = rope_inv_freq(cfg.theta, cfg.head_dim, RopeScaling::None);
        Ok(GrokModel {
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

    pub fn config(&self) -> &GrokConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn new_state(&self) -> GrokState {
        GrokState {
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
    /// into the memory that is left (a bounded per-layer cache of experts uploaded when first used,
    /// released when evicted). Never fails: without a usable device, or for what does not fit, the
    /// CPU keeps running.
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
        let (h, ff) = (self.cfg.hidden, self.cfg.ff);
        let logits: Vec<f32> = l
            .router
            .chunks_exact(h)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut out = vec![0.0f32; h];
        for (e, w) in route(&logits, self.cfg.used) {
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
                    Ok::<_, GrokError>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.gate, ex.dev[0].as_ref(), h, x, &mut g)?;
            mv_res(ac, &ex.up, ex.dev[1].as_ref(), h, x, &mut u)?;
            for i in 0..ff {
                g[i] = gelu(g[i]) * u[i];
            }
            mv_res(ac, &ex.down, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += w * d);
        }
        Ok(out)
    }

    fn step(&self, st: &mut GrokState, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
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
        x.iter_mut().for_each(|v| *v *= c.embed_scale);
        let group = nh / nkv;
        for (li, l) in self.layers.iter().enumerate() {
            let a = rms(&x, &l.attn_norm, eps);
            let (mut q, mut k, mut v) =
                (vec![0.0; nh * hd], vec![0.0; nkv * hd], vec![0.0; nkv * hd]);
            self.mv(&l.wq, h, &a, &mut q)?;
            self.mv(&l.wk, h, &a, &mut k)?;
            self.mv(&l.wv, h, &a, &mut v)?;
            for hh in 0..nh {
                rope_apply(&mut q[hh * hd..(hh + 1) * hd], pos, &self.rope);
            }
            for hh in 0..nkv {
                rope_apply(&mut k[hh * hd..(hh + 1) * hd], pos, &self.rope);
            }
            let cache = &mut st.caches[li];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let n = cache.k.len() / (nkv * hd);
            let mut att = vec![0.0f32; nh * hd];
            let mut sc = vec![0.0f32; n];
            for head in 0..nh {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, s) in sc.iter_mut().enumerate() {
                    let kk = &cache.k[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let dot = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>();
                    *s = softcap(dot * c.attn_scale, c.softcap);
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
            let proj = rms(&proj, &l.attn_out_norm, eps);
            x.iter_mut().zip(&proj).for_each(|(a, b)| *a += b);
            let f = self.experts(l, &rms(&x, &l.ffn_norm, eps))?;
            let f = rms(&f, &l.out_norm, eps);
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
        logits.iter_mut().for_each(|v| *v *= c.logit_scale);
        Ok(logits)
    }

    /// Feed `tokens`, return the logits of the last one. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut GrokState,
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
    use crate::quant::DType;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const FF: usize = 32;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 8;
    const E: usize = 4;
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
        /// explicit multipliers/cap written to the file (`None` = leave the defaults to the loader)
        cap: Option<f32>,
        emb: Option<f32>,
        out: Option<f32>,
        /// factor on the weights of the two post norms
        post: f32,
        scale: f32,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                cap: None,
                emb: Some(1.0), // 78 would saturate a tiny random model
                out: None,
                post: 1.0,
                scale: 0.6,
            }
        }
    }

    fn write(path: &std::path::Path, o: Opt) {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut t: Vec<(String, Vec<u64>, DType, Vec<u8>)> = vec![];
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((
                n.into(),
                s.iter().map(|x| *x as u64).collect(),
                DType::F32,
                d.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        };
        let sc = o.scale;
        let norm = |r: &mut Rng, n, k: f32| {
            r.mat(n, 0.4)
                .iter()
                .map(|v| (1.0 + v) * k)
                .collect::<Vec<f32>>()
        };
        f("token_embd.weight", &[V, H], r.mat(V * H, sc));
        f("output_norm.weight", &[H], norm(&mut r, H, 1.0));
        f("output.weight", &[V, H], r.mat(V * H, sc));
        for i in 0..L {
            let n = |p: &str| format!("blk.{i}.{p}");
            f(&n("attn_norm.weight"), &[H], norm(&mut r, H, 1.0));
            f(&n("attn_q.weight"), &[NH * HD, H], r.mat(NH * HD * H, sc));
            f(&n("attn_k.weight"), &[NKV * HD, H], r.mat(NKV * HD * H, sc));
            f(&n("attn_v.weight"), &[NKV * HD, H], r.mat(NKV * HD * H, sc));
            f(
                &n("attn_output.weight"),
                &[H, NH * HD],
                r.mat(H * NH * HD, sc),
            );
            f(&n("attn_out_norm.weight"), &[H], norm(&mut r, H, o.post));
            f(&n("ffn_norm.weight"), &[H], norm(&mut r, H, 1.0));
            f(&n("ffn_gate_inp.weight"), &[E, H], r.mat(E * H, 1.0));
            for (nm, shape) in [
                ("ffn_gate_exps", [E, FF, H]),
                ("ffn_up_exps", [E, FF, H]),
                ("ffn_down_exps", [E, H, FF]),
            ] {
                f(
                    &n(&format!("{nm}.weight")),
                    &shape,
                    r.mat(shape.iter().product(), sc),
                );
            }
            f(
                &n("layer_output_norm.weight"),
                &[H],
                norm(&mut r, H, o.post),
            );
        }
        let a = "grok";
        let mut meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(L as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(NKV as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.expert_count"), M::U32(E as u32)),
            (format!("{a}.expert_used_count"), M::U32(2)),
            (format!("{a}.expert_feed_forward_length"), M::U32(FF as u32)),
            (format!("{a}.rope.freq_base"), M::F32(10000.0)),
        ];
        for (k, v) in [
            ("attn_logit_softcapping", o.cap),
            ("embedding_scale", o.emb),
            ("logit_scale", o.out),
        ] {
            if let Some(v) = v {
                meta.push((format!("{a}.{k}"), M::F32(v)));
            }
        }
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, d, _)| TensorDesc::new(n.clone(), s, *d))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].3.clone())).unwrap();
    }

    fn open(o: Opt) -> GrokModel {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "grok-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, o);
        let f = GgufFile::open(&p).unwrap();
        assert!(handles(f.gguf.architecture().unwrap()));
        let cfg = GrokConfig::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let opts = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        GrokModel::load(cfg, &src, opts).unwrap()
    }
    fn run(m: &GrokModel, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(diff(a, b) < 1e-4, "{}", diff(a, b));
    }
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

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
        assert!(st.bytes() > 0);
    }

    #[test]
    fn defaults_are_the_grok_constants() {
        let m = open(Opt {
            emb: None,
            out: None,
            ..Opt::new()
        });
        let c = m.config();
        assert!((c.embed_scale - 78.38367).abs() < 1e-3);
        assert!((c.logit_scale - 0.57735).abs() < 1e-4);
        assert_eq!(c.softcap, 30.0);
        assert!((c.attn_scale - 1.0 / 8f32.sqrt()).abs() < 1e-7);
    }

    #[test]
    fn the_output_and_embedding_multipliers_are_applied() {
        let one = run(
            &open(Opt {
                out: Some(1.0),
                ..Opt::new()
            }),
            &TOKS,
        );
        let half = run(
            &open(Opt {
                out: Some(0.5),
                ..Opt::new()
            }),
            &TOKS,
        );
        for (a, b) in one.iter().zip(&half) {
            assert_eq!(a * 0.5, *b);
        }
        let big = run(
            &open(Opt {
                emb: Some(3.0),
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(diff(&big, &run(&open(Opt::new()), &TOKS)) > 1e-4);
    }

    #[test]
    fn soft_cap_bounds_the_scores_and_changes_attention() {
        assert!(softcap(1e6, 30.0) <= 30.0 && softcap(-1e6, 30.0) >= -30.0);
        assert!((softcap(0.3, 30.0) - 0.3).abs() < 1e-3);
        assert_eq!(softcap(7.0, 0.0), 7.0);
        let cap = |c| {
            run(
                &open(Opt {
                    cap: Some(c),
                    ..Opt::new()
                }),
                &TOKS,
            )
        };
        // a huge cap is no cap; a tiny one flattens the attention weights
        close(&cap(1e6), &cap(0.0));
        assert!(diff(&cap(0.01), &cap(0.0)) > 1e-4);
    }

    #[test]
    fn the_two_post_norms_gate_what_joins_the_residual_stream() {
        // zero post norms: neither attention nor the experts add anything, so the context is
        // invisible and only the last token (embedding, final norm, head) decides
        let m = open(Opt {
            post: 0.0,
            ..Opt::new()
        });
        close(&run(&m, &[4, 7, 12]), &run(&m, &[12]));
        let n = open(Opt::new());
        assert!(diff(&run(&n, &[4, 7, 12]), &run(&n, &[12])) > 1e-4);
    }

    #[test]
    fn routing_is_a_full_softmax_without_renormalising() {
        let r = route(&[0.1, 2.0, -1.0, 1.9], 2);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 3]);
        let z: f32 = [0.1f32, 2.0, -1.0, 1.9].iter().map(|v| v.exp()).sum();
        assert!((r[0].1 - 2.0f32.exp() / z).abs() < 1e-6);
        assert!(r.iter().map(|p| p.1).sum::<f32>() < 1.0);
        assert!(
            (gelu(0.0)).abs() < 1e-9 && (gelu(3.0) - 3.0).abs() < 0.01 && gelu(-4.0).abs() < 1e-3
        );
        assert!((gelu(1.0) - 0.8412).abs() < 1e-3);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices > 4, "{rep:?}");
        close(&run(&m, &TOKS), &cpu);
        assert!(m.accel_failure().is_none());
        m.attach_backend(Odd::new(8, 1.0, None));
        close(&run(&m, &TOKS), &cpu);
        assert!(m.accel_failure().is_some());
        assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
    }

    #[test]
    fn experts_run_on_the_device_and_survive_its_loss() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.note.contains("routed experts"), "{rep:?}");
        close(&run(&m, &TOKS), &cpu);
        let (n, bytes) = m.resident_experts();
        assert!(n > 0 && bytes > 0, "{n} {bytes}");
        close(&run(&m, &TOKS), &cpu);
        assert_eq!(m.resident_experts(), (n, bytes));
        m.attach_backend(Odd::new(usize::MAX, 1.5, None));
        assert_eq!(m.resident_experts(), (0, 0));
        for ok in [3, 20, 60, 150] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            close(&run(&m, &TOKS), &cpu);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
    }
}
