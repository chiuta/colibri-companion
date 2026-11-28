//! Llama 4 (Scout and Maverick), run from a GGUF file (architecture `llama4`).
//!
//! What sets it apart from the shared Llama decoder in `model.rs`:
//! * **iRoPE** — every fourth layer has no rotary embedding at all ("NoPE") and attends to the
//!   whole context, with its query scaled by `1 + 0.1·ln(1 + floor((pos+1)/8192))` ("attention
//!   temperature tuning") so that long contexts stay sharp; the other layers use rotary embeddings
//!   (adjacent-pair layout, optional llama3-style frequency scaling) and look only at the tokens
//!   of their own *chunk* of `attention.chunk_size` positions.
//! * on the rotary layers the queries and keys are L2-normalised per head (no weights) after the
//!   rotation.
//! * a layer's feed-forward is either dense or, every `interleave_moe_layer_step`-th layer, a
//!   mixture: one always-on shared expert plus the top-k routed experts. The router is a plain
//!   linear map; a routed expert's *input* is multiplied by `sigmoid(logit)` of its router logit
//!   (not its output), and the experts use SwiGLU.
//!
//! Own model, own cache, reached through `family::load_any`. Written from the published
//! architecture. Checked on small synthetic models; **not** compared with a real Llama 4 file.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::arch::RopeScaling;
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::gptoss::slice_weight;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::model::{ModelError, Weight, rope_inv_freq};
use std::sync::Arc;

#[derive(Debug)]
pub enum Llama4Error {
    Config(String),
    Load(String),
}
impl std::fmt::Display for Llama4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Llama4Error::Config(s) | Llama4Error::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for Llama4Error {}
fn load_err(e: impl std::fmt::Display) -> Llama4Error {
    Llama4Error::Load(e.to_string())
}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(arch, "llama4" | "llama-4" | "llama_4")
}

#[derive(Clone, Debug, PartialEq)]
pub struct Llama4Config {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub context: usize,
    pub eps: f32,
    /// Feed-forward width of a dense layer.
    pub ff: usize,
    /// Width of a routed or shared expert.
    pub moe_ff: usize,
    pub experts: usize,
    pub used: usize,
    /// Every n-th layer (counting from 1) is a mixture layer; 1 = all of them, 0 = none.
    pub moe_step: usize,
    /// Every n-th layer (counting from 1) has no rotary embedding; 0 = none.
    pub nope_interval: usize,
    pub chunk: usize,
    pub qk_norm: bool,
    /// Query scale `1 + temp_scale · ln(1 + floor((pos+1) / temp_floor))` on NoPE layers; 0 = off.
    pub temp_scale: f32,
    pub temp_floor: f32,
    pub theta: f64,
    pub rope_dim: usize,
    /// llama3-style frequency scaling `(factor, low, high, original context)`.
    pub rope_scaling: Option<(f64, f64, f64, f64)>,
}

impl Llama4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Llama4Config, Llama4Error> {
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| Llama4Error::Config(format!("llama4.{k} is missing")))
        };
        let layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let experts = g.get_u64("expert_count").unwrap_or(0) as usize;
        let used = g.get_u64("expert_used_count").unwrap_or(1) as usize;
        if layers > 512 || hidden > 1 << 16 || heads > 1 << 10 || experts > 4096 {
            return Err(Llama4Error::Config("implausible model size".into()));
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
            return Err(Llama4Error::Config(format!(
                "{heads} heads, {kv_heads} key/value heads, head size {head_dim} do not fit"
            )));
        }
        if experts > 0 && (used == 0 || used > experts) {
            return Err(Llama4Error::Config(
                "experts used does not fit the expert count".into(),
            ));
        }
        let ff = g
            .get_u64("feed_forward_length")
            .map_or(hidden, |v| v as usize);
        let rope_dim = g
            .get_u64("rope.dimension_count")
            .filter(|v| *v > 0)
            .map_or(head_dim, |v| v as usize)
            .min(head_dim);
        if !rope_dim.is_multiple_of(2) {
            return Err(Llama4Error::Config("odd rotary size".into()));
        }
        let rope_scaling = g
            .get_f64("rope.scaling.factor")
            .filter(|f| *f > 1.0)
            .map(|f| {
                (
                    f,
                    g.get_f64("rope.scaling.low_freq_factor").unwrap_or(1.0),
                    g.get_f64("rope.scaling.high_freq_factor").unwrap_or(4.0),
                    g.get_u64("rope.scaling.original_context_length")
                        .unwrap_or(8192) as f64,
                )
            });
        Ok(Llama4Config {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            context: g.get_u64("context_length").unwrap_or(131_072) as usize,
            eps: g
                .get_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5) as f32,
            ff,
            moe_ff: g
                .get_u64("expert_feed_forward_length")
                .filter(|v| *v > 0)
                .map_or(ff, |v| v as usize),
            experts,
            used,
            moe_step: g.get_u64("interleave_moe_layer_step").unwrap_or(1) as usize,
            nope_interval: g.get_u64("no_rope_layer_interval").unwrap_or(4) as usize,
            chunk: g
                .get_u64("attention.chunk_size")
                .filter(|v| *v > 0)
                .map_or(8192, |v| v as usize),
            qk_norm: g.get_u64("attention.use_qk_norm").is_none_or(|v| v != 0),
            temp_scale: g.get_f64("attention.temperature_scale").unwrap_or(0.1) as f32,
            temp_floor: g
                .get_f64("attention.temperature_length")
                .filter(|v| *v > 0.0)
                .unwrap_or(8192.0) as f32,
            theta: g.get_f64("rope.freq_base").unwrap_or(500_000.0),
            rope_dim,
            rope_scaling,
        })
    }

    /// Layer `i` (from 0) has no rotary embedding and attends to everything.
    pub fn nope(&self, i: usize) -> bool {
        self.nope_interval > 0 && (i + 1).is_multiple_of(self.nope_interval)
    }
    /// Layer `i` (from 0) has a mixture of experts instead of a dense MLP.
    pub fn moe(&self, i: usize) -> bool {
        self.experts > 0 && self.moe_step > 0 && (i + 1).is_multiple_of(self.moe_step)
    }
}

/// A dense SwiGLU MLP (also the shared expert).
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
impl Bank {
    fn get(&self, e: usize) -> Result<Expert, Llama4Error> {
        let (h, ff) = (self.hidden, self.ff);
        let w = |n: &str, s: usize, r: usize, c: usize| {
            slice_weight(&self.src, n, s, r, c, self.mmap).map_err(Llama4Error::Load)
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

struct Moe {
    router: Vec<f32>,
    bank: Bank,
    shared: Mlp,
    cache: LruCache<Expert>,
}
enum Ffn {
    Dense(Mlp),
    Moe(Box<Moe>),
}

struct Layer {
    nope: bool,
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

pub struct Llama4Model {
    cfg: Llama4Config,
    embed: Weight,
    head: Option<Weight>,
    final_norm: Vec<f32>,
    layers: Vec<Layer>,
    vocab: usize,
    /// rotary inverse frequencies (one per adjacent pair)
    inv: Vec<f64>,
    accel: Option<Accel>,
}

#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
    /// absolute position of the first stored entry
    first: usize,
}
pub struct Llama4State {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl Llama4State {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, Llama4Error> {
    let v = src
        .read(name)
        .map_err(|_| Llama4Error::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(Llama4Error::Load(format!(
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
) -> Result<(Weight, usize), Llama4Error> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(Llama4Error::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(Llama4Error::Load(format!(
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
/// `x / sqrt(mean(x²) + eps)` in place (an RMS norm without weights).
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= inv);
}
/// Rotary embedding on adjacent pairs `(x[2i], x[2i+1])`; the rest of the head is left alone.
pub fn rope_pairs(head: &mut [f32], pos: usize, inv: &[f64]) {
    for (i, f) in inv.iter().enumerate() {
        let (s, c) = (pos as f64 * f).sin_cos();
        let (a, b) = (head[2 * i] as f64, head[2 * i + 1] as f64);
        head[2 * i] = (a * c - b * s) as f32;
        head[2 * i + 1] = (a * s + b * c) as f32;
    }
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
/// Query multiplier of a NoPE layer at position `pos`.
pub fn temperature(pos: usize, scale: f32, floor: f32) -> f32 {
    if scale == 0.0 {
        return 1.0;
    }
    1.0 + scale * (((pos + 1) as f32 / floor).floor() + 1.0).ln()
}
/// Best `k` router logits with `sigmoid(logit)` as the weight (to multiply the expert's input).
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, sigmoid(logits[i]))).collect()
}

impl Llama4Model {
    pub fn load(
        cfg: Llama4Config,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<Llama4Model, Llama4Error> {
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
        let mlp = |g: &str, u: &str, d: &str| -> Result<Mlp, Llama4Error> {
            let (gate, ff) = mat(s, g, None, h, o)?;
            let up = mat(s, u, Some(ff), h, o)?.0;
            let down = mat(s, d, Some(h), ff, o)?.0;
            Ok(Mlp { gate, up, down, ff })
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| format!("blk.{i}.{p}");
            let ffn = if cfg.moe(i) {
                Ffn::Moe(Box::new(Moe {
                    router: vec1(s, &n("ffn_gate_inp.weight"), cfg.experts * h)?,
                    bank: Bank {
                        src: src.clone(),
                        gate: n("ffn_gate_exps.weight"),
                        up: n("ffn_up_exps.weight"),
                        down: n("ffn_down_exps.weight"),
                        hidden: h,
                        ff: cfg.moe_ff,
                        mmap: o.mmap,
                    },
                    shared: mlp(
                        &n("ffn_gate_shexp.weight"),
                        &n("ffn_up_shexp.weight"),
                        &n("ffn_down_shexp.weight"),
                    )?,
                    cache: LruCache::default(),
                }))
            } else {
                Ffn::Dense(mlp(
                    &n("ffn_gate.weight"),
                    &n("ffn_up.weight"),
                    &n("ffn_down.weight"),
                )?)
            };
            layers.push(Layer {
                nope: cfg.nope(i),
                attn_norm: vec1(s, &n("attn_norm.weight"), h)?,
                wq: mat(s, &n("attn_q.weight"), Some(qd), h, o)?.0,
                wk: mat(s, &n("attn_k.weight"), Some(kd), h, o)?.0,
                wv: mat(s, &n("attn_v.weight"), Some(kd), h, o)?.0,
                wo: mat(s, &n("attn_output.weight"), Some(h), qd, o)?.0,
                ffn_norm: vec1(s, &n("ffn_norm.weight"), h)?,
                ffn,
            });
        }
        let pairs = cfg.rope_dim / 2;
        let inv = if s.has("rope_freqs.weight") {
            // per-pair divisors written by the converter for llama3-style scaling
            let f = vec1(s, "rope_freqs.weight", pairs)?;
            let (base, _) = rope_inv_freq(cfg.theta, cfg.rope_dim, RopeScaling::None);
            base.iter().zip(&f).map(|(b, f)| b / *f as f64).collect()
        } else {
            let sc = match cfg.rope_scaling {
                Some((factor, low_freq_factor, high_freq_factor, original_max)) => {
                    RopeScaling::Llama3 {
                        factor,
                        low_freq_factor,
                        high_freq_factor,
                        original_max,
                    }
                }
                None => RopeScaling::None,
            };
            rope_inv_freq(cfg.theta, cfg.rope_dim, sc).0
        };
        Ok(Llama4Model {
            cfg,
            embed,
            head,
            final_norm,
            layers,
            vocab,
            inv,
            accel: None,
        })
    }

    pub fn config(&self) -> &Llama4Config {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn new_state(&self) -> Llama4State {
        Llama4State {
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

    fn moe_layers(&self) -> impl Iterator<Item = &Moe> {
        self.layers.iter().filter_map(|l| match &l.ffn {
            Ffn::Moe(m) => Some(&**m),
            _ => None,
        })
    }

    /// Put the attention matrices, the dense and shared MLPs and the output head on `be`, and let
    /// the routed experts follow into the memory that is left (a bounded per-layer cache of experts
    /// uploaded when first used, released when evicted). Never fails: without a usable device, or
    /// for what does not fit, the CPU keeps running.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        for m in self.moe_layers() {
            m.cache.reset(0);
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
            let mlp = match &l.ffn {
                Ffn::Dense(m) => m,
                Ffn::Moe(m) => &m.shared,
            };
            items.extend([
                Item::new(&mlp.gate, h, false),
                Item::new(&mlp.up, h, false),
                Item::new(&mlp.down, mlp.ff, false),
            ]);
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        let n_moe = self.moe_layers().count();
        if let (Some(a), Some(m0)) = (&self.accel, self.moe_layers().next())
            && let Ok(ex) = m0.bank.get(0)
        {
            let (h, ff) = (self.cfg.hidden, self.cfg.moe_ff);
            let bytes = [(&ex.gate, h), (&ex.up, h), (&ex.down, ff)]
                .iter()
                .map(|(w, c)| weight_bytes(w, *c))
                .sum::<Option<u64>>()
                .unwrap_or(0);
            let cap = a.expert_cap(bytes, n_moe, self.cfg.experts, self.cfg.used);
            for m in self.moe_layers() {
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
        (
            self.moe_layers().map(|m| m.cache.len()).sum(),
            self.accel.as_ref().map_or(0, Accel::resident_bytes),
        )
    }

    /// `down(silu(gate x) * up x)` of a dense MLP.
    fn mlp(&self, m: &Mlp, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        let (mut g, mut u, mut d) = (vec![0.0; m.ff], vec![0.0; m.ff], vec![0.0; h]);
        self.mv(&m.gate, h, x, &mut g)?;
        self.mv(&m.up, h, x, &mut u)?;
        crate::ops::silu_mul(&mut g, &u);
        self.mv(&m.down, m.ff, &g, &mut d)?;
        Ok(d)
    }

    fn moe(&self, m: &Moe, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (h, ff) = (self.cfg.hidden, self.cfg.moe_ff);
        let logits: Vec<f32> = m
            .router
            .chunks_exact(h)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape("the router produced a non-number".into()));
        }
        let mut out = self.mlp(&m.shared, x)?;
        for (e, w) in route(&logits, self.cfg.used) {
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
                    Ok::<_, Llama4Error>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            // the router score scales the expert's input, not its output
            let xs: Vec<f32> = x.iter().map(|v| v * w).collect();
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.gate, ex.dev[0].as_ref(), h, &xs, &mut g)?;
            mv_res(ac, &ex.up, ex.dev[1].as_ref(), h, &xs, &mut u)?;
            crate::ops::silu_mul(&mut g, &u);
            mv_res(ac, &ex.down, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += d);
        }
        Ok(out)
    }

    fn step(&self, st: &mut Llama4State, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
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
        for (li, l) in self.layers.iter().enumerate() {
            let a = rms(&x, &l.attn_norm, eps);
            let (mut q, mut k, mut v) =
                (vec![0.0; nh * hd], vec![0.0; nkv * hd], vec![0.0; nkv * hd]);
            self.mv(&l.wq, h, &a, &mut q)?;
            self.mv(&l.wk, h, &a, &mut k)?;
            self.mv(&l.wv, h, &a, &mut v)?;
            if l.nope {
                let t = temperature(pos, c.temp_scale, c.temp_floor);
                if t != 1.0 {
                    q.iter_mut().for_each(|v| *v *= t);
                }
            } else {
                for hh in 0..nh {
                    rope_pairs(&mut q[hh * hd..(hh + 1) * hd], pos, &self.inv);
                }
                for hh in 0..nkv {
                    rope_pairs(&mut k[hh * hd..(hh + 1) * hd], pos, &self.inv);
                }
                if c.qk_norm {
                    q.chunks_exact_mut(hd).for_each(|s| l2_norm(s, eps));
                    k.chunks_exact_mut(hd).for_each(|s| l2_norm(s, eps));
                }
            }
            let cache = &mut st.caches[li];
            if cache.k.is_empty() {
                cache.first = pos;
            }
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            // rotary layers see only their own chunk: older chunks are dropped for good
            if !l.nope {
                let start = pos / c.chunk * c.chunk;
                if start > cache.first {
                    let drop = start - cache.first;
                    cache.k.drain(..drop * nkv * hd);
                    cache.v.drain(..drop * nkv * hd);
                    cache.first = start;
                }
            }
            let (lo, hi) = (0, cache.k.len() / (nkv * hd));
            let mut att = vec![0.0f32; nh * hd];
            let mut sc = vec![0.0f32; hi - lo];
            for head in 0..nh {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, s) in (lo..hi).zip(sc.iter_mut()) {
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
                for (t, s) in (lo..hi).zip(&sc) {
                    let vv = &cache.v[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let w = s / z;
                    o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
                }
            }
            let mut proj = vec![0.0; h];
            self.mv(&l.wo, nh * hd, &att, &mut proj)?;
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
        st: &mut Llama4State,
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
        layers: usize,
        moe_step: u32,
        nope: u32,
        chunk: u32,
        qk_norm: bool,
        temp: f32,
        floor: f32,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                layers: 4,
                moe_step: 2,
                nope: 4,
                chunk: 5,
                qk_norm: true,
                temp: 0.1,
                floor: 4.0,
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
        let sc = 0.6;
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("token_embd.weight", &[V, H], r.mat(V * H, sc));
        f("output_norm.weight", &[H], norm(&mut r, H));
        f("output.weight", &[V, H], r.mat(V * H, sc));
        for i in 0..o.layers {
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
            f(&n("ffn_norm.weight"), &[H], norm(&mut r, H));
            if o.moe_step > 0 && (i as u32 + 1).is_multiple_of(o.moe_step) {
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
                f(&n("ffn_gate_shexp.weight"), &[FF, H], r.mat(FF * H, sc));
                f(&n("ffn_up_shexp.weight"), &[FF, H], r.mat(FF * H, sc));
                f(&n("ffn_down_shexp.weight"), &[H, FF], r.mat(H * FF, sc));
            } else {
                f(&n("ffn_gate.weight"), &[FF, H], r.mat(FF * H, sc));
                f(&n("ffn_up.weight"), &[FF, H], r.mat(FF * H, sc));
                f(&n("ffn_down.weight"), &[H, FF], r.mat(H * FF, sc));
            }
        }
        let a = "llama4";
        let meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(o.layers as u32)),
            (format!("{a}.context_length"), M::U32(64)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.feed_forward_length"), M::U32(FF as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.head_count_kv"), M::U32(NKV as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.attention.chunk_size"), M::U32(o.chunk)),
            (
                format!("{a}.attention.use_qk_norm"),
                M::U32(o.qk_norm as u32),
            ),
            (format!("{a}.attention.temperature_scale"), M::F32(o.temp)),
            (format!("{a}.attention.temperature_length"), M::F32(o.floor)),
            (format!("{a}.no_rope_layer_interval"), M::U32(o.nope)),
            (format!("{a}.interleave_moe_layer_step"), M::U32(o.moe_step)),
            (format!("{a}.expert_count"), M::U32(E as u32)),
            (format!("{a}.expert_used_count"), M::U32(1)),
            (format!("{a}.expert_feed_forward_length"), M::U32(FF as u32)),
            (format!("{a}.rope.freq_base"), M::F32(500000.0)),
            (format!("{a}.rope.scaling.factor"), M::F32(8.0)),
            (format!("{a}.rope.scaling.low_freq_factor"), M::F32(1.0)),
            (format!("{a}.rope.scaling.high_freq_factor"), M::F32(4.0)),
            (
                format!("{a}.rope.scaling.original_context_length"),
                M::U32(16),
            ),
        ];
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, d, _)| TensorDesc::new(n.clone(), s, *d))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].3.clone())).unwrap();
    }

    fn open(o: Opt) -> Llama4Model {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "llama4-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, o);
        let f = GgufFile::open(&p).unwrap();
        assert!(handles(f.gguf.architecture().unwrap()));
        let cfg = Llama4Config::from_gguf(&f.gguf).unwrap();
        let src: Arc<dyn WeightFile> = Arc::new(f);
        let opts = LoadOptions {
            prefer_quantized: true,
            mmap: true,
            ..LoadOptions::default()
        };
        Llama4Model::load(cfg, &src, opts).unwrap()
    }
    fn run(m: &Llama4Model, toks: &[usize]) -> Vec<f32> {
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
    fn layer_pattern_follows_the_config() {
        let m = open(Opt::new());
        let c = m.config();
        assert_eq!(
            (0..4).map(|i| c.nope(i)).collect::<Vec<_>>(),
            [false, false, false, true]
        );
        assert_eq!(
            (0..4).map(|i| c.moe(i)).collect::<Vec<_>>(),
            [false, true, false, true]
        );
        assert!(matches!(m.layers[0].ffn, Ffn::Dense(_)));
        assert!(matches!(m.layers[1].ffn, Ffn::Moe(_)));
        assert!(c.rope_scaling.is_some());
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
    }

    #[test]
    fn chunked_layers_forget_across_chunks() {
        // no NoPE layer, chunks of 3: the second chunk cannot see the first
        let o = Opt {
            nope: 100,
            chunk: 3,
            ..Opt::new()
        };
        let m = open(o);
        let a = run(&m, &[1, 2, 3, 4, 5, 6]);
        let b = run(&m, &[9, 8, 7, 4, 5, 6]);
        assert_eq!(a, b);
        // inside one chunk the first token matters
        assert!(diff(&run(&m, &[1, 4, 5]), &run(&m, &[9, 4, 5])) > 1e-4);
        // with a long chunk the beginning is visible again
        let wide = open(Opt { chunk: 50, ..o });
        assert!(
            diff(
                &run(&wide, &[1, 2, 3, 4, 5, 6]),
                &run(&wide, &[9, 8, 7, 4, 5, 6])
            ) > 1e-4
        );
        // the cache keeps only the current chunk
        let mut st = m.new_state();
        m.forward_batch(&mut st, &(0..10).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(st.caches[0].k.len(), NKV * HD); // position 9 is alone in chunk 3
        assert_eq!(st.caches[0].first, 9);
    }

    #[test]
    fn a_nope_layer_ignores_the_order_of_earlier_tokens() {
        let nope = Opt {
            layers: 1,
            moe_step: 1,
            nope: 1,
            temp: 0.0,
            ..Opt::new()
        };
        let m = open(nope);
        assert!(m.layers[0].nope);
        let (a, b) = (run(&m, &[4, 7, 12]), run(&m, &[7, 4, 12]));
        assert!(diff(&a, &b) < 1e-4);
        // a rotary layer does not
        let rope = open(Opt { nope: 100, ..nope });
        assert!(diff(&run(&rope, &[4, 7, 12]), &run(&rope, &[7, 4, 12])) > 1e-4);
    }

    #[test]
    fn temperature_tuning_and_qk_norm_change_the_result() {
        assert_eq!(temperature(0, 0.1, 8192.0), 1.0);
        assert_eq!(temperature(8190, 0.1, 8192.0), 1.0);
        let t = temperature(8191, 0.1, 8192.0);
        assert!((t - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
        assert_eq!(temperature(100_000, 0.0, 8192.0), 1.0);
        let all_nope = Opt {
            nope: 1,
            ..Opt::new()
        };
        let (on, off) = (
            run(&open(all_nope), &TOKS),
            run(
                &open(Opt {
                    temp: 0.0,
                    ..all_nope
                }),
                &TOKS,
            ),
        );
        assert!(diff(&on, &off) > 1e-4);
        // before the first floor boundary (pos + 1 < 4) nothing changes
        assert_eq!(
            run(&open(all_nope), &TOKS[..3]),
            run(
                &open(Opt {
                    temp: 0.0,
                    ..all_nope
                }),
                &TOKS[..3]
            )
        );
        let rope = Opt {
            nope: 100,
            ..Opt::new()
        };
        let (n1, n0) = (
            run(&open(rope), &TOKS),
            run(
                &open(Opt {
                    qk_norm: false,
                    ..rope
                }),
                &TOKS,
            ),
        );
        assert!(diff(&n1, &n0) > 1e-4);
    }

    #[test]
    fn helpers_follow_the_formulas() {
        let mut v = [3.0f32, 4.0];
        l2_norm(&mut v, 0.0);
        let ms = ((9.0 + 16.0) / 2.0f32).sqrt();
        assert!((v[0] - 3.0 / ms).abs() < 1e-6 && (v[1] - 4.0 / ms).abs() < 1e-6);
        // adjacent-pair rotation by pos·freq; position 0 is the identity
        let mut p = [1.0f32, 0.0, 0.0, 1.0];
        rope_pairs(&mut p, 0, &[1.0, 0.1]);
        assert_eq!(p, [1.0, 0.0, 0.0, 1.0]);
        rope_pairs(&mut p, 2, &[1.0, 0.1]);
        assert!((p[0] - 2f32.cos()).abs() < 1e-6 && (p[1] - 2f32.sin()).abs() < 1e-6);
        // the routed expert gets sigmoid(logit) of the best logit only
        let r = route(&[0.1, 2.0, -1.0, 1.9], 1);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, 1);
        assert!((r[0].1 - 1.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
        assert_eq!(route(&[0.5, 0.5], 1)[0].0, 0);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = run(&m, &TOKS);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices > 10, "{rep:?}");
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
        let be = Odd::new(usize::MAX, 1.0, None);
        let rep = m.attach_backend(be.clone());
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
