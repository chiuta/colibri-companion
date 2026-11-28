//! T5, FLAN-T5 and mT5 (encoder-decoder) and the encoder-only T5 (`t5encoder`), run from a GGUF file.
//!
//! What sets it apart from the decoder-only models of the other modules:
//! * two stacks: a bidirectional encoder and a causal decoder whose every layer also has a
//!   cross-attention over the encoder output;
//! * `T5LayerNorm` is a plain RMS norm (no mean, no bias);
//! * no rotary embeddings and **no `1/sqrt(d)` scaling** of the attention scores: position enters as
//!   a learned bias per (head, relative-position bucket), added to the scores. The table lives in
//!   layer 0 of each stack and is shared by all its layers (UMT5 instead has a table in **every**
//!   layer: `blk.N.attn_rel_b.weight` for each N is used when present); the encoder buckets both
//!   directions, the decoder only the past. Cross-attention has no position bias;
//! * feed-forward either `act(wi x) -> wo` (original T5, relu) or `act(wi_0 x) * (wi_1 x) -> wo`
//!   (v1.1, FLAN, mT5, UMT5: gelu; some fine-tunes: silu). The activation comes from the
//!   `feed_forward_activation` metadata string when present, else gelu (tanh form) if gated and
//!   relu if not;
//! * the output head is tied to the token embedding (rescaled by `d_model^-0.5`) in the original T5,
//!   separate (no rescale) in v1.1 and later.
//!
//! # Calling convention for generation
//! One state serves one input. The **first** [`T5Model::forward_batch`] call on a fresh state takes
//! the *encoder input* (the caller appends `</s>` as the tokenizer's template says): it encodes the
//! tokens, precomputes the cross-attention keys and values for every decoder layer, feeds the
//! decoder start token, and returns the logits for the first generated token (`state.pos` is then
//! 1). Every **later** call takes decoder tokens (the ones that were generated), exactly like a
//! decoder-only model, and returns the logits after the last one. The encoder-only `t5encoder`
//! architecture has no decoder: `forward_batch` returns the mean-pooled final encoder hidden state
//! (`d_model` values) and keeps no state; [`T5Model::encode`] returns every position.
//!
//! Written from the published architecture. Checked on small synthetic models; **not** compared
//! with a real T5 file.
use crate::accel::{Accel, AttachReport, Item, key_of};
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use std::sync::Arc;

#[derive(Debug)]
pub enum T5Error {
    Config(String),
    Load(String),
}
impl std::fmt::Display for T5Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            T5Error::Config(s) | T5Error::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for T5Error {}

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(arch, "t5" | "t5encoder")
}

/// The feed-forward activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Relu,
    /// the tanh form (`gelu_new`), what gated T5 variants use
    Gelu,
    /// the exact (erf) form, Hugging Face's plain `gelu`
    GeluErf,
    Silu,
}
impl Act {
    /// Hugging Face / GGUF names; a `gated-` prefix is ignored (gating is found from the tensors).
    pub fn parse(s: &str) -> Option<Act> {
        match s.strip_prefix("gated-").map_or(s, |a| {
            // Hugging Face's `gated-gelu` means the tanh form
            if a == "gelu" { "gelu_new" } else { a }
        }) {
            "relu" => Some(Act::Relu),
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" | "gelu_tanh" => Some(Act::Gelu),
            "gelu" => Some(Act::GeluErf),
            "silu" | "swish" => Some(Act::Silu),
            _ => None,
        }
    }
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Relu => x.max(0.0),
            Act::Gelu => gelu(x),
            Act::GeluErf => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
            Act::Silu => x / (1.0 + (-x).exp()),
        }
    }
}

/// Error function, Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7).
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
        + 0.254_829_6)
        * t;
    (1.0 - p * (-x * x).exp()).copysign(x)
}

/// Largest distance with its own bucket; farther ones share the last bucket.
const MAX_DISTANCE: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub struct T5Config {
    pub encoder_layers: usize,
    /// 0 for the encoder-only architecture
    pub decoder_layers: usize,
    pub hidden: usize,
    pub heads: usize,
    /// size of one head of keys, queries and values (`heads * head_dim` need not equal `hidden`)
    pub head_dim: usize,
    pub ff: usize,
    pub buckets: usize,
    pub max_distance: usize,
    pub eps: f32,
    /// longest encoder input and decoder output accepted
    pub context: usize,
    pub decoder_start: usize,
    pub encoder_only: bool,
    /// gated feed-forward (`act(gate) * up`); found from the tensors by [`T5Model::load`]
    pub gated: bool,
    /// feed-forward activation from the `feed_forward_activation` metadata; `None` until
    /// [`T5Model::load`] resolves it (gelu if gated, relu if not)
    pub act: Option<Act>,
    /// every layer has its own position-bias table (UMT5); found from the tensors by `load`
    pub per_layer_bias: bool,
}

impl T5Config {
    pub fn from_gguf(g: &Gguf) -> Result<T5Config, T5Error> {
        let arch = g.architecture().unwrap_or("t5");
        let need = |k: &str| {
            g.get_u64(k)
                .filter(|v| *v > 0)
                .ok_or_else(|| T5Error::Config(format!("{arch}.{k} is missing")))
        };
        let encoder_only = arch == "t5encoder";
        let encoder_layers = need("block_count")? as usize;
        let hidden = need("embedding_length")? as usize;
        let heads = need("attention.head_count")? as usize;
        let ff = need("feed_forward_length")? as usize;
        let decoder_layers = if encoder_only {
            0
        } else {
            g.get_u64("decoder_block_count")
                .filter(|v| *v > 0)
                .map_or(encoder_layers, |v| v as usize)
        };
        if encoder_layers > 512
            || decoder_layers > 512
            || hidden > 1 << 16
            || heads > 1 << 10
            || ff > 1 << 20
        {
            return Err(T5Error::Config("implausible model size".into()));
        }
        let head_dim = g
            .get_u64("attention.key_length")
            .filter(|v| *v > 0)
            .map_or(hidden / heads, |v| v as usize);
        if head_dim == 0 || head_dim > 1 << 12 {
            return Err(T5Error::Config(format!(
                "head size {head_dim} does not fit"
            )));
        }
        if let Some(v) = g.get_u64("attention.value_length")
            && v as usize != head_dim
        {
            return Err(T5Error::Config(format!(
                "value size {v} differs from key size {head_dim}"
            )));
        }
        let buckets = g
            .get_u64("attention.relative_buckets_count")
            .filter(|v| *v > 0)
            .map_or(32, |v| v as usize);
        if !(2..=4096).contains(&buckets) || !buckets.is_multiple_of(2) {
            return Err(T5Error::Config(format!(
                "{buckets} relative position buckets do not fit"
            )));
        }
        let act = match g.meta.get(&format!("{arch}.feed_forward_activation")) {
            None => None,
            Some(v) => Some(v.as_str().and_then(Act::parse).ok_or_else(|| {
                T5Error::Config(format!("{arch}.feed_forward_activation is not known"))
            })?),
        };
        Ok(T5Config {
            encoder_layers,
            decoder_layers,
            hidden,
            heads,
            head_dim,
            ff,
            buckets,
            max_distance: MAX_DISTANCE,
            eps: g
                .get_f64("attention.layer_norm_epsilon")
                .or_else(|| g.get_f64("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-6) as f32,
            context: g.get_u64("context_length").unwrap_or(512).max(1) as usize,
            decoder_start: g.get_u64("decoder_start_token_id").unwrap_or(0) as usize,
            encoder_only,
            gated: false,
            act,
            per_layer_bias: false,
        })
    }
    fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
}

/// The relative-position bucket of a key at `rel = key_position - query_position`.
///
/// Exact for the nearest distances, then logarithmically coarser up to `max_distance`, then one
/// shared bucket. `bidirectional` (encoder) gives half the buckets to keys after the query; the
/// decoder maps every "future" key (which it cannot see anyway) to bucket 0.
pub fn relative_bucket(
    rel: i64,
    bidirectional: bool,
    buckets: usize,
    max_distance: usize,
) -> usize {
    let mut n = -rel; // distance into the past; negative = the key lies ahead
    let mut base = 0usize;
    let mut buckets = buckets;
    if bidirectional {
        buckets /= 2;
        if n < 0 {
            base = buckets;
        }
        n = n.abs();
    } else {
        n = n.max(0);
    }
    let max_exact = (buckets / 2) as i64;
    let within = if n < max_exact {
        n as usize
    } else {
        let r = (n as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln();
        let big = max_exact as usize + (r * (buckets as i64 - max_exact) as f32) as usize;
        big.min(buckets - 1)
    };
    base + within
}

struct Attn {
    norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
}
struct Ffn {
    norm: Vec<f32>,
    gate: Option<Weight>,
    up: Weight,
    down: Weight,
}
struct EncLayer {
    attn: Attn,
    ffn: Ffn,
}
struct DecLayer {
    attn: Attn,
    cross: Attn,
    ffn: Ffn,
}

pub struct T5Model {
    cfg: T5Config,
    embed: Weight,
    /// `None` = tied to the embedding (rescaled by `hidden^-0.5`)
    head: Option<Weight>,
    vocab: usize,
    enc: Vec<EncLayer>,
    /// one `buckets × heads` table (shared by all layers) or one per layer
    enc_bias: Vec<Vec<f32>>,
    enc_norm: Vec<f32>,
    dec: Vec<DecLayer>,
    dec_bias: Vec<Vec<f32>>,
    dec_norm: Vec<f32>,
    accel: Option<Accel>,
}

/// What the encoder left for the decoder: its output and, per decoder layer, the cross-attention
/// keys and values computed from it (`n × heads·head_dim` each).
struct Encoded {
    n: usize,
    out: Vec<f32>,
    ck: Vec<Vec<f32>>,
    cv: Vec<Vec<f32>>,
}
#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
pub struct T5State {
    enc: Option<Encoded>,
    caches: Vec<Cache>,
    /// decoder tokens fed so far (the start token counts)
    pub pos: usize,
}
impl T5State {
    pub fn bytes(&self) -> usize {
        let own: usize = self
            .caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum();
        let enc = self.enc.as_ref().map_or(0, |e| {
            (e.out.len()
                + e.ck.iter().map(Vec::len).sum::<usize>()
                + e.cv.iter().map(Vec::len).sum::<usize>())
                * 4
        });
        own + enc
    }
    /// Length of the encoder input this state holds (0 before the first call).
    pub fn encoder_len(&self) -> usize {
        self.enc.as_ref().map_or(0, |e| e.n)
    }
}

fn attn_items<'a>(a: &'a Attn, (h, inner): (usize, usize), items: &mut Vec<Item<'a>>) {
    items.extend([
        Item::new(&a.wq, h, false),
        Item::new(&a.wk, h, false),
        Item::new(&a.wv, h, false),
        Item::new(&a.wo, inner, false),
    ]);
}
fn ffn_items<'a>(f: &'a Ffn, (h, ff): (usize, usize), items: &mut Vec<Item<'a>>) {
    if let Some(g) = &f.gate {
        items.push(Item::new(g, h, false));
    }
    items.push(Item::new(&f.up, h, false));
    items.push(Item::new(&f.down, ff, false));
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, T5Error> {
    let v = src
        .read(name)
        .map_err(|_| T5Error::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(T5Error::Load(format!(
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
) -> Result<(Weight, usize), T5Error> {
    let w = load_weight(src, name, o)
        .map_err(|e| T5Error::Load(format!("{name} is missing or unreadable ({e})")))?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(T5Error::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(T5Error::Load(format!("{name}: {r} rows, expected {want}")));
    }
    Ok((w, r))
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// The tanh form of GELU that T5 v1.1 uses (`gelu_new`).
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
}

/// `out = softmax(scores) · values` per head. `q` is one query (`heads·hd`), `k`/`v` hold `n` rows
/// of `heads·hd`; `bias(head, t)` is added to each score. No `1/sqrt(hd)` scaling, as in T5.
fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    (nh, hd): (usize, usize),
    bias: &dyn Fn(usize, usize) -> f32,
    out: &mut [f32],
) {
    let inner = nh * hd;
    let mut sc = vec![0.0f32; n];
    for h in 0..nh {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut m = f32::NEG_INFINITY;
        for t in 0..n {
            let kk = &k[t * inner + h * hd..t * inner + (h + 1) * hd];
            sc[t] = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>() + bias(h, t);
            m = m.max(sc[t]);
        }
        let mut z = 0.0;
        for s in sc.iter_mut() {
            *s = (*s - m).exp();
            z += *s;
        }
        let o = &mut out[h * hd..(h + 1) * hd];
        o.fill(0.0);
        for t in 0..n {
            let vv = &v[t * inner + h * hd..t * inner + (h + 1) * hd];
            let w = sc[t] / z;
            o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
        }
    }
}

impl T5Model {
    pub fn load(
        mut cfg: T5Config,
        src: &dyn TensorSource,
        o: LoadOptions,
    ) -> Result<T5Model, T5Error> {
        let s = src;
        let (h, ff, inner) = (cfg.hidden, cfg.ff, cfg.inner());
        let (embed, vocab) = mat(s, "token_embd.weight", None, h, o)?;
        cfg.gated = s.has("enc.blk.0.ffn_gate.weight");
        let act = cfg
            .act
            .unwrap_or(if cfg.gated { Act::Gelu } else { Act::Relu });
        cfg.act = Some(act);
        let attn = |p: &str, q: &str, i: usize| -> Result<Attn, T5Error> {
            let n = |t: &str| format!("{p}.blk.{i}.{t}");
            let out = if s.has(&n(&format!("{q}_o.weight"))) {
                n(&format!("{q}_o.weight"))
            } else {
                n(&format!("{q}_output.weight"))
            };
            Ok(Attn {
                norm: vec1(s, &n(&format!("{q}_norm.weight")), h)?,
                wq: mat(s, &n(&format!("{q}_q.weight")), Some(inner), h, o)?.0,
                wk: mat(s, &n(&format!("{q}_k.weight")), Some(inner), h, o)?.0,
                wv: mat(s, &n(&format!("{q}_v.weight")), Some(inner), h, o)?.0,
                wo: mat(s, &out, Some(h), inner, o)?.0,
            })
        };
        let ffn = |p: &str, i: usize| -> Result<Ffn, T5Error> {
            let n = |t: &str| format!("{p}.blk.{i}.{t}");
            Ok(Ffn {
                norm: vec1(s, &n("ffn_norm.weight"), h)?,
                gate: if cfg.gated {
                    Some(mat(s, &n("ffn_gate.weight"), Some(ff), h, o)?.0)
                } else {
                    None
                },
                up: mat(s, &n("ffn_up.weight"), Some(ff), h, o)?.0,
                down: mat(s, &n("ffn_down.weight"), Some(h), ff, o)?.0,
            })
        };
        let norm_of = |p: &str| -> Result<Vec<f32>, T5Error> {
            let n = format!("{p}.output_norm.weight");
            if s.has(&n) {
                vec1(s, &n, h)
            } else {
                vec1(s, "output_norm.weight", h)
            }
        };
        let mut enc = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            enc.push(EncLayer {
                attn: attn("enc", "attn", i)?,
                ffn: ffn("enc", i)?,
            });
        }
        let bias_of = |p: &str, layers: usize| -> Result<Vec<Vec<f32>>, T5Error> {
            let n = |i: usize| format!("{p}.blk.{i}.attn_rel_b.weight");
            let count = if layers > 1 && s.has(&n(1)) {
                layers
            } else {
                1
            };
            (0..count)
                .map(|i| vec1(s, &n(i), cfg.buckets * cfg.heads))
                .collect()
        };
        let enc_bias = bias_of("enc", cfg.encoder_layers)?;
        cfg.per_layer_bias = enc_bias.len() > 1;
        let enc_norm = norm_of("enc")?;
        let (mut dec, mut dec_bias, mut dec_norm, mut head) = (vec![], vec![], vec![], None);
        if !cfg.encoder_only {
            for i in 0..cfg.decoder_layers {
                dec.push(DecLayer {
                    attn: attn("dec", "attn", i)?,
                    cross: attn("dec", "cross_attn", i)?,
                    ffn: ffn("dec", i)?,
                });
            }
            dec_bias = bias_of("dec", cfg.decoder_layers)?;
            cfg.per_layer_bias |= dec_bias.len() > 1;
            dec_norm = norm_of("dec")?;
            if s.has("output.weight") {
                head = Some(mat(s, "output.weight", Some(vocab), h, o)?.0);
            }
        }
        if !cfg.encoder_only && cfg.decoder_start >= vocab {
            return Err(T5Error::Config(format!(
                "decoder start token {} is outside the vocabulary of {vocab}",
                cfg.decoder_start
            )));
        }
        Ok(T5Model {
            cfg,
            embed,
            head,
            vocab,
            enc,
            enc_bias,
            enc_norm,
            dec,
            dec_bias,
            dec_norm,
            accel: None,
        })
    }

    pub fn config(&self) -> &T5Config {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn is_encoder_only(&self) -> bool {
        self.cfg.encoder_only
    }
    /// The token the decoder is fed first.
    pub fn decoder_start(&self) -> usize {
        self.cfg.decoder_start
    }
    pub fn new_state(&self) -> T5State {
        T5State {
            enc: None,
            caches: vec![Cache::default(); self.cfg.decoder_layers],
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

    /// Put the attention and feed-forward matrices of both stacks and the output head on `be`.
    /// Never fails: without a usable device, or for what does not fit, the CPU keeps running.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        let (h, ff, inner) = (self.cfg.hidden, self.cfg.ff, self.cfg.inner());
        let mut items = vec![];
        if !self.cfg.encoder_only {
            items.push(Item::new(
                self.head.as_ref().unwrap_or(&self.embed),
                h,
                true,
            ));
        }
        for l in &self.enc {
            attn_items(&l.attn, (h, inner), &mut items);
            ffn_items(&l.ffn, (h, ff), &mut items);
        }
        for l in &self.dec {
            attn_items(&l.attn, (h, inner), &mut items);
            attn_items(&l.cross, (h, inner), &mut items);
            ffn_items(&l.ffn, (h, ff), &mut items);
        }
        let (acc, rep) = Accel::build(be, &items);
        self.accel = acc;
        rep
    }

    fn ffn(&self, f: &Ffn, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (h, ff) = (self.cfg.hidden, self.cfg.ff);
        let act = self.cfg.act.unwrap_or(Act::Relu);
        let a = rms(x, &f.norm, self.cfg.eps);
        let mut u = vec![0.0; ff];
        self.mv(&f.up, h, &a, &mut u)?;
        if let Some(g) = &f.gate {
            let mut gv = vec![0.0; ff];
            self.mv(g, h, &a, &mut gv)?;
            for i in 0..ff {
                u[i] *= act.apply(gv[i]);
            }
        } else {
            u.iter_mut().for_each(|v| *v = act.apply(*v));
        }
        let mut d = vec![0.0; h];
        self.mv(&f.down, ff, &u, &mut d)?;
        Ok(d)
    }

    /// Project `x` (already normed) to a query, key and value.
    fn qkv(&self, a: &Attn, x: &[f32]) -> Result<[Vec<f32>; 3], ModelError> {
        let (h, inner) = (self.cfg.hidden, self.cfg.inner());
        let mut r = [vec![0.0; inner], vec![0.0; inner], vec![0.0; inner]];
        let [q, k, v] = &mut r;
        self.mv(&a.wq, h, x, q)?;
        self.mv(&a.wk, h, x, k)?;
        self.mv(&a.wv, h, x, v)?;
        Ok(r)
    }

    /// The position-bias table of layer `i` of a stack (layer 0's when the stack shares one).
    fn table(tabs: &[Vec<f32>], i: usize) -> &[f32] {
        &tabs[if tabs.len() > 1 { i } else { 0 }]
    }

    fn check_tokens(&self, tokens: &[usize]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::NoTokens);
        }
        match tokens.iter().find(|t| **t >= self.vocab) {
            Some(t) => Err(ModelError::Token(*t)),
            None => Ok(()),
        }
    }

    /// The encoder over `tokens`: the final-normed hidden state of every position (`n × hidden`).
    pub fn encode(&self, tokens: &[usize]) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        self.check_tokens(tokens)?;
        if tokens.len() > c.context {
            return Err(ModelError::ContextFull(c.context));
        }
        let (h, nh, hd, inner, n) = (c.hidden, c.heads, c.head_dim, c.inner(), tokens.len());
        let mut x = vec![0.0f32; n * h];
        let mut tmp = vec![];
        for (i, t) in tokens.iter().enumerate() {
            self.embed
                .row_into(*t, h, &mut x[i * h..(i + 1) * h], &mut tmp)?;
        }
        // bucket of key j seen from query i depends on j - i only
        let tab: Vec<usize> = (0..2 * n - 1)
            .map(|d| relative_bucket(d as i64 - (n as i64 - 1), true, c.buckets, c.max_distance))
            .collect();
        for (li, l) in self.enc.iter().enumerate() {
            let tbl = Self::table(&self.enc_bias, li);
            let (mut k, mut v, mut q) = (
                vec![0.0; n * inner],
                vec![0.0; n * inner],
                vec![0.0; n * inner],
            );
            for i in 0..n {
                let a = rms(&x[i * h..(i + 1) * h], &l.attn.norm, c.eps);
                let [qi, ki, vi] = self.qkv(&l.attn, &a)?;
                q[i * inner..(i + 1) * inner].copy_from_slice(&qi);
                k[i * inner..(i + 1) * inner].copy_from_slice(&ki);
                v[i * inner..(i + 1) * inner].copy_from_slice(&vi);
            }
            for i in 0..n {
                let mut att = vec![0.0; inner];
                let bias = |head: usize, j: usize| tbl[tab[j + n - 1 - i] * nh + head];
                attend(
                    &q[i * inner..(i + 1) * inner],
                    &k,
                    &v,
                    n,
                    (nh, hd),
                    &bias,
                    &mut att,
                );
                let mut p = vec![0.0; h];
                self.mv(&l.attn.wo, inner, &att, &mut p)?;
                x[i * h..(i + 1) * h]
                    .iter_mut()
                    .zip(&p)
                    .for_each(|(a, b)| *a += b);
            }
            for i in 0..n {
                let f = self.ffn(&l.ffn, &x[i * h..(i + 1) * h])?;
                x[i * h..(i + 1) * h]
                    .iter_mut()
                    .zip(&f)
                    .for_each(|(a, b)| *a += b);
            }
        }
        let mut out = Vec::with_capacity(n * h);
        for i in 0..n {
            out.extend(rms(&x[i * h..(i + 1) * h], &self.enc_norm, c.eps));
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Shape(
                "the encoder produced a non-number".into(),
            ));
        }
        Ok(out)
    }

    /// Encode `tokens` and precompute every decoder layer's cross-attention keys and values.
    fn start(&self, tokens: &[usize]) -> Result<Encoded, ModelError> {
        let (h, inner) = (self.cfg.hidden, self.cfg.inner());
        let out = self.encode(tokens)?;
        let n = tokens.len();
        let (mut ck, mut cv) = (vec![], vec![]);
        for l in &self.dec {
            let (mut k, mut v) = (vec![0.0; n * inner], vec![0.0; n * inner]);
            for i in 0..n {
                let e = &out[i * h..(i + 1) * h];
                self.mv(&l.cross.wk, h, e, &mut k[i * inner..(i + 1) * inner])?;
                self.mv(&l.cross.wv, h, e, &mut v[i * inner..(i + 1) * inner])?;
            }
            ck.push(k);
            cv.push(v);
        }
        Ok(Encoded { n, out, ck, cv })
    }

    /// One decoder position.
    fn step(&self, st: &mut T5State, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, hd, inner, eps, pos) =
            (c.hidden, c.heads, c.head_dim, c.inner(), c.eps, st.pos);
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= c.context {
            return Err(ModelError::ContextFull(c.context));
        }
        let enc = st
            .enc
            .as_ref()
            .ok_or_else(|| ModelError::Shape("the encoder has not run".into()))?;
        let mut x = vec![0.0; h];
        let mut tmp = vec![];
        self.embed.row_into(token, h, &mut x, &mut tmp)?;
        // keys 0..=pos seen from the query at `pos`: only the distance into the past matters
        let tab: Vec<usize> = (0..=pos)
            .map(|t| relative_bucket(t as i64 - pos as i64, false, c.buckets, c.max_distance))
            .collect();
        for (li, l) in self.dec.iter().enumerate() {
            let a = rms(&x, &l.attn.norm, eps);
            let [q, k, v] = self.qkv(&l.attn, &a)?;
            let cache = &mut st.caches[li];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let mut att = vec![0.0; inner];
            let tbl = Self::table(&self.dec_bias, li);
            let bias = |head: usize, t: usize| tbl[tab[t] * nh + head];
            attend(&q, &cache.k, &cache.v, pos + 1, (nh, hd), &bias, &mut att);
            let mut p = vec![0.0; h];
            self.mv(&l.attn.wo, inner, &att, &mut p)?;
            x.iter_mut().zip(&p).for_each(|(a, b)| *a += b);

            let a = rms(&x, &l.cross.norm, eps);
            let mut q = vec![0.0; inner];
            self.mv(&l.cross.wq, h, &a, &mut q)?;
            let mut att = vec![0.0; inner];
            attend(
                &q,
                &enc.ck[li],
                &enc.cv[li],
                enc.n,
                (nh, hd),
                &|_, _| 0.0,
                &mut att,
            );
            self.mv(&l.cross.wo, inner, &att, &mut p)?;
            x.iter_mut().zip(&p).for_each(|(a, b)| *a += b);

            let f = self.ffn(&l.ffn, &x)?;
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        st.pos += 1;
        if !want {
            return Ok(vec![]);
        }
        self.logits(&x)
    }

    fn logits(&self, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        let mut xn = rms(x, &self.dec_norm, self.cfg.eps);
        if self.head.is_none() {
            let s = (h as f32).powf(-0.5);
            xn.iter_mut().for_each(|v| *v *= s);
        }
        let mut logits = vec![0.0; self.vocab];
        self.mv(
            self.head.as_ref().unwrap_or(&self.embed),
            h,
            &xn,
            &mut logits,
        )?;
        Ok(logits)
    }

    /// See the module documentation for the convention: the first call on a fresh state takes the
    /// encoder input and returns the logits for the first output token; later calls take decoder
    /// tokens. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut T5State,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        if self.cfg.encoder_only {
            let h = self.cfg.hidden;
            let out = self.encode(tokens)?;
            let mut mean = vec![0.0; h];
            for row in out.chunks_exact(h) {
                mean.iter_mut().zip(row).for_each(|(m, v)| *m += v);
            }
            mean.iter_mut().for_each(|m| *m /= tokens.len() as f32);
            return Ok(mean);
        }
        let mut rest = tokens;
        let mut out = vec![];
        if st.enc.is_none() {
            let e = self.start(tokens)?;
            st.enc = Some(e);
            out = self.step(st, self.cfg.decoder_start, true)?;
            rest = &[];
        }
        for (i, t) in rest.iter().enumerate() {
            out = self.step(st, *t, i + 1 == rest.len())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
impl T5Model {
    /// Reference decoder without a cache: runs the whole decoder input through each layer at once.
    fn decode_scratch(&self, enc_tokens: &[usize], dec_tokens: &[usize]) -> Vec<f32> {
        let c = &self.cfg;
        let (h, nh, hd, inner, eps) = (c.hidden, c.heads, c.head_dim, c.inner(), c.eps);
        let e = self.start(enc_tokens).unwrap();
        let mut seq = vec![c.decoder_start];
        seq.extend_from_slice(dec_tokens);
        let n = seq.len();
        let mut x = vec![0.0f32; n * h];
        let mut tmp = vec![];
        for (i, t) in seq.iter().enumerate() {
            self.embed
                .row_into(*t, h, &mut x[i * h..(i + 1) * h], &mut tmp)
                .unwrap();
        }
        for (li, l) in self.dec.iter().enumerate() {
            let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
            for i in 0..n {
                let a = rms(&x[i * h..(i + 1) * h], &l.attn.norm, eps);
                let [qi, ki, vi] = self.qkv(&l.attn, &a).unwrap();
                q.extend(qi);
                k.extend(ki);
                v.extend(vi);
            }
            for i in 0..n {
                let mut att = vec![0.0; inner];
                let tbl = Self::table(&self.dec_bias, li);
                let bias = |head: usize, t: usize| {
                    let b = relative_bucket(t as i64 - i as i64, false, c.buckets, c.max_distance);
                    tbl[b * nh + head]
                };
                // causal: only keys 0..=i
                attend(
                    &q[i * inner..(i + 1) * inner],
                    &k,
                    &v,
                    i + 1,
                    (nh, hd),
                    &bias,
                    &mut att,
                );
                let mut p = vec![0.0; h];
                self.mv(&l.attn.wo, inner, &att, &mut p).unwrap();
                x[i * h..(i + 1) * h]
                    .iter_mut()
                    .zip(&p)
                    .for_each(|(a, b)| *a += b);
            }
            for i in 0..n {
                let a = rms(&x[i * h..(i + 1) * h], &l.cross.norm, eps);
                let mut q = vec![0.0; inner];
                self.mv(&l.cross.wq, h, &a, &mut q).unwrap();
                let mut att = vec![0.0; inner];
                attend(
                    &q,
                    &e.ck[li],
                    &e.cv[li],
                    e.n,
                    (nh, hd),
                    &|_, _| 0.0,
                    &mut att,
                );
                let mut p = vec![0.0; h];
                self.mv(&l.cross.wo, inner, &att, &mut p).unwrap();
                x[i * h..(i + 1) * h]
                    .iter_mut()
                    .zip(&p)
                    .for_each(|(a, b)| *a += b);
                let f = self.ffn(&l.ffn, &x[i * h..(i + 1) * h]).unwrap();
                x[i * h..(i + 1) * h]
                    .iter_mut()
                    .zip(&f)
                    .for_each(|(a, b)| *a += b);
            }
        }
        self.logits(&x[(n - 1) * h..]).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_write::{GgufWriter, MetaValue as M, TensorDesc};
    use crate::loader::GgufFile;
    use crate::quant::DType;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 16;
    const NH: usize = 2;
    const HD: usize = 12; // 2 * 12 = 24 != H, as in mT5-small
    const INNER: usize = NH * HD;
    const FF: usize = 24;
    const V: usize = 20;
    const LE: usize = 2;
    const LD: usize = 3;
    const BK: usize = 8;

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
        gated: bool,
        tied: bool,
        encoder_only: bool,
        seed: u64,
        /// `feed_forward_activation` metadata
        act: Option<&'static str>,
        /// a position-bias table in every layer (UMT5)
        per_layer: bool,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                gated: true,
                tied: false,
                encoder_only: false,
                seed: 0x1234_5678_9abc_def1,
                act: None,
                per_layer: false,
            }
        }
    }

    fn write(path: &std::path::Path, o: Opt) {
        let mut r = Rng(o.seed);
        let mut t: Vec<(String, Vec<u64>, Vec<u8>)> = vec![];
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((
                n.into(),
                s.iter().map(|x| *x as u64).collect(),
                d.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        };
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("token_embd.weight", &[V, H], r.mat(V * H, 1.0));
        let stacks: &[(&str, usize)] = if o.encoder_only {
            &[("enc", LE)]
        } else {
            &[("enc", LE), ("dec", LD)]
        };
        for (p, nl) in stacks {
            for i in 0..*nl {
                let n = |s: &str| format!("{p}.blk.{i}.{s}");
                let attns: &[&str] = if *p == "dec" {
                    &["attn", "cross_attn"]
                } else {
                    &["attn"]
                };
                for a in attns {
                    f(&n(&format!("{a}_norm.weight")), &[H], norm(&mut r, H));
                    for q in ["q", "k", "v"] {
                        f(
                            &n(&format!("{a}_{q}.weight")),
                            &[INNER, H],
                            r.mat(INNER * H, 0.6),
                        );
                    }
                    f(
                        &n(&format!("{a}_o.weight")),
                        &[H, INNER],
                        r.mat(H * INNER, 0.6),
                    );
                }
                if i == 0 || o.per_layer {
                    f(&n("attn_rel_b.weight"), &[BK, NH], r.mat(BK * NH, 3.0));
                }
                f(&n("ffn_norm.weight"), &[H], norm(&mut r, H));
                if o.gated {
                    f(&n("ffn_gate.weight"), &[FF, H], r.mat(FF * H, 0.8));
                }
                f(&n("ffn_up.weight"), &[FF, H], r.mat(FF * H, 0.8));
                f(&n("ffn_down.weight"), &[H, FF], r.mat(H * FF, 0.8));
            }
            f(&format!("{p}.output_norm.weight"), &[H], norm(&mut r, H));
        }
        if !o.tied && !o.encoder_only {
            f("output.weight", &[V, H], r.mat(V * H, 1.0));
        }
        let a = if o.encoder_only { "t5encoder" } else { "t5" };
        let meta: Vec<(String, M)> = vec![
            ("general.architecture".into(), M::str(a)),
            (format!("{a}.block_count"), M::U32(LE as u32)),
            (format!("{a}.decoder_block_count"), M::U32(LD as u32)),
            (format!("{a}.context_length"), M::U32(24)),
            (format!("{a}.embedding_length"), M::U32(H as u32)),
            (format!("{a}.feed_forward_length"), M::U32(FF as u32)),
            (format!("{a}.attention.head_count"), M::U32(NH as u32)),
            (format!("{a}.attention.key_length"), M::U32(HD as u32)),
            (format!("{a}.attention.value_length"), M::U32(HD as u32)),
            (format!("{a}.attention.layer_norm_epsilon"), M::F32(1e-6)),
            (
                format!("{a}.attention.relative_buckets_count"),
                M::U32(BK as u32),
            ),
            (format!("{a}.decoder_start_token_id"), M::U32(0)),
        ];
        let mut meta = meta;
        if let Some(x) = o.act {
            meta.push((format!("{a}.feed_forward_activation"), M::str(x)));
        }
        let descs: Vec<TensorDesc> = t
            .iter()
            .map(|(n, s, _)| TensorDesc::new(n.clone(), s, DType::F32))
            .collect();
        let file = std::fs::File::create(path).unwrap();
        GgufWriter::write_all(file, &meta, descs, |i, _| Ok(t[i].2.clone())).unwrap();
    }

    fn open(o: Opt) -> T5Model {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "t5-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, o);
        let f = GgufFile::open(&p).unwrap();
        assert!(handles(f.gguf.architecture().unwrap()));
        let cfg = T5Config::from_gguf(&f.gguf).unwrap();
        let opts = LoadOptions {
            prefer_quantized: true,
            mmap: false,
            ..LoadOptions::default()
        };
        let m = T5Model::load(cfg, &f, opts).unwrap();
        std::fs::remove_dir_all(&d).ok();
        m
    }
    const ENC: [usize; 7] = [3, 9, 1, 12, 5, 5, 17];
    const DEC: [usize; 5] = [4, 11, 2, 2, 8];
    fn gen_(m: &T5Model, enc: &[usize], dec: &[usize]) -> Vec<f32> {
        let mut st = m.new_state();
        let mut last = m.forward_batch(&mut st, enc).unwrap();
        if !dec.is_empty() {
            last = m.forward_batch(&mut st, dec).unwrap();
        }
        last
    }
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4 * (1.0 + y.abs()), "{x} vs {y}");
        }
    }

    #[test]
    fn runs_finite_and_deterministic_in_every_variant() {
        for o in [
            Opt::new(),
            Opt {
                gated: false,
                ..Opt::new()
            },
            Opt {
                tied: true,
                ..Opt::new()
            },
            Opt {
                gated: false,
                tied: true,
                ..Opt::new()
            },
        ] {
            let m = open(o);
            assert_eq!(m.config().gated, o.gated);
            assert_eq!(m.head.is_none(), o.tied);
            let a = gen_(&m, &ENC, &DEC);
            assert_eq!(a.len(), V);
            assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-4));
            assert_eq!(a, gen_(&m, &ENC, &DEC));
        }
    }

    #[test]
    fn the_first_call_encodes_and_feeds_the_start_token() {
        let m = open(Opt::new());
        let mut st = m.new_state();
        assert_eq!(st.encoder_len(), 0);
        let a = m.forward_batch(&mut st, &ENC).unwrap();
        assert_eq!((st.pos, st.encoder_len()), (1, ENC.len()));
        assert!(st.bytes() > 0);
        // the same as scratch decoding of the start token alone
        close(&a, &m.decode_scratch(&ENC, &[]));
        assert_eq!(m.decoder_start(), 0);
    }

    #[test]
    fn encoder_output_is_reproducible_and_what_the_state_holds() {
        let m = open(Opt::new());
        let a = m.encode(&ENC).unwrap();
        assert_eq!(a.len(), ENC.len() * H);
        assert_eq!(a, m.encode(&ENC).unwrap());
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ENC).unwrap();
        assert_eq!(st.enc.as_ref().unwrap().out, a);
        // it is bidirectional: the first position sees the last token
        let mut e2 = ENC;
        e2[ENC.len() - 1] = 6;
        let b = m.encode(&e2).unwrap();
        assert!(
            a[..H]
                .iter()
                .zip(&b[..H])
                .any(|(x, y)| (x - y).abs() > 1e-5)
        );
    }

    #[test]
    fn cached_decoding_equals_recomputing_the_decoder_from_scratch() {
        for o in [
            Opt::new(),
            Opt {
                gated: false,
                tied: true,
                ..Opt::new()
            },
        ] {
            let m = open(o);
            let mut st = m.new_state();
            m.forward_batch(&mut st, &ENC).unwrap();
            for k in 0..DEC.len() {
                let got = m.forward_batch(&mut st, &DEC[k..k + 1]).unwrap();
                close(&got, &m.decode_scratch(&ENC, &DEC[..=k]));
            }
            assert_eq!(st.pos, 1 + DEC.len());
            // one call with several tokens gives the same as one at a time
            close(&gen_(&m, &ENC, &DEC), &m.decode_scratch(&ENC, &DEC));
        }
    }

    #[test]
    fn cross_attention_matters() {
        let m = open(Opt::new());
        let a = gen_(&m, &ENC, &DEC);
        let mut e2 = ENC;
        e2[2] = 14;
        let b = gen_(&m, &e2, &DEC);
        let d = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(d > 1e-3, "{d}");
        // and the decoder tokens matter too
        let c = gen_(&m, &ENC, &[4, 11, 2, 2, 9]);
        assert!(a.iter().zip(&c).any(|(x, y)| (x - y).abs() > 1e-4));
    }

    #[test]
    fn relative_buckets_follow_the_t5_definition() {
        // encoder: 8 buckets per direction, 4 exact; rel = key - query
        let b = |rel| relative_bucket(rel, true, 32, 128);
        assert_eq!(b(0), 0);
        assert_eq!(b(-1), 1);
        assert_eq!(b(-7), 7);
        assert_eq!(b(-8), 8);
        assert_eq!(b(-16), 10);
        assert_eq!(b(-128), 15);
        assert_eq!(b(-5000), 15);
        assert_eq!(b(1), 17);
        assert_eq!(b(7), 23);
        assert_eq!(b(16), 26);
        assert_eq!(b(5000), 31);
        // decoder: 16 exact, then logarithmic up to 128; the future collapses to 0
        let d = |rel| relative_bucket(rel, false, 32, 128);
        assert_eq!(d(0), 0);
        assert_eq!(d(-5), 5);
        assert_eq!(d(-15), 15);
        assert_eq!(d(-16), 16);
        assert_eq!(d(-32), 21);
        assert_eq!(d(-128), 31);
        assert_eq!(d(-500), 31);
        assert_eq!(d(3), 0);
        // buckets never leave their range and never decrease with distance
        let mut last = 0;
        for n in 0..1000 {
            let x = d(-n);
            assert!(x >= last && x < 32);
            last = x;
        }
    }

    #[test]
    fn the_tied_head_is_rescaled() {
        // the same weights read as tied or not differ by exactly hidden^-0.5 on the logits
        let t = open(Opt {
            tied: true,
            ..Opt::new()
        });
        let a = gen_(&t, &ENC, &DEC);
        // untie by hand: same embedding, no rescale
        let mut u = open(Opt {
            tied: true,
            ..Opt::new()
        });
        u.head = Some(u.embed.clone());
        let b = gen_(&u, &ENC, &DEC);
        let s = (H as f32).powf(-0.5);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y * s).abs() < 1e-5 * (1.0 + y.abs()), "{x} {y}");
        }
    }

    #[test]
    fn encoder_only_returns_the_pooled_hidden_state() {
        let m = open(Opt {
            encoder_only: true,
            ..Opt::new()
        });
        assert!(m.is_encoder_only() && m.dec.is_empty());
        let enc = m.encode(&ENC).unwrap();
        let mut st = m.new_state();
        let p = m.forward_batch(&mut st, &ENC).unwrap();
        assert_eq!(p.len(), H);
        for j in 0..H {
            let mean = (0..ENC.len()).map(|i| enc[i * H + j]).sum::<f32>() / ENC.len() as f32;
            assert!((p[j] - mean).abs() < 1e-5);
        }
        assert_eq!(p, m.forward_batch(&mut st, &ENC).unwrap());
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(Opt::new());
        let cpu = gen_(&m, &ENC, &DEC);
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices > 20, "{rep:?}");
        close(&gen_(&m, &ENC, &DEC), &cpu);
        assert!(m.accel_failure().is_none());
        for ok in [3, 40, 150] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            close(&gen_(&m, &ENC, &DEC), &cpu);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
        }
        assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
        close(&gen_(&m, &ENC, &DEC), &cpu);
        // the encoder-only model uses the device too
        let mut e = open(Opt {
            encoder_only: true,
            ..Opt::new()
        });
        let ecpu = e.forward_batch(&mut e.new_state(), &ENC).unwrap();
        let rep = e.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active, "{rep:?}");
        close(&e.forward_batch(&mut e.new_state(), &ENC).unwrap(), &ecpu);
    }

    #[test]
    fn per_layer_position_biases_are_used_when_present() {
        let shared = open(Opt::new());
        assert!(!shared.config().per_layer_bias);
        assert_eq!((shared.enc_bias.len(), shared.dec_bias.len()), (1, 1));
        let m = open(Opt {
            per_layer: true,
            ..Opt::new()
        });
        assert!(m.config().per_layer_bias);
        assert_eq!((m.enc_bias.len(), m.dec_bias.len()), (LE, LD));
        assert!(m.enc_bias[0] != m.enc_bias[1] && m.dec_bias[1] != m.dec_bias[2]);
        // different tables per layer do not behave like layer 0's table everywhere
        let per = gen_(&m, &ENC, &DEC);
        let mut s = open(Opt {
            per_layer: true,
            ..Opt::new()
        });
        s.enc_bias.truncate(1);
        s.dec_bias.truncate(1);
        let first = gen_(&s, &ENC, &DEC);
        assert!(per.iter().zip(&first).any(|(a, b)| (a - b).abs() > 1e-4));
        assert!(m.encode(&ENC).unwrap() != s.encode(&ENC).unwrap());
        // cached decoding still equals the from-scratch decoder
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ENC).unwrap();
        for k in 0..DEC.len() {
            let got = m.forward_batch(&mut st, &DEC[k..k + 1]).unwrap();
            close(&got, &m.decode_scratch(&ENC, &DEC[..=k]));
        }
        // a table whose copies are all alike is the shared case
        let mut t = open(Opt {
            per_layer: true,
            ..Opt::new()
        });
        t.enc_bias = vec![t.enc_bias[0].clone(); LE];
        t.dec_bias = vec![t.dec_bias[0].clone(); LD];
        close(&gen_(&t, &ENC, &DEC), &first);
        // the encoder-only model reads them too
        let e = open(Opt {
            encoder_only: true,
            per_layer: true,
            ..Opt::new()
        });
        assert_eq!(e.enc_bias.len(), LE);
        assert_eq!(e.forward_batch(&mut e.new_state(), &ENC).unwrap().len(), H);
    }

    #[test]
    fn the_activation_comes_from_metadata_or_the_tensors() {
        assert_eq!(open(Opt::new()).config().act, Some(Act::Gelu));
        let relu = open(Opt {
            gated: false,
            ..Opt::new()
        });
        assert_eq!(relu.config().act, Some(Act::Relu));
        let run = |gated, act| {
            let m = open(Opt {
                gated,
                act,
                ..Opt::new()
            });
            (m.config().act, gen_(&m, &ENC, &DEC))
        };
        let (a, gelu) = run(true, Some("gelu_new"));
        assert_eq!(a, Some(Act::Gelu));
        assert_eq!(gelu, run(true, None).1);
        let (a, silu) = run(true, Some("silu"));
        assert_eq!(a, Some(Act::Silu));
        let (a, erf) = run(true, Some("gelu"));
        assert_eq!(a, Some(Act::GeluErf));
        let differ = |x: &[f32], y: &[f32]| x.iter().zip(y).any(|(a, b)| (a - b).abs() > 1e-4);
        assert!(differ(&gelu, &silu) && differ(&gelu, &erf) && differ(&silu, &erf));
        assert!(silu.iter().all(|v| v.is_finite()));
        // an ungated model with a non-relu activation (T5 v1.0 with gelu)
        let (a, g0) = run(false, Some("gelu_new"));
        assert_eq!(a, Some(Act::Gelu));
        assert!(differ(&g0, &run(false, None).1));
        // unknown names are refused
        let d = std::env::temp_dir().join(format!("t5-act-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(
            &p,
            Opt {
                act: Some("tanh2"),
                ..Opt::new()
            },
        );
        let f = GgufFile::open(&p).unwrap();
        assert!(T5Config::from_gguf(&f.gguf).is_err());
        std::fs::remove_dir_all(&d).ok();
        assert_eq!(Act::parse("gated-silu"), Some(Act::Silu));
        assert_eq!(Act::parse("gated-gelu"), Some(Act::Gelu));
        assert_eq!(Act::parse("gelu"), Some(Act::GeluErf));
        assert!((Act::GeluErf.apply(1.0) - 0.841_345).abs() < 1e-5);
        assert!((Act::GeluErf.apply(-2.0) + 0.045_5).abs() < 1e-3);
        assert!((Act::Silu.apply(1.0) - 0.731_058_6).abs() < 1e-6);
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[1, V]).is_err());
        assert!(m.encode(&[]).is_err());
        let long: Vec<usize> = (0..25).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ENC).unwrap();
        assert!(m.forward_batch(&mut st, &[V]).is_err());
        assert!(m.forward_batch(&mut st, &[]).is_err());
        // the decoder runs out of context at 24 positions
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ENC).unwrap();
        let many: Vec<usize> = (0..30).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut st, &many).is_err());
    }

    #[test]
    fn a_broken_file_is_refused() {
        let d = std::env::temp_dir().join(format!("t5-bad-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, Opt::new());
        let f = GgufFile::open(&p).unwrap();
        let mut cfg = T5Config::from_gguf(&f.gguf).unwrap();
        cfg.hidden = H + 1; // shapes no longer agree
        assert!(T5Model::load(cfg.clone(), &f, LoadOptions::default()).is_err());
        cfg.hidden = H;
        cfg.decoder_start = V;
        assert!(T5Model::load(cfg, &f, LoadOptions::default()).is_err());
        std::fs::remove_dir_all(&d).ok();
    }
}
