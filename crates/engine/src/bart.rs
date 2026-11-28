//! BART, mBART, Marian (OPUS-MT) and Pegasus (encoder-decoder), run from a Hugging Face safetensors
//! folder with its `config.json`.
//!
//! What the four share, and what this module covers:
//! * two stacks: a bidirectional encoder and a causal decoder whose every layer also has a
//!   cross-attention (`encoder_attn`) over the encoder output;
//! * learned absolute positions (BART, mBART: stored with an **offset of 2**, position `p` reads row
//!   `p + 2`) or fixed sinusoidal ones (Marian, Pegasus: offset 0; used from the file when it has
//!   `embed_positions.weight`, else computed);
//! * LayerNorm with bias; **post-norm** (BART, Marian: `x = LN(x + sublayer(x))`) or **pre-norm**
//!   (mBART, Pegasus: `x = x + sublayer(LN(x))`, then a final `layer_norm` per stack). The choice
//!   comes from `normalize_before` in `config.json` or else from `model_type`; an optional
//!   `layernorm_embedding` (BART, mBART) after the embedding sum and the final norms are used when
//!   their tensors exist;
//! * biased q/k/v/out projections, `1/sqrt(head_dim)` applied to the query after its bias;
//! * feed-forward `fc2(act(fc1 x))` with `gelu` (exact), `gelu_new`/`gelu_pytorch_tanh`, `relu` or
//!   `silu`/`swish`;
//! * token embeddings shared by encoder, decoder and (unless `lm_head.weight` exists) the output
//!   head, optionally scaled by `sqrt(d_model)` (`scale_embedding`), plus `final_logits_bias`.
//!
//! The encoder and the decoder may differ in layer count, head count and feed-forward width.
//!
//! # Calling convention for generation
//! Same as [`crate::t5`]. One state serves one input. The **first** [`BartModel::forward_batch`]
//! call on a fresh state takes the *encoder input* (the caller adds the tokenizer's special tokens,
//! e.g. `</s>` or the mBART language code): it encodes it, precomputes the cross-attention keys and
//! values of every decoder layer, feeds `decoder_start_token_id` and returns the logits for the
//! first generated token (`state.pos` is then 1). Every **later** call takes decoder tokens, like a
//! decoder-only model, and returns the logits after the last one. Forced first tokens (mBART's
//! target language, `forced_bos_token_id`), banned tokens (Marian never emits padding) and the
//! stopping rule are the caller's business; [`BartConfig`] only exposes the ids.
//!
//! Written from the published architecture. Checked on small synthetic models against a cache-free
//! reference and against straight-line formulas for the embedding stage; **not** compared with a
//! real BART, mBART, Marian or Pegasus checkpoint.
use crate::accel::{Accel, AttachReport, Item, key_of};
use crate::backend::Backend;
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use std::sync::Arc;

#[derive(Debug)]
pub enum BartError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for BartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BartError::Config(s) | BartError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for BartError {}
fn load_err(e: impl std::fmt::Display) -> BartError {
    BartError::Load(e.to_string())
}

/// Hugging Face `model_type` values this module runs.
pub fn handles(model_type: &str) -> bool {
    ["bart", "mbart", "marian", "pegasus"]
        .iter()
        .any(|t| model_type.eq_ignore_ascii_case(t))
}

/// Feed-forward activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BartAct {
    Relu,
    /// exact (erf) GELU
    Gelu,
    /// the tanh approximation (`gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`)
    GeluTanh,
    Silu,
}
impl BartAct {
    fn parse(s: &str) -> Option<BartAct> {
        match s {
            "relu" => Some(BartAct::Relu),
            "gelu" => Some(BartAct::Gelu),
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Some(BartAct::GeluTanh),
            "silu" | "swish" => Some(BartAct::Silu),
            _ => None,
        }
    }
    fn apply(self, x: f32) -> f32 {
        match self {
            BartAct::Relu => x.max(0.0),
            BartAct::Gelu => crate::audio::gelu(x),
            BartAct::GeluTanh => {
                const C: f32 = 0.797_884_6; // sqrt(2 / pi)
                0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
            }
            BartAct::Silu => x / (1.0 + (-x).exp()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BartConfig {
    pub hidden: usize,
    pub enc_layers: usize,
    pub dec_layers: usize,
    pub enc_heads: usize,
    pub dec_heads: usize,
    pub enc_ffn: usize,
    pub dec_ffn: usize,
    pub act: BartAct,
    /// `max_position_embeddings`: longest encoder input and decoder output (also bounded by the
    /// position tables)
    pub context: usize,
    /// pre-norm (mBART, Pegasus) or post-norm (BART, Marian)
    pub pre_norm: bool,
    /// multiply the token embeddings by `sqrt(hidden)`
    pub scale_embedding: bool,
    /// rows of the learned position table that are skipped (2 for BART and mBART, else 0)
    pub pos_offset: usize,
    /// fixed sinusoidal positions when the file has no position table (Marian, Pegasus)
    pub sinusoidal: bool,
    pub eps: f32,
    pub decoder_start: usize,
    pub pad: Option<usize>,
    pub eos: Option<usize>,
    pub forced_bos: Option<usize>,
}

impl BartConfig {
    pub fn from_hf_config(json: &str) -> Result<BartConfig, BartError> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| BartError::Config(e.to_string()))?;
        let root = v.get("text_config").unwrap_or(&v);
        let mt = root
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("bart")
            .to_ascii_lowercase();
        if !handles(&mt) {
            return Err(BartError::Config(format!(
                "model_type `{mt}` is not BART, mBART, Marian or Pegasus"
            )));
        }
        let num = |k: &str| root.get(k).and_then(|x| x.as_u64());
        let size = |k: &str| {
            num(k)
                .filter(|n| *n > 0 && *n < 1 << 24)
                .map(|n| n as usize)
        };
        let need = |k: &str| {
            size(k).ok_or_else(|| BartError::Config(format!("config.json has no usable `{k}`")))
        };
        let layers = |k: &str| -> Result<usize, BartError> {
            match num(k).or_else(|| num("num_hidden_layers")) {
                Some(n) if n <= 512 => Ok(n as usize),
                _ => Err(BartError::Config(format!(
                    "config.json has no usable `{k}`"
                ))),
            }
        };
        let flag = |k: &str| root.get(k).and_then(|x| x.as_bool());
        let hidden = size("d_model")
            .or_else(|| size("hidden_size"))
            .ok_or_else(|| BartError::Config("config.json has no usable `d_model`".into()))?;
        let enc_heads = need("encoder_attention_heads").or_else(|_| need("num_attention_heads"))?;
        let dec_heads = need("decoder_attention_heads").unwrap_or(enc_heads);
        for h in [enc_heads, dec_heads] {
            if !hidden.is_multiple_of(h) {
                return Err(BartError::Config(format!(
                    "hidden size {hidden} is not a multiple of {h} heads"
                )));
            }
        }
        let enc_ffn = need("encoder_ffn_dim")?;
        let dec_ffn = need("decoder_ffn_dim").unwrap_or(enc_ffn);
        let act_name = root
            .get("activation_function")
            .and_then(|x| x.as_str())
            .unwrap_or("gelu");
        let act = BartAct::parse(act_name).ok_or_else(|| {
            BartError::Config(format!("activation `{act_name}` is not supported"))
        })?;
        let pre_default = matches!(mt.as_str(), "mbart" | "pegasus");
        let id = |k: &str| num(k).map(|n| n as usize);
        let eos = id("eos_token_id");
        Ok(BartConfig {
            hidden,
            enc_layers: layers("encoder_layers")?,
            dec_layers: layers("decoder_layers")?,
            enc_heads,
            dec_heads,
            enc_ffn,
            dec_ffn,
            act,
            context: size("max_position_embeddings").unwrap_or(1024),
            pre_norm: flag("normalize_before").unwrap_or(pre_default),
            scale_embedding: flag("scale_embedding").unwrap_or(false),
            pos_offset: if matches!(mt.as_str(), "bart" | "mbart") {
                2
            } else {
                0
            },
            sinusoidal: matches!(mt.as_str(), "marian" | "pegasus"),
            eps: 1e-5,
            decoder_start: id("decoder_start_token_id").or(eos).unwrap_or(2),
            pad: id("pad_token_id"),
            eos,
            forced_bos: id("forced_bos_token_id"),
        })
    }
}

/// Fixed sinusoidal positions as Marian and Pegasus compute them: `len × dim` (`dim` even), the
/// first half `sin(p / 10000^(2i/dim))`, the second half the matching cosines.
pub fn sinusoidal_positions(len: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; len * dim];
    for p in 0..len {
        for i in 0..half {
            let angle = p as f64 / 10000f64.powf(2.0 * i as f64 / dim as f64);
            out[p * dim + i] = angle.sin() as f32;
            out[p * dim + half + i] = angle.cos() as f32;
        }
    }
    out
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Norm {
    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + eps).sqrt();
        x.iter()
            .zip(self.w.iter().zip(&self.b))
            .map(|(v, (w, b))| (v - mean) * inv * w + b)
            .collect()
    }
}

struct Attn {
    norm: Norm,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
}
struct Ffn {
    norm: Norm,
    ff: usize,
    fc1: Weight,
    fc2: Weight,
    b1: Vec<f32>,
    b2: Vec<f32>,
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
/// What one stack owns besides its layers.
struct Frame {
    /// position table, `rows × hidden`
    pos: Vec<f32>,
    /// positions the stack can run
    ctx: usize,
    ln_embed: Option<Norm>,
    final_norm: Option<Norm>,
}

pub struct BartModel {
    cfg: BartConfig,
    embed: Weight,
    /// the encoder's own table when the file has no shared one and the two differ
    enc_embed: Option<Weight>,
    head: Option<Weight>,
    /// `final_logits_bias`; empty when the file has none
    logit_bias: Vec<f32>,
    vocab: usize,
    enc: Vec<EncLayer>,
    enc_frame: Frame,
    dec: Vec<DecLayer>,
    dec_frame: Frame,
    accel: Option<Accel>,
}

/// What the encoder left for the decoder: its output and, per decoder layer, the cross-attention
/// keys and values (`n × hidden` each, bias included).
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
pub struct BartState {
    enc: Option<Encoded>,
    caches: Vec<Cache>,
    /// decoder tokens fed so far (the start token counts)
    pub pos: usize,
}
impl BartState {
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

fn mat(
    src: &dyn TensorSource,
    name: &str,
    rows: Option<usize>,
    cols: usize,
    o: LoadOptions,
) -> Result<(Weight, usize), BartError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(BartError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(BartError::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// `out = softmax(q · kᵀ) · v` per head over `n` rows of `nh·hd`; `q` is already scaled.
fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, (nh, hd): (usize, usize), out: &mut [f32]) {
    let inner = nh * hd;
    let mut sc = vec![0.0f32; n];
    for h in 0..nh {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut m = f32::NEG_INFINITY;
        for (t, s) in sc.iter_mut().enumerate() {
            let kk = &k[t * inner + h * hd..t * inner + (h + 1) * hd];
            *s = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>();
            m = m.max(*s);
        }
        let mut z = 0.0;
        for s in sc.iter_mut() {
            *s = (*s - m).exp();
            z += *s;
        }
        let o = &mut out[h * hd..(h + 1) * hd];
        o.fill(0.0);
        for (t, s) in sc.iter().enumerate() {
            let vv = &v[t * inner + h * hd..t * inner + (h + 1) * hd];
            let w = s / z;
            o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
        }
    }
}

fn attn_items<'a>(a: &'a Attn, h: usize, items: &mut Vec<Item<'a>>) {
    for w in [&a.wq, &a.wk, &a.wv, &a.wo] {
        items.push(Item::new(w, h, false));
    }
}
fn ffn_items<'a>(f: &'a Ffn, h: usize, items: &mut Vec<Item<'a>>) {
    items.push(Item::new(&f.fc1, h, false));
    items.push(Item::new(&f.fc2, f.ff, false));
}

impl BartModel {
    /// Load from `src` (a [`crate::loader::SafeTensors`]); tensor names may start with `model.` or
    /// nothing.
    pub fn load(
        cfg: BartConfig,
        src: &dyn TensorSource,
        o: LoadOptions,
    ) -> Result<BartModel, BartError> {
        let pfx = ["model.", ""]
            .into_iter()
            .find(|p| {
                ["shared", "encoder.embed_tokens", "decoder.embed_tokens"]
                    .iter()
                    .any(|n| src.has(&format!("{p}{n}.weight")))
            })
            .ok_or_else(|| BartError::Load("shared.weight is missing".into()))?;
        let nm = |s: &str| format!("{pfx}{s}");
        let h = cfg.hidden;
        let read = |name: &str, n: usize| -> Result<Vec<f32>, BartError> {
            let v = src.read(name).map_err(load_err)?;
            if v.len() != n {
                return Err(BartError::Load(format!(
                    "{name}: {} values, expected {n}",
                    v.len()
                )));
            }
            Ok(v)
        };
        // a missing bias is read as zeros (some conversions drop them); a missing weight is an error
        let bias = |name: String, n: usize| -> Result<Vec<f32>, BartError> {
            if src.has(&name) {
                read(&name, n)
            } else {
                Ok(vec![0.0; n])
            }
        };
        let norm = |base: String| -> Result<Norm, BartError> {
            Ok(Norm {
                w: read(&format!("{base}.weight"), h)?,
                b: bias(format!("{base}.bias"), h)?,
            })
        };
        let opt_norm = |base: String| -> Result<Option<Norm>, BartError> {
            if src.has(&format!("{base}.weight")) {
                norm(base).map(Some)
            } else {
                Ok(None)
            }
        };
        let (embed, vocab, enc_embed) = if src.has(&nm("shared.weight")) {
            let (e, v) = mat(src, &nm("shared.weight"), None, h, o)?;
            (e, v, None)
        } else {
            let (d, v) = mat(src, &nm("decoder.embed_tokens.weight"), None, h, o)?;
            let e = if src.has(&nm("encoder.embed_tokens.weight")) {
                Some(mat(src, &nm("encoder.embed_tokens.weight"), Some(v), h, o)?.0)
            } else {
                None
            };
            (d, v, e)
        };
        let head = if src.has("lm_head.weight") {
            Some(mat(src, "lm_head.weight", Some(vocab), h, o)?.0)
        } else {
            None
        };
        let logit_bias = if src.has("final_logits_bias") {
            read("final_logits_bias", vocab)?
        } else {
            vec![]
        };
        let frame = |side: &str| -> Result<Frame, BartError> {
            let pn = nm(&format!("{side}.embed_positions.weight"));
            let (pos, ctx) = if src.has(&pn) {
                let pos = src.read(&pn).map_err(load_err)?;
                if !pos.len().is_multiple_of(h) || pos.len() / h <= cfg.pos_offset {
                    return Err(BartError::Load(format!(
                        "{pn} does not fit the hidden size"
                    )));
                }
                let ctx = cfg.context.min(pos.len() / h - cfg.pos_offset);
                (pos, ctx)
            } else if cfg.sinusoidal && h.is_multiple_of(2) {
                (sinusoidal_positions(cfg.context, h), cfg.context)
            } else {
                return Err(BartError::Load(format!("{pn} is missing")));
            };
            Ok(Frame {
                pos,
                ctx,
                ln_embed: opt_norm(nm(&format!("{side}.layernorm_embedding")))?,
                final_norm: opt_norm(nm(&format!("{side}.layer_norm")))?,
            })
        };
        let attn = |p: &str, a: &str, ln: &str| -> Result<Attn, BartError> {
            let n = |t: &str| format!("{p}.{t}");
            let w = |t: &str| mat(src, &n(&format!("{a}.{t}_proj.weight")), Some(h), h, o);
            let b = |t: &str| bias(n(&format!("{a}.{t}_proj.bias")), h);
            Ok(Attn {
                norm: norm(n(ln))?,
                wq: w("q")?.0,
                wk: w("k")?.0,
                wv: w("v")?.0,
                wo: w("out")?.0,
                bq: b("q")?,
                bk: b("k")?,
                bv: b("v")?,
                bo: b("out")?,
            })
        };
        let ffn = |p: &str, ff: usize| -> Result<Ffn, BartError> {
            let n = |t: &str| format!("{p}.{t}");
            Ok(Ffn {
                norm: norm(n("final_layer_norm"))?,
                ff,
                fc1: mat(src, &n("fc1.weight"), Some(ff), h, o)?.0,
                fc2: mat(src, &n("fc2.weight"), Some(h), ff, o)?.0,
                b1: bias(n("fc1.bias"), ff)?,
                b2: bias(n("fc2.bias"), h)?,
            })
        };
        let enc_frame = frame("encoder")?;
        let dec_frame = frame("decoder")?;
        let mut enc = Vec::with_capacity(cfg.enc_layers);
        for i in 0..cfg.enc_layers {
            let p = nm(&format!("encoder.layers.{i}"));
            enc.push(EncLayer {
                attn: attn(&p, "self_attn", "self_attn_layer_norm")?,
                ffn: ffn(&p, cfg.enc_ffn)?,
            });
        }
        let mut dec = Vec::with_capacity(cfg.dec_layers);
        for i in 0..cfg.dec_layers {
            let p = nm(&format!("decoder.layers.{i}"));
            dec.push(DecLayer {
                attn: attn(&p, "self_attn", "self_attn_layer_norm")?,
                cross: attn(&p, "encoder_attn", "encoder_attn_layer_norm")?,
                ffn: ffn(&p, cfg.dec_ffn)?,
            });
        }
        if cfg.decoder_start >= vocab {
            return Err(BartError::Config(format!(
                "decoder start token {} is outside the vocabulary of {vocab}",
                cfg.decoder_start
            )));
        }
        Ok(BartModel {
            cfg,
            embed,
            enc_embed,
            head,
            logit_bias,
            vocab,
            enc,
            enc_frame,
            dec,
            dec_frame,
            accel: None,
        })
    }

    pub fn config(&self) -> &BartConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// The token the decoder is fed first.
    pub fn decoder_start(&self) -> usize {
        self.cfg.decoder_start
    }
    /// Longest encoder input accepted.
    pub fn encoder_context(&self) -> usize {
        self.enc_frame.ctx
    }
    /// Longest decoder sequence (the start token included).
    pub fn decoder_context(&self) -> usize {
        self.dec_frame.ctx
    }
    pub fn new_state(&self) -> BartState {
        BartState {
            enc: None,
            caches: vec![Cache::default(); self.cfg.dec_layers],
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
        let h = self.cfg.hidden;
        let mut items = vec![Item::new(
            self.head.as_ref().unwrap_or(&self.embed),
            h,
            true,
        )];
        for l in &self.enc {
            attn_items(&l.attn, h, &mut items);
            ffn_items(&l.ffn, h, &mut items);
        }
        for l in &self.dec {
            attn_items(&l.attn, h, &mut items);
            attn_items(&l.cross, h, &mut items);
            ffn_items(&l.ffn, h, &mut items);
        }
        let (acc, rep) = Accel::build(be, &items);
        self.accel = acc;
        rep
    }

    /// `W · x + b` with `rows = b.len()`.
    fn lin(&self, w: &Weight, b: &[f32], x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let mut y = vec![0.0; b.len()];
        self.mv(w, self.cfg.hidden, x, &mut y)?;
        add(&mut y, b);
        Ok(y)
    }

    /// Normed input of a sublayer: the LayerNorm of `x` in pre-norm models, `x` itself otherwise.
    fn pre(&self, n: &Norm, x: &[f32]) -> Vec<f32> {
        if self.cfg.pre_norm {
            n.apply(x, self.cfg.eps)
        } else {
            x.to_vec()
        }
    }
    /// `x += sub`, then the LayerNorm in post-norm models.
    fn residual(&self, n: &Norm, x: &mut Vec<f32>, sub: &[f32]) {
        add(x, sub);
        if !self.cfg.pre_norm {
            *x = n.apply(x, self.cfg.eps);
        }
    }

    /// The query of `x` (already normed in pre-norm models), scaled by `1/sqrt(head_dim)`. A
    /// cross-attention needs nothing else: its keys and values come from the encoder.
    fn query(&self, a: &Attn, x: &[f32], hd: usize) -> Result<Vec<f32>, ModelError> {
        let mut q = self.lin(&a.wq, &a.bq, x)?;
        let s = 1.0 / (hd as f32).sqrt();
        q.iter_mut().for_each(|t| *t *= s);
        Ok(q)
    }
    /// Query, key and value of `x`.
    fn qkv(&self, a: &Attn, x: &[f32], hd: usize) -> Result<[Vec<f32>; 3], ModelError> {
        let q = self.query(a, x, hd)?;
        Ok([q, self.lin(&a.wk, &a.bk, x)?, self.lin(&a.wv, &a.bv, x)?])
    }

    fn ffn(&self, f: &Ffn, x: &mut Vec<f32>) -> Result<(), ModelError> {
        let a = self.pre(&f.norm, x);
        let mut u = self.lin(&f.fc1, &f.b1, &a)?;
        u.iter_mut().for_each(|v| *v = self.cfg.act.apply(*v));
        let mut d = vec![0.0; self.cfg.hidden];
        self.mv(&f.fc2, f.ff, &u, &mut d)?;
        add(&mut d, &f.b2);
        self.residual(&f.norm, x, &d);
        Ok(())
    }

    /// Token embedding (scaled), position row and the optional embedding LayerNorm.
    fn embed_input(
        &self,
        table: &Weight,
        fr: &Frame,
        token: usize,
        pos: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        let mut x = vec![0.0; h];
        let mut tmp = vec![];
        table.row_into(token, h, &mut x, &mut tmp)?;
        if self.cfg.scale_embedding {
            let s = (h as f32).sqrt();
            x.iter_mut().for_each(|v| *v *= s);
        }
        let row = (pos + self.cfg.pos_offset) * h;
        add(&mut x, &fr.pos[row..row + h]);
        if let Some(n) = &fr.ln_embed {
            x = n.apply(&x, self.cfg.eps);
        }
        Ok(x)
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

    /// The encoder over `tokens`: the hidden state of every position (`n × hidden`).
    pub fn encode(&self, tokens: &[usize]) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        self.check_tokens(tokens)?;
        if tokens.len() > self.enc_frame.ctx {
            return Err(ModelError::ContextFull(self.enc_frame.ctx));
        }
        let (h, nh, n) = (c.hidden, c.enc_heads, tokens.len());
        let hd = h / nh;
        let table = self.enc_embed.as_ref().unwrap_or(&self.embed);
        let mut xs = Vec::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            xs.push(self.embed_input(table, &self.enc_frame, *t, i)?);
        }
        for l in &self.enc {
            let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
            for x in &xs {
                let a = self.pre(&l.attn.norm, x);
                let [qi, ki, vi] = self.qkv(&l.attn, &a, hd)?;
                q.extend(qi);
                k.extend(ki);
                v.extend(vi);
            }
            for (i, x) in xs.iter_mut().enumerate() {
                let mut att = vec![0.0; h];
                attend(&q[i * h..(i + 1) * h], &k, &v, n, (nh, hd), &mut att);
                let p = self.lin(&l.attn.wo, &l.attn.bo, &att)?;
                self.residual(&l.attn.norm, x, &p);
                self.ffn(&l.ffn, x)?;
            }
        }
        let mut out = Vec::with_capacity(n * h);
        for x in &xs {
            match &self.enc_frame.final_norm {
                Some(f) => out.extend(f.apply(x, c.eps)),
                None => out.extend_from_slice(x),
            }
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
        let h = self.cfg.hidden;
        let out = self.encode(tokens)?;
        let n = tokens.len();
        let (mut ck, mut cv) = (vec![], vec![]);
        for l in &self.dec {
            let (mut k, mut v) = (Vec::with_capacity(n * h), Vec::with_capacity(n * h));
            for e in out.chunks_exact(h) {
                k.extend(self.lin(&l.cross.wk, &l.cross.bk, e)?);
                v.extend(self.lin(&l.cross.wv, &l.cross.bv, e)?);
            }
            ck.push(k);
            cv.push(v);
        }
        Ok(Encoded { n, out, ck, cv })
    }

    /// One decoder position.
    fn step(&self, st: &mut BartState, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, pos) = (c.hidden, c.dec_heads, st.pos);
        let hd = h / nh;
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= self.dec_frame.ctx {
            return Err(ModelError::ContextFull(self.dec_frame.ctx));
        }
        let enc = st
            .enc
            .as_ref()
            .ok_or_else(|| ModelError::Shape("the encoder has not run".into()))?;
        let mut x = self.embed_input(&self.embed, &self.dec_frame, token, pos)?;
        for (li, l) in self.dec.iter().enumerate() {
            let a = self.pre(&l.attn.norm, &x);
            let [q, k, v] = self.qkv(&l.attn, &a, hd)?;
            let cache = &mut st.caches[li];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let mut att = vec![0.0; h];
            attend(&q, &cache.k, &cache.v, pos + 1, (nh, hd), &mut att);
            let p = self.lin(&l.attn.wo, &l.attn.bo, &att)?;
            self.residual(&l.attn.norm, &mut x, &p);

            let a = self.pre(&l.cross.norm, &x);
            let q = self.query(&l.cross, &a, hd)?;
            let mut att = vec![0.0; h];
            attend(&q, &enc.ck[li], &enc.cv[li], enc.n, (nh, hd), &mut att);
            let p = self.lin(&l.cross.wo, &l.cross.bo, &att)?;
            self.residual(&l.cross.norm, &mut x, &p);

            self.ffn(&l.ffn, &mut x)?;
        }
        st.pos += 1;
        if !want {
            return Ok(vec![]);
        }
        self.logits(&x)
    }

    fn logits(&self, x: &[f32]) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden;
        let xn = match &self.dec_frame.final_norm {
            Some(n) => n.apply(x, self.cfg.eps),
            None => x.to_vec(),
        };
        let mut logits = vec![0.0; self.vocab];
        self.mv(
            self.head.as_ref().unwrap_or(&self.embed),
            h,
            &xn,
            &mut logits,
        )?;
        if !self.logit_bias.is_empty() {
            add(&mut logits, &self.logit_bias);
        }
        Ok(logits)
    }

    /// See the module documentation for the convention: the first call on a fresh state takes the
    /// encoder input and returns the logits for the first output token; later calls take decoder
    /// tokens. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut BartState,
        tokens: &[usize],
    ) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        if st.enc.is_none() {
            st.enc = Some(self.start(tokens)?);
            return self.step(st, self.cfg.decoder_start, true);
        }
        let mut out = vec![];
        for (i, t) in tokens.iter().enumerate() {
            out = self.step(st, *t, i + 1 == tokens.len())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
impl BartModel {
    /// Reference decoder without a cache: runs the whole decoder input through each layer at once.
    fn decode_scratch(&self, enc_tokens: &[usize], dec_tokens: &[usize]) -> Vec<f32> {
        let c = &self.cfg;
        let (h, nh) = (c.hidden, c.dec_heads);
        let hd = h / nh;
        let e = self.start(enc_tokens).unwrap();
        let mut seq = vec![c.decoder_start];
        seq.extend_from_slice(dec_tokens);
        let n = seq.len();
        let mut xs: Vec<Vec<f32>> = seq
            .iter()
            .enumerate()
            .map(|(i, t)| {
                self.embed_input(&self.embed, &self.dec_frame, *t, i)
                    .unwrap()
            })
            .collect();
        for (li, l) in self.dec.iter().enumerate() {
            let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
            for x in &xs {
                let a = self.pre(&l.attn.norm, x);
                let [qi, ki, vi] = self.qkv(&l.attn, &a, hd).unwrap();
                q.extend(qi);
                k.extend(ki);
                v.extend(vi);
            }
            for (i, x) in xs.iter_mut().enumerate() {
                let mut att = vec![0.0; h];
                // causal: only keys 0..=i
                attend(&q[i * h..(i + 1) * h], &k, &v, i + 1, (nh, hd), &mut att);
                let p = self.lin(&l.attn.wo, &l.attn.bo, &att).unwrap();
                self.residual(&l.attn.norm, x, &p);
            }
            for x in xs.iter_mut() {
                let a = self.pre(&l.cross.norm, x);
                let q = self.query(&l.cross, &a, hd).unwrap();
                let mut att = vec![0.0; h];
                attend(&q, &e.ck[li], &e.cv[li], e.n, (nh, hd), &mut att);
                let p = self.lin(&l.cross.wo, &l.cross.bo, &att).unwrap();
                self.residual(&l.cross.norm, x, &p);
                self.ffn(&l.ffn, x).unwrap();
            }
        }
        self.logits(&xs[n - 1]).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::SafeTensors;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 16;
    const EH: usize = 2;
    const DH: usize = 4; // the decoder has other head sizes than the encoder
    const EFF: usize = 24;
    const DFF: usize = 32;
    const V: usize = 20;
    const CTX: usize = 12;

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
        pre: bool,
        ln_embed: bool,
        final_norm: bool,
        act: &'static str,
        scale: bool,
        /// Marian style: no position tables in the file, offset 0
        sinusoidal: bool,
        enc_layers: usize,
        dec_layers: usize,
        logit_bias: bool,
        lm_head: bool,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                pre: false,
                ln_embed: true,
                final_norm: false,
                act: "gelu",
                scale: false,
                sinusoidal: false,
                enc_layers: 2,
                dec_layers: 2,
                logit_bias: true,
                lm_head: false,
            }
        }
        /// mBART style
        fn pre() -> Opt {
            Opt {
                pre: true,
                final_norm: true,
                scale: true,
                ..Opt::new()
            }
        }
    }

    type Map = HashMap<String, Vec<f32>>;
    type TestTensor = (String, Vec<usize>, Vec<f32>);

    fn tensors(o: Opt) -> Vec<TestTensor> {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let mut t: Vec<TestTensor> = vec![];
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((n.to_string(), s.to_vec(), d));
        };
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("model.shared.weight", &[V, H], r.mat(V * H, 0.8));
        if o.logit_bias {
            f("final_logits_bias", &[1, V], r.mat(V, 1.0));
        }
        for (side, layers, ffn) in [
            ("encoder", o.enc_layers, EFF),
            ("decoder", o.dec_layers, DFF),
        ] {
            let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
                assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
                t.push((format!("model.{side}.{n}"), s.to_vec(), d));
            };
            if !o.sinusoidal {
                let rows = CTX + 2;
                f("embed_positions.weight", &[rows, H], r.mat(rows * H, 0.8));
            }
            if o.ln_embed {
                f("layernorm_embedding.weight", &[H], norm(&mut r, H));
                f("layernorm_embedding.bias", &[H], r.mat(H, 0.3));
            }
            if o.final_norm {
                f("layer_norm.weight", &[H], norm(&mut r, H));
                f("layer_norm.bias", &[H], r.mat(H, 0.3));
            }
            for i in 0..layers {
                let n = |p: &str| format!("layers.{i}.{p}");
                let mut lns = vec!["self_attn_layer_norm", "final_layer_norm"];
                let mut attns = vec!["self_attn"];
                if side == "decoder" {
                    lns.push("encoder_attn_layer_norm");
                    attns.push("encoder_attn");
                }
                for ln in lns {
                    f(&n(&format!("{ln}.weight")), &[H], norm(&mut r, H));
                    f(&n(&format!("{ln}.bias")), &[H], r.mat(H, 0.3));
                }
                for a in attns {
                    for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                        f(&n(&format!("{a}.{p}.weight")), &[H, H], r.mat(H * H, 0.6));
                        f(&n(&format!("{a}.{p}.bias")), &[H], r.mat(H, 0.3));
                    }
                }
                f(&n("fc1.weight"), &[ffn, H], r.mat(ffn * H, 0.6));
                f(&n("fc1.bias"), &[ffn], r.mat(ffn, 0.3));
                f(&n("fc2.weight"), &[H, ffn], r.mat(H * ffn, 0.6));
                f(&n("fc2.bias"), &[H], r.mat(H, 0.3));
            }
        }
        if o.lm_head {
            t.push(("lm_head.weight".into(), vec![V, H], r.mat(V * H, 0.8)));
        }
        t
    }

    fn config(o: Opt) -> String {
        format!(
            r#"{{"model_type":"{}","d_model":{H},"encoder_attention_heads":{EH},"decoder_attention_heads":{DH},"encoder_layers":{},"decoder_layers":{},"encoder_ffn_dim":{EFF},"decoder_ffn_dim":{DFF},"vocab_size":{V},"max_position_embeddings":{CTX},"activation_function":"{}","scale_embedding":{},"normalize_before":{},"decoder_start_token_id":2,"pad_token_id":1,"eos_token_id":2}}"#,
            if o.sinusoidal { "marian" } else { "bart" },
            o.enc_layers,
            o.dec_layers,
            o.act,
            o.scale,
            o.pre
        )
    }

    fn write_dir(o: Opt, edit: &dyn Fn(&mut Vec<TestTensor>)) -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "bart-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        let mut ts = tensors(o);
        edit(&mut ts);
        let mut hdr = serde_json::Map::new();
        let mut off = 0;
        let mut body = vec![];
        for (n, shape, v) in &ts {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            hdr.insert(
                n.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + b.len()]}),
            );
            off += b.len();
            body.extend(b);
        }
        let h = serde_json::to_vec(&hdr).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(body);
        std::fs::write(d.join("model.safetensors"), f).unwrap();
        std::fs::write(d.join("config.json"), config(o)).unwrap();
        d
    }
    fn open_with(o: Opt, edit: &dyn Fn(&mut Vec<TestTensor>)) -> BartModel {
        let d = write_dir(o, edit);
        let cfg =
            BartConfig::from_hf_config(&std::fs::read_to_string(d.join("config.json")).unwrap())
                .unwrap();
        let st = SafeTensors::open(&d).unwrap();
        BartModel::load(cfg, &st, LoadOptions::default()).unwrap()
    }
    fn open(o: Opt) -> BartModel {
        open_with(o, &|_| {})
    }
    /// Encoder input, then the decoder tokens in one call.
    fn run(m: &BartModel, enc: &[usize], dec: &[usize]) -> Vec<f32> {
        let mut st = m.new_state();
        let mut out = m.forward_batch(&mut st, enc).unwrap();
        if !dec.is_empty() {
            out = m.forward_batch(&mut st, dec).unwrap();
        }
        out
    }
    fn spread(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    const ENC: [usize; 6] = [3, 9, 1, 12, 5, 2];
    const DEC: [usize; 4] = [7, 14, 4, 19];

    fn variants() -> Vec<Opt> {
        vec![
            Opt::new(),
            Opt::pre(),
            Opt {
                act: "relu",
                lm_head: true,
                final_norm: true,
                ..Opt::new()
            },
            Opt {
                sinusoidal: true,
                ln_embed: false,
                scale: true,
                act: "swish",
                ..Opt::new()
            },
            Opt {
                act: "gelu_new",
                ln_embed: false,
                logit_bias: false,
                ..Opt::pre()
            },
        ]
    }

    #[test]
    fn runs_finite_deterministic_and_cache_equals_scratch() {
        for o in variants() {
            let m = open(o);
            let a = run(&m, &ENC, &DEC);
            assert_eq!(a.len(), V);
            assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| v.abs() > 1e-4));
            assert_eq!(a, run(&m, &ENC, &DEC));
            // decoder tokens one by one equal them in one call
            let mut st = m.new_state();
            let first = m.forward_batch(&mut st, &ENC).unwrap();
            assert_eq!((st.pos, st.encoder_len()), (1, ENC.len()));
            assert_eq!(first, run(&m, &ENC, &[]));
            let mut last = vec![];
            for t in DEC {
                last = m.forward_batch(&mut st, &[t]).unwrap();
            }
            assert_eq!(a, last);
            assert_eq!(st.pos, 1 + DEC.len());
            // and both equal the cache-free reference
            for k in 0..=DEC.len() {
                let got = run(&m, &ENC, &DEC[..k]);
                let want = m.decode_scratch(&ENC, &DEC[..k]);
                assert!(spread(&got, &want) < 1e-4, "{k}: {}", spread(&got, &want));
            }
            let h = H;
            let cross = o.dec_layers * 2 * ENC.len() * h;
            let own = o.dec_layers * st.pos * h * 2;
            assert_eq!(st.bytes(), (own + cross + ENC.len() * h) * 4);
        }
    }

    #[test]
    fn the_encoder_input_matters_through_cross_attention() {
        for o in [Opt::new(), Opt::pre()] {
            let m = open(o);
            let a = run(&m, &ENC, &DEC);
            let b = run(&m, &[3, 9, 1, 12, 5, 6], &DEC);
            assert!(spread(&a, &b) > 1e-3);
            // also the length of the encoder input
            assert!(spread(&a, &run(&m, &ENC[..4], &DEC)) > 1e-3);
            // and the encoder is bidirectional: an earlier output changes with a later token
            let (e1, e2) = (m.encode(&ENC).unwrap(), m.encode(&ENC[..5]).unwrap());
            assert!(spread(&e1[..H], &e2[..H]) > 1e-4);
            // a decoder without layers has nothing to look at the encoder with
            let z = open(Opt { dec_layers: 0, ..o });
            assert_eq!(run(&z, &ENC, &DEC[..2]), run(&z, &[8, 8], &DEC[..2]));
        }
    }

    #[test]
    fn post_and_pre_norm_are_different_models() {
        let post = open(Opt {
            final_norm: false,
            scale: false,
            ..Opt::new()
        });
        let pre = open(Opt {
            pre: true,
            final_norm: false,
            scale: false,
            ..Opt::new()
        });
        assert!(spread(&run(&post, &ENC, &DEC), &run(&pre, &ENC, &DEC)) > 1e-3);
        // the config flag, not the model_type, decides for BART
        let cfg = BartConfig::from_hf_config(&config(Opt::pre())).unwrap();
        assert!(cfg.pre_norm);
    }

    #[test]
    fn no_layers_leave_only_the_embedding_stage() {
        // logits = head · [final LN] ([LN_embed] (embed * scale + position)) + bias
        for base in variants() {
            let o = Opt {
                enc_layers: 0,
                dec_layers: 0,
                ..base
            };
            let m: Map = tensors(o).into_iter().map(|(n, _, v)| (n, v)).collect();
            let g = |n: &str| m[n].as_slice();
            let e = g("model.shared.weight");
            let s = if o.scale { (H as f32).sqrt() } else { 1.0 };
            let pos_row: Vec<f32> = if o.sinusoidal {
                sinusoidal_positions(CTX, H)[..H].to_vec()
            } else {
                g("model.decoder.embed_positions.weight")[2 * H..3 * H].to_vec()
            };
            // the decoder start token (2) at position 0
            let mut x: Vec<f32> = (0..H).map(|i| e[2 * H + i] * s + pos_row[i]).collect();
            let ln = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
                let n = x.len() as f32;
                let mu = x.iter().sum::<f32>() / n;
                let var = x.iter().map(|a| (a - mu) * (a - mu)).sum::<f32>() / n;
                (0..x.len())
                    .map(|i| (x[i] - mu) / (var + 1e-5).sqrt() * w[i] + b[i])
                    .collect()
            };
            if o.ln_embed {
                x = ln(
                    &x,
                    g("model.decoder.layernorm_embedding.weight"),
                    g("model.decoder.layernorm_embedding.bias"),
                );
            }
            if o.final_norm {
                x = ln(
                    &x,
                    g("model.decoder.layer_norm.weight"),
                    g("model.decoder.layer_norm.bias"),
                );
            }
            let head = if o.lm_head { g("lm_head.weight") } else { e };
            let want: Vec<f32> = (0..V)
                .map(|r| {
                    let d: f32 = (0..H).map(|c| head[r * H + c] * x[c]).sum();
                    d + if o.logit_bias {
                        g("final_logits_bias")[r]
                    } else {
                        0.0
                    }
                })
                .collect();
            let got = run(&open(o), &[5, 6], &[]);
            assert!(spread(&got, &want) < 1e-4, "{}", spread(&got, &want));
        }
    }

    #[test]
    fn final_logits_bias_is_added() {
        let o = Opt::new();
        let with = run(&open(o), &ENC, &DEC);
        let zeroed = run(
            &open_with(o, &|ts| {
                ts.iter_mut()
                    .filter(|t| t.0 == "final_logits_bias")
                    .for_each(|t| t.2.fill(0.0))
            }),
            &ENC,
            &DEC,
        );
        let bias = tensors(o)
            .into_iter()
            .find(|t| t.0 == "final_logits_bias")
            .unwrap()
            .2;
        let want: Vec<f32> = zeroed.iter().zip(&bias).map(|(a, b)| a + b).collect();
        assert!(spread(&with, &want) < 1e-5);
        assert!(spread(&with, &zeroed) > 1e-2);
    }

    #[test]
    fn positions_start_at_row_two_in_both_stacks() {
        let o = Opt::new();
        let base = run(&open(o), &ENC, &DEC);
        let bump = |side: &'static str, row: usize| {
            move |ts: &mut Vec<TestTensor>| {
                let name = format!("model.{side}.embed_positions.weight");
                let t = ts.iter_mut().find(|t| t.0 == name).unwrap();
                t.2[row * H..(row + 1) * H]
                    .iter_mut()
                    .enumerate()
                    // not a constant: LayerNorm would remove a shift of every entry
                    .for_each(|(i, v)| *v += if i % 2 == 0 { 1.5 } else { -0.7 });
            }
        };
        for side in ["encoder", "decoder"] {
            // rows 0 and 1 are never read
            for row in [0, 1] {
                assert_eq!(run(&open_with(o, &bump(side, row)), &ENC, &DEC), base);
            }
            // row 2 is position 0; the encoder reads 6 positions (rows 2..=7), the decoder, with
            // its start token, 5 (rows 2..=6); the row after the last is unread
            let last = if side == "encoder" { 7 } else { 6 };
            for row in [2, last] {
                let got = run(&open_with(o, &bump(side, row)), &ENC, &DEC);
                assert!(spread(&got, &base) > 1e-3, "{side} {row}");
            }
            assert_eq!(run(&open_with(o, &bump(side, last + 1)), &ENC, &DEC), base);
        }
        // the last usable position is CTX - 1 (row CTX + 1)
        let m = open(o);
        assert_eq!((m.encoder_context(), m.decoder_context()), (CTX, CTX));
        let long: Vec<usize> = (0..CTX).map(|i| i % V).collect();
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &long).is_ok());
        assert!(m.forward_batch(&mut st, &long[..CTX - 1]).is_ok());
        assert!(m.forward_batch(&mut st, &[3]).is_err());
        let longer: Vec<usize> = (0..=CTX).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &longer).is_err());
    }

    #[test]
    fn sinusoidal_positions_follow_the_published_formula() {
        let t = sinusoidal_positions(4, 8);
        // position 0: sines 0, cosines 1
        assert!(t[..4].iter().all(|v| *v == 0.0) && t[4..8].iter().all(|v| *v == 1.0));
        // position 1: first entry sin(1), entry `half` cos(1), entry 1 sin(1 / 10000^(2/8))
        assert!((t[8] - 1f32.sin()).abs() < 1e-6 && (t[12] - 1f32.cos()).abs() < 1e-6);
        assert!((t[9] - (1.0 / 10f32.powf(1.0)).sin()).abs() < 1e-6);
        // a Marian file without position tables loads with them computed, and the cosines make
        // the first position differ from the second
        let m = open(Opt {
            sinusoidal: true,
            ..Opt::new()
        });
        assert_eq!(m.config().pos_offset, 0);
        assert!(spread(&run(&m, &[5, 6], &[]), &run(&m, &[5, 6], &[3])) > 1e-4);
    }

    #[test]
    fn a_separate_encoder_embedding_table_is_used_by_the_encoder_only() {
        let o = Opt::new();
        let base = run(&open(o), &ENC, &DEC);
        let m = open_with(o, &|ts| {
            let shared = ts
                .iter()
                .position(|t| t.0 == "model.shared.weight")
                .unwrap();
            let mut dec = ts.remove(shared);
            let mut enc = dec.clone();
            enc.0 = "model.encoder.embed_tokens.weight".into();
            enc.2
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v += (i % 3) as f32 * 0.2);
            dec.0 = "model.decoder.embed_tokens.weight".into();
            ts.push(enc);
            ts.push(dec);
        });
        assert!(spread(&run(&m, &ENC, &DEC), &base) > 1e-3);
    }

    #[test]
    fn config_is_read_and_checked() {
        let c = BartConfig::from_hf_config(&config(Opt::pre())).unwrap();
        assert!(c.pre_norm && c.scale_embedding && c.pos_offset == 2 && !c.sinusoidal);
        assert_eq!(
            (c.enc_heads, c.dec_heads, c.enc_ffn, c.dec_ffn),
            (EH, DH, EFF, DFF)
        );
        assert_eq!(
            (c.decoder_start, c.pad, c.eos, c.forced_bos),
            (2, Some(1), Some(2), None)
        );
        // model_type picks the defaults
        let d = BartConfig::from_hf_config(
            r#"{"model_type":"mbart","d_model":8,"encoder_attention_heads":2,"encoder_layers":1,"decoder_layers":1,"encoder_ffn_dim":16,"forced_bos_token_id":5}"#,
        )
        .unwrap();
        assert!(d.pre_norm && d.pos_offset == 2 && d.context == 1024 && d.dec_heads == 2);
        assert_eq!(
            (d.act, d.forced_bos, d.decoder_start),
            (BartAct::Gelu, Some(5), 2)
        );
        let m = BartConfig::from_hf_config(
            r#"{"model_type":"marian","d_model":8,"encoder_attention_heads":2,"encoder_layers":1,"decoder_layers":1,"encoder_ffn_dim":16,"activation_function":"swish","scale_embedding":true,"decoder_start_token_id":9}"#,
        )
        .unwrap();
        assert!(!m.pre_norm && m.pos_offset == 0 && m.sinusoidal && m.scale_embedding);
        assert_eq!((m.act, m.decoder_start), (BartAct::Silu, 9));
        let p = BartConfig::from_hf_config(
            r#"{"model_type":"pegasus","d_model":8,"encoder_attention_heads":2,"encoder_layers":1,"decoder_layers":1,"encoder_ffn_dim":16}"#,
        )
        .unwrap();
        assert!(p.pre_norm && p.pos_offset == 0 && p.sinusoidal);
        assert!(BartConfig::from_hf_config(&config(Opt::new()).replace("gelu", "mish")).is_err());
        assert!(
            BartConfig::from_hf_config(&config(Opt::new()).replace("\"bart\"", "\"gpt2\""))
                .is_err()
        );
        assert!(
            BartConfig::from_hf_config(
                &config(Opt::new()).replace("\"d_model\":16", "\"d_model\":15")
            )
            .is_err()
        );
        assert!(BartConfig::from_hf_config("{").is_err());
        assert!(handles("mBART") && handles("marian") && !handles("t5"));
    }

    #[test]
    fn broken_files_are_errors_not_panics() {
        let o = Opt::new();
        let try_load = |edit: &dyn Fn(&mut Vec<TestTensor>), cfg: String| {
            let d = write_dir(o, edit);
            let st = SafeTensors::open(&d).unwrap();
            let r = BartModel::load(
                BartConfig::from_hf_config(&cfg).unwrap(),
                &st,
                LoadOptions::default(),
            );
            std::fs::remove_dir_all(&d).ok();
            r.is_err()
        };
        assert!(!try_load(&|_| {}, config(o)));
        assert!(try_load(
            &|ts| ts.retain(|t| !t.0.ends_with("decoder.layers.1.encoder_attn.k_proj.weight")),
            config(o)
        ));
        assert!(try_load(
            &|ts| ts.retain(|t| t.0 != "model.shared.weight"),
            config(o)
        ));
        assert!(try_load(
            &|ts| ts.retain(|t| t.0 != "model.encoder.embed_positions.weight"),
            config(o)
        ));
        // a decoder start token outside the vocabulary
        assert!(try_load(
            &|_| {},
            config(o).replace(
                "\"decoder_start_token_id\":2",
                "\"decoder_start_token_id\":99"
            )
        ));
        // a bias of the wrong size
        assert!(try_load(
            &|ts| ts
                .iter_mut()
                .filter(|t| t.0 == "final_logits_bias")
                .for_each(|t| {
                    t.1 = vec![1, V - 1];
                    t.2.pop();
                }),
            config(o)
        ));
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        for o in [Opt::new(), Opt::pre()] {
            let mut m = open(o);
            let cpu = run(&m, &ENC, &DEC);
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(rep.active && rep.matrices > 20, "{rep:?}");
            assert!(spread(&run(&m, &ENC, &DEC), &cpu) < 1e-4);
            assert!(m.accel_failure().is_none());
            for ok in [3, 40, 120] {
                m.attach_backend(Odd::new(ok, 1.0, None));
                let r = run(&m, &ENC, &DEC);
                assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
                assert!(spread(&r, &cpu) < 1e-4);
                assert!(spread(&run(&m, &ENC, &DEC), &cpu) < 1e-4);
            }
            // a device that computes wrongly is refused before use
            assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
            assert_eq!(run(&m, &ENC, &DEC), cpu);
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ENC).unwrap();
        assert!(m.forward_batch(&mut st, &[]).is_err());
        assert!(m.forward_batch(&mut st, &[3, V]).is_err());
        assert!(m.encode(&[]).is_err());
        let long: Vec<usize> = vec![1; CTX + 1];
        assert!(m.encode(&long).is_err());
    }
}
