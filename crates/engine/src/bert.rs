//! BERT-family encoders: sentence embeddings and cross-encoder relevance scores.
//!
//! Covers the original BERT layout (post-layer-norm blocks, learned absolute positions, segment
//! embeddings, exact GELU) as stored by Hugging Face `transformers` (`BertModel`,
//! `BertForSequenceClassification`): MiniLM, bge-small/base/large v1.5, e5 (English), the ms-marco
//! cross-encoders and their relatives. RoBERTa and XLM-RoBERTa (bge-m3, multilingual-e5, the
//! bge-reranker-v2 cross-encoders) share the layout with three differences, all handled here:
//! position ids start after the padding id (so the table is read from row 2), the tokenizer is byte-level
//! BPE or sentencepiece Unigram (`<s> … </s>`, pairs as `<s> a </s></s> b </s>`), and a cross-encoder's
//! head is `dense → tanh → out_proj`. Not covered: DistilBERT (different tensor names), relative-position
//! variants.
//!
//! Tensor names are the `transformers` ones (`embeddings.word_embeddings.weight`,
//! `encoder.layer.N.attention.self.query.weight`, …, with or without a leading `bert.`), as
//! remembered from the library's public documentation. The maths is checked against a plain
//! f64 reference on small random models; no real checkpoint has been run.
//!
//! Weights are held as f32 (about four bytes per parameter).
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::loader::{LoadError, SafeTensors, TensorSource};
use crate::ops;
use serde_json::Value;
use std::path::Path;

#[derive(Debug, PartialEq, Eq)]
pub enum BertError {
    Load(String),
    Shape(String),
    Token(u32),
    TooLong { have: usize, max: usize },
    Empty,
    NoClassifier,
}
impl std::fmt::Display for BertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BertError::Load(s) => write!(f, "cannot load the encoder: {s}"),
            BertError::Shape(s) => write!(f, "the encoder does not match its configuration: {s}"),
            BertError::Token(t) => write!(f, "token {t} is outside the vocabulary"),
            BertError::TooLong { have, max } => {
                write!(f, "{have} tokens exceed the model's {max}-token window")
            }
            BertError::Empty => write!(f, "no tokens were given"),
            BertError::NoClassifier => write!(
                f,
                "this model has no classification head, so it cannot score a query against a document"
            ),
        }
    }
}
impl std::error::Error for BertError {}
impl From<LoadError> for BertError {
    fn from(e: LoadError) -> Self {
        BertError::Load(e.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Gelu,
    GeluNew,
    Relu,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BertConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub max_pos: usize,
    pub type_vocab: usize,
    pub eps: f32,
    pub act: Act,
    /// Position ids start here: 0 for BERT, `pad_token_id + 1` (normally 2) for RoBERTa / XLM-R.
    pub pos_offset: usize,
    /// RoBERTa / XLM-R family (affects the tokenizer and the classification head).
    pub roberta: bool,
}

/// Most hidden units / layers / vocabulary accepted from a configuration (guards allocations).
const MAX_HIDDEN: u64 = 16_384;
const MAX_LAYERS: u64 = 128;
const MAX_VOCAB: u64 = 1 << 22;
const MAX_FFN: u64 = 1 << 16;

impl BertConfig {
    /// How many tokens fit (RoBERTa-style models lose the first rows of the position table).
    pub fn window(&self) -> usize {
        self.max_pos - self.pos_offset
    }
    pub fn from_json(s: &str) -> Result<BertConfig, BertError> {
        let v: Value = serde_json::from_str(s).map_err(|e| BertError::Load(e.to_string()))?;
        let mt = v
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("bert");
        let roberta = matches!(mt, "roberta" | "xlm-roberta");
        if mt != "bert" && !roberta {
            return Err(BertError::Load(format!(
                "model type `{mt}` is not supported (BERT, RoBERTa and XLM-RoBERTa)"
            )));
        }
        if let Some(p) = v
            .get("position_embedding_type")
            .and_then(Value::as_str)
            .filter(|p| *p != "absolute")
        {
            return Err(BertError::Load(format!(
                "position embedding type `{p}` is not supported"
            )));
        }
        let n = |k: &str, max: u64| -> Result<usize, BertError> {
            let x = v
                .get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| BertError::Load(format!("config has no `{k}`")))?;
            if x == 0 || x > max {
                return Err(BertError::Load(format!("`{k}` = {x} is out of range")));
            }
            Ok(x as usize)
        };
        let hidden = n("hidden_size", MAX_HIDDEN)?;
        let heads = n("num_attention_heads", 1024)?;
        if hidden % heads != 0 {
            return Err(BertError::Load(format!(
                "hidden_size {hidden} is not a multiple of num_attention_heads {heads}"
            )));
        }
        let act = match v
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("gelu")
        {
            "gelu" => Act::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Act::GeluNew,
            "relu" => Act::Relu,
            o => {
                return Err(BertError::Load(format!(
                    "activation `{o}` is not supported"
                )));
            }
        };
        let pos_offset = if roberta {
            v.get("pad_token_id")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .min(1 << 20) as usize
                + 1
        } else {
            0
        };
        let max_pos = n("max_position_embeddings", 1 << 20)?;
        if pos_offset >= max_pos {
            return Err(BertError::Load(format!(
                "the padding id leaves no room in the {max_pos} positions"
            )));
        }
        Ok(BertConfig {
            vocab: n("vocab_size", MAX_VOCAB)?,
            hidden,
            layers: n("num_hidden_layers", MAX_LAYERS)?,
            heads,
            ffn: n("intermediate_size", MAX_FFN)?,
            max_pos,
            type_vocab: v
                .get("type_vocab_size")
                .and_then(Value::as_u64)
                .unwrap_or(2)
                .clamp(1, 64) as usize,
            eps: v
                .get("layer_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(if roberta { 1e-5 } else { 1e-12 }) as f32,
            act,
            pos_offset,
            roberta,
        })
    }
}

#[derive(Clone, Debug)]
struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    rows: usize,
    cols: usize,
}
#[derive(Clone, Debug)]
struct Ln {
    g: Vec<f32>,
    b: Vec<f32>,
}
#[derive(Clone, Debug)]
struct Layer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln1: Ln,
    up: Lin,
    down: Lin,
    ln2: Ln,
}

/// How a sequence of hidden states becomes one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// The first token's final hidden state (`[CLS]`): bge, BERT sentence classifiers.
    Cls,
    /// The mean over all tokens: MiniLM, e5, most sentence-transformers models.
    Mean,
}

#[derive(Debug, Clone)]
pub struct Bert {
    /// Declared first so it is dropped before the weights it points at.
    reg: crate::slicegpu::Registration,
    pub cfg: BertConfig,
    word: Vec<f32>,
    pos: Vec<f32>,
    typ: Vec<f32>,
    ln_e: Ln,
    layers: Vec<Layer>,
    pooler: Option<Lin>,
    /// RoBERTa-style head: `dense` (+ tanh) in front of `classifier` (the `out_proj`).
    cls_dense: Option<Lin>,
    classifier: Option<Lin>,
}

fn layer_norm(x: &mut [f32], ln: &Ln, eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((f64::from(*v) - mean) * inv) as f32 * ln.g[i] + ln.b[i];
    }
}

fn activate(a: Act, x: f32) -> f32 {
    match a {
        Act::Gelu => crate::audio::gelu(x),
        Act::GeluNew => {
            let x = f64::from(x);
            (0.5 * x
                * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()))
                as f32
        }
        Act::Relu => x.max(0.0),
    }
}

/// `out[t] = W · x[t] + b` for every row `t` of `x` (`n` rows), split over threads by rows.
fn linear(l: &Lin, x: &[f32], n: usize, out: &mut [f32]) {
    let (r, c) = (l.rows, l.cols);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let work = n.saturating_mul(r).saturating_mul(c);
    let one = |xs: &[f32], os: &mut [f32]| {
        for (xt, ot) in xs.chunks(c).zip(os.chunks_mut(r)) {
            ops::matvec(&l.w, c, xt, ot);
            for (o, b) in ot.iter_mut().zip(&l.b) {
                *o += b;
            }
        }
    };
    if threads <= 1 || n < 2 || work < (1 << 22) {
        return one(x, out);
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (xs, os) in x.chunks(per * c).zip(out.chunks_mut(per * r)) {
            let one = &one;
            s.spawn(move || one(xs, os));
        }
    });
}

impl Bert {
    /// Load `config.json` and the safetensors files of a Hugging Face folder.
    pub fn open(dir: &Path) -> Result<Bert, BertError> {
        let cfg = BertConfig::from_json(
            &std::fs::read_to_string(dir.join("config.json"))
                .map_err(|e| BertError::Load(format!("config.json: {e}")))?,
        )?;
        let st = SafeTensors::open(dir)?;
        Bert::from_source(cfg, &st)
    }

    pub fn from_source(cfg: BertConfig, t: &dyn TensorSource) -> Result<Bert, BertError> {
        let pre = if t.has("bert.embeddings.word_embeddings.weight") {
            "bert."
        } else if t.has("roberta.embeddings.word_embeddings.weight") {
            "roberta."
        } else {
            ""
        };
        let get = |name: &str, len: usize| -> Result<Vec<f32>, BertError> {
            let v = t.read(&format!("{pre}{name}"))?;
            if v.len() != len {
                return Err(BertError::Shape(format!(
                    "`{name}` has {} values, expected {len}",
                    v.len()
                )));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(BertError::Shape(format!(
                    "`{name}` holds non-finite values"
                )));
            }
            Ok(v)
        };
        let get_any = |names: &[&str], len: usize| -> Result<Vec<f32>, BertError> {
            for n in names {
                if t.has(&format!("{pre}{n}")) {
                    return get(n, len);
                }
            }
            Err(BertError::Load(format!(
                "the model has no tensor `{}`",
                names[0]
            )))
        };
        let h = cfg.hidden;
        let lin = |base: &str, rows: usize, cols: usize| -> Result<Lin, BertError> {
            Ok(Lin {
                w: get(&format!("{base}.weight"), rows * cols)?,
                b: get(&format!("{base}.bias"), rows)?,
                rows,
                cols,
            })
        };
        let ln = |base: &str| -> Result<Ln, BertError> {
            Ok(Ln {
                g: get_any(&[&format!("{base}.weight"), &format!("{base}.gamma")], h)?,
                b: get_any(&[&format!("{base}.bias"), &format!("{base}.beta")], h)?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("encoder.layer.{i}");
            layers.push(Layer {
                q: lin(&format!("{p}.attention.self.query"), h, h)?,
                k: lin(&format!("{p}.attention.self.key"), h, h)?,
                v: lin(&format!("{p}.attention.self.value"), h, h)?,
                o: lin(&format!("{p}.attention.output.dense"), h, h)?,
                ln1: ln(&format!("{p}.attention.output.LayerNorm"))?,
                up: lin(&format!("{p}.intermediate.dense"), cfg.ffn, h)?,
                down: lin(&format!("{p}.output.dense"), h, cfg.ffn)?,
                ln2: ln(&format!("{p}.output.LayerNorm"))?,
            });
        }
        let pooler = if t.has(&format!("{pre}pooler.dense.weight")) {
            Some(lin("pooler.dense", h, h)?)
        } else {
            None
        };
        // the classification head of BertForSequenceClassification is stored without the `bert.` prefix;
        // RobertaForSequenceClassification has `classifier.dense` and `classifier.out_proj` instead
        let head = |wn: &str, bn: &str, cols: usize| -> Result<Lin, BertError> {
            let w = t.read(wn)?;
            if w.is_empty() || w.len() % cols != 0 {
                return Err(BertError::Shape(format!("{wn} has a wrong size")));
            }
            let rows = w.len() / cols;
            let b = t.read(bn)?;
            if b.len() != rows {
                return Err(BertError::Shape(format!("{bn} has a wrong size")));
            }
            Ok(Lin { w, b, rows, cols })
        };
        let (cls_dense, classifier) = if t.has("classifier.out_proj.weight") {
            let d = head("classifier.dense.weight", "classifier.dense.bias", h)?;
            if d.rows != h {
                return Err(BertError::Shape(
                    "classifier.dense must be hidden × hidden".into(),
                ));
            }
            let o = head("classifier.out_proj.weight", "classifier.out_proj.bias", h)?;
            (Some(d), Some(o))
        } else if t.has("classifier.weight") {
            (None, Some(head("classifier.weight", "classifier.bias", h)?))
        } else {
            (None, None)
        };
        Ok(Bert {
            reg: Default::default(),
            word: get("embeddings.word_embeddings.weight", cfg.vocab * h)?,
            pos: get("embeddings.position_embeddings.weight", cfg.max_pos * h)?,
            typ: get(
                "embeddings.token_type_embeddings.weight",
                cfg.type_vocab * h,
            )?,
            ln_e: ln("embeddings.LayerNorm")?,
            layers,
            pooler,
            cls_dense,
            classifier,
            cfg,
        })
    }

    /// Put the big matrices (attention, feed-forward, pooler, classifier) on `be`; every product
    /// that goes through [`ops::matvec`] then runs there, and falls back to the CPU for good if
    /// the device errs. Never fails: the report says what happened. Copies made by `clone` start
    /// on the CPU.
    pub fn attach_backend(
        &mut self,
        be: std::sync::Arc<dyn crate::backend::Backend>,
    ) -> crate::accel::AttachReport {
        self.reg = Default::default();
        let mut mats: Vec<(&[f32], usize)> = vec![];
        for l in &self.layers {
            for m in [&l.q, &l.k, &l.v, &l.o, &l.up, &l.down] {
                mats.push((&m.w, m.cols));
            }
        }
        for m in self
            .pooler
            .iter()
            .chain(&self.cls_dense)
            .chain(&self.classifier)
        {
            mats.push((&m.w, m.cols));
        }
        let (reg, rep) = crate::slicegpu::register(be, &mats);
        self.reg = reg;
        rep
    }

    pub fn has_classifier(&self) -> bool {
        self.classifier.is_some()
    }

    /// Final hidden states, `ids.len() × hidden` row-major. `types` gives the segment id of every
    /// token (all zero when `None`). No padding mask is needed: one sequence at a time.
    pub fn forward(&self, ids: &[u32], types: Option<&[u32]>) -> Result<Vec<f32>, BertError> {
        let c = &self.cfg;
        let (n, h) = (ids.len(), c.hidden);
        if n == 0 {
            return Err(BertError::Empty);
        }
        if n + c.pos_offset > c.max_pos {
            return Err(BertError::TooLong {
                have: n,
                max: c.max_pos - c.pos_offset,
            });
        }
        if types.is_some_and(|t| t.len() != n) {
            return Err(BertError::Shape(
                "one segment id per token is needed".into(),
            ));
        }
        let mut x = vec![0.0f32; n * h];
        for (t, &id) in ids.iter().enumerate() {
            if id as usize >= c.vocab {
                return Err(BertError::Token(id));
            }
            let ty = types.map_or(0, |v| v[t]) as usize;
            if ty >= c.type_vocab {
                return Err(BertError::Shape(format!("segment id {ty} is out of range")));
            }
            let row = &mut x[t * h..(t + 1) * h];
            let (w, p, s) = (
                &self.word[id as usize * h..(id as usize + 1) * h],
                &self.pos[(t + c.pos_offset) * h..(t + c.pos_offset + 1) * h],
                &self.typ[ty * h..(ty + 1) * h],
            );
            for i in 0..h {
                row[i] = w[i] + p[i] + s[i];
            }
            layer_norm(row, &self.ln_e, c.eps);
        }
        let (nh, dh) = (c.heads, h / c.heads);
        let scale = 1.0 / (dh as f32).sqrt();
        let (mut q, mut k, mut v) = (
            vec![0.0f32; n * h],
            vec![0.0f32; n * h],
            vec![0.0f32; n * h],
        );
        let (mut ctx, mut tmp) = (vec![0.0f32; n * h], vec![0.0f32; n * h]);
        let mut ff = vec![0.0f32; n * c.ffn];
        let mut sc = vec![0.0f32; n];
        for l in &self.layers {
            linear(&l.q, &x, n, &mut q);
            linear(&l.k, &x, n, &mut k);
            linear(&l.v, &x, n, &mut v);
            for hd in 0..nh {
                let o = hd * dh;
                for i in 0..n {
                    let qi = &q[i * h + o..i * h + o + dh];
                    for j in 0..n {
                        let kj = &k[j * h + o..j * h + o + dh];
                        sc[j] = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    ops::softmax(&mut sc);
                    let out = &mut ctx[i * h + o..i * h + o + dh];
                    out.fill(0.0);
                    for j in 0..n {
                        ops::axpy(sc[j], &v[j * h + o..j * h + o + dh], out);
                    }
                }
            }
            linear(&l.o, &ctx, n, &mut tmp);
            for t in 0..n {
                let row = &mut tmp[t * h..(t + 1) * h];
                for i in 0..h {
                    row[i] += x[t * h + i];
                }
                layer_norm(row, &l.ln1, c.eps);
            }
            x.copy_from_slice(&tmp);
            linear(&l.up, &x, n, &mut ff);
            ff.iter_mut().for_each(|f| *f = activate(c.act, *f));
            linear(&l.down, &ff, n, &mut tmp);
            for t in 0..n {
                let row = &mut tmp[t * h..(t + 1) * h];
                for i in 0..h {
                    row[i] += x[t * h + i];
                }
                layer_norm(row, &l.ln2, c.eps);
            }
            x.copy_from_slice(&tmp);
        }
        Ok(x)
    }

    /// One vector for a token sequence (`Pool::Cls` or `Pool::Mean`), optionally scaled to unit length.
    pub fn embed(
        &self,
        ids: &[u32],
        types: Option<&[u32]>,
        pool: Pool,
        normalize: bool,
    ) -> Result<Vec<f32>, BertError> {
        let h = self.cfg.hidden;
        let x = self.forward(ids, types)?;
        let mut v = match pool {
            Pool::Cls => x[..h].to_vec(),
            Pool::Mean => {
                let mut m = vec![0.0f64; h];
                for row in x.chunks(h) {
                    for (a, b) in m.iter_mut().zip(row) {
                        *a += f64::from(*b);
                    }
                }
                m.iter().map(|a| (*a / ids.len() as f64) as f32).collect()
            }
        };
        if normalize {
            let n = v
                .iter()
                .map(|a| f64::from(*a) * f64::from(*a))
                .sum::<f64>()
                .sqrt();
            if n > 0.0 && n.is_finite() {
                v.iter_mut().for_each(|a| *a = (f64::from(*a) / n) as f32);
            }
        }
        if v.iter().any(|a| !a.is_finite()) {
            return Err(BertError::Shape("the embedding is not finite".into()));
        }
        Ok(v)
    }

    /// The raw classification logit(s) for a (query, document) pair already encoded as
    /// `[CLS] q [SEP] d [SEP]` with its segment ids: `tanh(pooler(h[CLS]))` through the classifier.
    /// A single-label cross-encoder returns one relevance score (higher is more relevant).
    pub fn classify(&self, ids: &[u32], types: &[u32]) -> Result<Vec<f32>, BertError> {
        let cl = self.classifier.as_ref().ok_or(BertError::NoClassifier)?;
        let h = self.cfg.hidden;
        let x = self.forward(ids, Some(types))?;
        let mut cls = x[..h].to_vec();
        if let Some(d) = &self.cls_dense {
            let mut o = vec![0.0f32; h];
            linear(d, &cls, 1, &mut o);
            cls = o.into_iter().map(f32::tanh).collect();
        } else if let Some(p) = &self.pooler {
            let mut o = vec![0.0f32; h];
            linear(p, &cls, 1, &mut o);
            cls = o.into_iter().map(f32::tanh).collect();
        }
        let mut out = vec![0.0f32; cl.rows];
        linear(cl, &cls, 1, &mut out);
        if out.iter().any(|a| !a.is_finite()) {
            return Err(BertError::Shape("the score is not finite".into()));
        }
        Ok(out)
    }
}

/// The tokenizer of an encoder: WordPiece for BERT, byte-level BPE or Unigram for RoBERTa / XLM-R.
#[derive(Debug, Clone)]
pub enum EncTok {
    Wp(crate::wordpiece::WordPiece),
    /// `<s> … </s>` around texts produced by `inner`.
    Roberta {
        inner: Box<RobertaInner>,
        cls: u32,
        sep: u32,
    },
}

#[derive(Debug, Clone)]
pub enum RobertaInner {
    Unigram(std::sync::Arc<crate::unigram::Unigram>),
    Bpe(std::sync::Arc<crate::tokenizer::Tokenizer>),
}

impl EncTok {
    pub fn vocab_size(&self) -> usize {
        match self {
            EncTok::Wp(w) => w.vocab_size(),
            EncTok::Roberta { inner, .. } => match &**inner {
                RobertaInner::Unigram(u) => u.vocab_size(),
                RobertaInner::Bpe(t) => t.vocab_size(),
            },
        }
    }
    /// The id that ends a text (`[SEP]` or `</s>`).
    pub fn sep_id(&self) -> Option<u32> {
        match self {
            EncTok::Wp(w) => w.sep,
            EncTok::Roberta { sep, .. } => Some(*sep),
        }
    }
    fn plain(&self, text: &str) -> Vec<u32> {
        match self {
            EncTok::Wp(w) => w.tokenize(text),
            EncTok::Roberta { inner, .. } => match &**inner {
                RobertaInner::Unigram(u) => u.encode(text),
                RobertaInner::Bpe(t) => t.encode_plain(text, false),
            },
        }
    }
    /// `[CLS] text [SEP]` / `<s> text </s>`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            EncTok::Wp(w) => w.encode(text),
            EncTok::Roberta { cls, sep, .. } => {
                let mut v = vec![*cls];
                v.extend(self.plain(text));
                v.push(*sep);
                v
            }
        }
    }
    /// A (query, document) pair cut to `max_len` tokens (the longer text is trimmed first) with its
    /// segment ids; RoBERTa-style models use `<s> a </s></s> b </s>` and segment id 0 throughout.
    pub fn encode_pair(&self, a: &str, b: &str, max_len: usize) -> (Vec<u32>, Vec<u32>) {
        match self {
            EncTok::Wp(w) => w.encode_pair(a, b, max_len),
            EncTok::Roberta { cls, sep, .. } => {
                let (mut x, mut y) = (self.plain(a), self.plain(b));
                let budget = max_len.saturating_sub(4);
                while x.len() + y.len() > budget {
                    if x.len() >= y.len() {
                        x.pop();
                    } else {
                        y.pop();
                    }
                }
                let mut ids = vec![*cls];
                ids.extend(&x);
                ids.extend([*sep, *sep]);
                ids.extend(&y);
                ids.push(*sep);
                let types = vec![0u32; ids.len()];
                (ids, types)
            }
        }
    }
}

/// An encoder together with its tokenizer: text in, vectors and scores out.
#[derive(Debug, Clone)]
pub struct Encoder {
    pub bert: Bert,
    pub tok: EncTok,
    /// The pooling the model was trained with (`1_Pooling/config.json` when the folder has one, else mean).
    pub pool: Pool,
    pub name: String,
}

impl Encoder {
    /// See [`Bert::attach_backend`].
    pub fn attach_backend(
        &mut self,
        be: std::sync::Arc<dyn crate::backend::Backend>,
    ) -> crate::accel::AttachReport {
        self.bert.attach_backend(be)
    }

    /// A Hugging Face folder: `config.json`, `tokenizer.json`, safetensors, optionally `1_Pooling/config.json`.
    pub fn open(dir: &Path) -> Result<Encoder, BertError> {
        let bert = Bert::open(dir)?;
        let tok = if bert.cfg.roberta {
            let raw = std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .unwrap_or(Value::Null);
            let id = |k: &str, d: u32| {
                raw.get(k)
                    .and_then(Value::as_u64)
                    .map_or(d, |v| v.min(u32::MAX as u64) as u32)
            };
            let tp = dir.join("tokenizer.json");
            let text = std::fs::read_to_string(&tp)
                .map_err(|e| BertError::Load(format!("tokenizer.json: {e}")))?;
            let is_unigram = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v["model"]["type"].as_str().map(|t| t == "Unigram"))
                .unwrap_or(false);
            let inner = if is_unigram {
                RobertaInner::Unigram(std::sync::Arc::new(
                    crate::unigram::Unigram::from_json(&text)
                        .map_err(|e| BertError::Load(e.to_string()))?,
                ))
            } else {
                RobertaInner::Bpe(std::sync::Arc::new(
                    crate::tokenizer::Tokenizer::from_json(&text)
                        .map_err(|e| BertError::Load(format!("tokenizer.json: {e}")))?,
                ))
            };
            EncTok::Roberta {
                inner: Box::new(inner),
                cls: id("bos_token_id", 0),
                sep: id("eos_token_id", 2),
            }
        } else {
            EncTok::Wp(
                crate::wordpiece::WordPiece::from_file(&dir.join("tokenizer.json"))
                    .map_err(|e| BertError::Load(format!("tokenizer.json: {e}")))?,
            )
        };
        if tok.vocab_size() > bert.cfg.vocab {
            return Err(BertError::Load(format!(
                "the tokenizer has {} tokens but the model's vocabulary is {}",
                tok.vocab_size(),
                bert.cfg.vocab
            )));
        }
        let pool = std::fs::read_to_string(dir.join("1_Pooling").join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .map(|v| {
                if v.get("pooling_mode_cls_token").and_then(Value::as_bool) == Some(true) {
                    Pool::Cls
                } else {
                    Pool::Mean
                }
            })
            .unwrap_or(Pool::Mean);
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("encoder")
            .to_string();
        Ok(Encoder {
            bert,
            tok,
            pool,
            name,
        })
    }

    /// `[CLS] text [SEP]`, cut to the model's window (the end of the text is dropped).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.tok.encode(text);
        let max = self.bert.cfg.window();
        if ids.len() > max {
            ids.truncate(max);
            if let (Some(sep), Some(last)) = (self.tok.sep_id(), ids.last_mut()) {
                *last = sep;
            }
        }
        ids
    }

    /// Token count of `text` as `embed` would see it.
    pub fn count(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    pub fn embed_text(
        &self,
        text: &str,
        pool: Option<Pool>,
        normalize: bool,
    ) -> Result<Vec<f32>, BertError> {
        self.bert.embed(
            &self.encode(text),
            None,
            pool.unwrap_or(self.pool),
            normalize,
        )
    }

    /// Relevance of `doc` to `query` (needs a model with a classification head): the first logit.
    pub fn score(&self, query: &str, doc: &str) -> Result<f32, BertError> {
        let (ids, types) = self.tok.encode_pair(query, doc, self.bert.cfg.window());
        Ok(self.bert.classify(&ids, &types)?[0])
    }
}

/// Small random encoders for tests and demos: nothing here is a trained model.
#[doc(hidden)]
pub mod demo {
    use super::*;
    use std::collections::HashMap;

    pub struct Rng(u64);
    impl Rng {
        pub fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6
        }
        pub fn v(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f()).collect()
        }
        pub fn ones(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 1.0 + self.f() * 0.2).collect()
        }
    }

    pub fn tiny_cfg() -> BertConfig {
        BertConfig {
            vocab: 20,
            hidden: 8,
            layers: 2,
            heads: 2,
            ffn: 16,
            max_pos: 12,
            type_vocab: 2,
            eps: 1e-12,
            act: Act::Gelu,
            pos_offset: 0,
            roberta: false,
        }
    }

    pub struct Mem(pub HashMap<String, Vec<f32>>);
    impl TensorSource for Mem {
        fn read(&self, n: &str) -> Result<Vec<f32>, LoadError> {
            self.0
                .get(n)
                .cloned()
                .ok_or_else(|| LoadError::Missing(n.into()))
        }
        fn has(&self, n: &str) -> bool {
            self.0.contains_key(n)
        }
    }

    pub fn tiny_tensors(c: &BertConfig, seed: u64, classifier: bool, prefix: &str) -> Mem {
        let mut r = Rng(seed);
        let mut m = HashMap::new();
        let h = c.hidden;
        let mut put = |k: String, v: Vec<f32>| {
            m.insert(format!("{prefix}{k}"), v);
        };
        put("embeddings.word_embeddings.weight".into(), r.v(c.vocab * h));
        put(
            "embeddings.position_embeddings.weight".into(),
            r.v(c.max_pos * h),
        );
        put(
            "embeddings.token_type_embeddings.weight".into(),
            r.v(c.type_vocab * h),
        );
        put("embeddings.LayerNorm.weight".into(), r.ones(h));
        put("embeddings.LayerNorm.bias".into(), r.v(h));
        for i in 0..c.layers {
            let p = format!("encoder.layer.{i}");
            for (n, rows, cols) in [
                ("attention.self.query", h, h),
                ("attention.self.key", h, h),
                ("attention.self.value", h, h),
                ("attention.output.dense", h, h),
                ("intermediate.dense", c.ffn, h),
                ("output.dense", h, c.ffn),
            ] {
                put(format!("{p}.{n}.weight"), r.v(rows * cols));
                put(format!("{p}.{n}.bias"), r.v(rows));
            }
            for n in ["attention.output.LayerNorm", "output.LayerNorm"] {
                put(format!("{p}.{n}.weight"), r.ones(h));
                put(format!("{p}.{n}.bias"), r.v(h));
            }
        }
        put("pooler.dense.weight".into(), r.v(h * h));
        put("pooler.dense.bias".into(), r.v(h));
        if classifier {
            m.insert("classifier.weight".into(), r.v(h));
            m.insert("classifier.bias".into(), r.v(1));
        }
        Mem(m)
    }

    pub fn write_st(path: &Path, m: &Mem) {
        let mut names: Vec<&String> = m.0.keys().collect();
        names.sort();
        let mut hdr = serde_json::Map::new();
        let mut data: Vec<u8> = vec![];
        for n in names {
            let v = &m.0[n];
            let (a, b) = (data.len(), data.len() + v.len() * 4);
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            hdr.insert(
                n.clone(),
                serde_json::json!({"dtype": "F32", "shape": [v.len()], "data_offsets": [a, b]}),
            );
        }
        let h = Value::Object(hdr).to_string();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h.as_bytes());
        f.extend(data);
        std::fs::write(path, f).unwrap();
    }

    /// Write a whole random encoder folder (`config.json`, `tokenizer.json`, `model.safetensors`),
    /// tokenizer and weights agreeing, for tests and for trying `corbul embed` / `corbul rerank`.
    pub fn write_folder(dir: &Path, classifier: bool, seed: u64) -> std::io::Result<()> {
        let c = BertConfig {
            vocab: 18,
            ..tiny_cfg()
        };
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"bert","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":2,"intermediate_size":16,"vocab_size":18,"max_position_embeddings":12}"#,
        )?;
        let toks = [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "un", "##aff",
            "##able", "!", ",", "a", "##s", "cafe", "sa", "##rut", "##a",
        ];
        let vocab: serde_json::Map<String, Value> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i.into()))
            .collect();
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({"model": {"type": "WordPiece", "vocab": vocab, "unk_token": "[UNK]"}})
                .to_string(),
        )?;
        write_st(
            &dir.join("model.safetensors"),
            &tiny_tensors(&c, seed, classifier, "bert."),
        );
        Ok(())
    }

    /// A random RoBERTa-style folder: Unigram tokenizer (`<s>` 0, `<pad>` 1, `</s>` 2, `<unk>` 3), position
    /// table with the two reserved rows, one segment type, and the `dense` + `out_proj` head.
    pub fn write_roberta_folder(dir: &Path, seed: u64) -> std::io::Result<()> {
        let c = BertConfig {
            vocab: 20,
            max_pos: 14,
            type_vocab: 1,
            pos_offset: 2,
            roberta: true,
            ..tiny_cfg()
        };
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"roberta","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":2,"intermediate_size":16,"vocab_size":20,"max_position_embeddings":14,"type_vocab_size":1,"pad_token_id":1,"bos_token_id":0,"eos_token_id":2,"layer_norm_eps":1e-5}"#,
        )?;
        let pieces = [
            ("<s>", 0.0),
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("▁", -3.0),
            ("▁hello", -2.0),
            ("▁world", -2.0),
            ("▁un", -3.0),
            ("aff", -4.0),
            ("able", -3.0),
            ("!", -3.0),
            (",", -3.0),
            ("▁a", -3.0),
            ("s", -4.0),
            ("▁cafe", -3.0),
            ("▁sa", -4.0),
            ("rut", -4.0),
            ("a", -4.0),
        ];
        let vocab: Vec<Value> = pieces
            .iter()
            .map(|(t, s)| serde_json::json!([t, s]))
            .collect();
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "normalizer": null,
                "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
                "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab}
            })
            .to_string(),
        )?;
        let mut m = tiny_tensors(&c, seed, false, "roberta.");
        let mut r = Rng(seed ^ 0x5eed);
        let h = c.hidden;
        m.0.insert("classifier.dense.weight".into(), r.v(h * h));
        m.0.insert("classifier.dense.bias".into(), r.v(h));
        m.0.insert("classifier.out_proj.weight".into(), r.v(h));
        m.0.insert("classifier.out_proj.bias".into(), r.v(1));
        write_st(&dir.join("model.safetensors"), &m);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::demo::*;
    use super::*;

    /// A direct f64 transcription of the BERT equations, independent of the production code.
    fn reference(c: &BertConfig, t: &Mem, ids: &[u32], types: &[u32], pre: &str) -> Vec<Vec<f64>> {
        let g = |n: &str| -> Vec<f64> {
            t.0[&format!("{pre}{n}")]
                .iter()
                .map(|&x| f64::from(x))
                .collect()
        };
        let h = c.hidden;
        let ln = |x: &[f64], gm: &[f64], bt: &[f64]| -> Vec<f64> {
            let m = x.iter().sum::<f64>() / h as f64;
            let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / h as f64;
            (0..h)
                .map(|i| (x[i] - m) / (v + f64::from(c.eps)).sqrt() * gm[i] + bt[i])
                .collect()
        };
        let lin = |w: &[f64], b: &[f64], x: &[f64], rows: usize| -> Vec<f64> {
            (0..rows)
                .map(|r| (0..x.len()).map(|k| w[r * x.len() + k] * x[k]).sum::<f64>() + b[r])
                .collect()
        };
        let gelu = |x: f64| -> f64 {
            // erf via a high-order series/continued evaluation: use the library-independent identity
            // gelu(x) = x * Phi(x), Phi from numerical integration of the normal density
            let steps = 4000;
            let (lo, hi) = (-9.0f64, x);
            let dx = (hi - lo) / steps as f64;
            let mut s = 0.0;
            for i in 0..=steps {
                let u = lo + dx * i as f64;
                let wgt = if i == 0 || i == steps { 0.5 } else { 1.0 };
                s += wgt * (-0.5 * u * u).exp();
            }
            x * s * dx / (2.0 * std::f64::consts::PI).sqrt()
        };
        let (word, posn, typ) = (
            g("embeddings.word_embeddings.weight"),
            g("embeddings.position_embeddings.weight"),
            g("embeddings.token_type_embeddings.weight"),
        );
        let mut x: Vec<Vec<f64>> = ids
            .iter()
            .enumerate()
            .map(|(p, &id)| {
                let e: Vec<f64> = (0..h)
                    .map(|i| {
                        word[id as usize * h + i] + posn[p * h + i] + typ[types[p] as usize * h + i]
                    })
                    .collect();
                ln(
                    &e,
                    &g("embeddings.LayerNorm.weight"),
                    &g("embeddings.LayerNorm.bias"),
                )
            })
            .collect();
        let (nh, dh) = (c.heads, h / c.heads);
        for l in 0..c.layers {
            let p = format!("encoder.layer.{l}");
            let proj = |n: &str, x: &Vec<Vec<f64>>, rows: usize| -> Vec<Vec<f64>> {
                let (w, b) = (g(&format!("{p}.{n}.weight")), g(&format!("{p}.{n}.bias")));
                x.iter().map(|r| lin(&w, &b, r, rows)).collect()
            };
            let (q, k, v) = (
                proj("attention.self.query", &x, h),
                proj("attention.self.key", &x, h),
                proj("attention.self.value", &x, h),
            );
            let n = x.len();
            let mut ctx = vec![vec![0.0f64; h]; n];
            for hd in 0..nh {
                for i in 0..n {
                    let s: Vec<f64> = (0..n)
                        .map(|j| {
                            (0..dh)
                                .map(|d| q[i][hd * dh + d] * k[j][hd * dh + d])
                                .sum::<f64>()
                                / (dh as f64).sqrt()
                        })
                        .collect();
                    let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|a| (a - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..dh {
                        ctx[i][hd * dh + d] = (0..n).map(|j| e[j] / z * v[j][hd * dh + d]).sum();
                    }
                }
            }
            let o = proj("attention.output.dense", &ctx, h);
            let x1: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let r: Vec<f64> = (0..h).map(|a| o[i][a] + x[i][a]).collect();
                    ln(
                        &r,
                        &g(&format!("{p}.attention.output.LayerNorm.weight")),
                        &g(&format!("{p}.attention.output.LayerNorm.bias")),
                    )
                })
                .collect();
            let up = proj("intermediate.dense", &x1, c.ffn);
            let act: Vec<Vec<f64>> = up
                .iter()
                .map(|r| r.iter().map(|&a| gelu(a)).collect())
                .collect();
            let (w, b) = (
                g(&format!("{p}.output.dense.weight")),
                g(&format!("{p}.output.dense.bias")),
            );
            x = (0..n)
                .map(|i| {
                    let d = lin(&w, &b, &act[i], h);
                    let r: Vec<f64> = (0..h).map(|a| d[a] + x1[i][a]).collect();
                    ln(
                        &r,
                        &g(&format!("{p}.output.LayerNorm.weight")),
                        &g(&format!("{p}.output.LayerNorm.bias")),
                    )
                })
                .collect();
        }
        x
    }

    #[test]
    fn matches_a_plain_f64_reference_with_and_without_the_bert_prefix() {
        let c = tiny_cfg();
        for pre in ["", "bert."] {
            let t = tiny_tensors(&c, 7, false, pre);
            let m = Bert::from_source(c.clone(), &t).unwrap();
            let ids = [3u32, 11, 4, 4, 19, 0];
            let ty = [0u32, 0, 0, 1, 1, 1];
            let got = m.forward(&ids, Some(&ty)).unwrap();
            let want = reference(&c, &t, &ids, &ty, pre);
            for (t, row) in want.iter().enumerate() {
                for (i, w) in row.iter().enumerate() {
                    let g = f64::from(got[t * c.hidden + i]);
                    assert!(
                        (g - w).abs() < 2e-4,
                        "prefix {pre:?} token {t} dim {i}: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_accelerator_gives_the_same_vectors_and_the_cpu_takes_over_when_it_fails() {
        use crate::accel::testbe::Odd;
        let _g = crate::slicegpu::test_lock();
        let c = tiny_cfg();
        let mut m = Bert::from_source(c.clone(), &tiny_tensors(&c, 5, true, "")).unwrap();
        let ids = [3u32, 11, 4, 4, 19, 0];
        let ty = [0u32, 0, 0, 1, 1, 1];
        let cpu = m.forward(&ids, Some(&ty)).unwrap();
        let cpu_score = m.classify(&ids, &ty).unwrap();
        let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
        assert!(rep.active && rep.matrices >= 12, "{rep:?}");
        let on = m.forward(&ids, Some(&ty)).unwrap();
        for (a, b) in on.iter().zip(&cpu) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        let on_score = m.classify(&ids, &ty).unwrap();
        assert!((on_score[0] - cpu_score[0]).abs() < 1e-3);
        // a copy is on the CPU and bit-identical to the original CPU run
        assert_eq!(m.clone().forward(&ids, Some(&ty)).unwrap(), cpu);
        // the device dies after a few products: same answer, the failure is recorded
        m.attach_backend(Odd::new(4, 1.0, None));
        let again = m.forward(&ids, Some(&ty)).unwrap();
        for (a, b) in again.iter().zip(&cpu) {
            assert!((a - b).abs() < 1e-3);
        }
        assert!(crate::slicegpu::failure().is_some());
        drop(m);
        // the registry is empty again: a fresh model runs on the CPU exactly as before
        let fresh = Bert::from_source(c.clone(), &tiny_tensors(&c, 5, true, "")).unwrap();
        assert_eq!(fresh.forward(&ids, Some(&ty)).unwrap(), cpu);
    }

    #[test]
    fn embeddings_pool_normalise_and_depend_on_the_input() {
        let c = tiny_cfg();
        let m = Bert::from_source(c.clone(), &tiny_tensors(&c, 3, false, "")).unwrap();
        let ids = [2u32, 5, 9];
        let cls = m.embed(&ids, None, Pool::Cls, true).unwrap();
        let mean = m.embed(&ids, None, Pool::Mean, true).unwrap();
        for v in [&cls, &mean] {
            let n: f64 = v.iter().map(|x| f64::from(*x).powi(2)).sum();
            assert!((n - 1.0).abs() < 1e-4);
        }
        assert_ne!(cls, mean);
        assert_eq!(cls, m.embed(&ids, None, Pool::Cls, true).unwrap());
        assert_ne!(cls, m.embed(&[2, 5, 8], None, Pool::Cls, true).unwrap());
        // the CLS pooling equals the first row of the hidden states (not normalised)
        let raw = m.embed(&ids, None, Pool::Cls, false).unwrap();
        assert_eq!(raw, m.forward(&ids, None).unwrap()[..c.hidden]);
    }

    #[test]
    fn classifier_scores_pairs_and_is_required() {
        let c = tiny_cfg();
        let m = Bert::from_source(c.clone(), &tiny_tensors(&c, 5, true, "")).unwrap();
        assert!(m.has_classifier());
        let a = m.classify(&[1, 4, 2, 6, 2], &[0, 0, 0, 1, 1]).unwrap();
        let b = m.classify(&[1, 4, 2, 7, 2], &[0, 0, 0, 1, 1]).unwrap();
        assert_eq!(a.len(), 1);
        assert_ne!(a, b);
        // by hand: tanh(pooler(h0)) through the classifier
        let t = tiny_tensors(&c, 5, true, "");
        let x = m.forward(&[1, 4, 2, 6, 2], Some(&[0, 0, 0, 1, 1])).unwrap();
        let (pw, pb) = (&t.0["pooler.dense.weight"], &t.0["pooler.dense.bias"]);
        let pooled: Vec<f64> = (0..c.hidden)
            .map(|r| {
                let dot: f64 = (0..c.hidden)
                    .map(|k| f64::from(pw[r * c.hidden + k]) * f64::from(x[k]))
                    .sum();
                (dot + f64::from(pb[r])).tanh()
            })
            .collect();
        let score: f64 = pooled
            .iter()
            .zip(&t.0["classifier.weight"])
            .map(|(a, w)| a * f64::from(*w))
            .sum::<f64>()
            + f64::from(t.0["classifier.bias"][0]);
        assert!(
            (f64::from(a[0]) - score).abs() < 1e-4,
            "{} vs {score}",
            a[0]
        );
        let plain = Bert::from_source(c.clone(), &tiny_tensors(&c, 5, false, "")).unwrap();
        assert_eq!(
            plain.classify(&[1, 2], &[0, 0]),
            Err(BertError::NoClassifier)
        );
    }

    #[test]
    fn a_folder_loads_embeds_text_and_scores_pairs() {
        let d = std::env::temp_dir().join(format!("bert-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        write_folder(&d, true, 9).unwrap();
        std::fs::create_dir_all(d.join("1_Pooling")).unwrap();
        std::fs::write(
            d.join("1_Pooling/config.json"),
            r#"{"pooling_mode_cls_token": true}"#,
        )
        .unwrap();
        let e = Encoder::open(&d).unwrap();
        assert_eq!(e.pool, Pool::Cls);
        let v = e.embed_text("hello world", None, true).unwrap();
        assert_eq!(v.len(), 8);
        assert_ne!(v, e.embed_text("world hello", None, true).unwrap());
        assert_ne!(
            v,
            e.embed_text("hello world", Some(Pool::Mean), true).unwrap()
        );
        // text longer than the 12-token window is cut and still closes with [SEP]
        let long = "hello ".repeat(40);
        let ids = e.encode(&long);
        assert_eq!(ids.len(), 12);
        assert_eq!(*ids.last().unwrap(), e.tok.sep_id().unwrap());
        assert!(e.embed_text(&long, None, true).is_ok());
        let (s1, s2) = (
            e.score("hello", "world").unwrap(),
            e.score("hello", "hello").unwrap(),
        );
        assert!(s1.is_finite() && s2.is_finite() && s1 != s2);
        // a vocabulary larger than the model's is refused
        std::fs::write(
            d.join("config.json"),
            r#"{"model_type":"bert","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":2,
                "intermediate_size":16,"vocab_size":10,"max_position_embeddings":12}"#,
        )
        .unwrap();
        assert!(Encoder::open(&d).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn bad_input_and_bad_weights_are_errors() {
        let c = tiny_cfg();
        let t = tiny_tensors(&c, 1, false, "");
        let m = Bert::from_source(c.clone(), &t).unwrap();
        assert_eq!(m.forward(&[], None), Err(BertError::Empty));
        assert_eq!(m.forward(&[99], None), Err(BertError::Token(99)));
        assert!(matches!(
            m.forward(&[1; 13], None),
            Err(BertError::TooLong { have: 13, max: 12 })
        ));
        assert!(m.forward(&[1, 2], Some(&[0])).is_err());
        assert!(m.forward(&[1, 2], Some(&[0, 5])).is_err());
        // a missing tensor, a wrong-size tensor and a non-finite tensor
        let mut miss = t.0.clone();
        miss.remove("encoder.layer.1.output.dense.bias");
        assert!(Bert::from_source(c.clone(), &Mem(miss)).is_err());
        let mut sz = t.0.clone();
        sz.get_mut("embeddings.word_embeddings.weight")
            .unwrap()
            .pop();
        assert!(Bert::from_source(c.clone(), &Mem(sz)).is_err());
        let mut nan = t.0.clone();
        nan.get_mut("embeddings.LayerNorm.bias").unwrap()[0] = f32::NAN;
        assert!(Bert::from_source(c, &Mem(nan)).is_err());
    }

    #[test]
    fn config_parsing_rejects_other_architectures_and_absurd_sizes() {
        let ok = r#"{"model_type":"bert","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":2,
            "intermediate_size":16,"vocab_size":20,"max_position_embeddings":12}"#;
        let c = BertConfig::from_json(ok).unwrap();
        assert_eq!((c.hidden, c.type_vocab, c.act), (8, 2, Act::Gelu));
        for bad in [
            r#"{"model_type":"roberta"}"#.to_string(),
            ok.replace("\"hidden_size\":8", "\"hidden_size\":7"),
            ok.replace("\"hidden_size\":8", "\"hidden_size\":99999999"),
            ok.replace("\"num_hidden_layers\":2", "\"num_hidden_layers\":0"),
            ok.replace("}", ",\"hidden_act\":\"swish\"}"),
            ok.replace("}", ",\"position_embedding_type\":\"relative_key\"}"),
            "{".to_string(),
        ] {
            assert!(BertConfig::from_json(&bad).is_err(), "{bad}");
        }
    }

    fn roberta_dir(tag: &str, seed: u64) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("corbul-roberta-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        write_roberta_folder(&d, seed).unwrap();
        d
    }

    /// Position ids start at `pad + 1`: the same weights with the first two position rows removed
    /// and no offset give the same hidden states.
    #[test]
    fn roberta_positions_start_after_the_padding_id() {
        let cr = BertConfig {
            vocab: 20,
            max_pos: 14,
            type_vocab: 1,
            pos_offset: 2,
            roberta: true,
            ..tiny_cfg()
        };
        let mem = tiny_tensors(&cr, 5, false, "");
        let h = cr.hidden;
        let mut shifted = Mem(mem.0.clone());
        let pos = shifted
            .0
            .get_mut("embeddings.position_embeddings.weight")
            .unwrap();
        pos.drain(..2 * h);
        let cb = BertConfig {
            max_pos: 12,
            pos_offset: 0,
            roberta: false,
            ..cr.clone()
        };
        let a = Bert::from_source(cr, &mem).unwrap();
        let b = Bert::from_source(cb, &shifted).unwrap();
        let ids = [0u32, 5, 6, 7, 2];
        let (xa, xb) = (
            a.forward(&ids, None).unwrap(),
            b.forward(&ids, None).unwrap(),
        );
        assert_eq!(xa, xb);
        // the window is two rows shorter than the table
        assert_eq!(a.cfg.window(), 12);
        let long = vec![5u32; 13];
        assert_eq!(
            a.forward(&long, None),
            Err(BertError::TooLong { have: 13, max: 12 })
        );
    }

    #[test]
    fn a_roberta_folder_embeds_and_scores() {
        let d = roberta_dir("a", 21);
        let e = Encoder::open(&d).unwrap();
        assert!(e.bert.cfg.roberta && e.bert.has_classifier());
        // <s> … </s>, nothing else added
        let ids = e.encode("hello world");
        assert_eq!(ids, vec![0, 5, 6, 2]);
        // a pair is <s> a </s></s> b </s> with segment 0 throughout
        let (ids, types) = e.tok.encode_pair("hello", "world!", 12);
        assert_eq!(ids, vec![0, 5, 2, 2, 6, 10, 2]);
        assert!(types.iter().all(|t| *t == 0));
        let v = e.embed_text("hello world", None, true).unwrap();
        assert_eq!(v.len(), 8);
        let n: f32 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-4);
        let s1 = e.score("hello", "world").unwrap();
        let s2 = e.score("hello", "cafe").unwrap();
        assert!(s1.is_finite() && s2.is_finite() && s1 != s2);
        // texts longer than the window are cut and still end with </s>
        let long = "hello ".repeat(40);
        let ids = e.encode(&long);
        assert_eq!(ids.len(), e.bert.cfg.window());
        assert_eq!(*ids.last().unwrap(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The head is tanh(dense(h[CLS])) through out_proj, computed here by hand.
    #[test]
    fn the_roberta_head_is_dense_tanh_out_proj() {
        let d = roberta_dir("b", 33);
        let e = Encoder::open(&d).unwrap();
        let (ids, types) = e.tok.encode_pair("hello", "world", 12);
        let x = e.bert.forward(&ids, Some(&types)).unwrap();
        let h = e.bert.cfg.hidden;
        let st = SafeTensors::open(&d).unwrap();
        let dw = st.read("classifier.dense.weight").unwrap();
        let db = st.read("classifier.dense.bias").unwrap();
        let ow = st.read("classifier.out_proj.weight").unwrap();
        let ob = st.read("classifier.out_proj.bias").unwrap();
        let cls = &x[..h];
        let mid: Vec<f64> = (0..h)
            .map(|r| {
                (db[r] as f64
                    + (0..h)
                        .map(|c| dw[r * h + c] as f64 * cls[c] as f64)
                        .sum::<f64>())
                .tanh()
            })
            .collect();
        let want = ob[0] as f64 + (0..h).map(|c| ow[c] as f64 * mid[c]).sum::<f64>();
        let got = e.score("hello", "world").unwrap() as f64;
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Byte-level BPE as RoBERTa uses it: ids match the Hugging Face `tokenizers` library for a small
    /// trained model, and `<s>` / `</s>` are added around them.
    #[test]
    fn the_roberta_bpe_path_matches_the_reference_ids() {
        let tok = crate::tokenizer::Tokenizer::from_json(include_str!("roberta_bpe_test_tok.json"))
            .unwrap();
        let mut n = 0;
        for line in include_str!("roberta_bpe_test_vectors.jsonl")
            .lines()
            .filter(|l| !l.is_empty())
        {
            let v: Value = serde_json::from_str(line).unwrap();
            let want: Vec<u32> = v["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let t = EncTok::Roberta {
                inner: Box::new(RobertaInner::Bpe(std::sync::Arc::new(
                    crate::tokenizer::Tokenizer::from_json(include_str!(
                        "roberta_bpe_test_tok.json"
                    ))
                    .unwrap(),
                ))),
                cls: 0,
                sep: 2,
            };
            let text = v["text"].as_str().unwrap();
            let got = t.encode(text);
            assert_eq!(got[0], 0);
            assert_eq!(*got.last().unwrap(), 2);
            assert_eq!(&got[1..got.len() - 1], &want[..], "text {text:?}");
            n += 1;
        }
        assert_eq!(n, 10);
        assert!(tok.vocab_size() > 600);
    }
}
