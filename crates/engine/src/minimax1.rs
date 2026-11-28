//! MiniMax-Text-01 and MiniMax-M1 (Hugging Face `model_type` `minimax_text_01` / `minimax_m1`),
//! run from a safetensors folder with its `config.json` (there is no GGUF conversion).
//!
//! A hybrid decoder. Most layers use **lightning attention**, a linear attention with a recurrent
//! state `kv` of `heads x d x d` numbers per layer: `qkv = silu(W_qkv x)` is split per head into
//! `(q, k, v)`, every token does `kv = exp(-slope) * kv + k v^T` and `o = q kv`, the output of all
//! heads goes through an RMSNorm over the whole `heads * d` vector, is multiplied by
//! `sigmoid(W_gate x)` and projected out. The decay `slope` of head `h` in layer `i` is
//! `2^(-8/heads * (h+1)) * (1 - i/(layers-1+1e-5) + 1e-5)`: a geometric ALiBi-style schedule over
//! the heads, scaled down towards the last layer. Every layer whose `attn_type_list` entry is 1
//! (every 8th) is ordinary softmax attention with grouped key/value heads and rotary embeddings on
//! the first `rotary_dim` entries of each head. Every layer has a Mixtral-style mixture of experts
//! (softmax over `num_local_experts`, top `num_experts_per_tok`, weights renormalised, SiLU-gated
//! experts `w2(silu(w1 x) * w3 x)`, one small tensor per expert). The residual is scaled:
//! `x = alpha * x + beta * sublayer(norm(x))`, with `alpha`/`beta` from the config per kind of
//! sublayer (`layernorm_full_attention_*`, `layernorm_linear_attention_*`, `layernorm_mlp_*`);
//! `postnorm` makes the residual the normalised input instead.
//!
//! Decoding uses the recurrent form; a batch is a loop of steps. Written from the published
//! architecture and the reference modelling code as remembered; checked on small synthetic models
//! and against the O(n^2) masked-decay form of lightning attention; **not** compared with a real
//! checkpoint. See the caveats in the module tests' names: the per-head `(q, k, v)` layout of the
//! fused `qkv_proj`, the Mixtral-style renormalisation of the router weights (config key
//! `norm_topk_prob`, default true) and the slope schedule are the points a real file would settle.
//! `shared_intermediate_size > 0` (a shared expert with a sigmoid coefficient) is refused: neither
//! released model uses it.
use crate::accel::{Accel, AttachReport, Item, LruCache, Resident, key_of, mv_res, weight_bytes};
use crate::arch::RopeScaling;
use crate::backend::Backend;
use crate::loader::{LoadOptions, TensorSource, WeightFile, load_weight};
use crate::minimax::{rms, rope_partial, route};
use crate::model::{ModelError, Weight, rope_inv_freq};
use std::sync::Arc;

#[derive(Debug)]
pub enum MiniMax1Error {
    Config(String),
    Load(String),
}
impl std::fmt::Display for MiniMax1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MiniMax1Error::Config(s) | MiniMax1Error::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for MiniMax1Error {}
fn load_err(e: impl std::fmt::Display) -> MiniMax1Error {
    MiniMax1Error::Load(e.to_string())
}

/// Hugging Face `model_type`s this module runs.
pub fn handles(model_type: &str) -> bool {
    matches!(
        model_type.to_ascii_lowercase().replace('-', "_").as_str(),
        "minimax_text_01" | "minimax_m1"
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct MiniMax1Config {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// leading entries of each head of a softmax layer that are rotated
    pub rot: usize,
    pub context: usize,
    pub eps: f32,
    pub theta: f64,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    /// per layer: `true` = softmax attention, `false` = lightning attention
    pub full: Vec<bool>,
    /// residual and branch factors: softmax attention, lightning attention, MLP
    pub full_ab: (f32, f32),
    pub linear_ab: (f32, f32),
    pub mlp_ab: (f32, f32),
    /// the residual is the normalised input instead of the raw one
    pub postnorm: bool,
    /// renormalise the picked router weights to sum to one
    pub norm_topk: bool,
}

/// The released layout: every 8th layer is softmax attention.
pub fn default_kinds(layers: usize) -> Vec<bool> {
    (0..layers).map(|i| i % 8 == 7).collect()
}

impl MiniMax1Config {
    pub fn from_hf_config(json: &str) -> Result<MiniMax1Config, MiniMax1Error> {
        let cerr = |s: String| MiniMax1Error::Config(s);
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| cerr(e.to_string()))?;
        let root = v.get("text_config").filter(|t| t.is_object()).unwrap_or(&v);
        let num = |k: &str| root.get(k).and_then(|x| x.as_u64());
        let real = |k: &str, d: f64| root.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let need = |k: &str| {
            num(k)
                .filter(|n| *n > 0 && *n < 1 << 24)
                .map(|n| n as usize)
                .ok_or_else(|| cerr(format!("config.json has no usable `{k}`")))
        };
        if let Some(mt) = root.get("model_type").and_then(|x| x.as_str())
            && !handles(mt)
        {
            return Err(cerr(format!("model_type `{mt}` is not MiniMax-Text-01/M1")));
        }
        let act = root
            .get("hidden_act")
            .and_then(|x| x.as_str())
            .unwrap_or("silu");
        if act != "silu" {
            return Err(cerr(format!(
                "activation `{act}` is not supported (only silu)"
            )));
        }
        if num("shared_intermediate_size").unwrap_or(0) > 0 {
            return Err(cerr(
                "a shared expert (shared_intermediate_size > 0) is not supported".into(),
            ));
        }
        let hidden = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let layers = need("num_hidden_layers")?;
        let experts = need("num_local_experts")?;
        let used = need("num_experts_per_tok")?;
        let kv_heads = need("num_key_value_heads").unwrap_or(heads);
        let head_dim = match need("head_dim") {
            Ok(d) => d,
            Err(_) if hidden.is_multiple_of(heads) => hidden / heads,
            Err(_) => {
                return Err(cerr(format!(
                    "hidden size {hidden} is not a multiple of {heads} heads"
                )));
            }
        };
        let rot = need("rotary_dim").unwrap_or(head_dim);
        if layers > 512
            || hidden > 1 << 16
            || heads > 1 << 10
            || experts > 4096
            || head_dim > 1 << 12
        {
            return Err(cerr("implausible model size".into()));
        }
        if !heads.is_multiple_of(kv_heads) {
            return Err(cerr(format!(
                "{heads} heads, {kv_heads} key/value heads do not fit"
            )));
        }
        if rot > head_dim || !rot.is_multiple_of(2) {
            return Err(cerr(format!(
                "{rot} rotary dimensions do not fit a head of {head_dim}"
            )));
        }
        if used > experts {
            return Err(cerr("more experts used than the model has".into()));
        }
        let full = match root.get("attn_type_list") {
            None | Some(serde_json::Value::Null) => default_kinds(layers),
            Some(serde_json::Value::Array(a)) => {
                if a.len() != layers {
                    return Err(cerr(format!(
                        "attn_type_list has {} entries for {layers} layers",
                        a.len()
                    )));
                }
                a.iter()
                    .map(|x| match x.as_u64() {
                        Some(0) => Ok(false),
                        Some(1) => Ok(true),
                        _ => Err(cerr("attn_type_list entries must be 0 or 1".into())),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Some(_) => return Err(cerr("attn_type_list is not a list".into())),
        };
        let ab = |a: &str, b: &str| (real(a, 1.0) as f32, real(b, 1.0) as f32);
        Ok(MiniMax1Config {
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            rot,
            context: num("max_position_embeddings").map_or(1 << 20, |c| c as usize),
            eps: real("rms_norm_eps", 1e-5) as f32,
            theta: real("rope_theta", 10_000.0),
            experts,
            used,
            ff: need("intermediate_size")?,
            full,
            full_ab: ab(
                "layernorm_full_attention_alpha",
                "layernorm_full_attention_beta",
            ),
            linear_ab: ab(
                "layernorm_linear_attention_alpha",
                "layernorm_linear_attention_beta",
            ),
            mlp_ab: ab("layernorm_mlp_alpha", "layernorm_mlp_beta"),
            postnorm: root
                .get("postnorm")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            norm_topk: root
                .get("norm_topk_prob")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
        })
    }
}

/// Decay slope of every head of lightning-attention layer `layer` (of `layers`).
pub fn decay_slopes(heads: usize, layer: usize, layers: usize) -> Vec<f32> {
    let base = 1.0 / 2f64.powf(8.0 / heads as f64);
    let factor = 1.0 - layer as f64 / ((layers as f64 - 1.0) + 1e-5) + 1e-5;
    (0..heads)
        .map(|h| (base.powi(h as i32 + 1) * factor) as f32)
        .collect()
}

/// One recurrent step of lightning attention for all heads. `kv` is `heads x d x d`
/// (`[head][key dim][value dim]`), `q`/`k`/`v` are `heads x d`, `ratio[h] = exp(-slope[h])`.
pub fn lightning_step(
    kv: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ratio: &[f32],
    d: usize,
    out: &mut [f32],
) {
    for (h, r) in ratio.iter().enumerate() {
        let st = &mut kv[h * d * d..(h + 1) * d * d];
        let (qh, kh, vh) = (
            &q[h * d..(h + 1) * d],
            &k[h * d..(h + 1) * d],
            &v[h * d..(h + 1) * d],
        );
        let o = &mut out[h * d..(h + 1) * d];
        o.fill(0.0);
        for i in 0..d {
            let row = &mut st[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = r * row[j] + kh[i] * vh[j];
                o[j] += qh[i] * row[j];
            }
        }
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

enum Mixer {
    Linear {
        qkv: Weight,
        gate: Weight,
        out: Weight,
        norm: Vec<f32>,
        ratio: Vec<f32>,
    },
    Full {
        wq: Weight,
        wk: Weight,
        wv: Weight,
        wo: Weight,
    },
}

struct Bank {
    src: Arc<dyn WeightFile>,
    base: String,
    hidden: usize,
    ff: usize,
    o: LoadOptions,
}
impl Bank {
    fn weight(&self, e: usize, w: &str, rows: usize, cols: usize) -> Result<Weight, MiniMax1Error> {
        let name = format!("{}.{e}.{w}.weight", self.base);
        let m = load_weight(self.src.as_ref(), &name, self.o).map_err(load_err)?;
        if m.len() != rows * cols {
            return Err(MiniMax1Error::Load(format!(
                "{name}: {} values, expected {rows} x {cols}",
                m.len()
            )));
        }
        Ok(m)
    }
    fn get(&self, e: usize) -> Result<Expert, MiniMax1Error> {
        let (h, ff) = (self.hidden, self.ff);
        Ok(Expert {
            w1: self.weight(e, "w1", ff, h)?,
            w3: self.weight(e, "w3", ff, h)?,
            w2: self.weight(e, "w2", h, ff)?,
            dev: [None, None, None],
        })
    }
}
struct Expert {
    w1: Weight,
    w3: Weight,
    w2: Weight,
    /// device copies of w1, w3, w2 (freed on the device with the expert)
    dev: [Option<Resident>; 3],
}

struct Layer {
    in_norm: Vec<f32>,
    mixer: Mixer,
    post_norm: Vec<f32>,
    router: Vec<f32>,
    bank: Bank,
    cache: LruCache<Expert>,
}

pub struct MiniMax1Model {
    cfg: MiniMax1Config,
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
    /// softmax layers: keys and values of every token so far
    k: Vec<f32>,
    v: Vec<f32>,
    /// lightning layers: the recurrent state, `heads x d x d`
    kv: Vec<f32>,
}
pub struct MiniMax1State {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl MiniMax1State {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len() + c.kv.len()) * 4)
            .sum()
    }
}

fn vec1(src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, MiniMax1Error> {
    let v = src
        .read(name)
        .map_err(|_| MiniMax1Error::Load(format!("{name} is missing or unreadable")))?;
    if v.len() != n {
        return Err(MiniMax1Error::Load(format!(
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
) -> Result<(Weight, usize), MiniMax1Error> {
    if !src.has(name) {
        return Err(MiniMax1Error::Load(format!("{name} is missing")));
    }
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(MiniMax1Error::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(MiniMax1Error::Load(format!(
            "{name}: {r} rows, expected {want}"
        )));
    }
    Ok((w, r))
}

impl MiniMax1Model {
    /// Load from `src` (a [`crate::loader::SafeTensors`] in an `Arc`); tensor names may start with
    /// `model.` or nothing.
    pub fn load(
        cfg: MiniMax1Config,
        src: &Arc<dyn WeightFile>,
        o: LoadOptions,
    ) -> Result<MiniMax1Model, MiniMax1Error> {
        let s: &dyn TensorSource = src.as_ref();
        let pfx = ["model.", ""]
            .into_iter()
            .find(|p| s.has(&format!("{p}embed_tokens.weight")))
            .ok_or_else(|| MiniMax1Error::Load("embed_tokens.weight is missing".into()))?;
        let h = cfg.hidden;
        let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (embed, vocab) = mat(s, &format!("{pfx}embed_tokens.weight"), None, h, o)?;
        let head = if s.has("lm_head.weight") {
            Some(mat(s, "lm_head.weight", Some(vocab), h, o)?.0)
        } else {
            None
        };
        let final_norm = vec1(s, &format!("{pfx}norm.weight"), h)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| format!("{pfx}layers.{i}.{p}");
            let mixer = if cfg.full[i] {
                Mixer::Full {
                    wq: mat(s, &n("self_attn.q_proj.weight"), Some(nh * hd), h, o)?.0,
                    wk: mat(s, &n("self_attn.k_proj.weight"), Some(nkv * hd), h, o)?.0,
                    wv: mat(s, &n("self_attn.v_proj.weight"), Some(nkv * hd), h, o)?.0,
                    wo: mat(s, &n("self_attn.o_proj.weight"), Some(h), nh * hd, o)?.0,
                }
            } else {
                Mixer::Linear {
                    qkv: mat(s, &n("self_attn.qkv_proj.weight"), Some(3 * nh * hd), h, o)?.0,
                    gate: mat(s, &n("self_attn.output_gate.weight"), Some(nh * hd), h, o)?.0,
                    out: mat(s, &n("self_attn.out_proj.weight"), Some(h), nh * hd, o)?.0,
                    norm: vec1(s, &n("self_attn.norm.weight"), nh * hd)?,
                    ratio: decay_slopes(nh, i, cfg.layers)
                        .into_iter()
                        .map(|s| (-s).exp())
                        .collect(),
                }
            };
            let base = n("block_sparse_moe.experts");
            for e in 0..cfg.experts {
                for w in ["w1", "w2", "w3"] {
                    if !s.has(&format!("{base}.{e}.{w}.weight")) {
                        return Err(MiniMax1Error::Load(format!(
                            "{base}.{e}.{w}.weight is missing"
                        )));
                    }
                }
            }
            let bank = Bank {
                src: src.clone(),
                base,
                hidden: h,
                ff: cfg.ff,
                o,
            };
            // check the shape of the first expert now rather than at the first token
            bank.get(0)?;
            layers.push(Layer {
                in_norm: vec1(s, &n("input_layernorm.weight"), h)?,
                mixer,
                post_norm: vec1(s, &n("post_attention_layernorm.weight"), h)?,
                router: vec1(s, &n("block_sparse_moe.gate.weight"), cfg.experts * h)?,
                bank,
                cache: LruCache::default(),
            });
        }
        let rope = rope_inv_freq(cfg.theta, cfg.rot.max(2), RopeScaling::None);
        Ok(MiniMax1Model {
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

    pub fn config(&self) -> &MiniMax1Config {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn context(&self) -> usize {
        self.cfg.context
    }
    pub fn new_state(&self) -> MiniMax1State {
        let (nh, hd) = (self.cfg.heads, self.cfg.head_dim);
        let caches = self
            .layers
            .iter()
            .map(|l| Cache {
                kv: match l.mixer {
                    Mixer::Linear { .. } => vec![0.0; nh * hd * hd],
                    Mixer::Full { .. } => vec![],
                },
                ..Cache::default()
            })
            .collect();
        MiniMax1State { caches, pos: 0 }
    }
    /// Per-head `exp(-slope)` of a lightning layer, `None` for a softmax layer.
    pub fn decay_ratio(&self, layer: usize) -> Option<&[f32]> {
        match &self.layers.get(layer)?.mixer {
            Mixer::Linear { ratio, .. } => Some(ratio),
            Mixer::Full { .. } => None,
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
            match &l.mixer {
                Mixer::Linear { qkv, gate, out, .. } => items.extend([
                    Item::new(qkv, h, false),
                    Item::new(gate, h, false),
                    Item::new(out, qd, false),
                ]),
                Mixer::Full { wq, wk, wv, wo } => items.extend([
                    Item::new(wq, h, false),
                    Item::new(wk, h, false),
                    Item::new(wv, h, false),
                    Item::new(wo, qd, false),
                ]),
            }
        }
        let (acc, mut rep) = Accel::build(be, &items);
        self.accel = acc;
        if let (Some(a), Some(l0)) = (&self.accel, self.layers.first())
            && let Ok(ex) = l0.bank.get(0)
        {
            let (h, ff) = (self.cfg.hidden, self.cfg.ff);
            let bytes = [(&ex.w1, h), (&ex.w3, h), (&ex.w2, ff)]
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
        for (e, w) in route(&logits, &[], c.used, false, c.norm_topk, 1.0) {
            let ex = l
                .cache
                .get_or_load(e, || {
                    let mut ex = l.bank.get(e)?;
                    if let Some(a) = self.accel.as_ref().filter(|_| l.cache.cap() > 0) {
                        ex.dev = [
                            a.upload(&ex.w1, h),
                            a.upload(&ex.w3, h),
                            a.upload(&ex.w2, ff),
                        ];
                    }
                    Ok::<_, MiniMax1Error>(ex)
                })
                .map_err(|e| ModelError::Experts(e.to_string()))?;
            let ac = self.accel.as_ref();
            let (mut g, mut u, mut d) = (vec![0.0; ff], vec![0.0; ff], vec![0.0; h]);
            mv_res(ac, &ex.w1, ex.dev[0].as_ref(), h, x, &mut g)?;
            mv_res(ac, &ex.w3, ex.dev[1].as_ref(), h, x, &mut u)?;
            for i in 0..ff {
                g[i] = g[i] * sigmoid(g[i]) * u[i];
            }
            mv_res(ac, &ex.w2, ex.dev[2].as_ref(), ff, &g, &mut d)?;
            out.iter_mut().zip(&d).for_each(|(o, d)| *o += w * d);
        }
        Ok(out)
    }

    /// The mixer of layer `l` on the normalised input `a`, at position `pos`.
    fn mix(
        &self,
        l: &Layer,
        cache: &mut Cache,
        a: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.hidden, c.heads, c.kv_heads, c.head_dim);
        let mut proj = vec![0.0; h];
        match &l.mixer {
            Mixer::Linear {
                qkv,
                gate,
                out,
                norm,
                ratio,
            } => {
                let mut f = vec![0.0; 3 * nh * hd];
                self.mv(qkv, h, a, &mut f)?;
                f.iter_mut().for_each(|v| *v *= sigmoid(*v));
                // the fused projection is laid out head by head: [q | k | v] of head 0, then head 1, ...
                let (mut q, mut k, mut v) =
                    (vec![0.0; nh * hd], vec![0.0; nh * hd], vec![0.0; nh * hd]);
                for hh in 0..nh {
                    let src = &f[hh * 3 * hd..(hh + 1) * 3 * hd];
                    q[hh * hd..(hh + 1) * hd].copy_from_slice(&src[..hd]);
                    k[hh * hd..(hh + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
                    v[hh * hd..(hh + 1) * hd].copy_from_slice(&src[2 * hd..]);
                }
                let mut o = vec![0.0; nh * hd];
                lightning_step(&mut cache.kv, &q, &k, &v, ratio, hd, &mut o);
                let mut o = rms(&o, norm, c.eps);
                let mut g = vec![0.0; nh * hd];
                self.mv(gate, h, a, &mut g)?;
                o.iter_mut().zip(&g).for_each(|(o, g)| *o *= sigmoid(*g));
                self.mv(out, nh * hd, &o, &mut proj)?;
            }
            Mixer::Full { wq, wk, wv, wo } => {
                let (mut q, mut k, mut v) =
                    (vec![0.0; nh * hd], vec![0.0; nkv * hd], vec![0.0; nkv * hd]);
                self.mv(wq, h, a, &mut q)?;
                self.mv(wk, h, a, &mut k)?;
                self.mv(wv, h, a, &mut v)?;
                if c.rot > 0 {
                    for hh in 0..nh {
                        rope_partial(&mut q[hh * hd..(hh + 1) * hd], c.rot, pos, &self.rope);
                    }
                    for hh in 0..nkv {
                        rope_partial(&mut k[hh * hd..(hh + 1) * hd], c.rot, pos, &self.rope);
                    }
                }
                cache.k.extend_from_slice(&k);
                cache.v.extend_from_slice(&v);
                let stored = cache.k.len() / (nkv * hd);
                let group = nh / nkv;
                let scale = 1.0 / (hd as f32).sqrt();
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
                self.mv(wo, nh * hd, &att, &mut proj)?;
            }
        }
        Ok(proj)
    }

    fn step(
        &self,
        st: &mut MiniMax1State,
        token: usize,
        want: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, eps, pos) = (c.hidden, c.eps, st.pos);
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= c.context {
            return Err(ModelError::ContextFull(c.context));
        }
        let mut x = vec![0.0; h];
        let mut tmp = vec![];
        self.embed.row_into(token, h, &mut x, &mut tmp)?;
        // x = alpha * residual + beta * branch
        let join = |res: &[f32], br: &[f32], (a, b): (f32, f32)| -> Vec<f32> {
            res.iter().zip(br).map(|(r, y)| r * a + y * b).collect()
        };
        for (li, l) in self.layers.iter().enumerate() {
            let a = rms(&x, &l.in_norm, eps);
            let res = if c.postnorm { &a } else { &x };
            let proj = self.mix(l, &mut st.caches[li], &a, pos)?;
            let ab = if c.full[li] { c.full_ab } else { c.linear_ab };
            x = join(res, &proj, ab);
            let f = rms(&x, &l.post_norm, eps);
            let res = if c.postnorm { &f } else { &x };
            let m = self.experts(l, &f)?;
            x = join(res, &m, c.mlp_ab);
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
        st: &mut MiniMax1State,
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
    use crate::loader::SafeTensors;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const FF: usize = 16;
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

    #[derive(Clone)]
    struct Opt {
        layers: usize,
        /// `attn_type_list`; `None` leaves it out of the config
        kinds: Option<Vec<u8>>,
        /// full, linear, mlp: alpha and beta
        ab: [(f32, f32); 3],
        postnorm: bool,
        extra: &'static str,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                layers: 4,
                kinds: Some(vec![0, 1, 0, 0]),
                ab: [(2.0, 1.0), (3.0, 0.8), (2.5, 1.0)],
                postnorm: false,
                extra: "",
            }
        }
    }
    type Tensor = (String, Vec<usize>, Vec<f32>);

    fn tensors(o: &Opt) -> Vec<Tensor> {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut t: Vec<Tensor> = vec![];
        let kinds = o.kinds.clone().unwrap_or_else(|| {
            default_kinds(o.layers)
                .iter()
                .map(|b| u8::from(*b))
                .collect()
        });
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((n.into(), s.to_vec(), d));
        };
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("model.embed_tokens.weight", &[V, H], r.mat(V * H, 0.6));
        f("model.norm.weight", &[H], norm(&mut r, H));
        f("lm_head.weight", &[V, H], r.mat(V * H, 0.6));
        for (i, kind) in kinds.iter().enumerate().take(o.layers) {
            let n = |p: &str| format!("model.layers.{i}.{p}");
            f(&n("input_layernorm.weight"), &[H], norm(&mut r, H));
            f(&n("post_attention_layernorm.weight"), &[H], norm(&mut r, H));
            if *kind == 1 {
                f(
                    &n("self_attn.q_proj.weight"),
                    &[NH * HD, H],
                    r.mat(NH * HD * H, 0.6),
                );
                f(
                    &n("self_attn.k_proj.weight"),
                    &[NKV * HD, H],
                    r.mat(NKV * HD * H, 0.6),
                );
                f(
                    &n("self_attn.v_proj.weight"),
                    &[NKV * HD, H],
                    r.mat(NKV * HD * H, 0.6),
                );
                f(
                    &n("self_attn.o_proj.weight"),
                    &[H, NH * HD],
                    r.mat(H * NH * HD, 0.6),
                );
            } else {
                f(
                    &n("self_attn.qkv_proj.weight"),
                    &[3 * NH * HD, H],
                    r.mat(3 * NH * HD * H, 0.6),
                );
                f(
                    &n("self_attn.output_gate.weight"),
                    &[NH * HD, H],
                    r.mat(NH * HD * H, 0.6),
                );
                f(
                    &n("self_attn.out_proj.weight"),
                    &[H, NH * HD],
                    r.mat(H * NH * HD, 0.6),
                );
                f(
                    &n("self_attn.norm.weight"),
                    &[NH * HD],
                    norm(&mut r, NH * HD),
                );
            }
            f(
                &n("block_sparse_moe.gate.weight"),
                &[E, H],
                r.mat(E * H, 2.0),
            );
            for e in 0..E {
                let m =
                    |p: &str| format!("model.layers.{i}.block_sparse_moe.experts.{e}.{p}.weight");
                f(&m("w1"), &[FF, H], r.mat(FF * H, 0.6));
                f(&m("w3"), &[FF, H], r.mat(FF * H, 0.6));
                f(&m("w2"), &[H, FF], r.mat(H * FF, 0.6));
            }
        }
        t
    }
    fn config(o: &Opt) -> String {
        let kinds = o
            .kinds
            .as_ref()
            .map(|k| format!(r#""attn_type_list":{k:?},"#))
            .unwrap_or_default();
        let [(fa, fb), (la, lb), (ma, mb)] = o.ab;
        format!(
            r#"{{"model_type":"minimax_text_01","hidden_size":{H},"num_attention_heads":{NH},"num_key_value_heads":{NKV},"head_dim":{HD},"rotary_dim":4,"rope_theta":10000.0,"num_hidden_layers":{},"num_local_experts":{E},"num_experts_per_tok":2,"intermediate_size":{FF},"vocab_size":{V},"max_position_embeddings":64,"hidden_act":"silu","rms_norm_eps":1e-5,{kinds}"layernorm_full_attention_alpha":{fa},"layernorm_full_attention_beta":{fb},"layernorm_linear_attention_alpha":{la},"layernorm_linear_attention_beta":{lb},"layernorm_mlp_alpha":{ma},"layernorm_mlp_beta":{mb},"postnorm":{},"shared_intermediate_size":0{}}}"#,
            o.layers, o.postnorm, o.extra
        )
    }
    fn write_dir(o: &Opt, edit: &dyn Fn(&mut Vec<Tensor>)) -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "minimax1-{}-{}",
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
    fn try_open(o: &Opt, edit: &dyn Fn(&mut Vec<Tensor>)) -> Result<MiniMax1Model, MiniMax1Error> {
        let d = write_dir(o, edit);
        let cfg = MiniMax1Config::from_hf_config(
            &std::fs::read_to_string(d.join("config.json")).unwrap(),
        )?;
        let src: Arc<dyn WeightFile> = Arc::new(SafeTensors::open(&d).unwrap());
        MiniMax1Model::load(
            cfg,
            &src,
            LoadOptions {
                mmap: true,
                ..LoadOptions::default()
            },
        )
    }
    fn open(o: &Opt) -> MiniMax1Model {
        try_open(o, &|_| {}).unwrap()
    }
    fn run(m: &MiniMax1Model, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn spread(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        let m = open(&Opt::new());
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
        // three lightning layers keep a fixed state, one softmax layer keeps every token
        assert_eq!(
            st.bytes(),
            (3 * NH * HD * HD + TOKS.len() * NKV * HD * 2) * 4
        );
        // a split batch gives the same answer as one batch
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS[..4]).unwrap();
        assert_eq!(a, m.forward_batch(&mut st, &TOKS[4..]).unwrap());
    }

    /// Straight-line O(n^2) form: `o_t = sum_{s<=t} exp(-slope (t-s)) (q_t . k_s) v_s`.
    fn naive(q: &[f32], k: &[f32], v: &[f32], slopes: &[f32], n: usize, d: usize) -> Vec<f32> {
        let nh = slopes.len();
        let at = |a: &[f32], t: usize, h: usize| a[(t * nh + h) * d..(t * nh + h + 1) * d].to_vec();
        let mut out = vec![0.0; n * nh * d];
        for t in 0..n {
            for h in 0..nh {
                for s in 0..=t {
                    let dot: f32 = at(q, t, h)
                        .iter()
                        .zip(at(k, s, h))
                        .map(|(a, b)| a * b)
                        .sum();
                    let w = (-(slopes[h] as f64) * (t - s) as f64).exp() as f32 * dot;
                    for (j, vj) in at(v, s, h).iter().enumerate() {
                        out[(t * nh + h) * d + j] += w * vj;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn lightning_recurrence_equals_the_masked_decay_form() {
        let (n, nh, d) = (12, 3, 5);
        let mut r = Rng(77);
        let (q, k, v) = (
            r.mat(n * nh * d, 2.0),
            r.mat(n * nh * d, 2.0),
            r.mat(n * nh * d, 2.0),
        );
        let slopes = decay_slopes(nh, 3, 10);
        let want = naive(&q, &k, &v, &slopes, n, d);
        let ratio: Vec<f32> = slopes.iter().map(|s| (-s).exp()).collect();
        let mut kv = vec![0.0; nh * d * d];
        let mut got = vec![];
        for t in 0..n {
            let r = t * nh * d..(t + 1) * nh * d;
            let mut o = vec![0.0; nh * d];
            lightning_step(
                &mut kv,
                &q[r.clone()],
                &k[r.clone()],
                &v[r],
                &ratio,
                d,
                &mut o,
            );
            got.extend(o);
        }
        assert!(spread(&got, &want) < 1e-4, "{}", spread(&got, &want));
        // decay matters: with no decay the answer is another one
        let mut kv = vec![0.0; nh * d * d];
        let mut flat = vec![];
        for t in 0..n {
            let r = t * nh * d..(t + 1) * nh * d;
            let mut o = vec![0.0; nh * d];
            lightning_step(
                &mut kv,
                &q[r.clone()],
                &k[r.clone()],
                &v[r],
                &[1.0; 3],
                d,
                &mut o,
            );
            flat.extend(o);
        }
        assert!(spread(&flat, &want) > 1e-2);
        // the first token sees only itself, undecayed
        let dot: f32 = (0..d).map(|i| q[i] * k[i]).sum();
        assert!((got[0] - dot * v[0]).abs() < 1e-5);
    }

    #[test]
    fn decay_differs_per_head_and_per_layer() {
        let s0 = decay_slopes(4, 0, 4);
        // geometric over heads: 2^(-8/4 (h+1)) = 1/4, 1/16, ..., times 1 + 1e-5 in layer 0
        for (h, s) in s0.iter().enumerate() {
            let want = 0.25f64.powi(h as i32 + 1) * (1.0 + 1e-5);
            assert!((*s as f64 - want).abs() < 1e-7, "{h}: {s}");
        }
        assert!(s0.windows(2).all(|w| w[0] > w[1]));
        let (s1, s3) = (decay_slopes(4, 1, 4), decay_slopes(4, 3, 4));
        assert!(s0.iter().zip(&s1).all(|(a, b)| a > b));
        assert!(s1.iter().zip(&s3).all(|(a, b)| a > b));
        assert!(s3[0] < 1e-3, "the last layer barely decays");
        // in the model: two lightning layers have different ratios, softmax layers have none
        let m = open(&Opt::new());
        let (r0, r2) = (m.decay_ratio(0).unwrap(), m.decay_ratio(2).unwrap());
        assert!(r0 != r2 && r0.windows(2).all(|w| w[0] < w[1]));
        assert!(m.decay_ratio(1).is_none() && m.decay_ratio(9).is_none());
        assert!((r0[0] - (-s0[0]).exp()).abs() < 1e-7);
    }

    #[test]
    fn softmax_layers_sit_where_the_config_says() {
        let m = open(&Opt::new());
        assert_eq!(m.config().full, [false, true, false, false]);
        let mut st = m.new_state();
        m.forward_batch(&mut st, &TOKS[..5]).unwrap();
        for (i, want) in [false, true, false, false].into_iter().enumerate() {
            let c = &st.caches[i];
            assert_eq!(!c.k.is_empty(), want, "layer {i}");
            assert_eq!(c.k.len(), if want { 5 * NKV * HD } else { 0 });
            assert_eq!(c.kv.len(), if want { 0 } else { NH * HD * HD });
            assert!(want || c.kv.iter().any(|v| *v != 0.0));
        }
        // moving the softmax layer moves the answer
        let other = open(&Opt {
            kinds: Some(vec![0, 0, 1, 0]),
            ..Opt::new()
        });
        assert!(spread(&run(&m, &TOKS), &run(&other, &TOKS)) > 1e-4);
        // no list: every 8th layer is softmax
        assert_eq!(default_kinds(16).iter().filter(|b| **b).count(), 2);
        assert!(default_kinds(16)[7] && default_kinds(16)[15] && !default_kinds(16)[0]);
        let d = open(&Opt {
            layers: 8,
            kinds: None,
            ..Opt::new()
        });
        assert_eq!(d.config().full.iter().position(|b| *b), Some(7));
        assert!(run(&d, &TOKS).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn residual_factors_come_from_the_config() {
        let a = run(&open(&Opt::new()), &TOKS);
        // alpha = beta = 0 everywhere: the stream is zero, so are the logits
        let zero = open(&Opt {
            ab: [(0.0, 0.0); 3],
            ..Opt::new()
        });
        assert!(run(&zero, &TOKS).iter().all(|v| *v == 0.0));
        for i in 0..3 {
            let mut ab = Opt::new().ab;
            ab[i].0 += 0.7;
            let b = run(&open(&Opt { ab, ..Opt::new() }), &TOKS);
            assert!(spread(&a, &b) > 1e-4, "alpha {i}");
            let mut ab = Opt::new().ab;
            ab[i].1 += 0.7;
            let b = run(&open(&Opt { ab, ..Opt::new() }), &TOKS);
            assert!(spread(&a, &b) > 1e-4, "beta {i}");
        }
        let post = run(
            &open(&Opt {
                postnorm: true,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(post.iter().all(|v| v.is_finite()) && spread(&a, &post) > 1e-4);
        // only the kind of sublayer present is affected: no softmax layer, no `full` factors needed
        let none = Opt {
            kinds: Some(vec![0; 4]),
            ..Opt::new()
        };
        let mut ab = none.ab;
        ab[0] = (9.0, 9.0);
        let (x, y) = (
            run(&open(&none), &TOKS),
            run(&open(&Opt { ab, ..none.clone() }), &TOKS),
        );
        assert_eq!(x, y);
    }

    #[test]
    fn routing_is_softmax_top_k() {
        let r = route(&[2.0, 1.0, 0.0, -1.0], &[], 2, false, true, 1.0);
        assert_eq!(r.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
        assert!((r.iter().map(|p| p.1).sum::<f32>() - 1.0).abs() < 1e-6);
        let raw = route(&[2.0, 1.0, 0.0, -1.0], &[], 2, false, false, 1.0);
        assert!(raw.iter().map(|p| p.1).sum::<f32>() < 0.99);
        // the renormalisation switch reaches the model
        let a = run(&open(&Opt::new()), &TOKS);
        let b = run(
            &open(&Opt {
                extra: r#","norm_topk_prob":false"#,
                ..Opt::new()
            }),
            &TOKS,
        );
        assert!(spread(&a, &b) > 1e-4);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        let mut m = open(&Opt::new());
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
        let mut m = open(&Opt::new());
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
        assert!(be.calls.load(Ordering::Relaxed) - before > TOKS.len() * 4 * 4);
        m.attach_backend(Odd::new(usize::MAX, 1.5, None));
        assert_eq!(m.resident_experts(), (0, 0));
        assert_eq!(run(&m, &TOKS), cpu);
        for ok in [3, 20, 60, 150] {
            m.attach_backend(Odd::new(ok, 1.0, None));
            assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
            assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
            assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
        }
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
        let m = open(&Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
        let long: Vec<usize> = (0..70).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_err());
        assert_eq!(m.context(), 64);
        assert!(handles("minimax_text_01") && handles("MiniMax-M1") && handles("minimax_m1"));
        assert!(!handles("minimax") && !handles("minimax_m2") && !handles("opt"));
    }

    #[test]
    fn bad_config_and_bad_files_are_errors() {
        let cfg = |o: &Opt| MiniMax1Config::from_hf_config(&config(o));
        assert!(cfg(&Opt::new()).is_ok());
        assert!(
            cfg(&Opt {
                kinds: Some(vec![0, 1, 0]),
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                kinds: Some(vec![0, 2, 0, 0]),
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","num_experts_per_tok":9"#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","shared_intermediate_size":64"#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","hidden_act":"gelu""#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","model_type":"llama""#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","num_key_value_heads":3"#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(
            cfg(&Opt {
                extra: r#","rotary_dim":3"#,
                ..Opt::new()
            })
            .is_err()
        );
        assert!(MiniMax1Config::from_hf_config("[]").is_err());
        assert!(MiniMax1Config::from_hf_config("{").is_err());
        let c = cfg(&Opt::new()).unwrap();
        assert_eq!((c.layers, c.experts, c.used, c.rot), (4, E, 2, 4));
        assert_eq!(c.full_ab, (2.0, 1.0));
        assert_eq!(c.linear_ab, (3.0, 0.8));
        // missing and mis-shaped tensors
        let o = Opt::new();
        let e = try_open(&o, &|t| t.retain(|x| !x.0.ends_with("experts.3.w2.weight")));
        assert!(e.err().unwrap().to_string().contains("experts.3.w2"));
        assert!(try_open(&o, &|t| t.retain(|x| !x.0.contains("output_gate"))).is_err());
        assert!(try_open(&o, &|t| t.retain(|x| x.0 != "model.norm.weight")).is_err());
        assert!(try_open(&o, &|t| t.retain(|x| x.0 != "model.embed_tokens.weight")).is_err());
        assert!(
            try_open(&o, &|t| t.retain(
                |x| !x.0.ends_with("gate.weight") || x.0.contains("output")
            ))
            .is_err()
        );
        let e = try_open(&o, &|t| {
            for x in t
                .iter_mut()
                .filter(|x| x.0.ends_with("layers.0.self_attn.norm.weight"))
            {
                x.1 = vec![NH * HD - 1];
                x.2.pop();
            }
        });
        assert!(e.is_err());
        let e = try_open(&o, &|t| {
            for x in t
                .iter_mut()
                .filter(|x| x.0.ends_with("experts.0.w2.weight"))
            {
                x.1 = vec![H + 1, FF];
                x.2.extend(vec![0.0; FF]);
            }
        });
        assert!(e.is_err());
    }
}
