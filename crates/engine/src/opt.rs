//! OPT (Meta; 125M to 66B), run from a Hugging Face safetensors folder with its `config.json`
//! (OPT has no GGUF conversion).
//!
//! A decoder with learned absolute positions stored with an offset of 2 (position `p` reads row
//! `p + 2` of the table), LayerNorm with bias, separate biased q/k/v/out projections, a plain ReLU
//! MLP (`fc1`, `fc2`) and a tied output head. `do_layer_norm_before` chooses pre-norm (every
//! model but OPT-350m) or post-norm (350m: `x = LN(x + sublayer(x))`, no final norm); models whose
//! `word_embed_proj_dim` differs from the hidden size (350m) project in after the embedding and out
//! before the head. Own model, own cache, reached through `family::load_any`.
//!
//! Written from the published architecture. Checked on small synthetic models and against a
//! straight-line reference of one layer; **not** compared with a real OPT checkpoint.
use crate::accel::{Accel, AttachReport, Item, key_of};
use crate::backend::Backend;
use crate::loader::{LoadOptions, TensorSource, load_weight};
use crate::model::{ModelError, Weight};
use std::sync::Arc;

#[derive(Debug)]
pub enum OptError {
    Config(String),
    Load(String),
}
impl std::fmt::Display for OptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OptError::Config(s) | OptError::Load(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for OptError {}
fn load_err(e: impl std::fmt::Display) -> OptError {
    OptError::Load(e.to_string())
}

/// Hugging Face `model_type` this module runs.
pub fn handles(model_type: &str) -> bool {
    model_type.eq_ignore_ascii_case("opt")
}

/// Learned positions are stored from row 2: rows 0 and 1 are never read.
pub const POS_OFFSET: usize = 2;

#[derive(Clone, Debug, PartialEq)]
pub struct OptConfig {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub ffn: usize,
    /// size of the token embeddings (`word_embed_proj_dim`; differs from `hidden` in OPT-350m)
    pub embed_dim: usize,
    pub context: usize,
    /// pre-norm (`true`) or post-norm (`false`, OPT-350m)
    pub pre_norm: bool,
    pub eps: f32,
    pub bias: bool,
    pub affine: bool,
}

impl OptConfig {
    pub fn from_hf_config(json: &str) -> Result<OptConfig, OptError> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| OptError::Config(e.to_string()))?;
        let root = v.get("text_config").unwrap_or(&v);
        let num = |k: &str| root.get(k).and_then(|x| x.as_u64());
        let need = |k: &str| {
            num(k)
                .filter(|n| *n > 0 && *n < 1 << 24)
                .map(|n| n as usize)
                .ok_or_else(|| OptError::Config(format!("config.json has no usable `{k}`")))
        };
        let flag = |k: &str, d: bool| root.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        if let Some(mt) = root.get("model_type").and_then(|x| x.as_str())
            && !handles(mt)
        {
            return Err(OptError::Config(format!("model_type `{mt}` is not OPT")));
        }
        let act = root
            .get("activation_function")
            .and_then(|x| x.as_str())
            .unwrap_or("relu");
        if act != "relu" {
            return Err(OptError::Config(format!(
                "OPT activation `{act}` is not supported (only relu)"
            )));
        }
        let hidden = need("hidden_size")?;
        let heads = need("num_attention_heads")?;
        let layers = root
            .get("num_hidden_layers")
            .and_then(|x| x.as_u64())
            .filter(|n| *n <= 512)
            .ok_or_else(|| {
                OptError::Config("config.json has no usable `num_hidden_layers`".into())
            })? as usize;
        if !hidden.is_multiple_of(heads) {
            return Err(OptError::Config(format!(
                "hidden size {hidden} is not a multiple of {heads} heads"
            )));
        }
        Ok(OptConfig {
            layers,
            hidden,
            heads,
            ffn: need("ffn_dim").or_else(|_| need("intermediate_size"))?,
            embed_dim: need("word_embed_proj_dim").unwrap_or(hidden),
            context: num("max_position_embeddings").unwrap_or(2048) as usize,
            pre_norm: flag("do_layer_norm_before", true),
            eps: 1e-5,
            bias: flag("enable_bias", true),
            affine: flag("layer_norm_elementwise_affine", true),
        })
    }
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

struct Layer {
    attn_norm: Norm,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    ffn_norm: Norm,
    fc1: Weight,
    fc2: Weight,
    b1: Vec<f32>,
    b2: Vec<f32>,
}

pub struct OptModel {
    cfg: OptConfig,
    embed: Weight,
    head: Option<Weight>,
    pos: Vec<f32>,
    proj_in: Option<Weight>,
    proj_out: Option<Weight>,
    final_norm: Option<Norm>,
    layers: Vec<Layer>,
    vocab: usize,
    context: usize,
    accel: Option<Accel>,
}

#[derive(Default, Clone)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}
pub struct OptState {
    caches: Vec<Cache>,
    pub pos: usize,
}
impl OptState {
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|c| (c.k.len() + c.v.len()) * 4)
            .sum()
    }
}

fn mat(
    src: &dyn TensorSource,
    name: &str,
    rows: Option<usize>,
    cols: usize,
    o: LoadOptions,
) -> Result<(Weight, usize), OptError> {
    let w = load_weight(src, name, o).map_err(load_err)?;
    let len = w.len();
    if cols == 0 || !len.is_multiple_of(cols) {
        return Err(OptError::Load(format!(
            "{name}: {len} values do not fill rows of {cols}"
        )));
    }
    let r = len / cols;
    if let Some(want) = rows
        && want != r
    {
        return Err(OptError::Load(format!("{name}: {r} rows, expected {want}")));
    }
    Ok((w, r))
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

impl OptModel {
    /// Load from `src` (a [`crate::loader::SafeTensors`]); tensor names may start with
    /// `model.decoder.`, `decoder.` or nothing.
    pub fn load(
        cfg: OptConfig,
        src: &dyn TensorSource,
        o: LoadOptions,
    ) -> Result<OptModel, OptError> {
        let pfx = ["model.decoder.", "decoder.", ""]
            .into_iter()
            .find(|p| src.has(&format!("{p}embed_tokens.weight")))
            .ok_or_else(|| OptError::Load("embed_tokens.weight is missing".into()))?;
        let nm = |s: &str| format!("{pfx}{s}");
        let (h, ed, ffn) = (cfg.hidden, cfg.embed_dim, cfg.ffn);
        let vec =
            |name: String, n: usize, default: f32, needed: bool| -> Result<Vec<f32>, OptError> {
                if !src.has(&name) {
                    return if needed {
                        Err(OptError::Load(format!("{name} is missing")))
                    } else {
                        Ok(vec![default; n])
                    };
                }
                let v = src.read(&name).map_err(load_err)?;
                if v.len() != n {
                    return Err(OptError::Load(format!(
                        "{name}: {} values, expected {n}",
                        v.len()
                    )));
                }
                Ok(v)
            };
        let bias = |name: String, n: usize| vec(name, n, 0.0, cfg.bias);
        let norm = |base: String, n: usize| -> Result<Norm, OptError> {
            Ok(Norm {
                w: vec(format!("{base}.weight"), n, 1.0, cfg.affine)?,
                b: vec(format!("{base}.bias"), n, 0.0, cfg.affine)?,
            })
        };
        let (embed, vocab) = mat(src, &nm("embed_tokens.weight"), None, ed, o)?;
        let head = if src.has("lm_head.weight") {
            Some(mat(src, "lm_head.weight", Some(vocab), ed, o)?.0)
        } else {
            None
        };
        let pos = src.read(&nm("embed_positions.weight")).map_err(load_err)?;
        if !pos.len().is_multiple_of(h) || pos.len() / h <= POS_OFFSET {
            return Err(OptError::Load(
                "embed_positions.weight does not fit the hidden size".into(),
            ));
        }
        let context = cfg.context.min(pos.len() / h - POS_OFFSET);
        let (proj_in, proj_out) = if ed != h {
            (
                Some(mat(src, &nm("project_in.weight"), Some(h), ed, o)?.0),
                Some(mat(src, &nm("project_out.weight"), Some(ed), h, o)?.0),
            )
        } else {
            (None, None)
        };
        let final_norm = if cfg.pre_norm && src.has(&nm("final_layer_norm.weight")) {
            Some(norm(nm("final_layer_norm"), h)?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |p: &str| nm(&format!("layers.{i}.{p}"));
            layers.push(Layer {
                attn_norm: norm(n("self_attn_layer_norm"), h)?,
                wq: mat(src, &n("self_attn.q_proj.weight"), Some(h), h, o)?.0,
                wk: mat(src, &n("self_attn.k_proj.weight"), Some(h), h, o)?.0,
                wv: mat(src, &n("self_attn.v_proj.weight"), Some(h), h, o)?.0,
                wo: mat(src, &n("self_attn.out_proj.weight"), Some(h), h, o)?.0,
                bq: bias(n("self_attn.q_proj.bias"), h)?,
                bk: bias(n("self_attn.k_proj.bias"), h)?,
                bv: bias(n("self_attn.v_proj.bias"), h)?,
                bo: bias(n("self_attn.out_proj.bias"), h)?,
                ffn_norm: norm(n("final_layer_norm"), h)?,
                fc1: mat(src, &n("fc1.weight"), Some(ffn), h, o)?.0,
                fc2: mat(src, &n("fc2.weight"), Some(h), ffn, o)?.0,
                b1: bias(n("fc1.bias"), ffn)?,
                b2: bias(n("fc2.bias"), h)?,
            });
        }
        Ok(OptModel {
            cfg,
            embed,
            head,
            pos,
            proj_in,
            proj_out,
            final_norm,
            layers,
            vocab,
            context,
            accel: None,
        })
    }

    pub fn config(&self) -> &OptConfig {
        &self.cfg
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// Positions the model can run (the smaller of `max_position_embeddings` and the table).
    pub fn context(&self) -> usize {
        self.context
    }
    pub fn new_state(&self) -> OptState {
        OptState {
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

    /// Put the big matrices on `be` (see [`Accel::build`]); never fails, the CPU stays the fall-back.
    pub fn attach_backend(&mut self, be: Arc<dyn Backend>) -> AttachReport {
        self.accel = None;
        let (h, ed, ffn) = (self.cfg.hidden, self.cfg.embed_dim, self.cfg.ffn);
        let head = self.head.as_ref().unwrap_or(&self.embed);
        let mut items = vec![Item::new(head, ed, true)];
        if let Some(w) = &self.proj_in {
            items.push(Item::new(w, ed, false));
        }
        if let Some(w) = &self.proj_out {
            items.push(Item::new(w, h, false));
        }
        for l in &self.layers {
            items.extend([
                Item::new(&l.wq, h, false),
                Item::new(&l.wk, h, false),
                Item::new(&l.wv, h, false),
                Item::new(&l.wo, h, false),
                Item::new(&l.fc1, h, false),
                Item::new(&l.fc2, ffn, false),
            ]);
        }
        let (acc, rep) = Accel::build(be, &items);
        self.accel = acc;
        rep
    }

    fn step(&self, st: &mut OptState, token: usize, want: bool) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        let (h, nh, ed, eps, pos) = (c.hidden, c.heads, c.embed_dim, c.eps, st.pos);
        let hd = h / nh;
        if token >= self.vocab {
            return Err(ModelError::Token(token));
        }
        if pos >= self.context {
            return Err(ModelError::ContextFull(self.context));
        }
        let mut x = vec![0.0; ed];
        let mut tmp = vec![];
        self.embed.row_into(token, ed, &mut x, &mut tmp)?;
        if let Some(pi) = &self.proj_in {
            let mut y = vec![0.0; h];
            self.mv(pi, ed, &x, &mut y)?;
            x = y;
        }
        let row = (pos + POS_OFFSET) * h;
        add(&mut x, &self.pos[row..row + h]);
        let scale = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            // attention
            let a = if c.pre_norm {
                l.attn_norm.apply(&x, eps)
            } else {
                x.clone()
            };
            let (mut q, mut k, mut v) = (vec![0.0; h], vec![0.0; h], vec![0.0; h]);
            self.mv(&l.wq, h, &a, &mut q)?;
            self.mv(&l.wk, h, &a, &mut k)?;
            self.mv(&l.wv, h, &a, &mut v)?;
            add(&mut q, &l.bq);
            add(&mut k, &l.bk);
            add(&mut v, &l.bv);
            q.iter_mut().for_each(|t| *t *= scale);
            let cache = &mut st.caches[li];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let stored = cache.k.len() / h;
            let mut att = vec![0.0f32; h];
            let mut sc = vec![0.0f32; stored];
            for head in 0..nh {
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, s) in sc.iter_mut().enumerate() {
                    let kk = &cache.k[t * h + head * hd..t * h + (head + 1) * hd];
                    *s = qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>();
                }
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - m).exp();
                    z += *s;
                }
                let o = &mut att[head * hd..(head + 1) * hd];
                for (t, s) in sc.iter().enumerate() {
                    let vv = &cache.v[t * h + head * hd..t * h + (head + 1) * hd];
                    let w = s / z;
                    o.iter_mut().zip(vv).for_each(|(o, v)| *o += w * v);
                }
            }
            let mut proj = vec![0.0; h];
            self.mv(&l.wo, h, &att, &mut proj)?;
            add(&mut proj, &l.bo);
            add(&mut x, &proj);
            if !c.pre_norm {
                x = l.attn_norm.apply(&x, eps);
            }
            // feed-forward
            let f = if c.pre_norm {
                l.ffn_norm.apply(&x, eps)
            } else {
                x.clone()
            };
            let mut u = vec![0.0; c.ffn];
            self.mv(&l.fc1, h, &f, &mut u)?;
            u.iter_mut()
                .zip(&l.b1)
                .for_each(|(a, b)| *a = (*a + b).max(0.0));
            let mut d = vec![0.0; h];
            self.mv(&l.fc2, c.ffn, &u, &mut d)?;
            add(&mut d, &l.b2);
            add(&mut x, &d);
            if !c.pre_norm {
                x = l.ffn_norm.apply(&x, eps);
            }
        }
        st.pos += 1;
        if !want {
            return Ok(vec![]);
        }
        if let Some(n) = &self.final_norm {
            x = n.apply(&x, eps);
        }
        if let Some(po) = &self.proj_out {
            let mut y = vec![0.0; ed];
            self.mv(po, h, &x, &mut y)?;
            x = y;
        }
        let mut logits = vec![0.0; self.vocab];
        self.mv(
            self.head.as_ref().unwrap_or(&self.embed),
            ed,
            &x,
            &mut logits,
        )?;
        Ok(logits)
    }

    /// Feed `tokens`, return the logits of the last one. After an `Err` the state must be discarded.
    pub fn forward_batch(
        &self,
        st: &mut OptState,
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
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};

    const H: usize = 32;
    const NH: usize = 4;
    const FFN: usize = 48;
    const V: usize = 30;
    const CTX: usize = 40;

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
        /// word_embed_proj_dim
        ed: usize,
        layers: usize,
        lm_head: bool,
    }
    impl Opt {
        fn new() -> Opt {
            Opt {
                pre: true,
                ed: H,
                layers: 3,
                lm_head: false,
            }
        }
    }

    type Map = HashMap<String, Vec<f32>>;

    fn tensors(o: Opt) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let mut t = vec![];
        let mut f = |n: &str, s: &[usize], d: Vec<f32>| {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            t.push((format!("model.decoder.{n}"), s.to_vec(), d));
        };
        let norm = |r: &mut Rng, n| r.mat(n, 0.4).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
        f("embed_tokens.weight", &[V, o.ed], r.mat(V * o.ed, 0.8));
        f(
            "embed_positions.weight",
            &[CTX + 2, H],
            r.mat((CTX + 2) * H, 0.8),
        );
        if o.ed != H {
            f("project_in.weight", &[H, o.ed], r.mat(H * o.ed, 0.8));
            f("project_out.weight", &[o.ed, H], r.mat(H * o.ed, 0.8));
        }
        if o.pre {
            f("final_layer_norm.weight", &[H], norm(&mut r, H));
            f("final_layer_norm.bias", &[H], r.mat(H, 0.3));
        }
        for i in 0..o.layers {
            let n = |p: &str| format!("layers.{i}.{p}");
            for ln in ["self_attn_layer_norm", "final_layer_norm"] {
                f(&n(&format!("{ln}.weight")), &[H], norm(&mut r, H));
                f(&n(&format!("{ln}.bias")), &[H], r.mat(H, 0.3));
            }
            for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                f(
                    &n(&format!("self_attn.{p}.weight")),
                    &[H, H],
                    r.mat(H * H, 0.6),
                );
                f(&n(&format!("self_attn.{p}.bias")), &[H], r.mat(H, 0.3));
            }
            f(&n("fc1.weight"), &[FFN, H], r.mat(FFN * H, 0.6));
            f(&n("fc1.bias"), &[FFN], r.mat(FFN, 0.3));
            f(&n("fc2.weight"), &[H, FFN], r.mat(H * FFN, 0.6));
            f(&n("fc2.bias"), &[H], r.mat(H, 0.3));
        }
        if o.lm_head {
            t.push(("lm_head.weight".into(), vec![V, o.ed], r.mat(V * o.ed, 0.8)));
        }
        t
    }

    type TestTensor = (String, Vec<usize>, Vec<f32>);

    fn write_dir(o: Opt, edit: &dyn Fn(&mut Vec<TestTensor>)) -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "opt-{}-{}",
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
    fn config(o: Opt) -> String {
        format!(
            r#"{{"model_type":"opt","hidden_size":{H},"num_attention_heads":{NH},"num_hidden_layers":{},"ffn_dim":{FFN},"vocab_size":{V},"max_position_embeddings":{CTX},"word_embed_proj_dim":{},"do_layer_norm_before":{},"activation_function":"relu"}}"#,
            o.layers, o.ed, o.pre
        )
    }
    fn open_with(o: Opt, edit: &dyn Fn(&mut Vec<TestTensor>)) -> OptModel {
        let d = write_dir(o, edit);
        let cfg =
            OptConfig::from_hf_config(&std::fs::read_to_string(d.join("config.json")).unwrap())
                .unwrap();
        let st = SafeTensors::open(&d).unwrap();
        OptModel::load(cfg, &st, LoadOptions::default()).unwrap()
    }
    fn open(o: Opt) -> OptModel {
        open_with(o, &|_| {})
    }
    fn run(m: &OptModel, toks: &[usize]) -> Vec<f32> {
        m.forward_batch(&mut m.new_state(), toks).unwrap()
    }
    fn spread(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }
    const TOKS: [usize; 9] = [3, 9, 1, 22, 5, 5, 17, 2, 11];

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        for o in [
            Opt::new(),
            Opt {
                pre: false,
                ed: 16,
                ..Opt::new()
            },
            Opt {
                lm_head: true,
                ..Opt::new()
            },
        ] {
            let m = open(o);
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
            assert_eq!(st.bytes(), o.layers * TOKS.len() * H * 2 * 4);
        }
    }

    // ---- a straight-line reference of one layer on one token at position 0
    fn mvm(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }
    fn ln(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
        let n = x.len() as f32;
        let m = x.iter().sum::<f32>() / n;
        let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / n;
        (0..x.len())
            .map(|i| (x[i] - m) / (v + 1e-5).sqrt() * w[i] + b[i])
            .collect()
    }
    fn plus(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }
    fn reference(o: Opt, token: usize) -> Vec<f32> {
        let m: Map = tensors(o)
            .into_iter()
            .map(|(n, _, v)| (n.trim_start_matches("model.decoder.").to_string(), v))
            .collect();
        let g = |n: &str| m[n].as_slice();
        let mut x = g("embed_tokens.weight")[token * o.ed..(token + 1) * o.ed].to_vec();
        if o.ed != H {
            x = mvm(g("project_in.weight"), H, o.ed, &x);
        }
        x = plus(&x, &g("embed_positions.weight")[2 * H..3 * H]);
        let l = |p: &str| g(&format!("layers.0.{p}"));
        // one token attends to itself only, so the attention output is its value vector
        let attn = |inp: &[f32]| {
            let v = plus(
                &mvm(l("self_attn.v_proj.weight"), H, H, inp),
                l("self_attn.v_proj.bias"),
            );
            plus(
                &mvm(l("self_attn.out_proj.weight"), H, H, &v),
                l("self_attn.out_proj.bias"),
            )
        };
        let ffn = |inp: &[f32]| {
            let u: Vec<f32> = plus(&mvm(l("fc1.weight"), FFN, H, inp), l("fc1.bias"))
                .into_iter()
                .map(|v| v.max(0.0))
                .collect();
            plus(&mvm(l("fc2.weight"), H, FFN, &u), l("fc2.bias"))
        };
        let (sa_w, sa_b) = (
            l("self_attn_layer_norm.weight"),
            l("self_attn_layer_norm.bias"),
        );
        let (fl_w, fl_b) = (l("final_layer_norm.weight"), l("final_layer_norm.bias"));
        if o.pre {
            x = plus(&x, &attn(&ln(&x, sa_w, sa_b)));
            x = plus(&x, &ffn(&ln(&x, fl_w, fl_b)));
            x = ln(&x, g("final_layer_norm.weight"), g("final_layer_norm.bias"));
        } else {
            x = ln(&plus(&x, &attn(&x)), sa_w, sa_b);
            x = ln(&plus(&x, &ffn(&x)), fl_w, fl_b);
        }
        if o.ed != H {
            x = mvm(g("project_out.weight"), o.ed, H, &x);
        }
        let head = if o.lm_head {
            g("lm_head.weight")
        } else {
            g("embed_tokens.weight")
        };
        mvm(head, V, o.ed, &x)
    }

    #[test]
    fn one_layer_matches_a_straight_line_reference_pre_and_post_norm() {
        let mut results = vec![];
        for (pre, ed, lm_head) in [
            (true, H, false),
            (false, H, false),
            (false, 16, false),
            (true, 16, true),
        ] {
            let o = Opt {
                pre,
                ed,
                layers: 1,
                lm_head,
            };
            let got = run(&open(o), &[7]);
            let want = reference(o, 7);
            assert!(
                spread(&got, &want) < 1e-3,
                "pre={pre} ed={ed}: {}",
                spread(&got, &want)
            );
            if ed == H {
                results.push(got);
            }
        }
        // same weights, different order of norm and residual: not the same model
        assert!(spread(&results[0], &results[1]) > 1e-3);
    }

    #[test]
    fn zero_layers_show_the_final_norm_only_in_pre_norm_models() {
        // pre-norm: head · LN(embed + pos); post-norm (no final norm tensor): head · (embed + pos)
        for pre in [true, false] {
            let o = Opt {
                pre,
                layers: 0,
                ..Opt::new()
            };
            let m: Map = tensors(o)
                .into_iter()
                .map(|(n, _, v)| (n.trim_start_matches("model.decoder.").to_string(), v))
                .collect();
            let e = &m["embed_tokens.weight"];
            let mut x = plus(&e[4 * H..5 * H], &m["embed_positions.weight"][2 * H..3 * H]);
            if pre {
                x = ln(
                    &x,
                    &m["final_layer_norm.weight"],
                    &m["final_layer_norm.bias"],
                );
            }
            let want = mvm(e, V, H, &x);
            assert!(spread(&run(&open(o), &[4]), &want) < 1e-4, "pre={pre}");
        }
    }

    #[test]
    fn positions_start_at_row_two() {
        let base = run(&open(Opt::new()), &TOKS);
        let bump = |row: usize| {
            move |ts: &mut Vec<(String, Vec<usize>, Vec<f32>)>| {
                let t = ts
                    .iter_mut()
                    .find(|t| t.0.ends_with("embed_positions.weight"))
                    .unwrap();
                t.2[row * H..(row + 1) * H]
                    .iter_mut()
                    .enumerate()
                    // not a constant: LayerNorm would remove a shift of every entry
                    .for_each(|(i, v)| *v += if i % 2 == 0 { 1.5 } else { -0.7 });
            }
        };
        // rows 0 and 1 are never read
        for row in [0, 1] {
            assert_eq!(run(&open_with(Opt::new(), &bump(row)), &TOKS), base);
        }
        // row 2 is position 0, row 2 + 8 is position 8 (the last token here)
        for row in [2, 10] {
            assert!(
                spread(&run(&open_with(Opt::new(), &bump(row)), &TOKS), &base) > 1e-3,
                "{row}"
            );
        }
        // the last usable position is CTX - 1, row CTX + 1
        let m = open(Opt::new());
        assert_eq!(m.context(), CTX);
        let long: Vec<usize> = (0..CTX).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &long).is_ok());
        let longer: Vec<usize> = (0..=CTX).map(|i| i % V).collect();
        assert!(m.forward_batch(&mut m.new_state(), &longer).is_err());
    }

    #[test]
    fn config_is_read_and_checked() {
        let c = OptConfig::from_hf_config(&config(Opt {
            pre: false,
            ed: 16,
            ..Opt::new()
        }))
        .unwrap();
        assert!(!c.pre_norm && c.embed_dim == 16 && c.hidden == H && c.ffn == FFN && c.bias);
        let d = OptConfig::from_hf_config(
            r#"{"model_type":"opt","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":1,"ffn_dim":16}"#,
        )
        .unwrap();
        assert!(d.pre_norm && d.embed_dim == 8 && d.context == 2048);
        assert!(OptConfig::from_hf_config(&config(Opt::new()).replace("relu", "gelu")).is_err());
        assert!(
            OptConfig::from_hf_config(&config(Opt::new()).replace("\"opt\"", "\"gpt2\"")).is_err()
        );
        assert!(
            OptConfig::from_hf_config(
                &config(Opt::new()).replace("\"hidden_size\":32", "\"hidden_size\":30")
            )
            .is_err()
        );
        assert!(OptConfig::from_hf_config("{").is_err());
        assert!(handles("opt") && !handles("llama"));
        // a missing tensor is an error, not a panic
        let o = Opt::new();
        let d = write_dir(o, &|ts| {
            ts.retain(|t| !t.0.ends_with("layers.1.fc2.weight"))
        });
        let st = SafeTensors::open(&d).unwrap();
        assert!(
            OptModel::load(
                OptConfig::from_hf_config(&config(o)).unwrap(),
                &st,
                LoadOptions::default()
            )
            .is_err()
        );
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back_on_failure() {
        use crate::accel::testbe::Odd;
        for o in [
            Opt::new(),
            Opt {
                pre: false,
                ed: 16,
                ..Opt::new()
            },
        ] {
            let mut m = open(o);
            let cpu = run(&m, &TOKS);
            let rep = m.attach_backend(Odd::new(usize::MAX, 1.0, None));
            assert!(rep.active && rep.matrices > 10, "{rep:?}");
            assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
            assert!(m.accel_failure().is_none());
            for ok in [3, 20, 60] {
                m.attach_backend(Odd::new(ok, 1.0, None));
                let r = run(&m, &TOKS);
                assert!(m.accel_failure().unwrap().contains("device lost"), "{ok}");
                assert!(spread(&r, &cpu) < 1e-4);
                assert!(spread(&run(&m, &TOKS), &cpu) < 1e-4);
            }
            // a device that computes wrongly is refused before use
            assert!(!m.attach_backend(Odd::new(usize::MAX, 1.5, None)).active);
            assert_eq!(run(&m, &TOKS), cpu);
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let m = open(Opt::new());
        assert!(m.forward_batch(&mut m.new_state(), &[]).is_err());
        assert!(m.forward_batch(&mut m.new_state(), &[V]).is_err());
    }
}
