//! Hugging Face safetensors folders for DBRX, Phi-3.5-MoE and Gemma 4.
//!
//! The companion of [`crate::hfmap`] for the three families it skipped. `legacy` (DBRX, `phimoe`)
//! and `gemma4` ask a weight source for GGUF tensor names and read GGUF metadata; this module
//! presents a `config.json` and a [`SafeTensors`] folder that way ([`open_hf2`]) and builds the
//! model ([`load_hf2`]). The adapter ([`Hf2Source`]) is a private twin of `hfmap::HfAsGguf`
//! (that one cannot be built from outside its module): one-to-one tensors are passed through with
//! their stored BF16 / F16 bytes, stacked experts are assembled per expert on demand, a few small
//! tensors (`rope_factors_short.weight`, `rope_freqs.weight`) are synthesised from the config.
//!
//! * **DBRX** (`transformer.blocks.N.norm_attn_norm.{norm_1,norm_2,attn.Wqkv,attn.out_proj}`,
//!   `ffn.router.layer`, `ffn.experts.mlp.{w1,v1,w2}` as flat `[E*ff, h]` tensors): `w1` / `v1` are
//!   already `[E, ff, h]` gate / up, `w2` is `[E, ff, h]` and is transposed to the GGUF
//!   `[E, h, ff]`. Config comes from the nested `attn_config` / `ffn_config`.
//! * **Phi-3.5-MoE** (`block_sparse_moe.gate`, `experts.N.{w1,w3,w2}`, biased q/k/v/o and
//!   LayerNorms): `rope_scaling.short_factor` becomes `rope_factors_short.weight` (and
//!   `long_factor` an extra `rope_factors_long.weight` that `legacy` does not read).
//! * **Gemma 4** (`gemma4` / `gemma4_text`, text tower only): Gemma-style names under
//!   `model.language_model.` (or `model.`, `language_model.model.`), several spellings accepted
//!   for the Gemma-4-specific tensors; the router, per-layer-embedding and shared-K/V pieces map
//!   one-to-one. A missing mandatory tensor is reported by its GGUF and Hugging Face names.
//!
//! RoPE row order: none of the three needs q/k rows permuted. `legacy` rotates the pairs
//! `(i, i + rot/2)` for both DBRX and Phi and `gemma4` does the same, exactly as the Hugging Face
//! `rotate_half` code (and the llama.cpp converters, which do not permute these families either).
//!
//! Written from the published checkpoint layouts, checked on tiny synthetic folders against the
//! same weights as GGUF (identical logits); **not** run on a real checkpoint. The Gemma 4 names
//! are from memory of the transformers code and may need a spelling added.
use crate::family::{AnyModel, FamilyError};
use crate::gguf::{Gguf, TensorInfo, Value};
use crate::loader::{LoadError, LoadOptions, RawTensor, SafeTensors, TensorSource, WeightFile};
use crate::moe::{MoeError, RangeSource};
use crate::quant::DType;
use serde_json::Value as J;
use std::collections::HashMap;
use std::sync::Arc;

type R<T> = Result<T, FamilyError>;

fn cfg_err<T>(s: impl Into<String>) -> R<T> {
    Err(FamilyError::Config(s.into()))
}
fn lerr(e: impl std::fmt::Display) -> LoadError {
    LoadError::Format(e.to_string())
}
fn merr(e: LoadError) -> MoeError {
    MoeError::Load(e.to_string())
}

// ------------------------------------------------------------------------------ the adapter

/// Builds unit `u` (one expert) of a virtual stacked tensor.
type Make = Box<dyn Fn(&SafeTensors, usize) -> Result<Vec<f32>, LoadError> + Send + Sync>;
/// The stored form of unit `u`, when it is a plain HF tensor.
type MakeRaw =
    Box<dyn Fn(&SafeTensors, usize, bool) -> Result<Option<RawTensor>, LoadError> + Send + Sync>;

enum Src {
    /// The same data under a Hugging Face name; `reshaped` when the served shape differs from the
    /// stored one (a flat `[E*ff, h]` served as `[E, ff, h]`).
    Alias { hf: String, reshaped: bool },
    Units {
        count: usize,
        unit: usize,
        make: Make,
        raw: Option<MakeRaw>,
    },
    /// Small tensors computed from the config.
    Data(Vec<f32>),
}
struct Entry {
    shape: Vec<u64>,
    src: Src,
}

/// A safetensors folder presented under GGUF tensor names.
pub struct Hf2Source {
    st: SafeTensors,
    map: HashMap<String, Entry>,
}

impl Hf2Source {
    /// The GGUF names this adapter serves.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.map.keys().map(String::as_str)
    }
    /// The underlying folder.
    pub fn safetensors(&self) -> &SafeTensors {
        &self.st
    }
    fn entry(&self, name: &str) -> Result<&Entry, LoadError> {
        self.map
            .get(name)
            .ok_or_else(|| LoadError::Missing(name.into()))
    }
}

impl TensorSource for Hf2Source {
    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
    fn read(&self, name: &str) -> Result<Vec<f32>, LoadError> {
        match &self.entry(name)?.src {
            Src::Alias { hf, .. } => self.st.read(hf),
            Src::Data(d) => Ok(d.clone()),
            Src::Units {
                count, unit, make, ..
            } => {
                let mut out = Vec::with_capacity(count * unit);
                for u in 0..*count {
                    out.extend(make(&self.st, u)?);
                }
                Ok(out)
            }
        }
    }
    fn read_raw(&self, name: &str, mmap: bool) -> Result<Option<RawTensor>, LoadError> {
        match &self.entry(name)?.src {
            Src::Alias {
                hf,
                reshaped: false,
            } => self.st.read_raw(hf, mmap),
            _ => Ok(None),
        }
    }
    /// Name, shape (fastest-varying dimension first, as in a GGUF) and type of every served tensor.
    fn infos(&self) -> Vec<TensorInfo> {
        let stored: HashMap<String, TensorInfo> = self
            .st
            .infos()
            .into_iter()
            .map(|i| (i.name.clone(), i))
            .collect();
        self.map
            .iter()
            .map(|(n, e)| {
                let dtype = match &e.src {
                    Src::Alias { hf, .. } => stored.get(hf).map_or(DType::F32, |i| i.dtype),
                    _ => DType::F32,
                };
                TensorInfo {
                    name: n.clone(),
                    dims: e.shape.iter().rev().copied().collect(),
                    dtype,
                    offset: 0,
                }
            })
            .collect()
    }
}

impl RangeSource for Hf2Source {
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, MoeError> {
        let e = self
            .map
            .get(name)
            .ok_or_else(|| MoeError::Missing(name.into()))?;
        match &e.src {
            Src::Alias { hf, .. } => self.st.read_range(hf, start, len),
            Src::Data(d) => start
                .checked_add(len)
                .and_then(|end| d.get(start..end))
                .map(<[f32]>::to_vec)
                .ok_or_else(|| MoeError::Shape(format!("{name}: range past the end"))),
            Src::Units {
                count, unit, make, ..
            } => {
                let end = start
                    .checked_add(len)
                    .filter(|e| *e <= count * unit)
                    .ok_or_else(|| MoeError::Shape(format!("{name}: range past the end")))?;
                let mut out = Vec::with_capacity(len);
                let mut pos = start;
                while pos < end {
                    let (u, off) = (pos / unit, pos % unit);
                    let take = (unit - off).min(end - pos);
                    let v = make(&self.st, u).map_err(merr)?;
                    out.extend_from_slice(&v[off..off + take]);
                    pos += take;
                }
                Ok(out)
            }
        }
    }
    fn read_range_raw(
        &self,
        name: &str,
        start: usize,
        rows: usize,
        cols: usize,
        mmap: bool,
    ) -> Result<Option<RawTensor>, MoeError> {
        let e = self
            .map
            .get(name)
            .ok_or_else(|| MoeError::Missing(name.into()))?;
        match &e.src {
            Src::Alias { hf, .. } => self.st.read_range_raw(hf, start, rows, cols, mmap),
            Src::Units {
                unit,
                raw: Some(raw),
                ..
            } if rows.checked_mul(cols) == Some(*unit) && start.is_multiple_of(*unit) => {
                let r = raw(&self.st, start / unit, mmap).map_err(merr)?;
                Ok(r.filter(|r| r.rows == rows && r.cols == cols))
            }
            _ => Ok(None),
        }
    }
}

// ----------------------------------------------------------------------------- the builder

struct B {
    shapes: HashMap<String, Vec<u64>>,
    map: HashMap<String, Entry>,
}

impl B {
    fn new(st: &SafeTensors) -> B {
        B {
            shapes: st.infos().into_iter().map(|i| (i.name, i.dims)).collect(),
            map: HashMap::new(),
        }
    }
    fn has(&self, hf: &str) -> bool {
        self.shapes.contains_key(hf)
    }
    fn alias(&mut self, g: &str, hf: &str) -> bool {
        match self.shapes.get(hf) {
            Some(s) => {
                let e = Entry {
                    shape: s.clone(),
                    src: Src::Alias {
                        hf: hf.into(),
                        reshaped: false,
                    },
                };
                self.map.insert(g.into(), e);
                true
            }
            None => false,
        }
    }
    /// The first of `hf` that exists.
    fn alias_any(&mut self, g: &str, hf: &[String]) -> bool {
        hf.iter().any(|h| self.alias(g, h))
    }
    /// A mandatory tensor: the first spelling in `hf` that exists, else an error naming both sides.
    fn need_any(&mut self, g: &str, hf: &[String]) -> R<()> {
        if self.alias_any(g, hf) {
            Ok(())
        } else {
            cfg_err(format!(
                "tensor `{g}` has no counterpart in the folder (tried {})",
                hf.join(", ")
            ))
        }
    }
    /// `hf` served under the shape `shape` (same number of elements).
    fn alias_shaped(&mut self, g: &str, hf: &[String], shape: &[usize]) -> R<bool> {
        let want = shape.iter().product::<usize>() as u64;
        for h in hf {
            let Some(s) = self.shapes.get(h) else {
                continue;
            };
            if s.iter().product::<u64>() != want {
                return cfg_err(format!(
                    "{h} has {} values, expected {want} for {g}",
                    s.iter().product::<u64>()
                ));
            }
            let e = Entry {
                shape: shape.iter().map(|d| *d as u64).collect(),
                src: Src::Alias {
                    hf: h.clone(),
                    reshaped: s.len() != shape.len()
                        || s.iter().zip(shape).any(|(a, b)| *a != *b as u64),
                },
            };
            self.map.insert(g.into(), e);
            return Ok(true);
        }
        Ok(false)
    }
    fn data(&mut self, g: &str, d: Vec<f32>) {
        self.map.insert(
            g.into(),
            Entry {
                shape: vec![d.len() as u64],
                src: Src::Data(d),
            },
        );
    }
    /// A stacked `[experts, ..]` tensor made of one HF tensor per expert.
    fn stack(&mut self, g: &str, names: Vec<String>) -> R<bool> {
        let Some(first) = names.first().and_then(|n| self.shapes.get(n)).cloned() else {
            return Ok(false);
        };
        if let Some(m) = names.iter().find(|n| self.shapes.get(*n) != Some(&first)) {
            return cfg_err(format!("expert tensor {m} is missing or differs in shape"));
        }
        let unit = first.iter().product::<u64>() as usize;
        let mut shape = vec![names.len() as u64];
        shape.extend(&first);
        let (n1, n2) = (names.clone(), names.clone());
        self.map.insert(
            g.into(),
            Entry {
                shape,
                src: Src::Units {
                    count: names.len(),
                    unit,
                    make: Box::new(move |st, e| st.read(&n1[e])),
                    raw: Some(Box::new(move |st, e, mmap| st.read_raw(&n2[e], mmap))),
                },
            },
        );
        Ok(true)
    }
    fn units(&mut self, g: &str, shape: &[usize], make: Make) {
        self.map.insert(
            g.into(),
            Entry {
                shape: shape.iter().map(|d| *d as u64).collect(),
                src: Src::Units {
                    count: shape[0],
                    unit: shape[1..].iter().product(),
                    make,
                    raw: None,
                },
            },
        );
    }
    /// `[e, rows, cols]` out of HF `[e, cols, rows]` (expert matrices stored for `x @ W`).
    fn transposed(&mut self, g: &str, hf: &str, e: usize, rows: usize, cols: usize) {
        let hf = hf.to_string();
        self.units(
            g,
            &[e, rows, cols],
            Box::new(move |st, u| {
                let v = st
                    .read_range(&hf, u * rows * cols, rows * cols)
                    .map_err(lerr)?;
                let mut out = vec![0.0; rows * cols];
                for c in 0..cols {
                    for r in 0..rows {
                        out[r * cols + c] = v[c * rows + r];
                    }
                }
                Ok(out)
            }),
        );
    }
}

// ------------------------------------------------------------------------- config.json access

/// Looks a key up in a list of JSON objects, first non-null hit.
struct Cfg<'a> {
    objs: Vec<&'a J>,
}
impl Cfg<'_> {
    fn raw(&self, k: &str) -> Option<&J> {
        self.objs
            .iter()
            .filter_map(|o| o.get(k))
            .find(|v| !v.is_null())
    }
    fn any(&self, ks: &[&str]) -> Option<&J> {
        ks.iter().find_map(|k| self.raw(k))
    }
    fn f(&self, ks: &[&str]) -> Option<f64> {
        match self.any(ks)? {
            J::Array(a) => a.first()?.as_f64(),
            v => v.as_f64(),
        }
    }
    fn u(&self, ks: &[&str]) -> Option<u64> {
        self.f(ks).filter(|v| *v >= 0.0).map(|v| v as u64)
    }
    fn need(&self, ks: &[&str]) -> R<u64> {
        self.u(ks)
            .filter(|v| *v > 0)
            .ok_or_else(|| FamilyError::Config(format!("config.json has no `{}`", ks[0])))
    }
}

/// GGUF metadata under construction.
struct Meta {
    arch: String,
    m: HashMap<String, Value>,
}
impl Meta {
    fn new(arch: &str) -> Meta {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), Value::Str(arch.into()));
        Meta {
            arch: arch.into(),
            m,
        }
    }
    fn key(&self, k: &str) -> String {
        format!("{}.{k}", self.arch)
    }
    fn u(&mut self, k: &str, v: u64) {
        self.m.insert(self.key(k), Value::U64(v));
    }
    fn ou(&mut self, k: &str, v: Option<u64>) {
        if let Some(v) = v {
            self.u(k, v);
        }
    }
    fn f(&mut self, k: &str, v: f64) {
        self.m.insert(self.key(k), Value::F64(v));
    }
    fn of(&mut self, k: &str, v: Option<f64>) {
        if let Some(v) = v {
            self.f(k, v);
        }
    }
    fn gguf(self) -> Gguf {
        Gguf {
            version: 3,
            meta: self.m,
            tensors: vec![],
            data_start: 0,
        }
    }
}

fn join(l: &str, alts: &[&str]) -> Vec<String> {
    alts.iter().map(|a| format!("{l}{a}")).collect()
}

// ---------------------------------------------------------------------------------- entry points

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Dbrx,
    PhiMoe,
    Gemma4,
}

fn kind_of(top: &J) -> Option<Kind> {
    let root = top
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(top);
    [root, top]
        .into_iter()
        .filter_map(|o| o.get("model_type")?.as_str())
        .find_map(|mt| match mt {
            "dbrx" => Some(Kind::Dbrx),
            "phimoe" => Some(Kind::PhiMoe),
            "gemma4" | "gemma4_text" => Some(Kind::Gemma4),
            _ => None,
        })
}

/// Whether [`open_hf2`] knows this `model_type` of a `config.json`.
pub fn handles_hf2(model_type: &str) -> bool {
    kind_of(&serde_json::json!({ "model_type": model_type })).is_some()
}

/// What [`open_hf2`] produces: the GGUF architecture name, the tensors under GGUF names and the
/// matching metadata.
pub struct Hf2Family {
    pub arch: String,
    pub source: Hf2Source,
    pub gguf: Gguf,
}

/// Translate a safetensors folder and its `config.json`. `Err(Unsupported)` when the `model_type`
/// is not DBRX, `phimoe` or Gemma 4 (the caller goes on with its other loaders).
pub fn open_hf2(st: SafeTensors, config_json: &str) -> R<Hf2Family> {
    let top: J = serde_json::from_str(config_json)
        .map_err(|e| FamilyError::Config(format!("config.json: {e}")))?;
    if !top.is_object() {
        return cfg_err("config.json is not a JSON object");
    }
    let Some(kind) = kind_of(&top) else {
        return Err(FamilyError::Unsupported(
            "model_type is not handled by the second Hugging Face adapter".into(),
        ));
    };
    let root = top
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(&top);
    let mut objs = vec![root, &top];
    if kind == Kind::Dbrx {
        for k in ["attn_config", "ffn_config"] {
            objs.extend(root.get(k).filter(|v| v.is_object()));
        }
    }
    let c = Cfg { objs };
    let mut b = B::new(&st);
    let meta = match kind {
        Kind::Dbrx => dbrx(&mut b, &c)?,
        Kind::PhiMoe => phimoe(&mut b, &c)?,
        Kind::Gemma4 => gemma4(&mut b, &c)?,
    };
    let arch = meta.arch.clone();
    Ok(Hf2Family {
        arch,
        source: Hf2Source { st, map: b.map },
        gguf: meta.gguf(),
    })
}

/// [`open_hf2`] followed by the family's own `from_gguf` and `load`.
pub fn load_hf2(st: SafeTensors, config_json: &str, opts: LoadOptions) -> R<AnyModel> {
    let Hf2Family {
        arch,
        source,
        gguf: g,
    } = open_hf2(st, config_json)?;
    let src: Arc<dyn WeightFile> = Arc::new(source);
    let ce = |e: &dyn std::fmt::Display| FamilyError::Config(e.to_string());
    let le = |e: &dyn std::fmt::Display| FamilyError::Load(e.to_string());
    if crate::legacy::handles(&arch) {
        let cfg = crate::legacy::LegacyConfig::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::legacy::LegacyModel::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Legacy(Box::new(m)));
    }
    if arch == "gemma4" {
        let cfg = crate::gemma4::G4Config::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::gemma4::Gemma4Model::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Gemma4(Box::new(m)));
    }
    Err(FamilyError::Unsupported(format!(
        "no loader for architecture `{arch}`"
    )))
}

// ------------------------------------------------------------------------------------- DBRX

fn dbrx(b: &mut B, c: &Cfg) -> R<Meta> {
    let hidden = c.need(&["d_model", "hidden_size"])? as usize;
    let heads = c.need(&["n_heads", "num_attention_heads"])? as usize;
    let layers = c.need(&["n_layers", "num_hidden_layers"])? as usize;
    let kv = c.need(&["kv_n_heads", "num_key_value_heads"])?;
    let experts = c.need(&["moe_num_experts", "num_local_experts"])? as usize;
    let ff = c.need(&["ffn_hidden_size", "intermediate_size"])? as usize;
    if let Some(p) = c.f(&["moe_normalize_expert_weights"])
        && p != 1.0
    {
        return cfg_err(format!(
            "ffn_config.moe_normalize_expert_weights = {p}: only the L1 normalisation (1.0) is implemented"
        ));
    }
    let mut m = Meta::new("dbrx");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("feed_forward_length", ff as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv);
    m.u("expert_count", experts as u64);
    m.u(
        "expert_used_count",
        c.need(&["moe_top_k", "num_experts_per_tok"])?,
    );
    m.ou(
        "context_length",
        c.u(&["max_seq_len", "max_position_embeddings"]),
    );
    m.f("attention.layer_norm_epsilon", 1e-5);
    m.f("rope.freq_base", c.f(&["rope_theta"]).unwrap_or(10_000.0));
    m.of("attention.clamp_kqv", c.f(&["clip_qkv"]));
    m.u("rope.dimension_count", (hidden / heads) as u64);
    if !b.alias("token_embd.weight", "transformer.wte.weight") {
        return cfg_err("transformer.wte.weight is not in the folder");
    }
    b.need_any(
        "output_norm.weight",
        &[
            "transformer.norm_f.weight".into(),
            "model.norm_f.weight".into(),
        ],
    )?;
    b.alias("output.weight", "lm_head.weight");
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("transformer.blocks.{i}."));
        let a = format!("{l}norm_attn_norm.");
        for (gn, hn) in [
            ("attn_norm.weight", "norm_1.weight"),
            ("attn_output_norm.weight", "norm_2.weight"),
            ("attn_qkv.weight", "attn.Wqkv.weight"),
            ("attn_output.weight", "attn.out_proj.weight"),
        ] {
            b.need_any(&format!("{g}{gn}"), &[format!("{a}{hn}")])?;
        }
        b.need_any(
            &format!("{g}ffn_gate_inp.weight"),
            &join(&l, &["ffn.router.layer.weight"]),
        )?;
        for (gn, hn, shape) in [
            ("gate", "w1", [experts, ff, hidden]),
            ("up", "v1", [experts, ff, hidden]),
        ] {
            let alts = [
                format!("{l}ffn.experts.mlp.{hn}"),
                format!("{l}ffn.experts.mlp.{hn}.weight"),
            ];
            if !b.alias_shaped(&format!("{g}ffn_{gn}_exps.weight"), &alts, &shape)? {
                return cfg_err(format!("{} is not in the folder", alts[0]));
            }
        }
        // w2 is [E*ff, h] = [E, ff, h]; the GGUF (and legacy) want [E, h, ff]
        let w2 = [
            format!("{l}ffn.experts.mlp.w2"),
            format!("{l}ffn.experts.mlp.w2.weight"),
        ];
        let Some(w2) = w2.iter().find(|n| b.has(n)).cloned() else {
            return cfg_err(format!("{} is not in the folder", w2[0]));
        };
        if b.shapes[&w2].iter().product::<u64>() != (experts * ff * hidden) as u64 {
            return cfg_err(format!(
                "{w2} does not hold {experts} experts of {ff}x{hidden}"
            ));
        }
        b.transposed(
            &format!("{g}ffn_down_exps.weight"),
            &w2,
            experts,
            hidden,
            ff,
        );
    }
    Ok(m)
}

// -------------------------------------------------------------------------------- Phi-3.5-MoE

fn phimoe(b: &mut B, c: &Cfg) -> R<Meta> {
    let hidden = c.need(&["hidden_size"])? as usize;
    let heads = c.need(&["num_attention_heads"])? as usize;
    let layers = c.need(&["num_hidden_layers"])? as usize;
    let experts = c.need(&["num_local_experts"])? as usize;
    let hd = c
        .u(&["head_dim"])
        .filter(|v| *v > 0)
        .map_or(hidden / heads, |v| v as usize);
    if hd * heads != hidden {
        return cfg_err("phimoe: head_dim * num_attention_heads must equal hidden_size");
    }
    let mut m = Meta::new("phimoe");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("feed_forward_length", c.need(&["intermediate_size"])?);
    m.u("attention.head_count", heads as u64);
    m.u(
        "attention.head_count_kv",
        c.u(&["num_key_value_heads"])
            .filter(|v| *v > 0)
            .unwrap_or(heads as u64),
    );
    m.u("expert_count", experts as u64);
    m.u("expert_used_count", c.need(&["num_experts_per_tok"])?);
    m.ou("context_length", c.u(&["max_position_embeddings"]));
    m.f(
        "attention.layer_norm_epsilon",
        c.f(&["rms_norm_eps", "layer_norm_eps"]).unwrap_or(1e-5),
    );
    m.f("rope.freq_base", c.f(&["rope_theta"]).unwrap_or(10_000.0));
    m.u("rope.dimension_count", hd as u64);
    // LongRoPE: legacy divides the rotary frequencies by `short_factor`
    if let Some(rs) = c.raw("rope_scaling").filter(|v| v.is_object()) {
        for (key, g) in [
            ("short_factor", "rope_factors_short.weight"),
            ("long_factor", "rope_factors_long.weight"),
        ] {
            if let Some(a) = rs.get(key).and_then(J::as_array) {
                let v: Vec<f32> = a
                    .iter()
                    .filter_map(|x| x.as_f64())
                    .map(|x| x as f32)
                    .collect();
                if v.len() != a.len() || v.len() != hd / 2 {
                    return cfg_err(format!(
                        "rope_scaling.{key} has {} entries, expected {}",
                        a.len(),
                        hd / 2
                    ));
                }
                b.data(g, v);
            }
        }
    }
    if !b.alias("token_embd.weight", "model.embed_tokens.weight") {
        return cfg_err("model.embed_tokens.weight is not in the folder");
    }
    for t in ["weight", "bias"] {
        b.alias(&format!("output_norm.{t}"), &format!("model.norm.{t}"));
        b.alias(&format!("output.{t}"), &format!("lm_head.{t}"));
    }
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("model.layers.{i}."));
        for t in ["weight", "bias"] {
            b.alias(
                &format!("{g}attn_norm.{t}"),
                &format!("{l}input_layernorm.{t}"),
            );
            b.alias(
                &format!("{g}ffn_norm.{t}"),
                &format!("{l}post_attention_layernorm.{t}"),
            );
            for (gn, hn) in [
                ("attn_q", "q_proj"),
                ("attn_k", "k_proj"),
                ("attn_v", "v_proj"),
                ("attn_output", "o_proj"),
            ] {
                b.alias(&format!("{g}{gn}.{t}"), &format!("{l}self_attn.{hn}.{t}"));
            }
        }
        b.need_any(
            &format!("{g}ffn_gate_inp.weight"),
            &join(&l, &["block_sparse_moe.gate.weight"]),
        )?;
        let ex = format!("{l}block_sparse_moe.experts.");
        for (gn, hn) in [("gate", "w1"), ("up", "w3"), ("down", "w2")] {
            let names = (0..experts)
                .map(|e| format!("{ex}{e}.{hn}.weight"))
                .collect();
            if !b.stack(&format!("{g}ffn_{gn}_exps.weight"), names)? {
                return cfg_err(format!("{ex}0.{hn}.weight is not in the folder"));
            }
        }
    }
    Ok(m)
}

// ----------------------------------------------------------------------------------- Gemma 4

/// `rope_parameters` of one attention kind: either nested by `full_attention` / `sliding_attention`
/// or one flat object.
fn rope_params<'a>(c: &'a Cfg, kind: &str) -> Option<&'a J> {
    let rp = c.any(&["rope_parameters", "rope_scaling"])?;
    rp.get(kind).filter(|v| v.is_object()).or(Some(rp))
}

fn gemma4(b: &mut B, c: &Cfg) -> R<Meta> {
    let layers = c.need(&["num_hidden_layers"])? as usize;
    let hidden = c.need(&["hidden_size"])? as usize;
    let hd_swa = c.need(&["head_dim"])? as usize;
    let hd_full = c
        .u(&["global_head_dim"])
        .filter(|v| *v > 0)
        .map_or(hd_swa, |v| v as usize);
    let mut m = Meta::new("gemma4");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.key_length", hd_full as u64);
    m.u("attention.key_length_swa", hd_swa as u64);
    m.ou("context_length", c.u(&["max_position_embeddings"]));
    m.ou("attention.sliding_window", c.u(&["sliding_window"]));
    m.of("attention.layer_norm_rms_epsilon", c.f(&["rms_norm_eps"]));
    m.of("final_logit_softcapping", c.f(&["final_logit_softcapping"]));
    m.ou("attention.shared_kv_layers", c.u(&["num_kv_shared_layers"]));
    m.ou(
        "embedding_length_per_layer_input",
        c.u(&["hidden_size_per_layer_input"]),
    );
    // which layers slide
    let pattern: Option<Vec<bool>> = c.raw("layer_types").and_then(J::as_array).map(|a| {
        a.iter()
            .map(|t| t.as_str() != Some("full_attention"))
            .collect()
    });
    let pattern = pattern.or_else(|| {
        let n = c.u(&["sliding_window_pattern"]).filter(|n| *n > 0)? as usize;
        Some((0..layers).map(|i| (i + 1) % n != 0).collect())
    });
    if let Some(p) = pattern {
        if p.len() != layers {
            return cfg_err(format!(
                "layer_types has {} entries for {layers} layers",
                p.len()
            ));
        }
        m.m.insert(
            m.key("attention.sliding_window_pattern"),
            Value::Array(p.into_iter().map(Value::Bool).collect()),
        );
    }
    // RoPE: "proportional" rotates the first `partial_rotary_factor` of the pairs of the whole
    // head with theta^(-2i/head) and leaves the rest still; gemma4 expresses that as a
    // frequency-factor table (1 = on, huge = off).
    let full = rope_params(c, "full_attention");
    let swa = rope_params(c, "sliding_attention");
    let get = |o: Option<&J>, k: &str| o.and_then(|o| o.get(k)).and_then(J::as_f64);
    m.f(
        "rope.freq_base",
        get(full, "rope_theta")
            .or_else(|| c.f(&["rope_theta"]))
            .unwrap_or(1_000_000.0),
    );
    m.f(
        "rope.freq_base_swa",
        get(swa, "rope_theta")
            .or_else(|| c.f(&["rope_local_base_freq"]))
            .unwrap_or(10_000.0),
    );
    m.u("rope.dimension_count", hd_full as u64);
    let rot_swa = get(swa, "partial_rotary_factor").map_or(hd_swa, |p| {
        (((hd_swa as f64 * p) as usize) & !1).clamp(2, hd_swa)
    });
    m.u("rope.dimension_count_swa", rot_swa as u64);
    let partial = get(full, "partial_rotary_factor").unwrap_or(1.0);
    if partial < 1.0 {
        let on = ((hd_full as f64 * partial / 2.0).round() as usize).min(hd_full / 2);
        b.data(
            "rope_freqs.weight",
            (0..hd_full / 2)
                .map(|i| if i < on { 1.0 } else { 1e30 })
                .collect(),
        );
    }
    let experts = c.u(&["num_experts", "num_local_experts"]).unwrap_or(0) as usize;
    let ff_exp = c
        .u(&["moe_intermediate_size", "expert_intermediate_size"])
        .unwrap_or(0) as usize;
    if experts > 0 {
        m.u("expert_count", experts as u64);
        m.u(
            "expert_used_count",
            c.need(&["top_k_experts", "num_experts_per_tok"])?,
        );
        m.u("expert_feed_forward_length", ff_exp as u64);
    }
    // tensors
    let p = [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "",
    ]
    .into_iter()
    .find(|p| b.has(&format!("{p}embed_tokens.weight")))
    .map(str::to_string)
    .ok_or_else(|| {
        FamilyError::Config(
            "token_embd.weight has no counterpart: no `*embed_tokens.weight` in the folder".into(),
        )
    })?;
    b.alias("token_embd.weight", &format!("{p}embed_tokens.weight"));
    b.need_any("output_norm.weight", &join(&p, &["norm.weight"]))?;
    let top = p.strip_suffix("model.").unwrap_or(&p).to_string();
    b.alias_any(
        "output.weight",
        &[format!("{top}lm_head.weight"), "lm_head.weight".into()],
    );
    let ple = c.u(&["hidden_size_per_layer_input"]).unwrap_or(0) > 0;
    if ple {
        b.need_any(
            "per_layer_token_embd.weight",
            &join(
                &p,
                &["embed_tokens_per_layer.weight", "embed_tokens_per_layer"],
            ),
        )?;
        b.need_any(
            "per_layer_model_proj.weight",
            &join(
                &p,
                &[
                    "per_layer_model_projection.weight",
                    "per_layer_projection.weight",
                ],
            ),
        )?;
        b.need_any(
            "per_layer_proj_norm.weight",
            &join(
                &p,
                &[
                    "per_layer_projection_norm.weight",
                    "per_layer_proj_norm.weight",
                ],
            ),
        )?;
    }
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        let nm = |alts: &[&str]| join(&l, alts);
        for (gn, alts) in [
            ("attn_norm", &["input_layernorm.weight"][..]),
            ("attn_q", &["self_attn.q_proj.weight"]),
            ("attn_output", &["self_attn.o_proj.weight"]),
            ("attn_q_norm", &["self_attn.q_norm.weight"]),
            ("post_attention_norm", &["post_attention_layernorm.weight"]),
            ("ffn_norm", &["pre_feedforward_layernorm.weight"]),
            ("post_ffw_norm", &["post_feedforward_layernorm.weight"]),
            ("ffn_gate", &["mlp.gate_proj.weight"]),
            ("ffn_up", &["mlp.up_proj.weight"]),
            ("ffn_down", &["mlp.down_proj.weight"]),
        ] {
            b.need_any(&format!("{g}{gn}.weight"), &nm(alts))?;
        }
        // keys / values are absent on layers that borrow them, values also where K equals V
        for (gn, hn) in [
            ("attn_k", "self_attn.k_proj.weight"),
            ("attn_v", "self_attn.v_proj.weight"),
            ("attn_k_norm", "self_attn.k_norm.weight"),
        ] {
            b.alias(&format!("{g}{gn}.weight"), &format!("{l}{hn}"));
        }
        b.alias_any(
            &format!("{g}layer_output_scale.weight"),
            &nm(&["layer_scalar", "layer_scalar.weight"]),
        );
        let router = nm(&[
            "router.proj.weight",
            "router.weight",
            "moe.router.proj.weight",
        ]);
        if router.iter().any(|n| b.has(n)) {
            if experts == 0 || ff_exp == 0 {
                return cfg_err(
                    "the folder has routers but config.json has no num_experts / moe_intermediate_size",
                );
            }
            b.need_any(&format!("{g}ffn_gate_inp.weight"), &router)?;
            b.need_any(
                &format!("{g}ffn_gate_inp.scale"),
                &nm(&["router.scale", "router.scale.weight", "moe.router.scale"]),
            )?;
            b.alias_any(
                &format!("{g}ffn_down_exps.scale"),
                &nm(&[
                    "router.per_expert_scale",
                    "router.per_expert_scale.weight",
                    "moe.router.per_expert_scale",
                ]),
            );
            for (gn, alts) in [
                (
                    "pre_ffw_norm_2",
                    &["pre_feedforward_layernorm_2.weight"][..],
                ),
                ("post_ffw_norm_1", &["post_feedforward_layernorm_1.weight"]),
                ("post_ffw_norm_2", &["post_feedforward_layernorm_2.weight"]),
            ] {
                b.need_any(&format!("{g}{gn}.weight"), &nm(alts))?;
            }
            gemma_experts(b, &g, &l, experts, ff_exp, hidden)?;
        }
        if ple {
            for (gn, alts) in [
                ("inp_gate", &["per_layer_input_gate.weight"][..]),
                ("proj", &["per_layer_projection.weight"]),
                ("post_norm", &["post_per_layer_input_norm.weight"]),
            ] {
                b.need_any(&format!("{g}{gn}.weight"), &nm(alts))?;
            }
        }
    }
    Ok(m)
}

/// Fused gate+up `[E, 2*ff, h]` and down `[E, h, ff]` experts of one Gemma 4 layer, from a fused
/// `gate_up_proj` / `down_proj` (either orientation) or per-expert `gate_proj` / `up_proj` / `down_proj`.
fn gemma_experts(b: &mut B, g: &str, l: &str, e: usize, ff: usize, h: usize) -> R<()> {
    let both = |tail: &str| {
        [
            format!("{l}experts.{tail}"),
            format!("{l}experts.{tail}.weight"),
            format!("{l}moe.experts.{tail}"),
        ]
    };
    let gu_name = format!("{g}ffn_gate_up_exps.weight");
    let dn_name = format!("{g}ffn_down_exps.weight");
    let gu = both("gate_up_proj");
    if let Some(n) = gu.iter().find(|n| b.has(n)).cloned() {
        let down = both("down_proj");
        let Some(d) = down.iter().find(|n| b.has(n)).cloned() else {
            return cfg_err(format!("{} is not in the folder", down[0]));
        };
        let dims = b.shapes[&n].clone();
        // `[E, h, 2ff]` / `[E, ff, h]` are the `x @ W` orientation; a square case is taken as `[E, out, in]`
        let (gu_t, dn_t) = (
            dims == [e as u64, h as u64, 2 * ff as u64] && h != 2 * ff,
            b.shapes[&d] == [e as u64, ff as u64, h as u64] && ff != h,
        );
        if gu_t {
            b.transposed(&gu_name, &n, e, 2 * ff, h);
        } else if !b.alias_shaped(&gu_name, std::slice::from_ref(&n), &[e, 2 * ff, h])? {
            return cfg_err(format!("{n} is not in the folder"));
        }
        if dn_t {
            b.transposed(&dn_name, &d, e, h, ff);
        } else if !b.alias_shaped(&dn_name, std::slice::from_ref(&d), &[e, h, ff])? {
            return cfg_err(format!("{d} is not in the folder"));
        }
        return Ok(());
    }
    // one tensor per expert
    let ex = format!("{l}experts.");
    let mut parts = vec![];
    for t in ["gate_proj", "up_proj", "down_proj"] {
        parts.push(
            (0..e)
                .map(|x| format!("{ex}{x}.{t}.weight"))
                .collect::<Vec<_>>(),
        );
    }
    if !b.has(&parts[0][0]) {
        return cfg_err(format!(
            "tensor `{gu_name}` has no counterpart (tried {})",
            gu.join(", ")
        ));
    }
    let [gate, up, down]: [Vec<String>; 3] = parts.try_into().expect("three parts");
    let unit = 2 * ff * h;
    let (g2, u2) = (gate.clone(), up.clone());
    b.units(
        &gu_name,
        &[e, 2 * ff, h],
        Box::new(move |st, x| {
            let mut v = st.read(&g2[x])?;
            v.extend(st.read(&u2[x])?);
            debug_assert_eq!(v.len(), unit);
            Ok(v)
        }),
    );
    if !b.stack(&dn_name, down)? {
        return cfg_err("per-expert down_proj tensors are missing");
    }
    Ok(())
}

// -------------------------------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{self, LanguageModel};
    use crate::gguf_write::{GgufWriter, MetaValue, TensorDesc};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    type T = (String, Vec<usize>, Vec<f32>);

    fn tmpdir() -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "hfmap2-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn bf16(x: f32) -> u16 {
        let b = x.to_bits();
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
    fn bf16_round(x: f32) -> f32 {
        f32::from_bits((bf16(x) as u32) << 16)
    }
    fn write_st(path: &Path, ts: &[&T], as_bf16: bool) {
        let mut head = serde_json::Map::new();
        let mut data = vec![];
        for (n, s, d) in ts {
            let start = data.len();
            let half = as_bf16 && s.len() >= 2;
            for v in d {
                if half {
                    data.extend(bf16(*v).to_le_bytes());
                } else {
                    data.extend(v.to_le_bytes());
                }
            }
            head.insert(
                n.clone(),
                serde_json::json!({"dtype": if half {"BF16"} else {"F32"}, "shape": s,
                    "data_offsets": [start, data.len()]}),
            );
        }
        let h = serde_json::to_vec(&head).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        std::fs::write(path, out).unwrap();
    }

    struct Fx {
        s: u64,
        hf: Vec<T>,
        gg: Vec<T>,
        bf: bool,
    }
    impl Fx {
        fn new(bf: bool) -> Fx {
            Fx {
                s: 0x1234_5678_9abc_def1,
                hf: vec![],
                gg: vec![],
                bf,
            }
        }
        fn rnd(&mut self, n: usize, sc: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.s ^= self.s << 13;
                    self.s ^= self.s >> 7;
                    self.s ^= self.s << 17;
                    let v = ((self.s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * sc;
                    if self.bf { bf16_round(v) } else { v }
                })
                .collect()
        }
        fn hf(&mut self, n: &str, s: &[usize], d: Vec<f32>) {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            self.hf.push((n.into(), s.to_vec(), d));
        }
        fn gg(&mut self, n: &str, s: &[usize], d: Vec<f32>) {
            assert_eq!(s.iter().product::<usize>(), d.len(), "{n}");
            self.gg.push((n.into(), s.to_vec(), d));
        }
        fn both(&mut self, hf: &str, g: &str, s: &[usize], sc: f32) {
            let d = self.rnd(s.iter().product(), sc);
            self.hf(hf, s, d.clone());
            self.gg(g, s, d);
        }
        fn norm(&mut self, hf: &str, g: &str, n: usize) {
            let d: Vec<f32> = self
                .rnd(n, 0.4)
                .iter()
                .map(|v| bf16_round(1.0 + v))
                .collect();
            self.hf(hf, &[n], d.clone());
            self.gg(g, &[n], d);
        }
    }

    fn quick(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        let m = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() && (x - y).abs() <= tol * m, "{x} vs {y}");
        }
    }

    /// Run the HF folder and its GGUF twin through the family loaders.
    fn pair(fx: &Fx, json: &str, toks: &[usize], shards: usize) -> (Vec<f32>, Vec<f32>, Hf2Family) {
        let dir = tmpdir();
        std::fs::write(dir.join("config.json"), json).unwrap();
        if shards <= 1 {
            write_st(
                &dir.join("model.safetensors"),
                &fx.hf.iter().collect::<Vec<_>>(),
                fx.bf,
            );
        } else {
            let mut wm = serde_json::Map::new();
            for s in 0..shards {
                let name = format!("model-{s}.safetensors");
                let part: Vec<&T> = fx
                    .hf
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % shards == s)
                    .map(|(_, t)| t)
                    .collect();
                part.iter().for_each(|t| {
                    wm.insert(t.0.clone(), serde_json::json!(name));
                });
                write_st(&dir.join(&name), &part, fx.bf);
            }
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::json!({"metadata": {}, "weight_map": wm}).to_string(),
            )
            .unwrap();
        }
        let fam = open_hf2(SafeTensors::open(&dir).unwrap(), json).unwrap();
        for (n, _, d) in &fx.gg {
            assert!(fam.source.has(n), "{n} is not served");
            assert_eq!(&fam.source.read(n).unwrap(), d, "{n}");
        }
        let mut meta: Vec<(String, MetaValue)> = fam
            .gguf
            .meta
            .iter()
            .map(|(k, v)| (k.clone(), MetaValue::from_read(v)))
            .collect();
        meta.sort_by(|a, b| a.0.cmp(&b.0));
        let descs: Vec<TensorDesc> = fx
            .gg
            .iter()
            .map(|(n, s, _)| {
                TensorDesc::new(
                    n.clone(),
                    &s.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                    DType::F32,
                )
            })
            .collect();
        let gp = dir.join("twin.gguf");
        GgufWriter::write_all(std::fs::File::create(&gp).unwrap(), &meta, descs, |i, _| {
            Ok(fx.gg[i].2.iter().flat_map(|v| v.to_le_bytes()).collect())
        })
        .unwrap();
        let a = family::load_any(&gp).unwrap();
        let o = LoadOptions {
            prefer_quantized: true,
            mmap: false,
            ..LoadOptions::default()
        };
        let b = load_hf2(SafeTensors::open(&dir).unwrap(), json, o).unwrap();
        let run = |m: &AnyModel| m.forward_batch(&mut m.new_state(), toks).unwrap();
        let (la, lb) = (run(&a), run(&b));
        let mut st = b.new_state();
        let mut last = vec![];
        for t in toks {
            last = b.forward_batch(&mut st, std::slice::from_ref(t)).unwrap();
        }
        quick(&last, &lb, 1e-4);
        (la, lb, fam)
    }

    fn assert_same(a: &[f32], b: &[f32]) {
        assert!(a.iter().any(|v| v.abs() > 1e-4), "degenerate logits");
        assert_eq!(a, b);
    }

    /// Bit-identical for f32 folders; bf16 matrices are multiplied in their stored form, which
    /// sums in another order.
    fn close_or_same(a: &[f32], b: &[f32], bf: bool) {
        if bf {
            assert!(a.iter().any(|v| v.abs() > 1e-4), "degenerate logits");
            quick(a, b, 1e-4);
        } else {
            assert_same(a, b);
        }
    }

    const V: usize = 24;
    const H: usize = 32;
    const TOKS: [usize; 7] = [3, 9, 1, 22, 5, 17, 2];

    fn transpose(d: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut o = vec![0.0; d.len()];
        for r in 0..rows {
            for c in 0..cols {
                o[c * rows + r] = d[r * cols + c];
            }
        }
        o
    }

    // ----------------------------------------------------------------------------------- DBRX
    fn dbrx_fx(bf: bool) -> (Fx, String) {
        let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 16);
        let json = format!(
            r#"{{"model_type":"dbrx","d_model":{H},"n_heads":{nh},"n_layers":{l},"max_seq_len":64,"vocab_size":{V},
            "attn_config":{{"kv_n_heads":{nkv},"clip_qkv":0.5,"rope_theta":50000.0}},
            "ffn_config":{{"ffn_hidden_size":{ff},"moe_num_experts":{e},"moe_top_k":2,"moe_normalize_expert_weights":1.0}}}}"#
        );
        let mut fx = Fx::new(bf);
        fx.both("transformer.wte.weight", "token_embd.weight", &[V, H], 0.8);
        fx.norm("transformer.norm_f.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.8);
        for i in 0..l {
            let (p, g) = (format!("transformer.blocks.{i}."), format!("blk.{i}."));
            fx.norm(
                &format!("{p}norm_attn_norm.norm_1.weight"),
                &format!("{g}attn_norm.weight"),
                H,
            );
            fx.norm(
                &format!("{p}norm_attn_norm.norm_2.weight"),
                &format!("{g}attn_output_norm.weight"),
                H,
            );
            fx.both(
                &format!("{p}norm_attn_norm.attn.Wqkv.weight"),
                &format!("{g}attn_qkv.weight"),
                &[(nh + 2 * nkv) * hd, H],
                0.6,
            );
            fx.both(
                &format!("{p}norm_attn_norm.attn.out_proj.weight"),
                &format!("{g}attn_output.weight"),
                &[H, nh * hd],
                0.6,
            );
            fx.both(
                &format!("{p}ffn.router.layer.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            // flat [E*ff, h] tensors, with and without a `.weight` suffix
            for (hn, gn, sfx) in [("w1", "gate", ""), ("v1", "up", ".weight")] {
                fx.both(
                    &format!("{p}ffn.experts.mlp.{hn}{sfx}"),
                    &format!("{g}ffn_{gn}_exps.weight"),
                    &[e * ff, H],
                    0.6,
                );
                let last = fx.gg.last_mut().unwrap();
                last.1 = vec![e, ff, H];
            }
            let w2 = fx.rnd(e * ff * H, 0.6);
            fx.hf(&format!("{p}ffn.experts.mlp.w2"), &[e * ff, H], w2.clone());
            let mut down = vec![];
            for x in 0..e {
                down.extend(transpose(&w2[x * ff * H..(x + 1) * ff * H], ff, H));
            }
            fx.gg(&format!("{g}ffn_down_exps.weight"), &[e, H, ff], down);
        }
        (fx, json)
    }

    #[test]
    fn dbrx_folder_equals_gguf() {
        for (bf, shards) in [(false, 1), (true, 3)] {
            let (fx, json) = dbrx_fx(bf);
            let (a, b, fam) = pair(&fx, &json, &TOKS, shards);
            assert_eq!(fam.arch, "dbrx");
            close_or_same(&a, &b, bf);
            let mut names: Vec<&str> = fam.source.names().collect();
            names.sort();
            assert!(names.contains(&"blk.1.ffn_down_exps.weight"));
        }
    }

    #[test]
    fn dbrx_refuses_other_expert_normalisations_and_missing_tensors() {
        let (fx, json) = dbrx_fx(false);
        let dir = tmpdir();
        write_st(
            &dir.join("model.safetensors"),
            &fx.hf.iter().collect::<Vec<_>>(),
            false,
        );
        let bad = json.replace(
            "\"moe_normalize_expert_weights\":1.0",
            "\"moe_normalize_expert_weights\":2.0",
        );
        let e = open_hf2(SafeTensors::open(&dir).unwrap(), &bad)
            .err()
            .unwrap();
        assert!(e.to_string().contains("moe_normalize"), "{e}");
        let dir = tmpdir();
        let part: Vec<&T> = fx
            .hf
            .iter()
            .filter(|t| !t.0.ends_with("ffn.router.layer.weight"))
            .collect();
        write_st(&dir.join("model.safetensors"), &part, false);
        let e = open_hf2(SafeTensors::open(&dir).unwrap(), &json)
            .err()
            .unwrap();
        assert!(e.to_string().contains("ffn_gate_inp"), "{e}");
    }

    // ------------------------------------------------------------------------ Phi-3.5-MoE
    #[test]
    fn phimoe_folder_equals_gguf() {
        for bf in [false, true] {
            let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 16);
            let json = format!(
                r#"{{"model_type":"phimoe","hidden_size":{H},"num_hidden_layers":{l},"num_attention_heads":{nh},
                "num_key_value_heads":{nkv},"intermediate_size":{ff},"num_local_experts":{e},"num_experts_per_tok":2,
                "max_position_embeddings":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,"vocab_size":{V},
                "rope_scaling":{{"type":"longrope","short_factor":[1.0,1.5,2.0,0.5],"long_factor":[2.0,2.0,2.0,2.0],
                "original_max_position_embeddings":32}}}}"#
            );
            let mut fx = Fx::new(bf);
            fx.both(
                "model.embed_tokens.weight",
                "token_embd.weight",
                &[V, H],
                0.8,
            );
            fx.norm("model.norm.weight", "output_norm.weight", H);
            fx.both("model.norm.bias", "output_norm.bias", &[H], 0.2);
            fx.both("lm_head.weight", "output.weight", &[V, H], 0.8);
            fx.both("lm_head.bias", "output.bias", &[V], 0.2);
            fx.gg("rope_factors_short.weight", &[4], vec![1.0, 1.5, 2.0, 0.5]);
            for i in 0..l {
                let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
                for (hn, gn) in [
                    ("input_layernorm", "attn_norm"),
                    ("post_attention_layernorm", "ffn_norm"),
                ] {
                    fx.norm(&format!("{p}{hn}.weight"), &format!("{g}{gn}.weight"), H);
                    fx.both(
                        &format!("{p}{hn}.bias"),
                        &format!("{g}{gn}.bias"),
                        &[H],
                        0.2,
                    );
                }
                for (hn, gn, rows) in [
                    ("q", "q", nh * hd),
                    ("k", "k", nkv * hd),
                    ("v", "v", nkv * hd),
                    ("o", "output", H),
                ] {
                    let shape = if hn == "o" { [H, nh * hd] } else { [rows, H] };
                    fx.both(
                        &format!("{p}self_attn.{hn}_proj.weight"),
                        &format!("{g}attn_{gn}.weight"),
                        &shape,
                        0.6,
                    );
                    fx.both(
                        &format!("{p}self_attn.{hn}_proj.bias"),
                        &format!("{g}attn_{gn}.bias"),
                        &[rows],
                        0.2,
                    );
                }
                fx.both(
                    &format!("{p}block_sparse_moe.gate.weight"),
                    &format!("{g}ffn_gate_inp.weight"),
                    &[e, H],
                    1.0,
                );
                for (hn, gn, sh) in [
                    ("w1", "gate", [ff, H]),
                    ("w3", "up", [ff, H]),
                    ("w2", "down", [H, ff]),
                ] {
                    let mut all = vec![];
                    for x in 0..e {
                        let d = fx.rnd(ff * H, 0.6);
                        fx.hf(
                            &format!("{p}block_sparse_moe.experts.{x}.{hn}.weight"),
                            &sh,
                            d.clone(),
                        );
                        all.extend(d);
                    }
                    fx.gg(&format!("{g}ffn_{gn}_exps.weight"), &[e, sh[0], sh[1]], all);
                }
            }
            let (a, b, fam) = pair(&fx, &json, &TOKS, 2);
            assert_eq!(fam.arch, "phimoe");
            close_or_same(&a, &b, bf);
            assert!(fam.source.has("rope_factors_long.weight"));
            // the short factors matter: a model without them gives other logits
            let mut plain = json.clone();
            plain = plain.replace("[1.0,1.5,2.0,0.5]", "[1.0,1.0,1.0,1.0]");
            let dir = tmpdir();
            write_st(
                &dir.join("model.safetensors"),
                &fx.hf.iter().collect::<Vec<_>>(),
                bf,
            );
            let m = load_hf2(
                SafeTensors::open(&dir).unwrap(),
                &plain,
                LoadOptions::default(),
            )
            .unwrap();
            let c = m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
            assert_ne!(c, a);
        }
    }

    // --------------------------------------------------------------------------------- Gemma 4
    /// `transposed`: fused expert tensors stored `[E, h, 2ff]` / `[E, ff, h]` (for `x @ W`).
    fn gemma_fx(transposed: bool, prefix: &str) -> (Fx, String) {
        let (l, e, ffe, ff, ple) = (4usize, 4usize, 24usize, 32usize, 4usize);
        let (hs, hf_, nh, nkvs, nkvf) = (8usize, 16usize, 4usize, 2usize, 1usize);
        let json = format!(
            r#"{{"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{H},
            "num_hidden_layers":{l},"num_attention_heads":{nh},"num_key_value_heads":{nkvs},
            "num_global_key_value_heads":{nkvf},"head_dim":{hs},"global_head_dim":{hf_},"intermediate_size":{ff},
            "sliding_window":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],
            "rope_parameters":{{"full_attention":{{"rope_type":"proportional","partial_rotary_factor":0.5,"rope_theta":1000000.0}},
            "sliding_attention":{{"rope_type":"default","rope_theta":10000.0}}}},
            "final_logit_softcapping":30.0,"hidden_size_per_layer_input":{ple},"num_kv_shared_layers":1,
            "num_experts":{e},"top_k_experts":2,"moe_intermediate_size":{ffe},"rms_norm_eps":1e-6,
            "max_position_embeddings":64,"vocab_size":40}}}}"#
        );
        let v = 40;
        let mut fx = Fx::new(false);
        fx.both(
            &format!("{prefix}embed_tokens.weight"),
            "token_embd.weight",
            &[v, H],
            0.8,
        );
        fx.norm(&format!("{prefix}norm.weight"), "output_norm.weight", H);
        fx.both(
            &format!("{prefix}embed_tokens_per_layer.weight"),
            "per_layer_token_embd.weight",
            &[v, l * ple],
            0.8,
        );
        fx.both(
            &format!("{prefix}per_layer_model_projection.weight"),
            "per_layer_model_proj.weight",
            &[l * ple, H],
            0.6,
        );
        fx.norm(
            &format!("{prefix}per_layer_projection_norm.weight"),
            "per_layer_proj_norm.weight",
            ple,
        );
        fx.gg(
            "rope_freqs.weight",
            &[hf_ / 2],
            (0..hf_ / 2)
                .map(|i| if i < 4 { 1.0 } else { 1e30 })
                .collect(),
        );
        for i in 0..l {
            let sliding = i % 2 == 0;
            let (hd, nkv) = if sliding { (hs, nkvs) } else { (hf_, nkvf) };
            let (p, g) = (format!("{prefix}layers.{i}."), format!("blk.{i}."));
            for (hn, gn) in [
                ("input_layernorm", "attn_norm"),
                ("post_attention_layernorm", "post_attention_norm"),
                ("pre_feedforward_layernorm", "ffn_norm"),
                ("post_feedforward_layernorm", "post_ffw_norm"),
            ] {
                fx.norm(&format!("{p}{hn}.weight"), &format!("{g}{gn}.weight"), H);
            }
            fx.both(
                &format!("{p}self_attn.q_proj.weight"),
                &format!("{g}attn_q.weight"),
                &[nh * hd, H],
                0.6,
            );
            fx.both(
                &format!("{p}self_attn.k_proj.weight"),
                &format!("{g}attn_k.weight"),
                &[nkv * hd, H],
                0.6,
            );
            if sliding {
                fx.both(
                    &format!("{p}self_attn.v_proj.weight"),
                    &format!("{g}attn_v.weight"),
                    &[nkv * hd, H],
                    0.6,
                );
            }
            fx.norm(
                &format!("{p}self_attn.q_norm.weight"),
                &format!("{g}attn_q_norm.weight"),
                hd,
            );
            fx.norm(
                &format!("{p}self_attn.k_norm.weight"),
                &format!("{g}attn_k_norm.weight"),
                hd,
            );
            fx.both(
                &format!("{p}self_attn.o_proj.weight"),
                &format!("{g}attn_output.weight"),
                &[H, nh * hd],
                0.6,
            );
            for (hn, gn, sh) in [
                ("gate", "gate", [ff, H]),
                ("up", "up", [ff, H]),
                ("down", "down", [H, ff]),
            ] {
                fx.both(
                    &format!("{p}mlp.{hn}_proj.weight"),
                    &format!("{g}ffn_{gn}.weight"),
                    &sh,
                    0.6,
                );
            }
            fx.both(
                &format!("{p}layer_scalar"),
                &format!("{g}layer_output_scale.weight"),
                &[1],
                0.1,
            );
            fx.both(
                &format!("{p}per_layer_input_gate.weight"),
                &format!("{g}inp_gate.weight"),
                &[ple, H],
                0.6,
            );
            fx.both(
                &format!("{p}per_layer_projection.weight"),
                &format!("{g}proj.weight"),
                &[H, ple],
                0.6,
            );
            fx.norm(
                &format!("{p}post_per_layer_input_norm.weight"),
                &format!("{g}post_norm.weight"),
                H,
            );
            if i % 2 == 1 {
                fx.both(
                    &format!("{p}router.proj.weight"),
                    &format!("{g}ffn_gate_inp.weight"),
                    &[e, H],
                    1.0,
                );
                fx.both(
                    &format!("{p}router.scale"),
                    &format!("{g}ffn_gate_inp.scale"),
                    &[H],
                    0.4,
                );
                fx.both(
                    &format!("{p}router.per_expert_scale"),
                    &format!("{g}ffn_down_exps.scale"),
                    &[e],
                    0.4,
                );
                for (hn, gn) in [
                    ("pre_feedforward_layernorm_2", "pre_ffw_norm_2"),
                    ("post_feedforward_layernorm_1", "post_ffw_norm_1"),
                    ("post_feedforward_layernorm_2", "post_ffw_norm_2"),
                ] {
                    fx.norm(&format!("{p}{hn}.weight"), &format!("{g}{gn}.weight"), H);
                }
                let gu = fx.rnd(e * 2 * ffe * H, 0.6);
                let dn = fx.rnd(e * H * ffe, 0.6);
                fx.gg(
                    &format!("{g}ffn_gate_up_exps.weight"),
                    &[e, 2 * ffe, H],
                    gu.clone(),
                );
                fx.gg(
                    &format!("{g}ffn_down_exps.weight"),
                    &[e, H, ffe],
                    dn.clone(),
                );
                if transposed {
                    let (mut tg, mut td) = (vec![], vec![]);
                    for x in 0..e {
                        tg.extend(transpose(
                            &gu[x * 2 * ffe * H..(x + 1) * 2 * ffe * H],
                            2 * ffe,
                            H,
                        ));
                        td.extend(transpose(&dn[x * H * ffe..(x + 1) * H * ffe], H, ffe));
                    }
                    fx.hf(&format!("{p}experts.gate_up_proj"), &[e, H, 2 * ffe], tg);
                    fx.hf(&format!("{p}experts.down_proj"), &[e, ffe, H], td);
                } else {
                    fx.hf(&format!("{p}experts.gate_up_proj"), &[e, 2 * ffe, H], gu);
                    fx.hf(&format!("{p}experts.down_proj"), &[e, H, ffe], dn);
                }
            }
        }
        (fx, json)
    }

    #[test]
    fn gemma4_folder_equals_gguf() {
        let toks: Vec<usize> = (0..9).map(|i| (i * 5 + 2) % 40).collect();
        for (transposed, prefix) in [
            (false, "model.language_model."),
            (true, "model."),
            (false, "language_model.model."),
        ] {
            let (fx, json) = gemma_fx(transposed, prefix);
            let (a, b, fam) = pair(&fx, &json, &toks, 1);
            assert_eq!(fam.arch, "gemma4");
            assert_same(&a, &b);
        }
    }

    #[test]
    fn gemma4_names_the_missing_tensor() {
        let (fx, json) = gemma_fx(false, "model.language_model.");
        let dir = tmpdir();
        let part: Vec<&T> = fx
            .hf
            .iter()
            .filter(|t| !t.0.contains("layers.1.pre_feedforward_layernorm."))
            .collect();
        write_st(&dir.join("model.safetensors"), &part, false);
        let e = open_hf2(SafeTensors::open(&dir).unwrap(), &json)
            .err()
            .unwrap();
        let s = e.to_string();
        assert!(
            s.contains("blk.1.ffn_norm.weight") && s.contains("pre_feedforward_layernorm"),
            "{s}"
        );
    }

    #[test]
    fn other_model_types_are_declined() {
        assert!(handles_hf2("dbrx") && handles_hf2("phimoe") && handles_hf2("gemma4_text"));
        assert!(!handles_hf2("llama") && !handles_hf2("gpt_oss"));
        let dir = tmpdir();
        write_st(&dir.join("model.safetensors"), &[], false);
        let r = open_hf2(
            SafeTensors::open(&dir).unwrap(),
            r#"{"model_type":"llama"}"#,
        );
        assert!(matches!(r, Err(FamilyError::Unsupported(_))));
    }
}
