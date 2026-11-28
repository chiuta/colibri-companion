//! Hugging Face safetensors folders for the own-model families that otherwise read only GGUF.
//!
//! The families in `gptoss`, `t5`, `minimax`, `deepseek`, `llama4`, `grok`, `hunyuan` and `ernie`
//! ask their weight source for GGUF tensor names (`blk.3.attn_q.weight`, `token_embd.weight`,
//! `blk.3.ffn_gate_exps.weight`, ...) and are configured from GGUF metadata (`Config::from_gguf`).
//! This module offers the same two things on top of a `config.json` and a [`SafeTensors`] folder
//! (single file or sharded with `model.safetensors.index.json`), so the family modules run
//! unchanged:
//!
//! * [`HfAsGguf`] is a [`TensorSource`] + [`RangeSource`] that translates the GGUF names to the
//!   Hugging Face ones. One-to-one tensors are passed through (including the stored BF16 / F16
//!   bytes, so big matrices stay half-size in memory). Stacked expert tensors are *virtual*: an
//!   expert is assembled only when a range of it is read, either from per-expert HF tensors
//!   (`experts.N.w1.weight`, ...) or by transposing / de-interleaving one expert's slice of a fused
//!   HF tensor (`gate_up_proj` of gpt-oss and Llama 4).
//! * [`open_hf_family`] converts `config.json` into a [`Gguf`] holding the metadata keys the
//!   `from_gguf` functions read (no tensors; `Gguf` is a plain struct), and returns both together.
//!   [`load_hf_family`] goes on to build the [`AnyModel`].
//!
//! RoPE row order: none of the supported families needs the q/k rows permuted. gpt-oss, MiniMax,
//! Hunyuan and Grok rotate halves like the Hugging Face code does; Llama 4, Ernie 4.5 and DeepSeek
//! rotate adjacent pairs and the Hugging Face checkpoints are stored in exactly that layout (the
//! llama.cpp converters do not permute them either).
//!
//! Written from the published checkpoint layouts. Checked on tiny synthetic folders against the same
//! weights written as GGUF (identical logits); **not** run on a real checkpoint.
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
/// The stored form of unit `u`, when it is a plain HF tensor (`mmap` as in `read_raw`).
type MakeRaw =
    Box<dyn Fn(&SafeTensors, usize, bool) -> Result<Option<RawTensor>, LoadError> + Send + Sync>;

enum Src {
    /// The same data under a Hugging Face name.
    Alias(String),
    /// `count` units of `unit` elements each, built on demand.
    Units {
        count: usize,
        unit: usize,
        make: Make,
        raw: Option<MakeRaw>,
    },
}
struct Entry {
    /// row-major shape, as the family would see it in a GGUF
    shape: Vec<u64>,
    src: Src,
}

/// A safetensors folder presented under GGUF tensor names.
pub struct HfAsGguf {
    st: SafeTensors,
    map: HashMap<String, Entry>,
}

impl HfAsGguf {
    /// The GGUF names this adapter serves (for diagnostics and tests).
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

impl TensorSource for HfAsGguf {
    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
    fn read(&self, name: &str) -> Result<Vec<f32>, LoadError> {
        match &self.entry(name)?.src {
            Src::Alias(h) => self.st.read(h),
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
            Src::Alias(h) => self.st.read_raw(h, mmap),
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
                    Src::Alias(h) => stored.get(h).map_or(DType::F32, |i| i.dtype),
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

impl RangeSource for HfAsGguf {
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, MoeError> {
        let e = self
            .map
            .get(name)
            .ok_or_else(|| MoeError::Missing(name.into()))?;
        match &e.src {
            Src::Alias(h) => self.st.read_range(h, start, len),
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
            Src::Alias(h) => self.st.read_range_raw(h, start, rows, cols, mmap),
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

/// Collects the name map while a family's translation runs.
struct B {
    shapes: HashMap<String, Vec<u64>>,
    map: HashMap<String, Entry>,
    /// HF tensors the safetensors reader serves as engine MXFP4 (gpt-oss `*_blocks` + `*_scales`)
    mx: std::collections::HashSet<String>,
}

#[derive(Clone, Copy)]
enum Layout {
    /// gate in even columns, up in odd ones (gpt-oss)
    Interleaved,
    /// gate in the first half, up in the second (Llama 4)
    Halves,
}

impl B {
    fn new(st: &SafeTensors) -> B {
        B {
            shapes: st.infos().into_iter().map(|i| (i.name, i.dims)).collect(),
            map: HashMap::new(),
            mx: st
                .infos()
                .into_iter()
                .filter(|i| i.dtype == DType::MXFP4)
                .map(|i| i.name)
                .collect(),
        }
    }
    fn has(&self, hf: &str) -> bool {
        self.shapes.contains_key(hf)
    }
    fn shape(&self, hf: &str) -> Option<&Vec<u64>> {
        self.shapes.get(hf)
    }
    fn alias(&mut self, g: &str, hf: &str) -> bool {
        match self.shapes.get(hf) {
            Some(s) => {
                let e = Entry {
                    shape: s.clone(),
                    src: Src::Alias(hf.into()),
                };
                self.map.insert(g.into(), e);
                true
            }
            None => false,
        }
    }
    /// The first Hugging Face name of `hf` that exists.
    fn alias_any(&mut self, g: &str, hf: &[String]) -> bool {
        hf.iter().any(|h| self.alias(g, h))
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
        let count = shape[0];
        self.map.insert(
            g.into(),
            Entry {
                shape: shape.iter().map(|d| *d as u64).collect(),
                src: Src::Units {
                    count,
                    unit: shape[1..].iter().product(),
                    make,
                    raw: None,
                },
            },
        );
    }
    /// Gate (`part` 0) or up (`part` 1) matrices `[experts, ff, h]` out of a fused HF tensor
    /// `[experts, h, 2*ff]` (the activations are `x @ W`, so the matrices are transposed).
    fn fused_gate_up(
        &mut self,
        g: &str,
        hf: &str,
        dims: (usize, usize, usize),
        part: usize,
        l: Layout,
    ) {
        let (e, h, ff) = dims;
        let hf = hf.to_string();
        self.units(
            g,
            &[e, ff, h],
            Box::new(move |st, u| {
                let v = st
                    .read_range(&hf, u * h * 2 * ff, h * 2 * ff)
                    .map_err(lerr)?;
                let mut out = vec![0.0; ff * h];
                for i in 0..h {
                    for f in 0..ff {
                        let c = col(l, part, f, ff);
                        out[f * h + i] = v[i * 2 * ff + c];
                    }
                }
                Ok(out)
            }),
        );
    }
    /// Gate (`part` 0) or up (`part` 1) matrices `[experts, ff, h]` out of a fused MXFP4 tensor whose
    /// rows are already `[experts, 2*ff, h]` with gate and up rows interleaved (gpt-oss `gate_up_proj`
    /// stored as `_blocks` / `_scales`). Whole rows are copied, still quantised.
    fn fused_gate_up_mx(&mut self, g: &str, hf: &str, dims: (usize, usize, usize), part: usize) {
        let (e, h, ff) = dims;
        let rb = h / 32 * 17;
        let (h1, h2) = (hf.to_string(), hf.to_string());
        let pick = move |bytes: &[u8]| -> Vec<u8> {
            (0..ff)
                .flat_map(|f| {
                    let r = 2 * f + part;
                    bytes[r * rb..(r + 1) * rb].iter().copied()
                })
                .collect()
        };
        let unit = ff * h;
        let make: Make = Box::new(move |st, u| {
            let v = st.read_range(&h1, u * 2 * unit, 2 * unit).map_err(lerr)?;
            let mut out = Vec::with_capacity(unit);
            for f in 0..ff {
                let r = 2 * f + part;
                out.extend_from_slice(&v[r * h..(r + 1) * h]);
            }
            Ok(out)
        });
        let raw: MakeRaw = Box::new(move |st, u, mmap| {
            let r = st
                .read_range_raw(&h2, u * 2 * unit, 2 * ff, h, mmap)
                .map_err(lerr)?;
            Ok(r.filter(|r| r.dtype == DType::MXFP4).map(|r| RawTensor {
                dtype: DType::MXFP4,
                rows: ff,
                cols: h,
                bytes: crate::model::Bytes::owned(pick(r.bytes.as_slice())),
            }))
        });
        self.map.insert(
            g.into(),
            Entry {
                shape: vec![e as u64, ff as u64, h as u64],
                src: Src::Units {
                    count: e,
                    unit,
                    make,
                    raw: Some(raw),
                },
            },
        );
    }
    /// Gate or up biases `[experts, ff]` out of a fused `[experts, 2*ff]` tensor.
    fn fused_bias(&mut self, g: &str, hf: &str, dims: (usize, usize), part: usize, l: Layout) {
        let (e, ff) = dims;
        let hf = hf.to_string();
        self.units(
            g,
            &[e, ff],
            Box::new(move |st, u| {
                let v = st.read_range(&hf, u * 2 * ff, 2 * ff).map_err(lerr)?;
                Ok((0..ff).map(|f| v[col(l, part, f, ff)]).collect())
            }),
        );
    }
    /// Down matrices `[experts, h, ff]` out of HF `[experts, ff, h]`.
    fn transposed(&mut self, g: &str, hf: &str, dims: (usize, usize, usize)) {
        let (e, ff, h) = dims;
        let hf = hf.to_string();
        self.units(
            g,
            &[e, h, ff],
            Box::new(move |st, u| {
                let v = st.read_range(&hf, u * ff * h, ff * h).map_err(lerr)?;
                let mut out = vec![0.0; h * ff];
                for f in 0..ff {
                    for o in 0..h {
                        out[o * ff + f] = v[f * h + o];
                    }
                }
                Ok(out)
            }),
        );
    }
}

fn col(l: Layout, part: usize, f: usize, ff: usize) -> usize {
    match l {
        Layout::Interleaved => 2 * f + part,
        Layout::Halves => part * ff + f,
    }
}

// ------------------------------------------------------------------------- config.json access

struct Cfg<'a> {
    /// `text_config` when there is one, else the whole file
    root: &'a J,
    top: &'a J,
}
impl Cfg<'_> {
    fn raw(&self, k: &str) -> Option<&J> {
        [self.root, self.top]
            .into_iter()
            .filter_map(|o| o.get(k))
            .find(|v| !v.is_null())
    }
    /// A number, or the first of a list of numbers (Hunyuan stores per-layer lists).
    fn f(&self, k: &str) -> Option<f64> {
        match self.raw(k)? {
            J::Array(a) => a.first()?.as_f64(),
            v => v.as_f64(),
        }
    }
    fn u(&self, k: &str) -> Option<u64> {
        self.f(k).filter(|v| *v >= 0.0).map(|v| v as u64)
    }
    fn need(&self, k: &str) -> R<u64> {
        self.u(k)
            .filter(|v| *v > 0)
            .ok_or_else(|| FamilyError::Config(format!("config.json has no `{k}`")))
    }
    fn b(&self, k: &str) -> Option<bool> {
        self.raw(k)?.as_bool()
    }
    fn s(&self, k: &str) -> Option<&str> {
        self.raw(k)?.as_str()
    }
    fn rope(&self) -> Option<&J> {
        self.raw("rope_scaling")
            .or_else(|| self.raw("rope_parameters"))
            .filter(|v| v.is_object())
    }
    fn theta(&self, default: f64) -> f64 {
        self.f("rope_theta")
            .or_else(|| self.rope().and_then(|r| r.get("rope_theta")?.as_f64()))
            .unwrap_or(default)
    }
    fn heads(&self) -> R<(usize, usize, usize, usize)> {
        let hidden = self.need("hidden_size")? as usize;
        let heads = self.need("num_attention_heads")? as usize;
        let kv = self
            .u("num_key_value_heads")
            .filter(|v| *v > 0)
            .map_or(heads, |v| v as usize);
        let hd = self
            .u("head_dim")
            .filter(|v| *v > 0)
            .map_or(hidden / heads, |v| v as usize);
        Ok((hidden, heads, kv, hd))
    }
}
fn rope_f(r: &J, k: &str) -> Option<f64> {
    r.get(k)?.as_f64()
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
    fn b(&mut self, k: &str, v: bool) {
        self.m.insert(self.key(k), Value::Bool(v));
    }
    fn s(&mut self, k: &str, v: &str) {
        self.m.insert(self.key(k), Value::Str(v.into()));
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

// ---------------------------------------------------------------------------- shared pieces

/// The first prefix under which `tail` exists.
fn find_prefix(b: &B, cands: &[&str], tail: &str) -> Option<String> {
    cands
        .iter()
        .find(|p| b.has(&format!("{p}{tail}")))
        .map(|p| (*p).to_string())
}

/// Embedding, final norm and (untied) head of a decoder whose layers live under `p`
/// (`model.`, `language_model.model.`, ...).
fn llama_io(b: &mut B, p: &str) -> R<()> {
    if !b.alias("token_embd.weight", &format!("{p}embed_tokens.weight")) {
        return cfg_err(format!("{p}embed_tokens.weight is not in the folder"));
    }
    b.alias("output_norm.weight", &format!("{p}norm.weight"));
    let top = p.strip_suffix("model.").unwrap_or(p);
    b.alias_any(
        "output.weight",
        &[
            format!("{top}lm_head.weight"),
            "lm_head.weight".into(),
            "language_model.lm_head.weight".into(),
        ],
    );
    Ok(())
}

/// Norms and the four attention projections (with biases when stored) of layer `i`.
fn attn_llama(b: &mut B, g: &str, p: &str) {
    b.alias(
        &format!("{g}attn_norm.weight"),
        &format!("{p}input_layernorm.weight"),
    );
    b.alias(
        &format!("{g}ffn_norm.weight"),
        &format!("{p}post_attention_layernorm.weight"),
    );
    for (gn, hn) in [
        ("attn_q", "q_proj"),
        ("attn_k", "k_proj"),
        ("attn_v", "v_proj"),
        ("attn_output", "o_proj"),
    ] {
        for t in ["weight", "bias"] {
            b.alias(&format!("{g}{gn}.{t}"), &format!("{p}self_attn.{hn}.{t}"));
        }
    }
}

/// A gated feed-forward under `hf` (`...mlp.`, `...shared_experts.`) as `ffn_{gate,up,down}{sfx}`.
fn gated_mlp(b: &mut B, g: &str, hf: &str, sfx: &str) {
    for (gn, hn) in [
        ("gate", "gate_proj"),
        ("up", "up_proj"),
        ("down", "down_proj"),
    ] {
        b.alias(
            &format!("{g}ffn_{gn}{sfx}.weight"),
            &format!("{hf}{hn}.weight"),
        );
    }
}

/// Routed experts stored one tensor each: `{hf}{e}.{gate}.weight` and so on.
fn stack_experts(b: &mut B, g: &str, hf: &str, names: [&str; 3], experts: usize) -> R<bool> {
    let mut all = true;
    for (gn, hn) in ["gate", "up", "down"].into_iter().zip(names) {
        all &= b.stack(
            &format!("{g}ffn_{gn}_exps.weight"),
            (0..experts)
                .map(|e| format!("{hf}{e}.{hn}.weight"))
                .collect(),
        )?;
    }
    Ok(all)
}

// ---------------------------------------------------------------------------------- families

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    GptOss,
    T5,
    MiniMax,
    DeepSeek,
    Llama4,
    Hunyuan,
    Ernie,
    Grok,
}

fn kind_of(top: &J) -> Option<Kind> {
    let root = top
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(top);
    let mts = [root, top]
        .into_iter()
        .filter_map(|o| o.get("model_type")?.as_str());
    for mt in mts {
        let k = match mt {
            "gpt_oss" => Kind::GptOss,
            "t5" | "mt5" | "umt5" => Kind::T5,
            "minimax_m2" | "minimax-m2" => Kind::MiniMax,
            "deepseek_v2" | "deepseek_v3" | "kimi_k2" => Kind::DeepSeek,
            "llama4" | "llama4_text" => Kind::Llama4,
            "hunyuan_v1_moe" => Kind::Hunyuan,
            "ernie4_5_moe" | "ernie4_5" => Kind::Ernie,
            "grok-1" | "grok_1" | "grok1" => Kind::Grok,
            _ => continue,
        };
        return Some(k);
    }
    None
}

/// Whether [`open_hf_family`] knows this `model_type` of a `config.json`.
pub fn handles_hf(model_type: &str) -> bool {
    kind_of(&serde_json::json!({ "model_type": model_type })).is_some()
}

/// What [`open_hf_family`] produces: the architecture name a GGUF of the model would carry, the
/// tensors under GGUF names and the matching metadata.
pub struct HfFamily {
    pub arch: String,
    pub source: HfAsGguf,
    pub gguf: Gguf,
}

/// Translate a safetensors folder and its `config.json` for one of the supported families.
/// `Err(Unsupported)` when the `model_type` is not one of them (the caller then goes on with its
/// other loaders), `Err(Config)` / `Err(Load)` when it is but the files do not fit.
pub fn open_hf_family(st: SafeTensors, config_json: &str) -> R<HfFamily> {
    let top: J = serde_json::from_str(config_json)
        .map_err(|e| FamilyError::Config(format!("config.json: {e}")))?;
    if !top.is_object() {
        return cfg_err("config.json is not a JSON object");
    }
    let Some(kind) = kind_of(&top) else {
        return Err(FamilyError::Unsupported(
            "model_type is not handled by the Hugging Face adapter".into(),
        ));
    };
    let root = top
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(&top);
    let c = Cfg { root, top: &top };
    let mut b = B::new(&st);
    let meta = match kind {
        Kind::GptOss => gptoss(&mut b, &c)?,
        Kind::T5 => t5(&mut b, &c)?,
        Kind::MiniMax => minimax(&mut b, &c)?,
        Kind::DeepSeek => deepseek(&mut b, &c)?,
        Kind::Llama4 => llama4(&mut b, &c)?,
        Kind::Hunyuan => hunyuan(&mut b, &c)?,
        Kind::Ernie => ernie(&mut b, &c)?,
        Kind::Grok => grok(&mut b, &c)?,
    };
    let arch = meta.arch.clone();
    Ok(HfFamily {
        arch,
        source: HfAsGguf { st, map: b.map },
        gguf: meta.gguf(),
    })
}

/// [`open_hf_family`] followed by the family's own `Config::from_gguf` and `load`.
pub fn load_hf_family(st: SafeTensors, config_json: &str, opts: LoadOptions) -> R<AnyModel> {
    let HfFamily {
        arch,
        source,
        gguf: g,
    } = open_hf_family(st, config_json)?;
    let ce = |e: &dyn std::fmt::Display| FamilyError::Config(e.to_string());
    let le = |e: &dyn std::fmt::Display| FamilyError::Load(e.to_string());
    if crate::t5::handles(&arch) {
        let cfg = crate::t5::T5Config::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::t5::T5Model::load(cfg, &source, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::T5(Box::new(m)));
    }
    let src: Arc<dyn WeightFile> = Arc::new(source);
    if crate::gptoss::handles(&arch) {
        let cfg = crate::gptoss::GptOssConfig::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::gptoss::GptOssModel::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::GptOss(Box::new(m)));
    }
    if crate::minimax::handles(&arch) {
        let cfg = crate::minimax::MiniMaxConfig::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::minimax::MiniMaxModel::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::MiniMax(Box::new(m)));
    }
    if crate::deepseek::handles(&arch) {
        let cfg = crate::deepseek::DeepSeekConfig::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::deepseek::DeepSeekModel::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::DeepSeek(Box::new(m)));
    }
    if crate::llama4::handles(&arch) {
        let cfg = crate::llama4::Llama4Config::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::llama4::Llama4Model::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Llama4(Box::new(m)));
    }
    if crate::grok::handles(&arch) {
        let cfg = crate::grok::GrokConfig::from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::grok::GrokModel::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Grok(Box::new(m)));
    }
    if crate::hunyuan::handles(&arch) {
        let cfg = crate::hunyuan::config_from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::hunyuan::MoeDecoder::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Hunyuan(Box::new(m)));
    }
    if crate::ernie::handles(&arch) {
        let cfg = crate::ernie::config_from_gguf(&g).map_err(|e| ce(&e))?;
        let m = crate::hunyuan::MoeDecoder::load(cfg, &src, opts).map_err(|e| le(&e))?;
        return Ok(AnyModel::Ernie(Box::new(m)));
    }
    Err(FamilyError::Unsupported(format!(
        "no loader for architecture `{arch}`"
    )))
}

// -------------------------------------------------------------------------------- gpt-oss

fn gptoss(b: &mut B, c: &Cfg) -> R<Meta> {
    let (hidden, heads, kv, hd) = c.heads()?;
    let layers = c.need("num_hidden_layers")? as usize;
    let experts = c.need("num_local_experts")? as usize;
    let ff = c.need("intermediate_size")? as usize;
    if let Some(t) = c.raw("layer_types").and_then(J::as_array) {
        let ok = t.iter().enumerate().all(|(i, v)| {
            v.as_str()
                == Some(if i % 2 == 0 {
                    "sliding_attention"
                } else {
                    "full_attention"
                })
        });
        if !ok {
            return Err(FamilyError::Unsupported(
                "gpt-oss layer_types other than alternating sliding / full attention".into(),
            ));
        }
    }
    let mut m = Meta::new("gpt-oss");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv as u64);
    m.u("attention.key_length", hd as u64);
    m.u("expert_count", experts as u64);
    m.u("expert_used_count", c.need("num_experts_per_tok")?);
    m.u("expert_feed_forward_length", ff as u64);
    m.ou("context_length", c.u("max_position_embeddings"));
    m.ou("attention.sliding_window", c.u("sliding_window"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.f("rope.freq_base", c.theta(150_000.0));
    if let Some(r) = c.rope() {
        m.of("rope.scaling.factor", rope_f(r, "factor"));
        m.ou(
            "rope.scaling.original_context_length",
            rope_f(r, "original_max_position_embeddings").map(|v| v as u64),
        );
    }
    let p = find_prefix(b, &["model."], "embed_tokens.weight").ok_or_else(|| {
        FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
    })?;
    llama_io(b, &p)?;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        attn_llama(b, &g, &l);
        // the module prefers post_attention_norm.weight, which is the same HF tensor
        b.alias(
            &format!("{g}post_attention_norm.weight"),
            &format!("{l}post_attention_layernorm.weight"),
        );
        b.map.remove(&format!("{g}ffn_norm.weight"));
        b.alias(
            &format!("{g}attn_sinks.weight"),
            &format!("{l}self_attn.sinks"),
        );
        b.alias(
            &format!("{g}ffn_gate_inp.weight"),
            &format!("{l}mlp.router.weight"),
        );
        b.alias(
            &format!("{g}ffn_gate_inp.bias"),
            &format!("{l}mlp.router.bias"),
        );
        let ex = format!("{l}mlp.experts.");
        let gu = format!("{ex}gate_up_proj");
        if b.mx.contains(&gu) {
            // MXFP4 checkpoint: rows are [experts, 2 * ff, hidden] (out-major), no transposing needed
            let dn = format!("{ex}down_proj");
            let ok = matches!(b.shape(&gu), Some(s) if s[..] == [experts as u64, 2 * ff as u64, hidden as u64])
                && b.mx.contains(&dn)
                && matches!(b.shape(&dn), Some(s) if s[..] == [experts as u64, hidden as u64, ff as u64])
                && hidden % 32 == 0;
            if !ok {
                return cfg_err(format!(
                    "{gu} / {dn} are not MXFP4 [experts, 2 * intermediate_size, hidden] / [experts, hidden, intermediate_size] with hidden a multiple of 32"
                ));
            }
            for (part, n) in ["gate", "up"].into_iter().enumerate() {
                b.fused_gate_up_mx(
                    &format!("{g}ffn_{n}_exps.weight"),
                    &gu,
                    (experts, hidden, ff),
                    part,
                );
                b.fused_bias(
                    &format!("{g}ffn_{n}_exps.bias"),
                    &format!("{gu}_bias"),
                    (experts, ff),
                    part,
                    Layout::Interleaved,
                );
            }
            b.alias(&format!("{g}ffn_down_exps.weight"), &dn);
            b.alias(
                &format!("{g}ffn_down_exps.bias"),
                &format!("{ex}down_proj_bias"),
            );
            continue;
        }
        match b.shape(&gu) {
            Some(s) if s.len() == 3 && s[0] as usize == experts && s[2] as usize == 2 * ff => {
                let h = s[1] as usize;
                for (part, n) in ["gate", "up"].into_iter().enumerate() {
                    b.fused_gate_up(
                        &format!("{g}ffn_{n}_exps.weight"),
                        &gu,
                        (experts, h, ff),
                        part,
                        Layout::Interleaved,
                    );
                    b.fused_bias(
                        &format!("{g}ffn_{n}_exps.bias"),
                        &format!("{gu}_bias"),
                        (experts, ff),
                        part,
                        Layout::Interleaved,
                    );
                }
                b.transposed(
                    &format!("{g}ffn_down_exps.weight"),
                    &format!("{ex}down_proj"),
                    (experts, ff, h),
                );
                b.alias(
                    &format!("{g}ffn_down_exps.bias"),
                    &format!("{ex}down_proj_bias"),
                );
            }
            _ => {
                return cfg_err(format!(
                    "{gu} is missing or not [experts, hidden, 2 * intermediate_size]"
                ));
            }
        }
    }
    Ok(m)
}

// ------------------------------------------------------------------------------------- T5

fn t5(b: &mut B, c: &Cfg) -> R<Meta> {
    // `dense_act_fn` is the exact activation; else `feed_forward_proj` (`relu`, `gelu`,
    // `gated-gelu` = tanh gelu, `gated-silu`, ...). Gating itself follows the tensors (wi_0/wi_1).
    let proj = c.s("feed_forward_proj").unwrap_or("relu");
    let act = c.s("dense_act_fn").unwrap_or(proj);
    if crate::t5::Act::parse(act).is_none() {
        return Err(FamilyError::Unsupported(format!(
            "T5 activation `{act}` (relu, gelu, gelu_new, silu)"
        )));
    }
    let enc_layers = c.need("num_layers")? as usize;
    let dec_present = b.has("decoder.block.0.layer.0.SelfAttention.q.weight");
    let dec_layers = if dec_present {
        c.u("num_decoder_layers")
            .filter(|v| *v > 0)
            .map_or(enc_layers, |v| v as usize)
    } else {
        0
    };
    let mut m = Meta::new(if dec_present { "t5" } else { "t5encoder" });
    m.u("block_count", enc_layers as u64);
    if dec_present {
        m.u("decoder_block_count", dec_layers as u64);
    }
    m.u("embedding_length", c.need("d_model")?);
    m.u("attention.head_count", c.need("num_heads")?);
    m.u("feed_forward_length", c.need("d_ff")?);
    m.u("attention.key_length", c.need("d_kv")?);
    m.u("attention.value_length", c.need("d_kv")?);
    m.ou(
        "attention.relative_buckets_count",
        c.u("relative_attention_num_buckets"),
    );
    m.of("attention.layer_norm_epsilon", c.f("layer_norm_epsilon"));
    m.u("context_length", c.u("n_positions").unwrap_or(512));
    m.s("feed_forward_activation", act);
    m.u(
        "decoder_start_token_id",
        c.u("decoder_start_token_id").unwrap_or(0),
    );
    if !(b.alias("token_embd.weight", "shared.weight")
        || b.alias("token_embd.weight", "encoder.embed_tokens.weight"))
    {
        return cfg_err("neither shared.weight nor encoder.embed_tokens.weight is in the folder");
    }
    // the original T5 ties the head to the embedding and rescales it; the module does that when
    // there is no output.weight, so a duplicate lm_head in a tied model must stay hidden
    let tied = c.b("tie_word_embeddings").unwrap_or(true);
    if !tied {
        b.alias("output.weight", "lm_head.weight");
    }
    let sides: &[(&str, &str, usize)] = if dec_present {
        &[
            ("encoder", "enc", enc_layers),
            ("decoder", "dec", dec_layers),
        ]
    } else {
        &[("encoder", "enc", enc_layers)]
    };
    for &(side, gs, n) in sides {
        let dec = side == "decoder";
        for i in 0..n {
            let l = |k: usize| format!("{side}.block.{i}.layer.{k}.");
            let g = |t: &str| format!("{gs}.blk.{i}.{t}");
            let mut attn = |layer: usize, kind: &str, q: &str| {
                for (gn, hn) in [("q", "q"), ("k", "k"), ("v", "v"), ("o", "o")] {
                    b.alias(
                        &g(&format!("{q}_{gn}.weight")),
                        &format!("{}{kind}.{hn}.weight", l(layer)),
                    );
                }
                b.alias(
                    &g(&format!("{q}_norm.weight")),
                    &format!("{}layer_norm.weight", l(layer)),
                );
            };
            attn(0, "SelfAttention", "attn");
            if dec {
                attn(1, "EncDecAttention", "cross_attn");
            }
            let f = l(if dec { 2 } else { 1 });
            b.alias(&g("ffn_norm.weight"), &format!("{f}layer_norm.weight"));
            if b.has(&format!("{f}DenseReluDense.wi_0.weight")) {
                b.alias(
                    &g("ffn_gate.weight"),
                    &format!("{f}DenseReluDense.wi_0.weight"),
                );
                b.alias(
                    &g("ffn_up.weight"),
                    &format!("{f}DenseReluDense.wi_1.weight"),
                );
            } else {
                b.alias(&g("ffn_up.weight"), &format!("{f}DenseReluDense.wi.weight"));
            }
            b.alias(
                &g("ffn_down.weight"),
                &format!("{f}DenseReluDense.wo.weight"),
            );
        }
        // one table in block 0 (T5, mT5) or one in every block (UMT5)
        for i in 0..n {
            b.alias(
                &format!("{gs}.blk.{i}.attn_rel_b.weight"),
                &format!("{side}.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight"),
            );
        }
        b.alias(
            &format!("{gs}.output_norm.weight"),
            &format!("{side}.final_layer_norm.weight"),
        );
    }
    Ok(m)
}

// ---------------------------------------------------------------------------------- MiniMax

fn minimax(b: &mut B, c: &Cfg) -> R<Meta> {
    let (hidden, heads, kv, hd) = c.heads()?;
    let layers = c.need("num_hidden_layers")? as usize;
    let experts = c.need("num_local_experts")? as usize;
    let mut m = Meta::new("minimax-m2");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv as u64);
    m.u("attention.key_length", hd as u64);
    m.ou("rope.dimension_count", c.u("rotary_dim"));
    m.ou("context_length", c.u("max_position_embeddings"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.u("expert_count", experts as u64);
    m.u("expert_used_count", c.need("num_experts_per_tok")?);
    m.u("expert_feed_forward_length", c.need("intermediate_size")?);
    m.f("rope.freq_base", c.theta(5_000_000.0));
    m.u(
        "expert_gating_func",
        if c.s("scoring_func") == Some("softmax") {
            1
        } else {
            2
        },
    );
    m.u("expert_weights_norm", 1);
    let p = find_prefix(b, &["model."], "embed_tokens.weight").ok_or_else(|| {
        FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
    })?;
    llama_io(b, &p)?;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        attn_llama(b, &g, &l);
        b.alias(
            &format!("{g}attn_q_norm.weight"),
            &format!("{l}self_attn.q_norm.weight"),
        );
        b.alias(
            &format!("{g}attn_k_norm.weight"),
            &format!("{l}self_attn.k_norm.weight"),
        );
        let moe = format!("{l}block_sparse_moe.");
        b.alias(
            &format!("{g}ffn_gate_inp.weight"),
            &format!("{moe}gate.weight"),
        );
        b.alias(
            &format!("{g}exp_probs_b.bias"),
            &format!("{moe}e_score_correction_bias"),
        );
        if !stack_experts(
            b,
            &g,
            &format!("{moe}experts."),
            ["w1", "w3", "w2"],
            experts,
        )? {
            return cfg_err(format!(
                "{moe}experts.N.w1/w2/w3.weight are not all in the folder"
            ));
        }
    }
    Ok(m)
}

// --------------------------------------------------------------------------------- DeepSeek

fn deepseek(b: &mut B, c: &Cfg) -> R<Meta> {
    let hidden = c.need("hidden_size")?;
    let layers = c.need("num_hidden_layers")? as usize;
    let (nope, rope) = (c.need("qk_nope_head_dim")?, c.need("qk_rope_head_dim")?);
    let dense_lead = (c.u("first_k_dense_replace").unwrap_or(0) as usize).min(layers);
    if c.u("moe_layer_freq").is_some_and(|f| f > 1) {
        return Err(FamilyError::Unsupported("moe_layer_freq above 1".into()));
    }
    let experts = c.u("n_routed_experts").unwrap_or(0) as usize;
    let mut m = Meta::new("deepseek2");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden);
    m.u("attention.head_count", c.need("num_attention_heads")?);
    m.u("rope.dimension_count", rope);
    m.u("attention.kv_lora_rank", c.need("kv_lora_rank")?);
    m.ou(
        "attention.q_lora_rank",
        c.u("q_lora_rank").filter(|v| *v > 0),
    );
    m.u("attention.key_length", nope + rope);
    m.u("attention.value_length", c.need("v_head_dim")?);
    m.ou("context_length", c.u("max_position_embeddings"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.f("rope.freq_base", c.theta(10_000.0));
    m.u("leading_dense_block_count", dense_lead as u64);
    m.ou("feed_forward_length", c.u("intermediate_size"));
    if experts > 0 {
        m.u("expert_count", experts as u64);
        m.u("expert_used_count", c.need("num_experts_per_tok")?);
        m.u(
            "expert_feed_forward_length",
            c.need("moe_intermediate_size")?,
        );
        m.ou("expert_shared_count", c.u("n_shared_experts"));
        m.ou("expert_group_count", c.u("n_group").filter(|v| *v > 0));
        m.ou(
            "expert_group_used_count",
            c.u("topk_group").filter(|v| *v > 0),
        );
        m.u(
            "expert_gating_func",
            if c.s("scoring_func") == Some("sigmoid") {
                2
            } else {
                1
            },
        );
        m.b(
            "expert_weights_norm",
            c.b("norm_topk_prob").unwrap_or(false),
        );
        m.of("expert_weights_scale", c.f("routed_scaling_factor"));
    }
    if let Some(r) = c.rope()
        && let Some(f) = rope_f(r, "factor").filter(|f| *f > 1.0)
    {
        m.f("rope.scaling.factor", f);
        m.s("rope.scaling.type", "yarn");
        m.ou(
            "rope.scaling.original_context_length",
            rope_f(r, "original_max_position_embeddings").map(|v| v as u64),
        );
        m.f(
            "rope.scaling.yarn_log_multiplier",
            rope_f(r, "mscale_all_dim").unwrap_or(0.0),
        );
    }
    let p = find_prefix(b, &["model."], "embed_tokens.weight").ok_or_else(|| {
        FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
    })?;
    llama_io(b, &p)?;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        b.alias(
            &format!("{g}attn_norm.weight"),
            &format!("{l}input_layernorm.weight"),
        );
        b.alias(
            &format!("{g}ffn_norm.weight"),
            &format!("{l}post_attention_layernorm.weight"),
        );
        for (gn, hn) in [
            ("attn_q_a", "q_a_proj"),
            ("attn_q_b", "q_b_proj"),
            ("attn_q", "q_proj"),
            ("attn_kv_a_mqa", "kv_a_proj_with_mqa"),
            ("attn_kv_b", "kv_b_proj"),
            ("attn_output", "o_proj"),
        ] {
            b.alias(
                &format!("{g}{gn}.weight"),
                &format!("{l}self_attn.{hn}.weight"),
            );
        }
        b.alias(
            &format!("{g}attn_q_a_norm.weight"),
            &format!("{l}self_attn.q_a_layernorm.weight"),
        );
        b.alias(
            &format!("{g}attn_kv_a_norm.weight"),
            &format!("{l}self_attn.kv_a_layernorm.weight"),
        );
        let mlp = format!("{l}mlp.");
        if i < dense_lead || experts == 0 {
            gated_mlp(b, &g, &mlp, "");
        } else {
            b.alias(
                &format!("{g}ffn_gate_inp.weight"),
                &format!("{mlp}gate.weight"),
            );
            b.alias(
                &format!("{g}exp_probs_b.bias"),
                &format!("{mlp}gate.e_score_correction_bias"),
            );
            if !stack_experts(
                b,
                &g,
                &format!("{mlp}experts."),
                ["gate_proj", "up_proj", "down_proj"],
                experts,
            )? {
                return cfg_err(format!(
                    "{mlp}experts.N.gate_proj/up_proj/down_proj are not all in the folder"
                ));
            }
            gated_mlp(b, &g, &format!("{mlp}shared_experts."), "_shexp");
        }
    }
    Ok(m)
}

// ----------------------------------------------------------------------------------- Llama 4

fn llama4(b: &mut B, c: &Cfg) -> R<Meta> {
    let (hidden, heads, kv, hd) = c.heads()?;
    let layers = c.need("num_hidden_layers")? as usize;
    let experts = c.u("num_local_experts").unwrap_or(0) as usize;
    let step = c.u("interleave_moe_layer_step").unwrap_or(1);
    // `no_rope_layers[i] == 0` marks a NoPE layer; the module wants the interval of that pattern
    let interval = match c.raw("no_rope_layers").and_then(J::as_array) {
        Some(a) if !a.is_empty() => {
            let first = a
                .iter()
                .position(|v| v.as_u64() == Some(0))
                .map_or(0, |p| p + 1);
            let ok = a
                .iter()
                .enumerate()
                .all(|(i, v)| (v.as_u64() == Some(0)) == (first > 0 && (i + 1) % first == 0));
            if !ok {
                return Err(FamilyError::Unsupported(
                    "no_rope_layers is not a regular every-n-th-layer pattern".into(),
                ));
            }
            first as u64
        }
        _ => c.u("no_rope_layer_interval").unwrap_or(4),
    };
    let mut m = Meta::new("llama4");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv as u64);
    m.u("attention.key_length", hd as u64);
    m.u("rope.dimension_count", hd as u64);
    m.ou("context_length", c.u("max_position_embeddings"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.f("rope.freq_base", c.theta(500_000.0));
    m.u(
        "feed_forward_length",
        c.u("intermediate_size_mlp")
            .or(c.u("intermediate_size"))
            .unwrap_or(hidden as u64),
    );
    m.ou("expert_feed_forward_length", c.u("intermediate_size"));
    m.u("expert_count", experts as u64);
    m.u("expert_used_count", c.u("num_experts_per_tok").unwrap_or(1));
    m.u("interleave_moe_layer_step", step);
    m.u("no_rope_layer_interval", interval);
    m.ou("attention.chunk_size", c.u("attention_chunk_size"));
    m.b("attention.use_qk_norm", c.b("use_qk_norm").unwrap_or(true));
    let tune = c.b("attn_temperature_tuning").unwrap_or(true);
    m.f(
        "attention.temperature_scale",
        if tune {
            c.f("attn_scale").unwrap_or(0.1)
        } else {
            0.0
        },
    );
    m.of("attention.temperature_length", c.f("floor_scale"));
    if let Some(r) = c.rope()
        && let Some(f) = rope_f(r, "factor").filter(|f| *f > 1.0)
    {
        m.f("rope.scaling.factor", f);
        m.of("rope.scaling.low_freq_factor", rope_f(r, "low_freq_factor"));
        m.of(
            "rope.scaling.high_freq_factor",
            rope_f(r, "high_freq_factor"),
        );
        m.ou(
            "rope.scaling.original_context_length",
            rope_f(r, "original_max_position_embeddings").map(|v| v as u64),
        );
    }
    let Some(p) = find_prefix(
        b,
        &["language_model.model.", "model.language_model.", "model."],
        "embed_tokens.weight",
    ) else {
        return cfg_err("no embed_tokens.weight under language_model.model. / model.");
    };
    llama_io(b, &p)?;
    let ff = c.u("intermediate_size").unwrap_or(0) as usize;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        attn_llama(b, &g, &l);
        let f = format!("{l}feed_forward.");
        if experts > 0 && step > 0 && (i as u64 + 1).is_multiple_of(step) {
            b.alias(
                &format!("{g}ffn_gate_inp.weight"),
                &format!("{f}router.weight"),
            );
            gated_mlp(b, &g, &format!("{f}shared_expert."), "_shexp");
            let gu = format!("{f}experts.gate_up_proj");
            match b.shape(&gu) {
                Some(s) if s.len() == 3 && s[0] as usize == experts && s[2] as usize == 2 * ff => {
                    let h = s[1] as usize;
                    for (part, n) in ["gate", "up"].into_iter().enumerate() {
                        b.fused_gate_up(
                            &format!("{g}ffn_{n}_exps.weight"),
                            &gu,
                            (experts, h, ff),
                            part,
                            Layout::Halves,
                        );
                    }
                    b.transposed(
                        &format!("{g}ffn_down_exps.weight"),
                        &format!("{f}experts.down_proj"),
                        (experts, ff, h),
                    );
                }
                _ => {
                    return cfg_err(format!(
                        "{gu} is missing or not [experts, hidden, 2 * intermediate_size]"
                    ));
                }
            }
        } else {
            gated_mlp(b, &g, &f, "");
        }
    }
    Ok(m)
}

// ----------------------------------------------------------------------- Hunyuan and Ernie 4.5

fn moe_base(m: &mut Meta, c: &Cfg, experts_key: &str, used_key: &str) -> R<(usize, usize)> {
    let (hidden, heads, kv, hd) = c.heads()?;
    let layers = c.need("num_hidden_layers")? as usize;
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv as u64);
    m.u("attention.key_length", hd as u64);
    m.ou("context_length", c.u("max_position_embeddings"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.f("rope.freq_base", c.theta(10_000.0));
    m.ou("feed_forward_length", c.u("intermediate_size"));
    let experts = c.u(experts_key).unwrap_or(0) as usize;
    if experts > 0 {
        m.u("expert_count", experts as u64);
        m.u("expert_used_count", c.need(used_key)?);
        m.ou("expert_feed_forward_length", c.u("moe_intermediate_size"));
    }
    Ok((layers, experts))
}

fn hunyuan(b: &mut B, c: &Cfg) -> R<Meta> {
    let mut m = Meta::new("hunyuan-moe");
    let (layers, experts) = moe_base(&mut m, c, "num_experts", "moe_topk")?;
    if experts == 0 {
        return Err(FamilyError::Unsupported("dense Hunyuan models".into()));
    }
    if let Some(r) = c.rope() {
        m.of("rope.scaling.alpha", rope_f(r, "alpha"));
    }
    let p = find_prefix(b, &["model."], "embed_tokens.weight").ok_or_else(|| {
        FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
    })?;
    llama_io(b, &p)?;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        attn_llama(b, &g, &l);
        b.alias(
            &format!("{g}attn_q_norm.weight"),
            &format!("{l}self_attn.query_layernorm.weight"),
        );
        b.alias(
            &format!("{g}attn_k_norm.weight"),
            &format!("{l}self_attn.key_layernorm.weight"),
        );
        let mlp = format!("{l}mlp.");
        if b.has(&format!("{mlp}gate.wg.weight")) {
            b.alias(
                &format!("{g}ffn_gate_inp.weight"),
                &format!("{mlp}gate.wg.weight"),
            );
            if !stack_experts(
                b,
                &g,
                &format!("{mlp}experts."),
                ["gate_proj", "up_proj", "down_proj"],
                experts,
            )? {
                return cfg_err(format!(
                    "{mlp}experts.N.gate_proj/up_proj/down_proj are not all in the folder"
                ));
            }
            gated_mlp(b, &g, &format!("{mlp}shared_mlp."), "_shexp");
        } else {
            gated_mlp(b, &g, &mlp, "");
        }
    }
    Ok(m)
}

fn ernie(b: &mut B, c: &Cfg) -> R<Meta> {
    let experts = c.u("moe_num_experts").unwrap_or(0);
    let mut m = Meta::new(if experts > 0 {
        "ernie4_5-moe"
    } else {
        "ernie4_5"
    });
    // moe_base reads the expert count under one key, Ernie uses its own names
    let (layers, experts) = moe_base(&mut m, c, "moe_num_experts", "moe_k")?;
    if experts > 0 {
        m.u(
            "leading_dense_block_count",
            c.u("moe_layer_start_index").unwrap_or(0),
        );
        m.u(
            "interleave_moe_layer_step",
            c.u("moe_layer_interval").unwrap_or(1).max(1),
        );
    }
    let p = find_prefix(b, &["model."], "embed_tokens.weight").ok_or_else(|| {
        FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
    })?;
    llama_io(b, &p)?;
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        attn_llama(b, &g, &l);
        let mlp = format!("{l}mlp.");
        if b.has(&format!("{mlp}gate.weight")) {
            if b.has(&format!("{mlp}experts.gate_up_proj")) {
                return Err(FamilyError::Unsupported(
                    "Ernie 4.5 experts stored fused (experts.gate_up_proj)".into(),
                ));
            }
            b.alias(
                &format!("{g}ffn_gate_inp.weight"),
                &format!("{mlp}gate.weight"),
            );
            b.alias(
                &format!("{g}exp_probs_b.bias"),
                &format!("{mlp}moe_statics.e_score_correction_bias"),
            );
            if !stack_experts(
                b,
                &g,
                &format!("{mlp}experts."),
                ["gate_proj", "up_proj", "down_proj"],
                experts,
            )? {
                return cfg_err(format!(
                    "{mlp}experts.N.gate_proj/up_proj/down_proj are not all in the folder"
                ));
            }
            gated_mlp(b, &g, &format!("{mlp}shared_experts."), "_shexp");
        } else {
            gated_mlp(b, &g, &mlp, "");
        }
    }
    Ok(m)
}

// ------------------------------------------------------------------------------------- Grok

/// Grok-1 as converted to Hugging Face format (`attn.*_proj`, `moe_block.experts.N.linear*`,
/// four norms per layer). The names are from memory of one community port and are the least
/// certain part of this module; the `self_attn` / `block_sparse_moe` spellings are tried too.
fn grok(b: &mut B, c: &Cfg) -> R<Meta> {
    let (hidden, heads, kv, hd) = c.heads()?;
    let layers = c.need("num_hidden_layers")? as usize;
    let experts = c
        .need("num_experts")
        .or_else(|_| c.need("num_local_experts"))? as usize;
    let mut m = Meta::new("grok");
    m.u("block_count", layers as u64);
    m.u("embedding_length", hidden as u64);
    m.u("attention.head_count", heads as u64);
    m.u("attention.head_count_kv", kv as u64);
    m.u("attention.key_length", hd as u64);
    m.u("expert_count", experts as u64);
    m.u("expert_used_count", c.need("num_experts_per_tok")?);
    m.u("expert_feed_forward_length", c.need("intermediate_size")?);
    m.ou("context_length", c.u("max_position_embeddings"));
    m.of("attention.layer_norm_rms_epsilon", c.f("rms_norm_eps"));
    m.f("rope.freq_base", c.theta(10_000.0));
    m.of("embedding_scale", c.f("embedding_multiplier_scale"));
    m.of("logit_scale", c.f("output_multiplier_scale"));
    m.of("attention.scale", c.f("attn_output_multiplier"));
    m.of("attn_logit_softcapping", c.f("max_attn_value"));
    let p =
        find_prefix(b, &["model.", "transformer."], "embed_tokens.weight").ok_or_else(|| {
            FamilyError::Config("model.embed_tokens.weight is not in the folder".into())
        })?;
    llama_io(b, &p)?;
    let any = |l: &str, alts: &[&str]| -> Vec<String> {
        alts.iter().map(|a| format!("{l}{a}")).collect()
    };
    for i in 0..layers {
        let (g, l) = (format!("blk.{i}."), format!("{p}layers.{i}."));
        for (gn, alts) in [
            (
                "attn_norm",
                &["pre_attn_norm.weight", "input_layernorm.weight"][..],
            ),
            ("attn_out_norm", &["post_attn_norm.weight"]),
            (
                "ffn_norm",
                &["pre_moe_norm.weight", "post_attention_layernorm.weight"],
            ),
            ("layer_output_norm", &["post_moe_norm.weight"]),
        ] {
            b.alias_any(&format!("{g}{gn}.weight"), &any(&l, alts));
        }
        for (gn, hn) in [
            ("attn_q", "q_proj"),
            ("attn_k", "k_proj"),
            ("attn_v", "v_proj"),
            ("attn_output", "o_proj"),
        ] {
            b.alias_any(
                &format!("{g}{gn}.weight"),
                &[
                    format!("{l}attn.{hn}.weight"),
                    format!("{l}self_attn.{hn}.weight"),
                ],
            );
        }
        b.alias_any(
            &format!("{g}ffn_gate_inp.weight"),
            &any(
                &l,
                &["moe_block.gate.weight", "block_sparse_moe.gate.weight"],
            ),
        );
        let (moe, w) = if b.has(&format!("{l}moe_block.experts.0.linear.weight")) {
            (
                format!("{l}moe_block.experts."),
                ["linear", "linear_v", "linear_1"],
            )
        } else {
            (format!("{l}block_sparse_moe.experts."), ["w1", "w3", "w2"])
        };
        if !stack_experts(b, &g, &moe, w, experts)? {
            return cfg_err(format!(
                "the expert tensors under {moe} are not all in the folder"
            ));
        }
    }
    Ok(m)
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
            "hfmap-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn bf16(x: f32) -> u16 {
        let b = x.to_bits();
        let r = b.wrapping_add(0x7fff + ((b >> 16) & 1));
        (r >> 16) as u16
    }
    fn bf16_round(x: f32) -> f32 {
        f32::from_bits((bf16(x) as u32) << 16)
    }

    /// One safetensors file.
    fn write_st(path: &Path, ts: &[&T], as_bf16: bool) {
        let mut head = serde_json::Map::new();
        let mut data = vec![];
        for (n, s, d) in ts {
            let start = data.len();
            for v in d {
                if as_bf16 && s.len() >= 2 {
                    data.extend(bf16(*v).to_le_bytes());
                } else {
                    data.extend(v.to_le_bytes());
                }
            }
            let dt = if as_bf16 && s.len() >= 2 {
                "BF16"
            } else {
                "F32"
            };
            head.insert(
                n.clone(),
                serde_json::json!({"dtype": dt, "shape": s, "data_offsets": [start, data.len()]}),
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
        /// The same random tensor under both names.
        fn both(&mut self, hf: &str, g: &str, s: &[usize], sc: f32) {
            let d = self.rnd(s.iter().product(), sc);
            self.hf(hf, s, d.clone());
            self.gg(g, s, d);
        }
        fn norm(&mut self, hf: &str, g: &str, n: usize) {
            let d: Vec<f32> = self.rnd(n, 0.4).iter().map(|v| 1.0 + v).collect();
            let d = if self.bf {
                d.iter().map(|v| bf16_round(*v)).collect()
            } else {
                d
            };
            self.hf(hf, &[n], d.clone());
            self.gg(g, &[n], d);
        }
        /// Per-expert HF tensors and the stacked GGUF ones.
        #[allow(clippy::too_many_arguments)]
        fn experts(
            &mut self,
            hf: &str,
            g: &str,
            names: [&str; 3],
            e: usize,
            ff: usize,
            h: usize,
            sc: f32,
        ) {
            for (k, (gn, hn)) in ["gate", "up", "down"].iter().zip(names).enumerate() {
                let shape = if k == 2 { [h, ff] } else { [ff, h] };
                let mut all = vec![];
                for x in 0..e {
                    let d = self.rnd(ff * h, sc);
                    self.hf(&format!("{hf}{x}.{hn}.weight"), &shape, d.clone());
                    all.extend(d);
                }
                self.gg(
                    &format!("{g}ffn_{gn}_exps.weight"),
                    &[e, shape[0], shape[1]],
                    all,
                );
            }
        }
    }

    fn quick(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        let m = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() && (x - y).abs() <= tol * m, "{x} vs {y}");
        }
    }

    /// Run the HF folder and the GGUF twin through the family's own loader; `shards` splits the
    /// folder into several files with an index.
    fn pair(fx: &Fx, json: &str, toks: &[usize], shards: usize) -> (Vec<f32>, Vec<f32>, HfFamily) {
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
        let fam = open_hf_family(SafeTensors::open(&dir).unwrap(), json).unwrap();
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
        let b = load_hf_family(SafeTensors::open(&dir).unwrap(), json, o).unwrap();
        let run = |m: &AnyModel| m.forward_batch(&mut m.new_state(), toks).unwrap();
        let (la, lb) = (run(&a), run(&b));
        // incremental decoding through the adapter agrees with the batch
        let mut st = b.new_state();
        let mut last = vec![];
        for t in toks {
            last = b.forward_batch(&mut st, std::slice::from_ref(t)).unwrap();
        }
        if !matches!(b, AnyModel::T5(_)) {
            quick(&last, &lb, 1e-4);
        }
        (la, lb, fam)
    }

    fn assert_same(a: &[f32], b: &[f32]) {
        assert!(a.iter().any(|v| v.abs() > 1e-4), "degenerate logits");
        assert_eq!(a, b);
    }

    const V: usize = 24;
    const H: usize = 32;
    const TOKS: [usize; 7] = [3, 9, 1, 22, 5, 17, 2];

    fn dense_attn(fx: &mut Fx, p: &str, g: &str, nh: usize, nkv: usize, hd: usize, bias: bool) {
        fx.norm(
            &format!("{p}input_layernorm.weight"),
            &format!("{g}attn_norm.weight"),
            H,
        );
        for (hn, gn, rows) in [
            ("q", "q", nh * hd),
            ("k", "k", nkv * hd),
            ("v", "v", nkv * hd),
        ] {
            fx.both(
                &format!("{p}self_attn.{hn}_proj.weight"),
                &format!("{g}attn_{gn}.weight"),
                &[rows, H],
                0.6,
            );
            if bias {
                fx.both(
                    &format!("{p}self_attn.{hn}_proj.bias"),
                    &format!("{g}attn_{gn}.bias"),
                    &[rows],
                    0.2,
                );
            }
        }
        fx.both(
            &format!("{p}self_attn.o_proj.weight"),
            &format!("{g}attn_output.weight"),
            &[H, nh * hd],
            0.6,
        );
        if bias {
            fx.both(
                &format!("{p}self_attn.o_proj.bias"),
                &format!("{g}attn_output.bias"),
                &[H],
                0.2,
            );
        }
    }

    #[test]
    fn gpt_oss_sharded_folder_equals_gguf() {
        let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 16);
        let json = format!(
            r#"{{"model_type":"gpt_oss","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"head_dim":{hd},"num_local_experts":{e},"num_experts_per_tok":2,
            "intermediate_size":{ff},"sliding_window":3,"rope_theta":150000.0,"max_position_embeddings":64,
            "rope_scaling":{{"rope_type":"yarn","factor":32.0,"original_max_position_embeddings":16}},
            "rms_norm_eps":1e-5,"vocab_size":{V},"layer_types":["sliding_attention","full_attention"]}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, true);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}post_attention_norm.weight"),
                H,
            );
            fx.both(
                &format!("{p}self_attn.sinks"),
                &format!("{g}attn_sinks.weight"),
                &[nh],
                1.0,
            );
            fx.both(
                &format!("{p}mlp.router.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            fx.both(
                &format!("{p}mlp.router.bias"),
                &format!("{g}ffn_gate_inp.bias"),
                &[e],
                0.2,
            );
            // fused HF experts and what the GGUF stores for them
            let gu = fx.rnd(e * H * 2 * ff, 0.6);
            let gub = fx.rnd(e * 2 * ff, 0.2);
            let dn = fx.rnd(e * ff * H, 0.6);
            let dnb = fx.rnd(e * H, 0.2);
            let (mut gate, mut up, mut gb, mut ub, mut down) =
                (vec![], vec![], vec![], vec![], vec![]);
            for x in 0..e {
                for f in 0..ff {
                    for i2 in 0..H {
                        gate.push(gu[x * H * 2 * ff + i2 * 2 * ff + 2 * f]);
                        up.push(gu[x * H * 2 * ff + i2 * 2 * ff + 2 * f + 1]);
                    }
                    gb.push(gub[x * 2 * ff + 2 * f]);
                    ub.push(gub[x * 2 * ff + 2 * f + 1]);
                }
                for o in 0..H {
                    for f in 0..ff {
                        down.push(dn[x * ff * H + f * H + o]);
                    }
                }
            }
            fx.hf(&format!("{p}mlp.experts.gate_up_proj"), &[e, H, 2 * ff], gu);
            fx.hf(
                &format!("{p}mlp.experts.gate_up_proj_bias"),
                &[e, 2 * ff],
                gub,
            );
            fx.hf(&format!("{p}mlp.experts.down_proj"), &[e, ff, H], dn);
            fx.hf(
                &format!("{p}mlp.experts.down_proj_bias"),
                &[e, H],
                dnb.clone(),
            );
            fx.gg(&format!("{g}ffn_gate_exps.weight"), &[e, ff, H], gate);
            fx.gg(&format!("{g}ffn_up_exps.weight"), &[e, ff, H], up);
            fx.gg(&format!("{g}ffn_down_exps.weight"), &[e, H, ff], down);
            fx.gg(&format!("{g}ffn_gate_exps.bias"), &[e, ff], gb);
            fx.gg(&format!("{g}ffn_up_exps.bias"), &[e, ff], ub);
            fx.gg(&format!("{g}ffn_down_exps.bias"), &[e, H], dnb);
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 3);
        assert_eq!(fam.arch, "gpt-oss");
        assert_same(&a, &b);
        let cfg = crate::gptoss::GptOssConfig::from_gguf(&fam.gguf).unwrap();
        assert_eq!(
            (cfg.layers, cfg.experts, cfg.used, cfg.ff, cfg.window),
            (l, e, 2, ff, 3)
        );
        assert_eq!(
            (cfg.yarn_factor, cfg.yarn_original, cfg.head_dim),
            (32.0, 16.0, hd)
        );
    }

    /// HF `*_blocks` / `*_scales` bytes for engine MXFP4 blocks (the inverse of the loader's re-packing).
    fn mx_to_hf(engine: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (mut blocks, mut scales) = (vec![], vec![]);
        for b in engine.chunks_exact(17) {
            scales.push(b[0]);
            let v: Vec<u8> = (0..32)
                .map(|i| {
                    if i < 16 {
                        b[1 + i] & 15
                    } else {
                        b[1 + i - 16] >> 4
                    }
                })
                .collect();
            blocks.extend((0..16).map(|j| v[2 * j] | (v[2 * j + 1] << 4)));
        }
        (blocks, scales)
    }

    #[test]
    fn gpt_oss_mxfp4_folder_equals_the_mxfp4_gguf() {
        let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 32);
        let json = format!(
            r#"{{"model_type":"gpt_oss","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"head_dim":{hd},"num_local_experts":{e},"num_experts_per_tok":2,
            "intermediate_size":{ff},"sliding_window":3,"rope_theta":150000.0,"max_position_embeddings":64,
            "rms_norm_eps":1e-5,"vocab_size":{V},"layer_types":["sliding_attention","full_attention"],
            "quantization_config":{{"quant_method":"mxfp4"}}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        // (name, safetensors dtype, shape, bytes) for the folder, (name, shape, bytes) for the GGUF twin
        let mut hf_u8: Vec<(String, Vec<usize>, Vec<u8>)> = vec![];
        let mut gg_mx: Vec<(String, Vec<usize>, Vec<u8>)> = vec![];
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, true);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}post_attention_norm.weight"),
                H,
            );
            fx.both(
                &format!("{p}self_attn.sinks"),
                &format!("{g}attn_sinks.weight"),
                &[nh],
                1.0,
            );
            fx.both(
                &format!("{p}mlp.router.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            fx.both(
                &format!("{p}mlp.router.bias"),
                &format!("{g}ffn_gate_inp.bias"),
                &[e],
                0.2,
            );
            let ex = format!("{p}mlp.experts.");
            // rows [experts, 2 * ff, hidden] with gate in even and up in odd rows; down [experts, hidden, ff]
            let gu = crate::quant::enc_mxfp4(&fx.rnd(e * 2 * ff * H, 0.6));
            let dn = crate::quant::enc_mxfp4(&fx.rnd(e * H * ff, 0.6));
            let rb = H / 32 * 17;
            for (part, n) in ["gate", "up"].into_iter().enumerate() {
                let mut bytes = vec![];
                for x in 0..e {
                    for f in 0..ff {
                        let r = x * 2 * ff + 2 * f + part;
                        bytes.extend_from_slice(&gu[r * rb..(r + 1) * rb]);
                    }
                }
                gg_mx.push((format!("{g}ffn_{n}_exps.weight"), vec![e, ff, H], bytes));
            }
            gg_mx.push((
                format!("{g}ffn_down_exps.weight"),
                vec![e, H, ff],
                dn.clone(),
            ));
            let (b, s) = mx_to_hf(&gu);
            hf_u8.push((
                format!("{ex}gate_up_proj_blocks"),
                vec![e, 2 * ff, H / 32, 16],
                b,
            ));
            hf_u8.push((
                format!("{ex}gate_up_proj_scales"),
                vec![e, 2 * ff, H / 32],
                s,
            ));
            let (b, s) = mx_to_hf(&dn);
            hf_u8.push((format!("{ex}down_proj_blocks"), vec![e, H, ff / 32, 16], b));
            hf_u8.push((format!("{ex}down_proj_scales"), vec![e, H, ff / 32], s));
            let gub = fx.rnd(e * 2 * ff, 0.2);
            let dnb = fx.rnd(e * H, 0.2);
            let (mut gb, mut ub) = (vec![], vec![]);
            for x in 0..e {
                for f in 0..ff {
                    gb.push(gub[x * 2 * ff + 2 * f]);
                    ub.push(gub[x * 2 * ff + 2 * f + 1]);
                }
            }
            fx.hf(&format!("{ex}gate_up_proj_bias"), &[e, 2 * ff], gub);
            fx.hf(&format!("{ex}down_proj_bias"), &[e, H], dnb.clone());
            fx.gg(&format!("{g}ffn_gate_exps.bias"), &[e, ff], gb);
            fx.gg(&format!("{g}ffn_up_exps.bias"), &[e, ff], ub);
            fx.gg(&format!("{g}ffn_down_exps.bias"), &[e, H], dnb);
        }
        let dir = tmpdir();
        std::fs::write(dir.join("config.json"), &json).unwrap();
        write_st(
            &dir.join("model.safetensors"),
            &fx.hf.iter().collect::<Vec<_>>(),
            false,
        );
        // the U8 tensors go into a second shard of the same folder
        let mut head = serde_json::Map::new();
        let mut data = vec![];
        for (n, s, d) in &hf_u8 {
            head.insert(
                n.clone(),
                serde_json::json!({"dtype": "U8", "shape": s, "data_offsets": [data.len(), data.len() + d.len()]}),
            );
            data.extend_from_slice(d);
        }
        let h = serde_json::to_vec(&head).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        out.extend(data);
        std::fs::write(dir.join("model-experts.safetensors"), out).unwrap();

        let fam = open_hf_family(SafeTensors::open(&dir).unwrap(), &json).unwrap();
        assert_eq!(fam.arch, "gpt-oss");
        let mut meta: Vec<(String, MetaValue)> = fam
            .gguf
            .meta
            .iter()
            .map(|(k, v)| (k.clone(), MetaValue::from_read(v)))
            .collect();
        meta.sort_by(|a, b| a.0.cmp(&b.0));
        let mut descs: Vec<TensorDesc> = fx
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
        descs.extend(gg_mx.iter().map(|(n, s, _)| {
            TensorDesc::new(
                n.clone(),
                &s.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                DType::MXFP4,
            )
        }));
        let gp = dir.join("twin.gguf");
        GgufWriter::write_all(std::fs::File::create(&gp).unwrap(), &meta, descs, |i, _| {
            Ok(match fx.gg.get(i) {
                Some(t) => t.2.iter().flat_map(|v| v.to_le_bytes()).collect(),
                None => gg_mx[i - fx.gg.len()].2.clone(),
            })
        })
        .unwrap();
        let a = family::load_any(&gp).unwrap();
        let run = |m: &AnyModel| m.forward_batch(&mut m.new_state(), &TOKS).unwrap();
        let want = run(&a);
        for (quant, mmap) in [(true, false), (true, true), (false, false)] {
            let o = LoadOptions {
                prefer_quantized: quant,
                mmap,
                ..LoadOptions::default()
            };
            let b = load_hf_family(SafeTensors::open(&dir).unwrap(), &json, o).unwrap();
            assert_same(&want, &run(&b));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn t5_gated_tied_and_encoder_only() {
        let (nl, nh, hd, ff, bk) = (2, 4, 8, 48, 8);
        for (tied, mt, proj) in [
            (true, "t5", "gated-gelu"),
            (false, "t5", "gated-gelu"),
            (false, "umt5", "gated-silu"),
        ] {
            let json = format!(
                r#"{{"model_type":"{mt}","d_model":{H},"d_kv":{hd},"d_ff":{ff},"num_layers":{nl},"num_decoder_layers":{nl},
                "num_heads":{nh},"relative_attention_num_buckets":{bk},"layer_norm_epsilon":1e-6,
                "feed_forward_proj":"{proj}","tie_word_embeddings":{tied},"decoder_start_token_id":0,"vocab_size":{V}}}"#
            );
            let mut fx = Fx::new(false);
            let inner = nh * hd;
            fx.both("shared.weight", "token_embd.weight", &[V, H], 0.6);
            if !tied {
                fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
            } else {
                // a stray duplicate must not switch the rescale off
                let d = fx
                    .hf
                    .iter()
                    .find(|t| t.0 == "shared.weight")
                    .unwrap()
                    .2
                    .clone();
                fx.hf("lm_head.weight", &[V, H], d);
            }
            for (side, gs) in [("encoder", "enc"), ("decoder", "dec")] {
                let dec = side == "decoder";
                for i in 0..nl {
                    let l = |k: usize| format!("{side}.block.{i}.layer.{k}.");
                    let g = |t: &str| format!("{gs}.blk.{i}.{t}");
                    let attn = |fx: &mut Fx, layer: usize, kind: &str, q: &str| {
                        for (hn, gn) in [("q", "q"), ("k", "k"), ("v", "v")] {
                            fx.both(
                                &format!("{}{kind}.{hn}.weight", l(layer)),
                                &g(&format!("{q}_{gn}.weight")),
                                &[inner, H],
                                0.6,
                            );
                        }
                        fx.both(
                            &format!("{}{kind}.o.weight", l(layer)),
                            &g(&format!("{q}_o.weight")),
                            &[H, inner],
                            0.6,
                        );
                        fx.norm(
                            &format!("{}layer_norm.weight", l(layer)),
                            &g(&format!("{q}_norm.weight")),
                            H,
                        );
                    };
                    attn(&mut fx, 0, "SelfAttention", "attn");
                    if dec {
                        attn(&mut fx, 1, "EncDecAttention", "cross_attn");
                    }
                    let f = l(if dec { 2 } else { 1 });
                    fx.norm(&format!("{f}layer_norm.weight"), &g("ffn_norm.weight"), H);
                    fx.both(
                        &format!("{f}DenseReluDense.wi_0.weight"),
                        &g("ffn_gate.weight"),
                        &[ff, H],
                        0.6,
                    );
                    fx.both(
                        &format!("{f}DenseReluDense.wi_1.weight"),
                        &g("ffn_up.weight"),
                        &[ff, H],
                        0.6,
                    );
                    fx.both(
                        &format!("{f}DenseReluDense.wo.weight"),
                        &g("ffn_down.weight"),
                        &[H, ff],
                        0.6,
                    );
                }
                // UMT5 has a table in every block, T5 only in block 0
                for i in 0..if mt == "umt5" { nl } else { 1 } {
                    fx.both(
                        &format!(
                            "{side}.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight"
                        ),
                        &format!("{gs}.blk.{i}.attn_rel_b.weight"),
                        &[bk, nh],
                        3.0,
                    );
                }
                fx.norm(
                    &format!("{side}.final_layer_norm.weight"),
                    &format!("{gs}.output_norm.weight"),
                    H,
                );
            }
            let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
            assert_eq!(fam.arch, "t5");
            assert_same(&a, &b);
            let cfg = crate::t5::T5Config::from_gguf(&fam.gguf).unwrap();
            assert_eq!(
                (cfg.encoder_layers, cfg.heads, cfg.head_dim, cfg.buckets),
                (nl, nh, hd, bk)
            );
            assert_eq!(
                cfg.act,
                Some(if proj.ends_with("silu") {
                    crate::t5::Act::Silu
                } else {
                    crate::t5::Act::Gelu
                })
            );
        }
        // encoder only: no decoder tensors at all
        let json = format!(
            r#"{{"model_type":"t5","d_model":{H},"d_kv":8,"d_ff":{ff},"num_layers":1,"num_heads":{nh},
            "feed_forward_proj":"relu","relative_attention_num_buckets":{bk}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both("shared.weight", "token_embd.weight", &[V, H], 0.6);
        let (inner, i) = (nh * 8, 0);
        let l = |k: usize| format!("encoder.block.{i}.layer.{k}.");
        for n in ["q", "k", "v"] {
            fx.both(
                &format!("{}SelfAttention.{n}.weight", l(0)),
                &format!("enc.blk.0.attn_{n}.weight"),
                &[inner, H],
                0.6,
            );
        }
        fx.both(
            &format!("{}SelfAttention.o.weight", l(0)),
            "enc.blk.0.attn_o.weight",
            &[H, inner],
            0.6,
        );
        fx.norm(
            &format!("{}layer_norm.weight", l(0)),
            "enc.blk.0.attn_norm.weight",
            H,
        );
        fx.norm(
            &format!("{}layer_norm.weight", l(1)),
            "enc.blk.0.ffn_norm.weight",
            H,
        );
        fx.both(
            &format!("{}DenseReluDense.wi.weight", l(1)),
            "enc.blk.0.ffn_up.weight",
            &[ff, H],
            0.6,
        );
        fx.both(
            &format!("{}DenseReluDense.wo.weight", l(1)),
            "enc.blk.0.ffn_down.weight",
            &[H, ff],
            0.6,
        );
        fx.both(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            "enc.blk.0.attn_rel_b.weight",
            &[bk, nh],
            3.0,
        );
        fx.norm(
            "encoder.final_layer_norm.weight",
            "enc.output_norm.weight",
            H,
        );
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "t5encoder");
        assert_same(&a, &b);
    }

    #[test]
    fn minimax_per_expert_tensors_bf16_keep_their_stored_form() {
        let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 16);
        let json = format!(
            r#"{{"model_type":"minimax_m2","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"head_dim":{hd},"rotary_dim":4,"num_local_experts":{e},"num_experts_per_tok":2,
            "intermediate_size":{ff},"rope_theta":5000000.0,"scoring_func":"sigmoid","use_routing_bias":true,
            "rms_norm_eps":1e-6,"max_position_embeddings":64,"vocab_size":{V}}}"#
        );
        let mut fx = Fx::new(true);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, false);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}ffn_norm.weight"),
                H,
            );
            fx.norm(
                &format!("{p}self_attn.q_norm.weight"),
                &format!("{g}attn_q_norm.weight"),
                nh * hd,
            );
            fx.norm(
                &format!("{p}self_attn.k_norm.weight"),
                &format!("{g}attn_k_norm.weight"),
                nkv * hd,
            );
            fx.both(
                &format!("{p}block_sparse_moe.gate.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            fx.both(
                &format!("{p}block_sparse_moe.e_score_correction_bias"),
                &format!("{g}exp_probs_b.bias"),
                &[e],
                0.3,
            );
            fx.experts(
                &format!("{p}block_sparse_moe.experts."),
                &g,
                ["w1", "w3", "w2"],
                e,
                ff,
                H,
                0.6,
            );
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "minimax-m2");
        // bf16 matrices run through the quantised kernels, which also round the activations
        quick(&a, &b, 0.05);
        let cfg = crate::minimax::MiniMaxConfig::from_gguf(&fam.gguf).unwrap();
        assert_eq!(
            (cfg.rot, cfg.experts, cfg.used, cfg.ff, cfg.sigmoid),
            (4, e, 2, ff, true)
        );
        // the stored form is kept for the whole matrices and for one expert out of the stack
        let s = &fam.source;
        assert!(s.read_raw("blk.0.attn_q.weight", false).unwrap().is_some());
        let r = s
            .read_range_raw("blk.0.ffn_gate_exps.weight", ff * H * 2, ff, H, false)
            .unwrap()
            .unwrap();
        assert_eq!((r.dtype, r.rows, r.cols), (DType::BF16, ff, H));
        let whole = s.read("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(
            s.read_range("blk.0.ffn_gate_exps.weight", ff * H + 5, 3 * H)
                .unwrap(),
            whole[ff * H + 5..ff * H + 5 + 3 * H]
        );
        assert!(
            s.read_range("blk.0.ffn_gate_exps.weight", 0, e * ff * H + 1)
                .is_err()
        );
    }

    #[test]
    fn deepseek_with_latent_attention_dense_lead_shared_and_routed_experts() {
        let (l, nh, e, ff, dff, kvl, ql, nope, rope, vh) = (2, 2, 4, 16, 24, 8, 16, 8, 4, 8);
        let json = format!(
            r#"{{"model_type":"deepseek_v3","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "q_lora_rank":{ql},"kv_lora_rank":{kvl},"qk_nope_head_dim":{nope},"qk_rope_head_dim":{rope},"v_head_dim":{vh},
            "intermediate_size":{dff},"moe_intermediate_size":{ff},"n_routed_experts":{e},"n_shared_experts":1,
            "num_experts_per_tok":2,"first_k_dense_replace":1,"n_group":1,"topk_group":1,"norm_topk_prob":true,
            "routed_scaling_factor":2.5,"scoring_func":"sigmoid","topk_method":"noaux_tc","rope_theta":10000.0,
            "rope_scaling":{{"type":"yarn","factor":4.0,"original_max_position_embeddings":16,"mscale":1.0,"mscale_all_dim":1.0}},
            "rms_norm_eps":1e-6,"max_position_embeddings":64,"vocab_size":{V}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            fx.norm(
                &format!("{p}input_layernorm.weight"),
                &format!("{g}attn_norm.weight"),
                H,
            );
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}ffn_norm.weight"),
                H,
            );
            let a = format!("{p}self_attn.");
            fx.both(
                &format!("{a}q_a_proj.weight"),
                &format!("{g}attn_q_a.weight"),
                &[ql, H],
                0.6,
            );
            fx.norm(
                &format!("{a}q_a_layernorm.weight"),
                &format!("{g}attn_q_a_norm.weight"),
                ql,
            );
            fx.both(
                &format!("{a}q_b_proj.weight"),
                &format!("{g}attn_q_b.weight"),
                &[nh * (nope + rope), ql],
                0.6,
            );
            fx.both(
                &format!("{a}kv_a_proj_with_mqa.weight"),
                &format!("{g}attn_kv_a_mqa.weight"),
                &[kvl + rope, H],
                0.6,
            );
            fx.norm(
                &format!("{a}kv_a_layernorm.weight"),
                &format!("{g}attn_kv_a_norm.weight"),
                kvl,
            );
            fx.both(
                &format!("{a}kv_b_proj.weight"),
                &format!("{g}attn_kv_b.weight"),
                &[nh * (nope + vh), kvl],
                0.6,
            );
            fx.both(
                &format!("{a}o_proj.weight"),
                &format!("{g}attn_output.weight"),
                &[H, nh * vh],
                0.6,
            );
            let m = format!("{p}mlp.");
            if i == 0 {
                fx.both(
                    &format!("{m}gate_proj.weight"),
                    &format!("{g}ffn_gate.weight"),
                    &[dff, H],
                    0.6,
                );
                fx.both(
                    &format!("{m}up_proj.weight"),
                    &format!("{g}ffn_up.weight"),
                    &[dff, H],
                    0.6,
                );
                fx.both(
                    &format!("{m}down_proj.weight"),
                    &format!("{g}ffn_down.weight"),
                    &[H, dff],
                    0.6,
                );
            } else {
                fx.both(
                    &format!("{m}gate.weight"),
                    &format!("{g}ffn_gate_inp.weight"),
                    &[e, H],
                    1.0,
                );
                fx.both(
                    &format!("{m}gate.e_score_correction_bias"),
                    &format!("{g}exp_probs_b.bias"),
                    &[e],
                    0.3,
                );
                fx.experts(
                    &format!("{m}experts."),
                    &g,
                    ["gate_proj", "up_proj", "down_proj"],
                    e,
                    ff,
                    H,
                    0.6,
                );
                fx.both(
                    &format!("{m}shared_experts.gate_proj.weight"),
                    &format!("{g}ffn_gate_shexp.weight"),
                    &[ff, H],
                    0.6,
                );
                fx.both(
                    &format!("{m}shared_experts.up_proj.weight"),
                    &format!("{g}ffn_up_shexp.weight"),
                    &[ff, H],
                    0.6,
                );
                fx.both(
                    &format!("{m}shared_experts.down_proj.weight"),
                    &format!("{g}ffn_down_shexp.weight"),
                    &[H, ff],
                    0.6,
                );
            }
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "deepseek2");
        assert_same(&a, &b);
        let cfg = crate::deepseek::DeepSeekConfig::from_gguf(&fam.gguf).unwrap();
        assert_eq!(
            (cfg.nope, cfg.rope, cfg.v_head, cfg.dense_lead, cfg.shared),
            (nope, rope, vh, 1, 1)
        );
        assert_eq!(cfg.q_lora, Some(ql));
        assert_eq!(cfg.gate.gating, crate::deepseek::Gating::Sigmoid);
        assert!(cfg.gate.norm && cfg.gate.scale == 2.5);
        let y = cfg.yarn.unwrap();
        assert_eq!((y.factor, y.original, y.log_mul), (4.0, 16.0, 1.0));
    }

    #[test]
    fn llama4_fused_experts_halves_layout_and_nested_text_config() {
        let (l, nh, nkv, hd, e, ff, dff) = (4, 4, 2, 8, 4, 16, 24);
        let json = format!(
            r#"{{"model_type":"llama4","text_config":{{"model_type":"llama4_text","num_hidden_layers":{l},"hidden_size":{H},
            "num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"intermediate_size":{ff},
            "intermediate_size_mlp":{dff},"num_local_experts":{e},"num_experts_per_tok":1,"interleave_moe_layer_step":2,
            "no_rope_layers":[1,1,1,0],"attention_chunk_size":8,"use_qk_norm":true,"attn_temperature_tuning":true,
            "floor_scale":8,"attn_scale":0.1,"rope_theta":500000.0,
            "rope_scaling":{{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":16}},
            "rms_norm_eps":1e-5,"max_position_embeddings":64,"vocab_size":{V}}}}}"#
        );
        let mut fx = Fx::new(false);
        let lm = "language_model.model.";
        fx.both(
            &format!("{lm}embed_tokens.weight"),
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm(&format!("{lm}norm.weight"), "output_norm.weight", H);
        fx.both(
            "language_model.lm_head.weight",
            "output.weight",
            &[V, H],
            0.6,
        );
        for i in 0..l {
            let (p, g) = (format!("{lm}layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, false);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}ffn_norm.weight"),
                H,
            );
            let f = format!("{p}feed_forward.");
            if (i + 1) % 2 == 0 {
                fx.both(
                    &format!("{f}router.weight"),
                    &format!("{g}ffn_gate_inp.weight"),
                    &[e, H],
                    1.0,
                );
                for (hn, gn, rows, cols) in [
                    ("gate_proj", "gate", ff, H),
                    ("up_proj", "up", ff, H),
                    ("down_proj", "down", H, ff),
                ] {
                    fx.both(
                        &format!("{f}shared_expert.{hn}.weight"),
                        &format!("{g}ffn_{gn}_shexp.weight"),
                        &[rows, cols],
                        0.6,
                    );
                }
                let gu = fx.rnd(e * H * 2 * ff, 0.6);
                let dn = fx.rnd(e * ff * H, 0.6);
                let (mut gate, mut up, mut down) = (vec![], vec![], vec![]);
                for x in 0..e {
                    for fi in 0..ff {
                        for i2 in 0..H {
                            gate.push(gu[x * H * 2 * ff + i2 * 2 * ff + fi]);
                            up.push(gu[x * H * 2 * ff + i2 * 2 * ff + ff + fi]);
                        }
                    }
                    for o in 0..H {
                        for fi in 0..ff {
                            down.push(dn[x * ff * H + fi * H + o]);
                        }
                    }
                }
                fx.hf(&format!("{f}experts.gate_up_proj"), &[e, H, 2 * ff], gu);
                fx.hf(&format!("{f}experts.down_proj"), &[e, ff, H], dn);
                fx.gg(&format!("{g}ffn_gate_exps.weight"), &[e, ff, H], gate);
                fx.gg(&format!("{g}ffn_up_exps.weight"), &[e, ff, H], up);
                fx.gg(&format!("{g}ffn_down_exps.weight"), &[e, H, ff], down);
            } else {
                for (hn, gn, rows, cols) in [
                    ("gate_proj", "gate", dff, H),
                    ("up_proj", "up", dff, H),
                    ("down_proj", "down", H, dff),
                ] {
                    fx.both(
                        &format!("{f}{hn}.weight"),
                        &format!("{g}ffn_{gn}.weight"),
                        &[rows, cols],
                        0.6,
                    );
                }
            }
        }
        let long: Vec<usize> = (0..14).map(|i| (i * 5 + 1) % V).collect();
        let (a, b, fam) = pair(&fx, &json, &long, 1);
        assert_same(&a, &b);
        let cfg = crate::llama4::Llama4Config::from_gguf(&fam.gguf).unwrap();
        assert_eq!(
            (
                cfg.nope_interval,
                cfg.moe_step,
                cfg.chunk,
                cfg.ff,
                cfg.moe_ff
            ),
            (4, 2, 8, dff, ff)
        );
        assert!(cfg.nope(3) && !cfg.nope(2) && cfg.moe(1) && !cfg.moe(0));
        assert_eq!(cfg.temp_floor, 8.0);
    }

    #[test]
    fn hunyuan_and_ernie_run_from_per_expert_folders() {
        let (l, nh, nkv, hd, e, ff, dff) = (3, 4, 2, 8, 4, 16, 24);
        // Hunyuan: every layer routed, query / key layer norms, shared MLP
        let json = format!(
            r#"{{"model_type":"hunyuan_v1_moe","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"attention_head_dim":{hd},"head_dim":{hd},"intermediate_size":{dff},"moe_intermediate_size":{ff},
            "num_experts":{e},"moe_topk":2,"use_qk_norm":true,"rope_theta":10000.0,
            "rope_scaling":{{"type":"dynamic","alpha":100.0,"factor":1.0}},"rms_norm_eps":1e-5,"vocab_size":{V}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, false);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}ffn_norm.weight"),
                H,
            );
            fx.norm(
                &format!("{p}self_attn.query_layernorm.weight"),
                &format!("{g}attn_q_norm.weight"),
                hd,
            );
            fx.norm(
                &format!("{p}self_attn.key_layernorm.weight"),
                &format!("{g}attn_k_norm.weight"),
                hd,
            );
            let m = format!("{p}mlp.");
            fx.both(
                &format!("{m}gate.wg.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            fx.experts(
                &format!("{m}experts."),
                &g,
                ["gate_proj", "up_proj", "down_proj"],
                e,
                ff,
                H,
                0.6,
            );
            for (hn, gn, rows, cols) in [
                ("gate_proj", "gate", dff, H),
                ("up_proj", "up", dff, H),
                ("down_proj", "down", H, dff),
            ] {
                fx.both(
                    &format!("{m}shared_mlp.{hn}.weight"),
                    &format!("{g}ffn_{gn}_shexp.weight"),
                    &[rows, cols],
                    0.6,
                );
            }
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "hunyuan-moe");
        assert_same(&a, &b);
        assert!(crate::hunyuan::config_from_gguf(&fam.gguf).unwrap().qk_norm);

        // Ernie 4.5 MoE: first layer dense, routing bias [1, E], shared experts
        let json = format!(
            r#"{{"model_type":"ernie4_5_moe","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"head_dim":{hd},"intermediate_size":{dff},"moe_intermediate_size":{ff},
            "moe_num_experts":{e},"moe_k":2,"moe_layer_start_index":1,"moe_layer_interval":1,"moe_num_shared_experts":1,
            "rope_theta":10000.0,"rms_norm_eps":1e-5,"use_bias":false,"vocab_size":{V}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.6,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            dense_attn(&mut fx, &p, &g, nh, nkv, hd, false);
            fx.norm(
                &format!("{p}post_attention_layernorm.weight"),
                &format!("{g}ffn_norm.weight"),
                H,
            );
            let m = format!("{p}mlp.");
            if i == 0 {
                for (hn, gn, rows, cols) in [
                    ("gate_proj", "gate", dff, H),
                    ("up_proj", "up", dff, H),
                    ("down_proj", "down", H, dff),
                ] {
                    fx.both(
                        &format!("{m}{hn}.weight"),
                        &format!("{g}ffn_{gn}.weight"),
                        &[rows, cols],
                        0.6,
                    );
                }
            } else {
                fx.both(
                    &format!("{m}gate.weight"),
                    &format!("{g}ffn_gate_inp.weight"),
                    &[e, H],
                    1.0,
                );
                let bias = fx.rnd(e, 0.3);
                fx.hf(
                    &format!("{m}moe_statics.e_score_correction_bias"),
                    &[1, e],
                    bias.clone(),
                );
                fx.gg(&format!("{g}exp_probs_b.bias"), &[e], bias);
                fx.experts(
                    &format!("{m}experts."),
                    &g,
                    ["gate_proj", "up_proj", "down_proj"],
                    e,
                    ff,
                    H,
                    0.6,
                );
                for (hn, gn, rows, cols) in [
                    ("gate_proj", "gate", ff, H),
                    ("up_proj", "up", ff, H),
                    ("down_proj", "down", H, ff),
                ] {
                    fx.both(
                        &format!("{m}shared_experts.{hn}.weight"),
                        &format!("{g}ffn_{gn}_shexp.weight"),
                        &[rows, cols],
                        0.6,
                    );
                }
            }
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "ernie4_5-moe");
        assert_same(&a, &b);
        let cfg = crate::ernie::config_from_gguf(&fam.gguf).unwrap();
        assert!(cfg.interleaved && !cfg.is_moe(0) && cfg.is_moe(1));
    }

    #[test]
    fn grok_with_community_port_names() {
        let (l, nh, nkv, hd, e, ff) = (2, 4, 2, 8, 4, 16);
        let json = format!(
            r#"{{"model_type":"grok-1","num_hidden_layers":{l},"hidden_size":{H},"num_attention_heads":{nh},
            "num_key_value_heads":{nkv},"num_experts":{e},"num_experts_per_tok":2,"intermediate_size":{ff},
            "rms_norm_eps":1e-5,"rope_theta":10000.0,"embedding_multiplier_scale":78.38367176906169,
            "output_multiplier_scale":0.5773502691896257,"attn_output_multiplier":0.35,"max_attn_value":30.0,
            "max_position_embeddings":64,"vocab_size":{V}}}"#
        );
        let mut fx = Fx::new(false);
        fx.both(
            "model.embed_tokens.weight",
            "token_embd.weight",
            &[V, H],
            0.05,
        );
        fx.norm("model.norm.weight", "output_norm.weight", H);
        fx.both("lm_head.weight", "output.weight", &[V, H], 0.6);
        for i in 0..l {
            let (p, g) = (format!("model.layers.{i}."), format!("blk.{i}."));
            for (hn, gn, rows, cols) in [
                ("q", "q", nh * hd, H),
                ("k", "k", nkv * hd, H),
                ("v", "v", nkv * hd, H),
                ("o", "output", H, nh * hd),
            ] {
                fx.both(
                    &format!("{p}attn.{hn}_proj.weight"),
                    &format!("{g}attn_{gn}.weight"),
                    &[rows, cols],
                    0.6,
                );
            }
            for (hn, gn) in [
                ("pre_attn_norm", "attn_norm"),
                ("post_attn_norm", "attn_out_norm"),
                ("pre_moe_norm", "ffn_norm"),
                ("post_moe_norm", "layer_output_norm"),
            ] {
                fx.norm(&format!("{p}{hn}.weight"), &format!("{g}{gn}.weight"), H);
            }
            fx.both(
                &format!("{p}moe_block.gate.weight"),
                &format!("{g}ffn_gate_inp.weight"),
                &[e, H],
                1.0,
            );
            fx.experts(
                &format!("{p}moe_block.experts."),
                &g,
                ["linear", "linear_v", "linear_1"],
                e,
                ff,
                H,
                0.6,
            );
        }
        let (a, b, fam) = pair(&fx, &json, &TOKS, 1);
        assert_eq!(fam.arch, "grok");
        assert_same(&a, &b);
        let cfg = crate::grok::GrokConfig::from_gguf(&fam.gguf).unwrap();
        assert_eq!((cfg.softcap, cfg.attn_scale, cfg.experts), (30.0, 0.35, e));
    }

    #[test]
    fn unknown_families_and_broken_folders_are_errors_not_panics() {
        assert!(handles_hf("gpt_oss") && handles_hf("deepseek_v3") && handles_hf("kimi_k2"));
        assert!(!handles_hf("llama") && handles_hf("umt5"));
        let dir = tmpdir();
        let d: T = ("x".into(), vec![2], vec![1.0, 2.0]);
        write_st(&dir.join("model.safetensors"), &[&d], false);
        let open = || SafeTensors::open(&dir).unwrap();
        assert!(matches!(
            open_hf_family(open(), r#"{"model_type":"llama"}"#),
            Err(FamilyError::Unsupported(_))
        ));
        assert!(open_hf_family(open(), "[]").is_err());
        assert!(open_hf_family(open(), "{").is_err());
        // right family, nothing in the folder
        let e = open_hf_family(
            open(),
            r#"{"model_type":"minimax_m2","hidden_size":8,"num_attention_heads":2,"num_hidden_layers":1,"num_local_experts":2,"num_experts_per_tok":1,"intermediate_size":4}"#,
        );
        assert!(matches!(e, Err(FamilyError::Config(_))));
    }
}
