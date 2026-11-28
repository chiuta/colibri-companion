//! RoPE scaling as one reusable helper: from a Hugging Face `rope_scaling` / `rope_parameters`
//! object or from GGUF metadata (and the `rope_freqs.weight` / `rope_factors_*.weight` tensors) to
//! the table of inverse frequencies of the rotated pairs plus the attention magnitude factor that
//! multiplies the cosines and sines (so the query-key score carries its square).
//!
//! Supported: `linear`, `dynamic` (NTK-aware), `yarn` (blend of interpolated and original
//! frequencies, attention factor `0.1 ln(factor) + 1` or the configured one, `mscale` /
//! `mscale_all_dim`), `llama3`, `longrope` (`short_factor` / `long_factor` lists) and frequency
//! divisors from `rope_freqs.weight` (what llama.cpp's converter bakes a llama3 scaling into).
//!
//! The table is `(inv_freq, mscale)`, the same shape [`crate::model::rope_inv_freq`] returns, so
//! [`crate::model::rope_apply`] and [`crate::hunyuan::rope_pairs`] consume it directly.
//!
//! Conventions, where Hugging Face and llama.cpp differ:
//! * YaRN from a GGUF: `rope.scaling.attn_factor` *multiplies* `0.1 ln(factor) + 1` (llama.cpp's
//!   `attn_factor`); from Hugging Face `attention_factor` *replaces* it.
//! * LongRoPE: the long list is used when the configured window exceeds the original window and
//!   the short one otherwise, for the whole run (llama.cpp does the same; Hugging Face switches on the
//!   live length, which would change the rotation of keys already cached). The attention factor is
//!   `sqrt(1 + ln(factor) / ln(original))` unless given.
//! * Dynamic NTK has no GGUF key in llama.cpp; the type name `dynamic` is accepted here so that files
//!   written by this project's tools can carry it. The window it compares against is the original
//!   window when one is given, else the context.
//!
//! Written from the published formulas; checked against the closed forms in the tests below, not
//! against a Hugging Face or llama.cpp run.
use crate::gguf::{Gguf, Value};
use crate::loader::TensorSource;
use crate::simd::rmath::{ln64, powf64};
use serde_json::Value as J;
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    None,
    Linear,
    Dynamic,
    Yarn,
    Llama3,
    LongRope,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RopeSpec {
    pub kind: Kind,
    pub factor: f64,
    /// original window (`original_max_position_embeddings`); 0 = not given
    pub orig_max: f64,
    /// the model's configured window
    pub context: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// final attention factor when known (already combined for GGUF YaRN)
    pub attn_factor: Option<f64>,
    /// Hugging Face YaRN `mscale` and `mscale_all_dim`
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
    /// Hugging Face YaRN `truncate` (round the correction range to whole pairs)
    pub truncate: bool,
    /// LongRoPE divisors, one per pair
    pub short: Vec<f64>,
    pub long: Vec<f64>,
    /// `rope_freqs.weight`: one divisor per pair, applied to the base frequencies first
    pub freq_factors: Vec<f64>,
}

impl RopeSpec {
    pub fn none() -> RopeSpec {
        RopeSpec {
            kind: Kind::None,
            factor: 1.0,
            orig_max: 0.0,
            context: 0.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attn_factor: None,
            mscale: None,
            mscale_all_dim: None,
            truncate: true,
            short: vec![],
            long: vec![],
            freq_factors: vec![],
        }
    }

    /// Does the table depend on the position (so it must be asked for per token)?
    pub fn position_dependent(&self) -> bool {
        self.kind == Kind::Dynamic
    }

    /// Plain RoPE with nothing to apply.
    pub fn is_plain(&self) -> bool {
        self.kind == Kind::None && self.freq_factors.is_empty()
    }

    /// From a Hugging Face config: `c` is the (text) config, `root` the top level, which may hold
    /// the rope object or `original_max_position_embeddings` instead. `context` is
    /// `max_position_embeddings`.
    pub fn from_hf(c: &J, root: &J, context: usize) -> Result<RopeSpec, String> {
        let mut s = RopeSpec::none();
        s.context = context as f64;
        let Some(r) = ["rope_scaling", "rope_parameters"]
            .iter()
            .find_map(|k| c.get(*k).or_else(|| root.get(*k)).filter(|v| v.is_object()))
        else {
            return Ok(s);
        };
        let kind = r
            .get("rope_type")
            .or_else(|| r.get("type"))
            .and_then(J::as_str)
            .unwrap_or("default");
        let f = |k: &str| r.get(k).and_then(J::as_f64);
        let top_orig = c
            .get("original_max_position_embeddings")
            .or_else(|| root.get("original_max_position_embeddings"))
            .and_then(J::as_f64);
        let orig = f("original_max_position_embeddings").or(top_orig);
        let factor = f("factor");
        match kind {
            "default" | "none" | "mrope" => return Ok(s),
            "linear" => s.kind = Kind::Linear,
            "dynamic" => s.kind = Kind::Dynamic,
            "yarn" => {
                s.kind = Kind::Yarn;
                s.beta_fast = f("beta_fast").unwrap_or(32.0);
                s.beta_slow = f("beta_slow").unwrap_or(1.0);
                s.attn_factor = f("attention_factor");
                s.mscale = f("mscale");
                s.mscale_all_dim = f("mscale_all_dim");
                s.truncate = r.get("truncate").and_then(J::as_bool).unwrap_or(true);
            }
            "llama3" => {
                s.kind = Kind::Llama3;
                s.low_freq_factor = f("low_freq_factor").unwrap_or(1.0);
                s.high_freq_factor = f("high_freq_factor").unwrap_or(4.0);
            }
            "longrope" | "su" => {
                s.kind = Kind::LongRope;
                s.attn_factor = f("attention_factor");
                let list = |k: &str| -> Result<Vec<f64>, String> {
                    r.get(k)
                        .and_then(J::as_array)
                        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
                        .ok_or_else(|| format!("longrope scaling without `{k}`"))
                };
                s.short = list("short_factor")?;
                s.long = list("long_factor")?;
            }
            other => return Err(format!("rope scaling `{other}` is not supported")),
        }
        s.orig_max = orig.unwrap_or(0.0);
        // Hugging Face: a named original window defines the factor as window / original window
        s.factor = match (factor, orig) {
            (_, Some(o)) if s.kind == Kind::LongRope && o > 0.0 => s.context / o,
            (Some(f), _) => f,
            (None, Some(o)) if o > 0.0 && s.kind == Kind::Yarn => s.context / o,
            _ => 1.0,
        };
        s.validate()?;
        Ok(s)
    }

    /// From GGUF metadata (`{arch}.rope.scaling.*`). The divisor tensors are attached afterwards
    /// with [`RopeSpec::attach_tensors`].
    pub fn from_gguf(g: &Gguf, arch: &str, context: usize) -> Result<RopeSpec, String> {
        let mut s = RopeSpec::none();
        s.context = context as f64;
        let key = |k: &str| format!("{arch}.rope.scaling.{k}");
        let num = |k: &str| g.meta.get(&key(k)).and_then(Value::as_f64);
        let kind = g.meta.get(&key("type")).and_then(Value::as_str);
        let factor = num("factor").filter(|v| v.is_finite() && *v > 0.0);
        s.orig_max = num("original_context_length").unwrap_or(0.0);
        let has_lists = g
            .tensors
            .iter()
            .any(|t| t.name == "rope_factors_long.weight")
            && g.tensors
                .iter()
                .any(|t| t.name == "rope_factors_short.weight");
        let kind = match kind {
            None if has_lists => Kind::LongRope,
            None | Some("none" | "") => Kind::None,
            Some("linear") => Kind::Linear,
            Some("dynamic") => Kind::Dynamic,
            Some("yarn") => Kind::Yarn,
            Some("llama3") => Kind::Llama3,
            Some("longrope" | "su") => Kind::LongRope,
            Some(other) => return Err(format!("rope scaling `{other}` is not supported")),
        };
        s.kind = kind;
        let attn = num("attn_factor").filter(|v| v.is_finite() && *v > 0.0);
        match kind {
            Kind::None => {}
            Kind::Yarn => {
                s.factor = factor.unwrap_or(1.0);
                s.beta_fast = num("yarn_beta_fast").unwrap_or(32.0);
                s.beta_slow = num("yarn_beta_slow").unwrap_or(1.0);
                s.attn_factor = Some(attn.unwrap_or(1.0) * yarn_mscale(s.factor));
            }
            Kind::Llama3 => {
                s.factor = factor.unwrap_or(1.0);
                s.low_freq_factor = num("low_freq_factor").unwrap_or(1.0);
                s.high_freq_factor = num("high_freq_factor").unwrap_or(4.0);
            }
            Kind::LongRope => {
                // like llama.cpp: factor = window / original window
                s.factor = if s.orig_max > 1.0 {
                    s.context / s.orig_max
                } else {
                    factor.unwrap_or(1.0)
                };
                s.attn_factor = attn;
            }
            _ => s.factor = factor.unwrap_or(1.0),
        }
        s.validate_light()?;
        Ok(s)
    }

    /// Read the divisor tensors a GGUF carries: `rope_freqs.weight` (any type), and the two
    /// `rope_factors_*.weight` lists of LongRoPE. `pairs` is the number of rotated pairs.
    pub fn attach_tensors(&mut self, src: &dyn TensorSource, pairs: usize) -> Result<(), String> {
        let rd = |n: &str| -> Result<Vec<f64>, String> {
            let v = src.read(n).map_err(|e| format!("{n}: {e}"))?;
            if v.len() != pairs || v.iter().any(|x| !(x.is_finite() && *x > 0.0)) {
                return Err(format!("{n}: expected {pairs} positive divisors"));
            }
            Ok(v.into_iter().map(f64::from).collect())
        };
        if src.has("rope_freqs.weight") {
            self.freq_factors = rd("rope_freqs.weight")?;
        }
        if self.kind == Kind::LongRope {
            if !(src.has("rope_factors_long.weight") && src.has("rope_factors_short.weight")) {
                return Err(
                    "LongRoPE without rope_factors_short / rope_factors_long tensors".into(),
                );
            }
            self.short = rd("rope_factors_short.weight")?;
            self.long = rd("rope_factors_long.weight")?;
        }
        Ok(())
    }

    fn validate_light(&self) -> Result<(), String> {
        let pos = |v: f64| v.is_finite() && v > 0.0;
        if !(pos(self.factor)
            && pos(self.beta_fast)
            && pos(self.beta_slow)
            && pos(self.low_freq_factor)
            && pos(self.high_freq_factor))
        {
            return Err("rope scaling parameters must be positive numbers".into());
        }
        if self.kind == Kind::Llama3 && self.low_freq_factor == self.high_freq_factor {
            return Err("llama3 rope scaling needs low_freq_factor != high_freq_factor".into());
        }
        if !self.orig_max.is_finite() || self.orig_max < 0.0 {
            return Err("the original window must not be negative".into());
        }
        if self.kind == Kind::Llama3 && self.orig_max < 1.0 {
            return Err("llama3 rope scaling needs original_max_position_embeddings".into());
        }
        if let Some(a) = self.attn_factor
            && !(a.is_finite() && a > 0.0)
        {
            return Err("the attention factor must be positive".into());
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        self.validate_light()?;
        if self.kind == Kind::LongRope {
            let ok = |l: &[f64]| !l.is_empty() && l.iter().all(|x| x.is_finite() && *x > 0.0);
            if !ok(&self.short) || !ok(&self.long) || self.short.len() != self.long.len() {
                return Err("longrope short_factor / long_factor are missing or unusable".into());
            }
            if self.orig_max <= 1.0 && self.attn_factor.is_none() && self.factor > 1.0 {
                return Err("longrope without an original window".into());
            }
        }
        Ok(())
    }

    /// Check the spec fits `pairs` rotated pairs (lists, divisors).
    pub fn fits(&self, pairs: usize) -> Result<(), String> {
        // (a GGUF's lists arrive later, with `attach_tensors`, which checks them itself)
        let listed = !self.short.is_empty() || !self.long.is_empty();
        if self.kind == Kind::LongRope
            && listed
            && (self.short.len() != pairs || self.long.len() != pairs)
        {
            return Err(format!(
                "longrope lists have {} / {} entries, the model rotates {pairs} pairs",
                self.short.len(),
                self.long.len()
            ));
        }
        if !self.freq_factors.is_empty() && self.freq_factors.len() != pairs {
            return Err(format!(
                "rope_freqs has {} entries, the model rotates {pairs} pairs",
                self.freq_factors.len()
            ));
        }
        Ok(())
    }

    /// `(inverse frequencies, attention factor)` for `rot` rotated values at base `theta`, when the
    /// sequence is `seq_len` tokens long (only dynamic NTK looks at it).
    pub fn table(&self, theta: f64, rot: usize, seq_len: usize) -> (Vec<f64>, f64) {
        let pairs = rot / 2;
        let d = rot as f64;
        let ff = |i: usize| self.freq_factors.get(i).copied().unwrap_or(1.0);
        let base = |th: f64| -> Vec<f64> {
            (0..pairs)
                .map(|i| powf64(th, -(2.0 * i as f64) / d) / ff(i))
                .collect()
        };
        match self.kind {
            Kind::None => (base(theta), self.attn_factor.unwrap_or(1.0)),
            Kind::Linear => (
                base(theta).into_iter().map(|f| f / self.factor).collect(),
                1.0,
            ),
            Kind::Dynamic => {
                let max = if self.orig_max > 0.0 {
                    self.orig_max
                } else {
                    self.context
                };
                let seq = seq_len as f64;
                let th = if seq > max && rot > 2 {
                    theta * powf64(self.factor * seq / max - (self.factor - 1.0), d / (d - 2.0))
                } else {
                    theta
                };
                (base(th), 1.0)
            }
            Kind::Llama3 => {
                let (lo, hi, om) = (self.low_freq_factor, self.high_freq_factor, self.orig_max);
                let v = base(theta)
                    .into_iter()
                    .map(|f| {
                        let wl = 2.0 * std::f64::consts::PI / f;
                        if wl < om / hi {
                            f
                        } else if wl > om / lo {
                            f / self.factor
                        } else {
                            let sm = (om / wl - lo) / (hi - lo);
                            (1.0 - sm) * f / self.factor + sm * f
                        }
                    })
                    .collect();
                (v, 1.0)
            }
            Kind::Yarn => {
                let om = if self.orig_max > 0.0 {
                    self.orig_max
                } else {
                    self.context
                };
                let corr = |rot_n: f64| {
                    d * ln64(om / (rot_n * 2.0 * std::f64::consts::PI)) / (2.0 * ln64(theta))
                };
                let (mut lo, mut hi) = (corr(self.beta_fast), corr(self.beta_slow));
                if self.truncate {
                    lo = lo.floor();
                    hi = hi.ceil();
                }
                let (lo, hi) = (lo.max(0.0), hi.min(d - 1.0));
                let hi = if hi == lo { hi + 0.001 } else { hi };
                let v = base(theta)
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let extra = 1.0 - ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                        f / self.factor * (1.0 - extra) + f * extra
                    })
                    .collect();
                let m =
                    self.attn_factor
                        .unwrap_or_else(|| match (self.mscale, self.mscale_all_dim) {
                            (Some(a), Some(b)) => {
                                get_mscale(self.factor, a) / get_mscale(self.factor, b)
                            }
                            _ => yarn_mscale(self.factor),
                        });
                (v, m)
            }
            Kind::LongRope => {
                let om = if self.orig_max > 1.0 {
                    self.orig_max
                } else {
                    self.context
                };
                let list = if self.context > om {
                    &self.long
                } else {
                    &self.short
                };
                let v = (0..pairs)
                    .map(|i| {
                        1.0 / (list.get(i).copied().unwrap_or(1.0)
                            * powf64(theta, 2.0 * i as f64 / d))
                            / ff(i)
                    })
                    .collect();
                let f = self.factor;
                let m = self.attn_factor.unwrap_or(if f <= 1.0 || om <= 1.0 {
                    1.0
                } else {
                    (1.0 + ln64(f) / ln64(om)).sqrt()
                });
                (v, m)
            }
        }
    }
}

/// `0.1 ln(factor) + 1` (1 when the factor does not stretch).
pub fn yarn_mscale(factor: f64) -> f64 {
    get_mscale(factor, 1.0)
}
fn get_mscale(factor: f64, m: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * m * ln64(factor) + 1.0
    }
}

/// A [`RopeSpec`] bound to a base and a rotated width, with the table cached when it does not
/// depend on the position.
#[derive(Clone, Debug)]
pub struct RopeTable {
    spec: RopeSpec,
    theta: f64,
    rot: usize,
    fixed: Option<(Vec<f64>, f64)>,
}
impl RopeTable {
    pub fn new(spec: RopeSpec, theta: f64, rot: usize) -> Result<RopeTable, String> {
        spec.fits(rot / 2)?;
        let fixed = (!spec.position_dependent()).then(|| spec.table(theta, rot, 0));
        Ok(RopeTable {
            spec,
            theta,
            rot,
            fixed,
        })
    }
    /// The table for a token whose sequence is `seq_len` long (its position + 1).
    pub fn at(&self, seq_len: usize) -> Cow<'_, (Vec<f64>, f64)> {
        match &self.fixed {
            Some(t) => Cow::Borrowed(t),
            None => Cow::Owned(self.spec.table(self.theta, self.rot, seq_len)),
        }
    }
    pub fn spec(&self) -> &RopeSpec {
        &self.spec
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::rope_inv_freq;
    use serde_json::json;
    use std::f64::consts::PI;

    const TH: f64 = 10_000.0;
    const ROT: usize = 16;

    fn base(th: f64, rot: usize) -> Vec<f64> {
        (0..rot / 2)
            .map(|i| th.powf(-(2.0 * i as f64) / rot as f64))
            .collect()
    }
    fn same(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-12 * y.abs().max(1e-300), "{x} vs {y}");
        }
    }
    fn hf(r: J, context: usize) -> Result<RopeSpec, String> {
        let c = json!({ "rope_scaling": r });
        RopeSpec::from_hf(&c, &c, context)
    }

    #[test]
    fn plain_and_linear() {
        let s = RopeSpec::none();
        assert!(s.is_plain());
        let (t, m) = s.table(TH, ROT, 5);
        same(&t, &base(TH, ROT));
        assert_eq!(m, 1.0);
        let l = hf(json!({"rope_type":"linear","factor":4.0}), 64).unwrap();
        let (t, m) = l.table(TH, ROT, 5);
        same(
            &t,
            &base(TH, ROT).iter().map(|f| f / 4.0).collect::<Vec<_>>(),
        );
        assert_eq!(m, 1.0);
        // `type` is the old spelling
        assert_eq!(
            hf(json!({"type":"linear","factor":2.0}), 64).unwrap().kind,
            Kind::Linear
        );
        for plain in [json!({"rope_type":"default"}), json!({"rope_type":"mrope"})] {
            assert!(hf(plain, 64).unwrap().is_plain());
        }
    }

    #[test]
    fn dynamic_ntk_follows_the_closed_form_beyond_the_window_only() {
        let s = hf(
            json!({"rope_type":"dynamic","factor":4.0,"original_max_position_embeddings":32}),
            128,
        )
        .unwrap();
        assert!(s.position_dependent());
        for n in [1, 17, 32] {
            same(&s.table(TH, ROT, n).0, &base(TH, ROT));
        }
        for n in [33usize, 64, 100] {
            let th = TH * (4.0 * n as f64 / 32.0 - 3.0).powf(ROT as f64 / (ROT as f64 - 2.0));
            same(&s.table(TH, ROT, n).0, &base(th, ROT));
            assert_eq!(s.table(TH, ROT, n).1, 1.0);
        }
        // without an original window the context is the window
        let c = hf(json!({"rope_type":"dynamic","factor":2.0}), 40).unwrap();
        same(&c.table(TH, ROT, 40).0, &base(TH, ROT));
        assert_ne!(c.table(TH, ROT, 41).0, base(TH, ROT));
        let t = RopeTable::new(s, TH, ROT).unwrap();
        assert_ne!(t.at(10).0, t.at(90).0);
    }

    fn yarn_ref(f: f64, om: f64, bf: f64, bs: f64, th: f64, rot: usize, trunc: bool) -> Vec<f64> {
        let d = rot as f64;
        let dim = |n: f64| d * (om / (n * 2.0 * PI)).ln() / (2.0 * th.ln());
        let (mut lo, mut hi) = (dim(bf), dim(bs));
        if trunc {
            lo = lo.floor();
            hi = hi.ceil();
        }
        let (lo, hi) = (lo.max(0.0), hi.min(d - 1.0));
        let hi = if lo == hi { hi + 0.001 } else { hi };
        base(th, rot)
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let ramp = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                (b / f) * ramp + b * (1.0 - ramp)
            })
            .collect()
    }

    #[test]
    fn yarn_matches_the_formula_and_the_existing_helper() {
        let s = hf(
            json!({"rope_type":"yarn","factor":8.0,"original_max_position_embeddings":16}),
            128,
        )
        .unwrap();
        let (t, m) = s.table(TH, ROT, 1);
        same(&t, &yarn_ref(8.0, 16.0, 32.0, 1.0, TH, ROT, true));
        assert!((m - (1.0 + 0.1 * 8f64.ln())).abs() < 1e-12);
        // identical to what model.rs computes
        let (u, mu) = rope_inv_freq(
            TH,
            ROT,
            crate::arch::RopeScaling::Yarn {
                factor: 8.0,
                original_max: 16.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0 + 0.1 * 8f64.ln(),
            },
        );
        same(&t, &u);
        assert!((m - mu).abs() < 1e-12);
        // both ends really are different from plain and from fully interpolated
        let b = base(TH, ROT);
        assert_eq!(t[0], b[0]);
        assert!((t[ROT / 2 - 1] - b[ROT / 2 - 1] / 8.0).abs() < 1e-12);
        // explicit attention factor, betas, truncate off, mscale / mscale_all_dim
        let s = hf(
            json!({"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":16,
                "attention_factor":1.7,"beta_fast":20.0,"beta_slow":2.0,"truncate":false}),
            64,
        )
        .unwrap();
        let (t, m) = s.table(TH, ROT, 1);
        same(&t, &yarn_ref(4.0, 16.0, 20.0, 2.0, TH, ROT, false));
        assert_eq!(m, 1.7);
        let s = hf(
            json!({"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":16,
                "mscale":1.0,"mscale_all_dim":0.5}),
            64,
        )
        .unwrap();
        let want = (1.0 + 0.1 * 4f64.ln()) / (1.0 + 0.05 * 4f64.ln());
        assert!((s.table(TH, ROT, 1).1 - want).abs() < 1e-12);
        // factor derived from the windows when the config does not give one
        let s = hf(
            json!({"rope_type":"yarn","original_max_position_embeddings":16}),
            64,
        )
        .unwrap();
        assert_eq!(s.factor, 4.0);
        // a factor of 1 leaves the attention magnitude alone
        assert_eq!(yarn_mscale(1.0), 1.0);
    }

    #[test]
    fn llama3_matches_the_formula_in_all_three_bands() {
        let s = hf(
            json!({"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
                "high_freq_factor":4.0,"original_max_position_embeddings":64}),
            512,
        )
        .unwrap();
        let (t, m) = s.table(TH, ROT, 1);
        assert_eq!(m, 1.0);
        let (mut hi_n, mut lo_n, mut mid_n) = (0, 0, 0);
        for (i, b) in base(TH, ROT).into_iter().enumerate() {
            let wl = 2.0 * PI / b;
            let want = if wl < 64.0 / 4.0 {
                hi_n += 1;
                b
            } else if wl > 64.0 / 1.0 {
                lo_n += 1;
                b / 8.0
            } else {
                mid_n += 1;
                let sm = (64.0 / wl - 1.0) / 3.0;
                (1.0 - sm) * b / 8.0 + sm * b
            };
            assert!((t[i] - want).abs() < 1e-12 * want, "{i}");
        }
        assert!(hi_n > 0 && lo_n > 0 && mid_n > 0, "{hi_n} {lo_n} {mid_n}");
        let (u, _) = rope_inv_freq(
            TH,
            ROT,
            crate::arch::RopeScaling::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max: 64.0,
            },
        );
        same(&t, &u);
        // missing original window or equal factors are errors
        assert!(hf(json!({"rope_type":"llama3","factor":8.0}), 64).is_err());
        assert!(
            hf(
                json!({"rope_type":"llama3","factor":8.0,"low_freq_factor":2.0,
                "high_freq_factor":2.0,"original_max_position_embeddings":64}),
                64
            )
            .is_err()
        );
    }

    #[test]
    fn longrope_uses_the_lists_and_the_attention_factor() {
        let short: Vec<f64> = (0..ROT / 2).map(|i| 1.0 + 0.1 * i as f64).collect();
        let long: Vec<f64> = (0..ROT / 2).map(|i| 2.0 + 0.5 * i as f64).collect();
        let cfg = |ctx| {
            let c = json!({"original_max_position_embeddings": 16,
                "rope_scaling": {"rope_type":"longrope","short_factor":short,"long_factor":long}});
            RopeSpec::from_hf(&c, &c, ctx)
        };
        // window beyond the original: the long list, factor = window / original
        let s = cfg(64).unwrap();
        assert_eq!(s.factor, 4.0);
        let (t, m) = s.table(TH, ROT, 1);
        let want: Vec<f64> = (0..ROT / 2)
            .map(|i| 1.0 / (long[i] * TH.powf(2.0 * i as f64 / ROT as f64)))
            .collect();
        same(&t, &want);
        assert!((m - (1.0 + 4f64.ln() / 16f64.ln()).sqrt()).abs() < 1e-12);
        // within the original window: the short list and no magnitude change
        let s = cfg(16).unwrap();
        let (t, m) = s.table(TH, ROT, 1);
        let want: Vec<f64> = (0..ROT / 2)
            .map(|i| 1.0 / (short[i] * TH.powf(2.0 * i as f64 / ROT as f64)))
            .collect();
        same(&t, &want);
        assert_eq!(m, 1.0);
        // the same table as the Spec of arch.rs would give
        // explicit attention factor wins
        let c = json!({"rope_scaling": {"rope_type":"longrope","short_factor":short,
            "long_factor":long,"attention_factor":1.3,"original_max_position_embeddings":16}});
        assert_eq!(
            RopeSpec::from_hf(&c, &c, 64).unwrap().table(TH, ROT, 1).1,
            1.3
        );
        // errors: no lists, different lengths, wrong length for the model
        assert!(hf(json!({"rope_type":"longrope"}), 64).is_err());
        let c = json!({"rope_scaling": {"rope_type":"longrope","short_factor":[1.0],
            "long_factor":[1.0,2.0]}});
        assert!(RopeSpec::from_hf(&c, &c, 64).is_err());
        assert!(RopeTable::new(cfg(64).unwrap(), TH, 8).is_err());
        assert!(RopeTable::new(cfg(64).unwrap(), TH, ROT).is_ok());
    }

    #[test]
    fn divisor_tensors_divide_the_base_frequencies() {
        let mut s = RopeSpec::none();
        s.freq_factors = (0..ROT / 2).map(|i| 1.0 + i as f64).collect();
        assert!(!s.is_plain());
        let (t, _) = s.table(TH, ROT, 1);
        let b = base(TH, ROT);
        for i in 0..ROT / 2 {
            assert!((t[i] - b[i] / (1.0 + i as f64)).abs() < 1e-15);
        }
        assert!(s.fits(ROT / 2).is_ok() && s.fits(3).is_err());
        // linear on top of them divides again
        s.kind = Kind::Linear;
        s.factor = 2.0;
        assert!((s.table(TH, ROT, 1).0[3] - b[3] / 8.0).abs() < 1e-15);
    }

    fn gguf(meta: &[(&str, Value)]) -> Gguf {
        let mut g = Gguf::default();
        g.meta
            .insert("general.architecture".into(), Value::Str("x".into()));
        for (k, v) in meta {
            g.meta.insert(format!("x.rope.scaling.{k}"), v.clone());
        }
        g
    }

    #[test]
    fn gguf_keys_follow_llama_cpp() {
        let none = RopeSpec::from_gguf(&gguf(&[]), "x", 64).unwrap();
        assert!(none.is_plain());
        let n = RopeSpec::from_gguf(&gguf(&[("type", Value::Str("none".into()))]), "x", 64);
        assert!(n.unwrap().is_plain());
        let l = RopeSpec::from_gguf(
            &gguf(&[
                ("type", Value::Str("linear".into())),
                ("factor", Value::F64(4.0)),
            ]),
            "x",
            64,
        )
        .unwrap();
        assert_eq!((l.kind, l.factor), (Kind::Linear, 4.0));
        // YaRN: attn_factor multiplies the usual 0.1 ln(factor) + 1
        let y = |a: Option<f64>| {
            let mut m = vec![
                ("type", Value::Str("yarn".into())),
                ("factor", Value::F64(8.0)),
                ("original_context_length", Value::U64(16)),
            ];
            if let Some(a) = a {
                m.push(("attn_factor", Value::F64(a)));
            }
            RopeSpec::from_gguf(&gguf(&m), "x", 128).unwrap()
        };
        let (t, m) = y(None).table(TH, ROT, 1);
        same(&t, &yarn_ref(8.0, 16.0, 32.0, 1.0, TH, ROT, true));
        assert!((m - (1.0 + 0.1 * 8f64.ln())).abs() < 1e-12);
        let m2 = y(Some(2.0)).table(TH, ROT, 1).1;
        assert!((m2 - 2.0 * m).abs() < 1e-12);
        // the same scaling from Hugging Face gives the same table
        let h = hf(
            json!({"rope_type":"yarn","factor":8.0,"original_max_position_embeddings":16}),
            128,
        )
        .unwrap();
        same(&h.table(TH, ROT, 1).0, &t);
        // longrope declared: lists come from tensors, so the metadata alone is fine but the
        // attached source must have them
        let lr = RopeSpec::from_gguf(
            &gguf(&[
                ("type", Value::Str("longrope".into())),
                ("original_context_length", Value::U64(16)),
            ]),
            "x",
            64,
        )
        .unwrap();
        assert_eq!((lr.kind, lr.factor), (Kind::LongRope, 4.0));
        // unknown type
        assert!(
            RopeSpec::from_gguf(&gguf(&[("type", Value::Str("weird".into()))]), "x", 64).is_err()
        );
        // nonsense numbers
        let bad = gguf(&[
            ("type", Value::Str("yarn".into())),
            ("attn_factor", Value::F64(-1.0)),
        ]);
        // a negative attn_factor is ignored, the factor stays usable
        assert!(RopeSpec::from_gguf(&bad, "x", 64).is_ok());
    }

    struct Src(std::collections::HashMap<String, Vec<f32>>);
    impl TensorSource for Src {
        fn read(&self, n: &str) -> Result<Vec<f32>, crate::loader::LoadError> {
            self.0
                .get(n)
                .cloned()
                .ok_or_else(|| crate::loader::LoadError::Format(format!("{n} missing")))
        }
        fn has(&self, n: &str) -> bool {
            self.0.contains_key(n)
        }
    }

    #[test]
    fn tensors_are_attached_and_checked() {
        let mut src = Src(Default::default());
        let mut s = RopeSpec::none();
        s.attach_tensors(&src, 8).unwrap();
        assert!(s.is_plain());
        src.0.insert("rope_freqs.weight".into(), vec![2.0; 8]);
        s.attach_tensors(&src, 8).unwrap();
        assert_eq!(s.freq_factors, vec![2.0; 8]);
        assert!(s.attach_tensors(&src, 4).is_err());
        src.0.insert("rope_freqs.weight".into(), vec![0.0; 8]);
        assert!(RopeSpec::none().attach_tensors(&src, 8).is_err());
        let mut lr = RopeSpec::none();
        lr.kind = Kind::LongRope;
        assert!(lr.attach_tensors(&Src(Default::default()), 8).is_err());
        let mut both = Src(Default::default());
        both.0
            .insert("rope_factors_long.weight".into(), vec![3.0; 8]);
        both.0
            .insert("rope_factors_short.weight".into(), vec![1.5; 8]);
        lr.attach_tensors(&both, 8).unwrap();
        assert_eq!((lr.long[0], lr.short[7]), (3.0, 1.5));
        // lists present without a declared type mean LongRoPE, as in llama.cpp's Phi-3 files
        let mut g = gguf(&[]);
        for n in ["rope_factors_long.weight", "rope_factors_short.weight"] {
            g.tensors.push(crate::gguf::TensorInfo {
                name: n.into(),
                dims: vec![8],
                dtype: crate::quant::DType::F32,
                offset: 0,
            });
        }
        assert_eq!(
            RopeSpec::from_gguf(&g, "x", 64).unwrap().kind,
            Kind::LongRope
        );
    }

    #[test]
    fn unsupported_or_bad_hf_scaling_is_an_error() {
        assert!(hf(json!({"rope_type":"weird"}), 64).is_err());
        assert!(hf(json!({"rope_type":"linear","factor":-2.0}), 64).is_err());
        assert!(hf(json!({"rope_type":"yarn","factor":2.0,"beta_fast":0.0}), 64).is_err());
        let none = json!({});
        assert!(RopeSpec::from_hf(&none, &none, 64).unwrap().is_plain());
    }
}
