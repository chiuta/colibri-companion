//! Baidu Ernie 4.5, run from a GGUF file: the mixture-of-experts models (`ernie4_5-moe`) and the
//! dense ones (`ernie4_5`).
//!
//! Grouped-query attention with the rotary embedding on adjacent pairs `(2i, 2i + 1)` and no QK
//! norm. Layer `i` has a mixture of experts when `i >= leading_dense_block_count` and
//! `(i + 1) % interleave_moe_layer_step == 0` (the HF `moe_layer_start_index` /
//! `moe_layer_interval`); the others have a dense gated MLP. A MoE layer adds its shared
//! expert(s) to the routed ones. Routing: softmax over all experts, top-k chosen on
//! `softmax + e_score_correction_bias` (`exp_probs_b.bias`), the weights are the plain softmax
//! values of the chosen experts, renormalised.
//!
//! It runs on the decoder in `hunyuan.rs` (own state, cache, accelerator hook), configured here.
//! Written from the published architecture. Checked on small synthetic models; **not** compared
//! with a real Ernie file.
use crate::gguf::Gguf;
pub use crate::hunyuan::HunyuanError as ErnieError;
use crate::hunyuan::MoeConfig;

pub type ErnieModel = crate::hunyuan::MoeDecoder;
pub type ErnieState = crate::hunyuan::MoeState;
pub type ErnieConfig = MoeConfig;

/// GGUF architecture names this module runs.
pub fn handles(arch: &str) -> bool {
    matches!(
        arch,
        "ernie4_5-moe" | "ernie4_5_moe" | "ernie4_5" | "ernie45" | "ernie4.5"
    )
}

/// Configuration of an `ernie4_5-moe` or (without experts) `ernie4_5` GGUF.
pub fn config_from_gguf(g: &Gguf) -> Result<ErnieConfig, ErnieError> {
    let arch = g.architecture().unwrap_or("ernie4_5");
    let moe = arch.contains("moe");
    let mut c = MoeConfig::base(g, arch, moe)?;
    c.interleaved = true;
    c.qk_norm = false;
    if moe {
        c.moe_start = g.get_u64("leading_dense_block_count").unwrap_or(0) as usize;
        c.moe_interval = g
            .get_u64("interleave_moe_layer_step")
            .filter(|v| *v > 0)
            .unwrap_or(1) as usize;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hunyuan::testkit::*;

    fn dense_kit() -> Kit {
        Kit {
            arch: "ernie4_5",
            moe: vec![false; L],
            shared: false,
            pattern: None,
            ..Kit::ernie()
        }
    }

    #[test]
    fn runs_finite_deterministic_and_batch_equals_steps() {
        let m = open(&Kit::ernie(), config_from_gguf);
        assert!(m.config().interleaved && !m.config().qk_norm);
        basics(&m);
    }

    #[test]
    fn dense_and_moe_layers_mix_by_start_and_interval() {
        for ((start, step), want) in [
            ((1, 1), [false, true, true, true]),
            ((1, 2), [false, true, false, true]),
            ((2, 1), [false, false, true, true]),
            ((0, 2), [false, true, false, true]),
            ((0, 1), [true; 4]),
        ] {
            let k = Kit {
                moe: want.to_vec(),
                pattern: Some((start, step)),
                ..Kit::ernie()
            };
            let m = open(&k, config_from_gguf);
            assert_eq!(m.moe_layers(), want, "{start} {step}");
            assert_eq!(
                (0..L).map(|i| m.config().is_moe(i)).collect::<Vec<_>>(),
                want
            );
            assert!(run(&m, &TOKS).iter().all(|v| v.is_finite()));
        }
        // a pattern that wants experts the file lacks is an error, not a panic
        let bad = Kit {
            moe: vec![false; L],
            pattern: Some((0, 1)),
            ..Kit::ernie()
        };
        let d = std::env::temp_dir().join(format!("ernie-bad-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, &bad);
        let f = crate::loader::GgufFile::open(&p).unwrap();
        let c = config_from_gguf(&f.gguf).unwrap();
        let src: std::sync::Arc<dyn crate::loader::WeightFile> = std::sync::Arc::new(f);
        assert!(ErnieModel::load(c, &src, Default::default()).is_err());
    }

    #[test]
    fn the_dense_model_has_no_experts() {
        let m = open(&dense_kit(), config_from_gguf);
        assert_eq!(m.config().experts, 0);
        assert_eq!(m.moe_layers(), vec![false; L]);
        basics(&m);
        assert_eq!(m.resident_experts(), (0, 0));
    }

    #[test]
    fn the_correction_bias_steers_the_choice_but_not_the_weights() {
        let base = run(&open(&Kit::ernie(), config_from_gguf), &TOKS);
        // a constant bias moves every score alike: nothing changes
        let same = run(
            &open(
                &Kit {
                    corr: Some(vec![0.25; E]),
                    ..Kit::ernie()
                },
                config_from_gguf,
            ),
            &TOKS,
        );
        assert_eq!(base, same);
        // a large bias on one expert makes it always chosen: the output moves
        let steered = run(
            &open(
                &Kit {
                    corr: Some(vec![0.0, 0.0, 0.0, 10.0]),
                    ..Kit::ernie()
                },
                config_from_gguf,
            ),
            &TOKS,
        );
        assert!(maxdiff(&base, &steered) > 1e-4);
        assert!(steered.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn adjacent_pair_rope_differs_from_half_split_rope() {
        // the same weights read as the half-split layout give another answer
        let a = open(&Kit::ernie(), config_from_gguf);
        let mut cfg = a.config().clone();
        cfg.interleaved = false;
        let d = std::env::temp_dir().join(format!("ernie-rope-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write(&p, &Kit::ernie());
        let src: std::sync::Arc<dyn crate::loader::WeightFile> =
            std::sync::Arc::new(crate::loader::GgufFile::open(&p).unwrap());
        let b = ErnieModel::load(cfg, &src, Default::default()).unwrap();
        assert!(maxdiff(&run(&a, &TOKS), &run(&b, &TOKS)) > 1e-4);
    }

    #[test]
    fn accelerator_matches_the_cpu_and_falls_back() {
        accel_suite(|| open(&Kit::ernie(), config_from_gguf));
        // with dense layers and no shared expert as well
        accel_suite(|| {
            open(
                &Kit {
                    moe: vec![false, true, false, true],
                    pattern: Some((1, 2)),
                    shared: false,
                    corr: Some(vec![0.0, 0.1, 0.0, 0.2]),
                    ..Kit::ernie()
                },
                config_from_gguf,
            )
        });
    }
}
