//! "Recommended for the corbul engine": one real, dated model per architecture family that
//! corbul runs, matched to this computer's memory. The catalogue is
//! `companion_core::corbul_catalog`; nothing here downloads or starts a model, it shows the
//! facts, copies the repository name and links to the page the figures were read from.

use crate::app::CompanionApp;
use crate::light_ui::tier_of;
use crate::theme::Semibold;
use crate::widgets::*;
use companion_core::corbul_catalog as cc;
use egui::{RichText, Ui};

fn format_label(f: cc::Format) -> &'static str {
    match f {
        cc::Format::Gguf => "GGUF",
        cc::Format::SafetensorsBf16 => "safetensors BF16/F16",
        cc::Format::SafetensorsF32 => "safetensors F32",
        cc::Format::SafetensorsFp8 => "safetensors FP8",
        cc::Format::Mxfp4 => "MXFP4",
        cc::Format::Gptq => "GPTQ",
        cc::Format::Awq => "AWQ",
    }
}

/// What to show for a family on `tier` GB: the catalogue's pick, or, when nothing fits, the
/// smallest verified file so the person still sees what the family needs.
fn shown_for(tier: u32, family: &str) -> Option<&'static cc::CorbulModel> {
    cc::pick_for(tier, family).or_else(|| {
        cc::by_family(family)
            .into_iter()
            .min_by_key(|m| m.size_bytes)
    })
}

impl CompanionApp {
    pub fn corbul_models_section(&mut self, ui: &mut Ui) {
        egui::CollapsingHeader::new(
            RichText::new(self.t(
                "Recomandate pentru motorul corbul",
                "Recommended for the corbul engine",
            ))
            .semibold(),
        )
        .show(ui, |ui| self.corbul_models_body(ui));
    }

    fn fit_text(&self, f: cc::Fit) -> &'static str {
        match f {
            cc::Fit::Comfortable => self.t("Încape confortabil", "Fits comfortably"),
            cc::Fit::Tight => self.t("Încape strâns", "Fits tightly"),
            cc::Fit::No => self.t("Nu încape", "Does not fit"),
        }
    }

    fn corbul_models_body(&mut self, ui: &mut Ui) {
        let p = self.p;
        let ram = self.hardware.ready().map(|h| h.ram_total_gb).unwrap_or(0.0);
        let tier = if ram > 0.0 { tier_of(ram) } else { 16 };
        muted(
            ui,
            &p,
            self.t(
                "Câte o familie de modele pe care corbul o rulează, cu un fișier real citit de pe pagina lui. Se potrivește pe memoria calculatorului; descărcarea o faci de la sursă.",
                "One model family that corbul runs, with a real file read from its page. Matched to this computer's memory; you download from the source.",
            ),
        );
        ui.label(format!(
            "{} {} GB",
            self.t("Treapta de memorie folosită:", "Memory tier used:"),
            tier
        ));
        if ram <= 0.0 {
            muted(
                ui,
                &p,
                self.t(
                    "Memoria nu a fost detectată încă: se arată treapta de 16 GB.",
                    "Memory not detected yet: showing the 16 GB tier.",
                ),
            );
        }
        let mut only = self.corbul_comfortable_only;
        ui.checkbox(
            &mut only,
            self.t("Doar ce încape confortabil", "Only what fits comfortably"),
        );
        self.corbul_comfortable_only = only;
        let mut shown = 0usize;
        for (id, _label) in cc::families() {
            let Some(m) = shown_for(tier, id) else {
                continue;
            };
            let fit = cc::fit(m, tier);
            if only && fit != cc::Fit::Comfortable {
                continue;
            }
            shown += 1;
            ui.add_space(4.0);
            ui.group(|ui| {
                ui.label(RichText::new(format!("{} · {}", m.family_label, m.repo)).semibold());
                let params = m
                    .params_b
                    .map(|b| format!(" · {b} B"))
                    .unwrap_or_default();
                let moe = m
                    .moe
                    .map(|(e, a)| format!(" · MoE {a}/{e}"))
                    .unwrap_or_default();
                ui.label(format!(
                    "{}{}{} · {} · {} {} · {}",
                    format_label(m.format),
                    params,
                    moe,
                    m.licence,
                    self.t("descărcare", "download"),
                    m.size_printed,
                    self.fit_text(fit)
                ));
                if fit == cc::Fit::No {
                    ui.label(
                        RichText::new(format!(
                            "{} {} GB",
                            self.t("Memorie necesară (minim):", "Memory needed (minimum):"),
                            gb1(cc::ram_need_gb(m))
                        ))
                        .color(p.bad),
                    );
                }
                let note = if self.is_ro() { m.note_ro } else { m.note_en };
                if !note.is_empty() {
                    muted(ui, &p, note);
                }
                if m.third_party {
                    muted(
                        ui,
                        &p,
                        self.t(
                            "Depozit terț (nu al autorului modelului).",
                            "Third-party repository (not by the model's author).",
                        ),
                    );
                }
                if !m.dtype_printed && !matches!(m.format, cc::Format::Gguf) {
                    muted(
                        ui,
                        &p,
                        self.t(
                            "Tipul fișierului a fost dedus din mărime, nu e tipărit pe pagină.",
                            "The file type was inferred from the size; it is not printed on the page.",
                        ),
                    );
                }
                ui.horizontal(|ui| {
                    if secondary_button(
                        ui,
                        self.t("Copiază numele depozitului", "Copy repository name"),
                    )
                    .clicked()
                    {
                        ui.ctx().copy_text(m.repo.to_string());
                        self.toast(self.t("Numele e copiat.", "Name copied."));
                    }
                    ui.hyperlink_to(self.t("Sursa", "Source"), m.source_url);
                });
            });
        }
        if shown == 0 {
            muted(
                ui,
                &p,
                self.t(
                    "Nicio familie din catalog nu se potrivește acestei trepte de memorie.",
                    "No family in the catalogue fits this memory tier.",
                ),
            );
        }
        if !cc::UNVERIFIED.is_empty() {
            ui.add_space(6.0);
            egui::CollapsingHeader::new(self.t(
                "Familii rulate de corbul, fără încă un fișier verificat",
                "Families corbul runs, without a verified file yet",
            ))
            .show(ui, |ui| {
                for u in cc::UNVERIFIED {
                    ui.label(RichText::new(u.family_label).semibold());
                    // the reasons are kept as written when the pages were read (English)
                    muted(ui, &p, u.reason);
                }
            });
        }
        ui.add_space(4.0);
        muted(
            ui,
            &p,
            &format!(
                "{} {}",
                self.t(
                    "Cifrele sunt citite de pe paginile Hugging Face la data de",
                    "Figures were read from the Hugging Face pages on",
                ),
                cc::CHECKED
            ),
        );
        muted(
            ui,
            &p,
            self.t(
                "Nimic de aici nu a fost descărcat sau rulat în corbul; mărimile sunt cele tipărite, rotunjite de pagină.",
                "Nothing here was downloaded or run in corbul; sizes are the ones printed, rounded by the page.",
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widgets::testkit;
    use companion_core::Lang;
    use companion_core::store::Settings;

    fn app(lang: Lang) -> CompanionApp {
        CompanionApp::new(
            egui::Context::default(),
            Settings {
                lang,
                ..Settings::default()
            },
            Some("http://127.0.0.1:1".into()),
            false,
        )
    }

    #[test]
    fn every_verified_family_is_shown_on_a_big_enough_computer() {
        for (id, _) in cc::families() {
            assert!(shown_for(32, id).is_some(), "{id}");
        }
        // and on the smallest tier the smallest file is still shown, never silently dropped
        for (id, _) in cc::families() {
            assert!(shown_for(4, id).is_some(), "{id}");
        }
    }

    #[test]
    fn the_section_draws_in_every_language_without_clipping() {
        let mut problems = Vec::new();
        for lang in Lang::ALL {
            let mut a = app(lang);
            let ctx = a.ctx.clone();
            let draw = |a: &mut CompanionApp| {
                testkit::draw(&ctx, 560.0, 12000.0, |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| a.corbul_models_body(ui));
                    });
                })
            };
            draw(&mut a);
            let drawn = draw(&mut a);
            assert!(drawn.len() > 40, "{lang:?}: {} lines", drawn.len());
            for d in testkit::clipped(&drawn) {
                problems.push(format!("{lang:?}: '{}' is cut off", d.text));
            }
        }
        assert!(problems.is_empty(), "{problems:#?}");
    }
}
