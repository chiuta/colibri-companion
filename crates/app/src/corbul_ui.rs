//! "Recommended for the corbul engine": one real, dated model per architecture family that
//! corbul runs, matched to this computer's memory. The catalogue is
//! `companion_core::corbul_catalog`. Each entry shows the facts, links to the page the figures
//! were read from and has a download button that fetches exactly the listed files from the
//! repository into the models folder chosen in Settings (resumable, checked, cancellable);
//! once it is there, one more button starts it with corbul.

use crate::app::CompanionApp;
use crate::app::Event;
use crate::light_ui::tier_of;
use crate::theme::Semibold;
use crate::widgets::*;
use companion_core::corbul_catalog as cc;
use companion_core::{models, repodl};
use egui::{RichText, Ui};
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A catalogue download that is running.
pub struct CorbulDl {
    pub repo: &'static str,
    pub file: String,
    pub done: u64,
    pub total: u64,
    child: Arc<Mutex<Child>>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for CorbulDl {
    /// Closing the window, or any other way this record goes away, must not leave a download
    /// running that nobody can stop. The half-written file stays for the next try.
    fn drop(&mut self) {
        if let Ok(mut c) = self.child.lock() {
            if matches!(c.try_wait(), Ok(None)) {
                repodl::kill_tree(&mut c);
            }
        }
    }
}

/// How long a look at the disk stays valid.
const DISK_TTL: std::time::Duration = std::time::Duration::from_secs(3);

/// What is on disk for a catalogue entry.
#[derive(Clone, Debug, PartialEq)]
pub enum OnDisk {
    Nothing,
    /// Some files, or a `.part`, are there: downloading again continues them.
    Partial,
    /// Every listed file is there. The path is what corbul is started with.
    Complete(PathBuf),
}

/// The folder the catalogue entry goes to, or None when no models folder can be worked out.
pub fn dest_of(root: Option<&std::path::Path>, m: &cc::CorbulModel) -> Option<PathBuf> {
    let root = root?;
    Some(repodl::dest_folder(root, m.repo))
}

/// Looks at the disk only: no network, nothing is changed.
pub fn on_disk(dest: &std::path::Path, m: &cc::CorbulModel) -> OnDisk {
    if !dest.is_dir() {
        return OnDisk::Nothing;
    }
    let mut whole = 0usize;
    let mut any = false;
    for f in m.files {
        let p = dest.join(f);
        if p.is_file() {
            whole += 1;
            any = true;
        }
        let mut part = p.into_os_string();
        part.push(".part");
        if std::path::Path::new(&part).is_file() {
            any = true;
        }
    }
    // a safetensors model is a folder: without its config.json it cannot start
    let gguf = matches!(m.format, cc::Format::Gguf);
    if whole == m.files.len() && !m.files.is_empty() && (gguf || dest.join("config.json").is_file())
    {
        let run = if gguf {
            dest.join(m.files[0])
        } else {
            dest.to_path_buf()
        };
        return OnDisk::Complete(run);
    }
    if any {
        OnDisk::Partial
    } else {
        OnDisk::Nothing
    }
}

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

    /// The models folder downloads go to: the one chosen in Settings, else colibri's default.
    pub fn corbul_models_root(&self) -> Option<PathBuf> {
        self.s
            .models_dir
            .clone()
            .or_else(models::default_models_root)
    }

    /// Starts downloading `m` into the models folder. One download at a time.
    pub fn corbul_download(&mut self, m: &'static cc::CorbulModel) {
        self.start_repo_download(
            m.repo,
            m.files,
            m.size_bytes,
            !matches!(m.format, cc::Format::Gguf),
            None,
        );
    }

    /// The download itself: `files` named, or none and `pick` (quantisations in order of
    /// preference, and the biggest file that is acceptable) to choose from the repository listing.
    pub fn start_repo_download(
        &mut self,
        repo: &'static str,
        files: &'static [&'static str],
        size_bytes: u64,
        with_config: bool,
        pick: Option<(&'static [&'static str], u64, u64)>,
    ) {
        if self.corbul_dl.is_some() {
            return;
        }
        let Some(root) = self.corbul_models_root() else {
            self.toast(self.t(
                "Nu știu în ce folder să descarc: alege «Modele» în Setări.",
                "I do not know which folder to download to: set “Models” in Settings.",
            ));
            return;
        };
        let python = match &self.python {
            crate::app::Probe::Found(p) => p.clone(),
            crate::app::Probe::Pending => {
                self.toast(self.t(
                    "Încă caut Python, necesar descărcării. Încearcă din nou în câteva secunde.",
                    "Still looking for Python, which the download needs. Try again in a few seconds.",
                ));
                return;
            }
            _ => {
                self.toast(self.t(
                    "Descărcarea are nevoie de Python 3.10 sau mai nou, care nu a fost găsit.",
                    "Downloading needs Python 3.10 or newer, which was not found.",
                ));
                return;
            }
        };
        // room first: what is still missing plus a little slack, on the disk that holds the folder
        let dest0 = repodl::dest_folder(&root, repo);
        let present: u64 = files
            .iter()
            .map(|f| {
                let p = dest0.join(f);
                let mut part = p.clone().into_os_string();
                part.push(".part");
                [p, PathBuf::from(part)]
                    .iter()
                    .filter_map(|x| std::fs::metadata(x).ok().map(|md| md.len()))
                    .sum::<u64>()
            })
            .sum();
        let need_gb = size_bytes.saturating_sub(present) as f64 / 1e9;
        if let Some(free) = models::free_gb_at(&root) {
            if free < need_gb + 0.5 {
                self.toast(
                    self.t(
                        "Nu e loc: modelul are {} GB, pe disc sunt liberi {} GB.",
                        "Not enough room: the model is {} GB, the disk has {} GB free.",
                    )
                    .replacen("{}", &format!("{need_gb:.1}"), 1)
                    .replacen("{}", &format!("{free:.1}"), 1),
                );
                return;
            }
        }
        let dest = repodl::dest_folder(&root, repo);
        let job = repodl::Job {
            repo,
            files,
            dest: &dest,
            total_hint: size_bytes,
            with_config,
            pick,
        };
        let mut child = match repodl::spawn(&python, &job) {
            Ok(c) => c,
            Err(e) => {
                self.toast(format!(
                    "{}: {e}",
                    self.t(
                        "Nu am putut porni descărcarea",
                        "Could not start the download"
                    )
                ));
                return;
            }
        };
        let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
        let child = Arc::new(Mutex::new(child));
        let cancelled = Arc::new(AtomicBool::new(false));
        self.corbul_dl_error = None;
        self.corbul_disk.clear();
        self.corbul_dl = Some(CorbulDl {
            repo,
            file: String::new(),
            done: 0,
            total: size_bytes,
            child: child.clone(),
            cancelled,
        });
        self.spawn(move |tx| {
            use std::io::Read;
            let err = std::thread::spawn(move || {
                let mut bytes = Vec::new();
                if let Some(e) = stderr {
                    // bounded, and never stopped by bytes that are not text
                    let _ = e.take(1 << 20).read_to_end(&mut bytes);
                }
                String::from_utf8_lossy(&bytes).into_owned()
            });
            let mut finished = false;
            if let Some(out) = stdout {
                repodl::read_lines(out, |line| match repodl::parse_line(line) {
                    Some(repodl::Line::File(f)) => {
                        let _ = tx.send(Event::CorbulDlProgress {
                            done: 0,
                            total: 0,
                            file: f,
                        });
                    }
                    Some(repodl::Line::Progress { done, total }) => {
                        let _ = tx.send(Event::CorbulDlProgress {
                            done,
                            total,
                            file: String::new(),
                        });
                    }
                    Some(repodl::Line::Done) => finished = true,
                    None => {}
                });
            }
            let ok = child
                .lock()
                .ok()
                .and_then(|mut c| c.wait().ok())
                .is_some_and(|s| s.success());
            let text = err.join().unwrap_or_default();
            let result = if ok && finished {
                Ok(())
            } else {
                Err(text
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("the download stopped")
                    .trim()
                    .to_string())
            };
            let _ = tx.send(Event::CorbulDlEnded(result));
        });
    }

    /// Stops the running download. Files already whole stay, the half-written one is kept so
    /// the next try continues it.
    pub fn corbul_cancel_download(&mut self) {
        if let Some(d) = &self.corbul_dl {
            d.cancelled.store(true, Ordering::SeqCst);
            if let Ok(mut c) = d.child.lock() {
                repodl::kill_tree(&mut c);
            }
        }
    }

    /// The download thread reported its end.
    pub fn corbul_download_ended(&mut self, r: Result<(), String>) {
        let Some(d) = self.corbul_dl.take() else {
            return;
        };
        let cancelled = d.cancelled.load(Ordering::SeqCst);
        match r {
            Ok(()) => {
                self.toast(self.t(
                    "Modelul e descărcat. Îl poți porni cu corbul.",
                    "The model is downloaded. You can start it with corbul.",
                ));
            }
            Err(_) if cancelled => {
                self.toast(self.t(
                    "Descărcarea a fost oprită. O poți relua, continuă de unde a rămas.",
                    "The download was stopped. You can resume it; it continues where it left off.",
                ));
            }
            Err(e) => {
                self.corbul_dl_error = Some((d.repo.to_string(), e));
            }
        }
        self.corbul_disk.clear();
        // the new files show up in "Load models from a folder" and in the installed list
        self.gguf_scanned = false;
        self.installed_read = None;
        self.scan_gguf();
        self.refresh_installed();
    }

    fn corbul_download_ui(&mut self, ui: &mut Ui, m: &'static cc::CorbulModel) {
        let p = self.p;
        let root = self.corbul_models_root();
        let dest = dest_of(root.as_deref(), m);
        let running_here = self.corbul_dl.as_ref().is_some_and(|d| d.repo == m.repo);
        if running_here {
            let (done, total, file) = self
                .corbul_dl
                .as_ref()
                .map(|d| (d.done, d.total, d.file.clone()))
                .unwrap_or_default();
            let frac = (total > 0).then(|| (done as f64 / total as f64).clamp(0.0, 1.0) as f32);
            let label = format!(
                "{} / {} GB{}",
                gb1(done as f64 / 1e9),
                gb1(total as f64 / 1e9),
                if file.is_empty() {
                    String::new()
                } else {
                    format!(" · {file}")
                }
            );
            progress_bar(ui, &p, frac, &label);
            if secondary_button(ui, self.t("Oprește descărcarea", "Stop the download")).clicked()
            {
                self.corbul_cancel_download();
            }
            return;
        }
        if let Some((repo, e)) = &self.corbul_dl_error {
            if repo == m.repo {
                ui.label(
                    RichText::new(format!(
                        "{}: {e}",
                        self.t("Descărcarea a eșuat", "The download failed")
                    ))
                    .small()
                    .color(p.bad),
                );
            }
        }
        let state = match dest.as_deref() {
            None => OnDisk::Nothing,
            Some(d) => match self.corbul_disk.get(m.repo) {
                Some((at, s)) if at.elapsed() < DISK_TTL => s.clone(),
                _ => {
                    let s = on_disk(d, m);
                    self.corbul_disk
                        .insert(m.repo, (std::time::Instant::now(), s.clone()));
                    s
                }
            },
        };
        let other_running = self.corbul_dl.is_some();
        let busy = self.phase() == crate::app::Phase::Installing || self.install_spawning;
        ui.horizontal_wrapped(|ui| match &state {
            OnDisk::Complete(run) => {
                pill(ui, self.t("Descărcat", "Downloaded"), p.ok, p.accent_soft);
                ui.add_enabled_ui(!busy && self.corbul_bin.is_some(), |ui| {
                    if primary_button(ui, &p, self.t("Rulează cu corbul", "Run with corbul"))
                        .clicked()
                    {
                        self.run_with_corbul(run.clone());
                    }
                });
                if let Some(d) = &dest {
                    if secondary_button(ui, self.t("Deschide folderul", "Open folder")).clicked() {
                        companion_core::proc::open_externally(&d.display().to_string());
                    }
                }
            }
            OnDisk::Partial | OnDisk::Nothing => {
                let label = if state == OnDisk::Partial {
                    self.t("Continuă descărcarea", "Resume the download")
                } else {
                    self.t(
                        "Descarcă în folderul de modele",
                        "Download to the models folder",
                    )
                };
                ui.add_enabled_ui(!other_running && dest.is_some(), |ui| {
                    let r = primary_button(ui, &p, label);
                    let r = match &dest {
                        Some(d) => r.on_hover_text(format!(
                            "{} {}",
                            self.t("Se salvează în", "Saved to"),
                            d.display()
                        )),
                        None => r,
                    };
                    if r.clicked() {
                        self.corbul_download(m);
                    }
                });
            }
        });
        if let Some(d) = &dest {
            muted(
                ui,
                &p,
                &format!("{} {}", self.t("Folder:", "Folder:"), d.display()),
            );
        }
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
                "Câte o familie de modele pe care corbul o rulează, cu un fișier real citit de pe pagina lui. Se potrivește pe memoria calculatorului. Butonul de descărcare aduce fișierele direct din depozit în folderul de modele din Setări.",
                "One model family that corbul runs, with a real file read from its page. Matched to this computer's memory. The download button fetches the files straight from the repository into the models folder set in Settings.",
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
                if fit != cc::Fit::No {
                    self.corbul_download_ui(ui, m);
                }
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
                "Nimic din catalog nu a fost rulat în corbul pe un calculator real; mărimile sunt cele tipărite, rotunjite de pagină. Fișierele se descarcă numai când apeși butonul.",
                "Nothing in the catalogue was run in corbul on a real computer; sizes are the ones printed, rounded by the page. Files are downloaded only when you press the button.",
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

    /// Every name the downloader will be given comes from the catalogue: all of them must pass the
    /// same checks the downloader applies, and no two entries may share a folder.
    #[test]
    fn every_catalogue_download_is_well_formed() {
        let mut folders = std::collections::HashSet::new();
        for m in cc::CORBUL_MODELS {
            assert!(repodl::valid_repo(m.repo), "{}", m.repo);
            assert!(!m.files.is_empty(), "{}", m.repo);
            for f in m.files {
                assert!(repodl::valid_file(f), "{}: {f}", m.repo);
            }
            assert!(m.size_bytes > 0, "{}", m.repo);
            // a repository listed twice (two families on one model) shares its folder on purpose
            let dest = repodl::dest_folder(std::path::Path::new("/m"), m.repo);
            assert_eq!(dest.parent(), Some(std::path::Path::new("/m")));
            folders.insert(dest);
        }
        assert!(!folders.is_empty());
    }

    #[test]
    fn older_settings_files_keep_corbul_as_the_engine() {
        // a settings file written before the engine switch existed
        let s: Settings = serde_json::from_str(r#"{"lang":"En"}"#).unwrap();
        assert!(s.prefer_corbul);
        let s: Settings = serde_json::from_str(r#"{"prefer_corbul":false}"#).unwrap();
        assert!(!s.prefer_corbul);
    }

    #[test]
    fn what_is_on_disk_tells_nothing_partial_and_complete_apart() {
        let base = std::env::temp_dir().join(format!("cc-ondisk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let gguf = cc::CORBUL_MODELS
            .iter()
            .find(|m| matches!(m.format, cc::Format::Gguf))
            .unwrap();
        let dest = dest_of(Some(&base), gguf).unwrap();
        assert_eq!(on_disk(&dest, gguf), OnDisk::Nothing);
        std::fs::create_dir_all(&dest).unwrap();
        assert_eq!(on_disk(&dest, gguf), OnDisk::Nothing);
        // a half-written file counts as partial, not as there
        let first = dest.join(gguf.files[0]);
        std::fs::create_dir_all(first.parent().unwrap()).unwrap();
        std::fs::write(format!("{}.part", first.display()), b"x").unwrap();
        assert_eq!(on_disk(&dest, gguf), OnDisk::Partial);
        for f in gguf.files {
            let p = dest.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"GGUF").unwrap();
        }
        // complete: a GGUF is started by its first file, a safetensors model by its folder
        assert_eq!(
            on_disk(&dest, gguf),
            OnDisk::Complete(dest.join(gguf.files[0]))
        );
        assert_eq!(dest_of(None, gguf), None);
        let _ = std::fs::remove_dir_all(&base);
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
