# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · **Latina**

**Situs interretialis: https://colibri-companion.chiuta.ro** — depositio (download), tutoria visiva, auxilium.

Applicatio mensae scriptoriae (desktop) amica pro [colibri](https://github.com/JustVugg/colibri): eligas exemplar computatro tuo aptum, uno ictu id deponas, deinde colloquaris — exemplar in computatro tuo currit; sine ratione, sine servitio nubis.

## Initium

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Quattuor gradus

(1) Python et colibri invenit (et, si colibri deest, id deponendum offert), (2) exemplar eligere sinit (ea quae in RAM tuam non capiuntur celantur; commendatum notatur), (3) deponit et instruit cum progressu, intermissione et continuatione, (4) servitorem incipit et colloquium aperit.

Colloquium: responsa fluentia, Siste statim, Markdown, ratiocinatio plicabilis, conversationes servatae, stilus (Accuratus / Aequatus / Creativus), exscriptio et regeneratio; conversationes tuas quaere (Ctrl/⌘+K), eas renomina (ictus dexter), ultimum nuntium tuum muta, files textuales in nuntium trahe et conversationem ut fasciculum .md serva. Themata: lucidum, obscurum, contrastus altus.

**Documenta et instrumenta:** fasciculos adde (**More → Documents**) et de eis quaere: applicatio eos in computatro tuo quaerit (quaestio per verba clavis, sine nube) et sub unoquoque responso loca quibus usa est ostendit. **More → MCP tools** servitores MCP coniungit quos ipse addis et incipis; exemplar instrumentum adhibere petere potest, et omnis vocatio approbationem tuam requirit (proprietas praematura, ex eo pendet an exemplar formam sequatur).

Exemplaria: plura in computatro serva, inter ea muta vel alia ex una fenestra adde (**Models**), exemplari potentissimo quod computatrum tuum currere potest primo suggesto (computatra parvae RAM peritos (experts) ex SSD fluunt). Celeritas: CUDA pro NVIDIA, Vulkan pro aliis microcircuitibus graphicis, alioquin processor, sponte electa. **Resources** usum processoris, memoriae, tabellae graphicae et disci vivum ostendit, una cum argumento nihil computatrum tuum relinquere (omnis nexus apertus applicationis et machinae, cum mandato quo ipse inspicias). Si colibri deest, pro te deponitur (git non requiritur), et inspectio semel in die (quae exstingui potest) te monet cum colibri vel haec applicatio novam versionem habet.

**Computatrum tuum, analysatum:** in **Resources**, applicatio tabellas tuas graphicas sponte invenit et simplicibus verbis dicit an exemplar in memoriam capiatur et cur tardum esse possit (swap, alia programmata, tabella non usurpata). Solum monet; nullam optionem sponte mutat.

**Instrumenta recentiora (omnia sine exemplari vero probata, vide situm quid verificatum sit et quid non):** spatium celeritatis sub unoquoque exemplari ante depositionem (ex memoria, disco et catalogo tuis; numquam mensura) et registratio ROUTE_TRACE cum analysi eius quod lectiones disci servaret; adaptatio automatica memoriae affixae (pinned) et filorum (**Resources**); **Light models for your memory** in fenestra Models (11 exemplaria parva, filtrum pro vocatione instrumentorum documentata, mandatum `ollama run` exscribe); **Check citations** et **Scanned files (LegatorOCR)** in fenestra Documents (secundum programma separatum LegatorOCR requirit, licentia MIT; textus OCR non est transcriptio verificata); et tabula **Usage** iuxta unumquodque responsum (tempus, primum signum (token), signa intrantia et exeuntia, celeritas nunc, media et summa, contextus usurpatus, processor, memoria, swap et tabella graphica huius computatri; numeri cum ≈ aestimationes sunt). Sectio **Bibliography** fenestrae Documents BibTeX, RIS et CSL JSON convertit et indicem referentiarum exscribit (APA, Harvard, IEEE); probata tantum in inscriptionibus generatis. Eadem fenestra nunc **Research tools** habet: quaestionem cum numeris paginarum, inspectionem citationum cum paginis veris, apochas originis earumque inspectionem, declarationem usus intellegentiae artificialis in 8 linguis et mensuram quaestionis; Bibliography etiam fasciculos servat, duplicata coniungit, DOI/ISBN/ISSN/ORCID inspicit et citationes in textu scribit. Quaestio per sensum etiam in fenestra operatur si servitorem embeddings ipse incipis (exempli gratia `corbul serve --encoder`); probata est tantum cum servitore vicario, et styli citationum nunc Chicago et Vancouver includunt. Omnia in parvis fasciculis generatis probata sunt, non in thesibus veris. Plura in `docs/`, quisque fasciculus in omnibus octo linguis (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Novum in alpha.7: sectio **Citations** in fenestra Documents cuique documento citationem (`[@name]`) dat quam Check citations agnoscit, et totum indicem exscribit ut BibTeX, RIS, CSL JSON, APA, Harvard vel IEEE; fenestrae numquam ultra scaenam crescunt (contentum volvitur et vitta tituli cum bullula claudendi attingibilis manet) et Esc fenestram apertam claudit etiam ex area textus.

**Omne exemplar in disco tuo, et historia tua:** **Models** etiam exemplaria enumerat quae colibri non deposuit (tabularium cum `config.json` et ponderibus, exempli gratia Gemma, ut «Local copy» apparet; applicatio ea numquam delet). **Load models from a folder** tabularia quae addis meminit (per semitam vel trahendo), fasciculos .gguf in eis enumerat et **Convert and use** unum convertit et incipit. In vitta laterali, **History: export / import** omnes conversationes ut unum fasciculum JSON in forma aperta servat ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), quem etiam CartaColibri legit) vel ut unum fasciculum Markdown pro colloquio, easque reimportat (exemplar recentius antiquius substituit, numquam contra). Probatum tantum cum fasciculis simulatis, non cum exemplari vero.

**corbul in applicatione (alpha.20):** in **Models**, quaeque inscriptio «Recommended for the corbul engine» bullulam depositionis habet (Python 3.10 vel recentius requirit): fasciculos pro exemplari enumeratos ex eius repositorio Hugging Face in tabularium exemplarium in Settings constitutum affert (`<models folder>/<owner>__<name>`), spatium liberum inspicit, progressum ostendit, revocari potest, fasciculum dimidiate scriptum continuat et magnitudines cum indice repositorii comparat. **Commutator machinae** (Models et Settings) eligit utrum `.gguf` in corbul currat (praeceptum cum instructum est) an in colibri (prius convertit). **Choose folder…** dialogum tabularii ipsius systematis aperit, et **Load models from a folder** tabularium archivi (et tabularia sub eo) perscrutatur et exemplaria in eo enumerat. corbul nunc ad inscriptionem ex Settings respondet (`server_url`, praeceptum `http://127.0.0.1:8000`), ut CartaColibri et alia programmata eum videre possint; si ille portus occupatus est, corbul alium adhibet et applicatio id dicit. Fasciculi HQQ `view_as_float` nunc aperiuntur. Nondum verificata: scrinium verum (dialogus tabularii), depositio ex ipso Hugging Face et celeritas in tabella graphica.

## Quomodo operatur

Applicatio colibri non includit. Mandata JSON colibri exsequitur (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) et cum porta eius OpenAI-compatibili in `127.0.0.1` colloquitur. Numquam fasciculos systematis instruit: si quid deest, mandatum exscribendum tibi ostendit. Data tua (optiones, conversationes) localia manent in tabulario datorum usoris; `COLIBRI_COMPANION_HOME` id mutare potest.

## corbul: machina «clean-room» (alpha)

Praeter applicationem mensae scriptoriae, repositorium machinam inferentiae (inference) ab initio in Rust scriptam continet, et `corbul`, eius lineam mandatorum et servitorem localem (stylis OpenAI, Ollama et Anthropic, cum interfacie interretiali in `/`). Colibri in applicatione non substituit.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Status sincerus:** probatum tantum in exemplaribus syntheticis minimis et in fasciculis referentiae tokenizatoris (12 familiae exemplarium, 46 ex 46 casus aequales datis referentiae llama.cpp). Nullum exemplar verum depositum, nulla GPU et nulla machina Windows, macOS vel ARM id adhuc cucurrit; celeritates aestimationes sunt. Exemplaria densa (dense) et mixturae peritorum (mixture-of-experts) onerantur; Mamba, RWKV et Jamba/Bamba ut simplex continuatio currunt; attentio (attention) stili DeepSeek, imagines, sonus et GPU in `corbul` non praesto sunt; embeddings operantur, et reranking cum BERT cross-encoder per `--encoder` operatur. i-quants praeter IQ4_NL et IQ4_XS, et encoders stili RoBERTa, non sustinentur.

Documentatio (adhuc Anglice, translationes in apparatu sunt): [quid sit et quid non faciat](docs/engine/ENGINE.md) · [initium celere et omne vexillum](docs/engine/QUICKSTART.md) · [proprietates quae differunt](docs/engine/INNOVATIONS.md) · [processus clean-room](docs/engine/CLEANROOM.md) · [mutationes securitatis](docs/engine/CHANGES-SECURITY.md).

## Licentiae

- Hoc consilium: Apache-2.0 (`LICENSE`, `NOTICE`), sicut colibri.
- Dependentiae: solae licentiae permissivae, per `cargo deny check licenses` inspectae (`deny.toml`); index plenus in `THIRD_PARTY_LICENSES.md`. Typi litterarum: Inter, JetBrains Mono et Atkinson Hyperlegible (SIL OFL 1.1, in `licenses/`).
- Exemplaria suas licentias habent; applicatio eas ostendit et confirmationem petit ante depositionem.

## Suggesta

Linux (x86-64, ARM64; Wayland et X11), Windows 10/11 et macOS (Intel et Apple Silicon) — una basis codicis, redditio OpenGL (in tabellis graphicis vetustis et in machinis virtualibus operatur). `.github/workflows/build.yml` omnem variantem aedificat et probat et archiva ad distribuendum parata producit. In Linux, `packaging/linux/install.sh` applicationem ad indicem (menu) addit. Scalatio HiDPI, compendia Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, et Esc, et auxilium lectoris scaenae (AccessKit). Aedificationes et probationes automaticae omnia tria systemata complectuntur; probatio manualis in computatris veris Windows et macOS adhuc limitata est, et tituli lectoris scaenae (AccessKit) cum lectoribus scaenae veris non sunt temptati.

Linux vetustius (Debian 8+, Ubuntu 14.04+, CentOS 7+): aedificationes additae `linux-x86_64-glibc2.17` et `linux-aarch64-glibc2.17` cum glibc 2.17 nexae sunt; CI basim symbolorum inspicit et programma in Ubuntu 16.04 onerat. Bibliothecae fenestrarum et graphicae adhuc ex systemate tuo veniunt.

## Linguae

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — in Settings eliguntur, cum `--lang en|ro|fr|it|es|pt|de|hu`, vel secundum linguam systematis in primo initio. Translationes in `crates/app/src/i18n.rs` sunt (clavis est textus Anglicus); probatio inspicit omnem textum interfaciei omnes translationes habere. Auxilio intellegentiae artificialis factae sunt neque a locutoribus nativis recognitae.

## Evolutio

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
