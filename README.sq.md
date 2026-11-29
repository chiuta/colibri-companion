# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · **Shqip** · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Faqja: https://colibri-companion.chiuta.ro** — shkarkim, video-udhëzues, ndihmë.

Një aplikacion miqësor për kompjuter për [colibri](https://github.com/JustVugg/colibri): zgjidhni një model që i përshtatet kompjuterit tuaj, shkarkojeni me një klikim, pastaj bisedoni — modeli ekzekutohet në kompjuterin tuaj; pa llogari, pa shërbim në re.

## Ekzekutimi

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Katër hapat

(1) gjen Python-in dhe colibri (dhe ofron ta shkarkojë colibri nëse mungon), (2) ju lejon të zgjidhni një model (ata që nuk përshtaten në RAM-in tuaj fshihen; ai i rekomanduari shënohet), (3) shkarkon dhe instalon me progres, pauzë dhe vazhdim, (4) nis serverin dhe hap bisedën.

Biseda: përgjigje në rrjedhë, Stop i çastit, Markdown, arsyetim i palosshëm, biseda të ruajtura, stili (I saktë / I ekuilibruar / Krijues), kopjim dhe rigjenerim; kërkoni në bisedat tuaja (Ctrl/⌘+K), riemërtojini (klik i djathtë), redaktoni mesazhin tuaj të fundit, hidhni skedarë teksti në mesazh dhe ruani një bisedë si skedar .md. Tema: e çelët, e errët, kontrast i lartë.

**Dokumente dhe mjete:** shtoni skedarë (**More → Documents**) dhe bëni pyetje rreth tyre: aplikacioni i kërkon në kompjuterin tuaj (kërkim me fjalë kyçe, pa re) dhe tregon pjesët që ka përdorur nën çdo përgjigje. **More → MCP tools** lidh serverë MCP që i shtoni dhe i nisni vetë; modeli mund të kërkojë të përdorë një mjet, dhe çdo thirrje kërkon miratimin tuaj (veçori e hershme, varet nga ndjekja e formatit nga modeli).

Modelet: mbani disa në kompjuter, kaloni nga njëri te tjetri ose shtoni të tjerë nga një dritare e vetme (**Models**), me modelin më të aftë që kompjuteri juaj mund të ekzekutojë të sugjeruar i pari (kompjuterët me RAM të vogël i transmetojnë ekspertët (experts) nga SSD). Shpejtësia: CUDA për NVIDIA, Vulkan për çipat e tjerë grafikë, përndryshe procesori, zgjedhur automatikisht. **Resources** tregon drejtpërdrejt përdorimin e procesorit, memories, kartës grafike dhe diskut, plus provën që asgjë nuk del nga kompjuteri juaj (çdo lidhje e hapur e aplikacionit dhe e motorit, me komandën për ta kontrolluar vetë). Nëse mungon colibri, shkarkohet për ju (pa nevojë për git), dhe një kontroll një herë në ditë (mund të çaktivizohet) ju njofton kur colibri ose ky aplikacion ka version të ri.

**Kompjuteri juaj, i analizuar:** te **Resources**, aplikacioni i gjen vetë kartat tuaja grafike dhe thotë me fjalë të thjeshta nëse modeli përshtatet në memorie dhe pse mund të jetë i ngadaltë (swap, programe të tjera, një kartë e papërdorur). Ai vetëm këshillon; nuk ndryshon asnjë cilësim vetë.

**Mjete më të reja (të gjitha të testuara pa model të vërtetë, shihni faqen për çfarë është dhe çfarë nuk është verifikuar):** një interval shpejtësie nën çdo model përpara shkarkimit (nga memoria, disku dhe katalogu juaj; kurrë matje) dhe regjistrimi ROUTE_TRACE me një analizë të asaj që do të kursente leximet nga disku; akordim automatik i memories së ngjitur (pinned) dhe i fijeve (**Resources**); **Light models for your memory** në dritaren Models (11 modele të vogla, filtër për thirrje mjetesh të dokumentuara, kopjoni komandën `ollama run`); **Check citations** dhe **Scanned files (LegatorOCR)** në dritaren Documents (i dyti kërkon programin e veçantë LegatorOCR, licencë MIT; teksti OCR nuk është transkriptim i verifikuar); dhe një panel **Usage** pranë çdo përgjigjeje (koha, tokeni i parë, tokenë hyrës dhe dalës, shpejtësia tani, mesatare dhe maksimale, konteksti i përdorur, procesori, memoria, swap dhe karta grafike e këtij kompjuteri; shifrat me ≈ janë vlerësime). Seksioni **Bibliography** i dritares Documents konverton BibTeX, RIS dhe CSL JSON dhe kopjon një listë referencash (APA, Harvard, IEEE); i testuar vetëm me regjistrime të gjeneruara. E njëjta dritare tani ka **Research tools**: kërkim me numra faqesh, kontrollin e citimeve me faqe të vërteta, fatura të prejardhjes dhe kontrollin e tyre, një deklaratë përdorimi të IA-së në 8 gjuhë dhe një matje të kërkimit; Bibliography gjithashtu ruan skedarë, bashkon dublikatat, kontrollon DOI/ISBN/ISSN/ORCID dhe shkruan citime brenda tekstit. Kërkimi sipas kuptimit funksionon edhe në dritare nëse nisni vetë një server embeddings (për shembull `corbul serve --encoder`); është testuar vetëm me një server zëvendësues, dhe stilet e citimit tani përfshijnë Chicago dhe Vancouver. E gjithë kjo është testuar me skedarë të vegjël të gjeneruar, jo me teza të vërteta. Më shumë në `docs/`, çdo skedar në të tetë gjuhët (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). E re në alpha.7: një seksion **Citations** në dritaren Documents i jep çdo dokumenti një citim (`[@name]`) që Check citations e njeh, dhe kopjon të gjithë listën si BibTeX, RIS, CSL JSON, APA, Harvard ose IEEE; dritaret nuk e kalojnë më kurrë ekranin (përmbajtja rrëshqet dhe shiriti i titullit me butonin e mbylljes mbetet i arritshëm) dhe Esc mbyll dritaren e hapur edhe nga një kuti teksti.

**Çdo model në diskun tuaj dhe historiku juaj:** **Models** liston edhe modelet që colibri nuk i ka shkarkuar (një dosje me `config.json` dhe pesha, për shembull Gemma, shfaqet si «Local copy»; aplikacioni nuk i fshin kurrë ato). **Load models from a folder** kujton dosjet që shtoni (me shteg ose me tërheqje), liston skedarët .gguf në to dhe **Convert and use** konverton dhe nis një prej tyre. Në shiritin anësor, **History: export / import** ruan të gjitha bisedat si një skedar JSON në format të hapur ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), që e lexon edhe CartaColibri) ose si një skedar Markdown për çdo bisedë, dhe i importon përsëri (një kopje më e re zëvendëson një më të vjetër, kurrë e kundërta). Testuar vetëm me skedarë të simuluar, jo me model të vërtetë.

**corbul në aplikacion (alpha.20):** te **Models**, çdo hyrje e «Recommended for the corbul engine» ka një buton shkarkimi (kërkon Python 3.10 ose më të ri): merr skedarët e listuar për modelin nga depoja e tij në Hugging Face në dosjen e modeleve të caktuar te Settings (`<models folder>/<owner>__<name>`), kontrollon hapësirën e lirë, tregon progresin, mund të anulohet, vazhdon një skedar të shkruar përgjysmë dhe kontrollon madhësitë me listën e depos. Një **ndërprerës motori** (Models dhe Settings) zgjedh nëse një `.gguf` ekzekutohet në corbul (parazgjedhja kur është i instaluar) ose në colibri (konverton së pari). **Choose folder…** hap dialogun e dosjes të vetë sistemit, dhe **Load models from a folder** skanon një dosje arkivi (dhe dosjet nën të) dhe liston modelet në të. corbul tani përgjigjet në adresën nga Settings (`server_url`, parazgjedhja `http://127.0.0.1:8000`), kështu që CartaColibri dhe programe të tjera mund ta shohin; nëse ajo portë është e zënë, corbul përdor një tjetër dhe aplikacioni e thotë. Skedarët HQQ `view_as_float` tani hapen. Ende të paverifikuara: një desktop i vërtetë (dialogu i dosjes), një shkarkim nga vetë Hugging Face dhe shpejtësia në një kartë grafike.

## Si funksionon

Aplikacioni nuk e përfshin colibri. Ai ekzekuton komandat JSON të colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) dhe flet me portën e tij të përputhshme me OpenAI në `127.0.0.1`. Nuk instalon kurrë paketa sistemi: nëse mungon diçka, ju tregon komandën për ta kopjuar. Të dhënat tuaja (cilësimet, bisedat) mbeten lokale në dosjen e të dhënave të përdoruesit; `COLIBRI_COMPANION_HOME` mund ta ndryshojë atë.

## corbul: motori clean-room (alpha)

Përveç aplikacionit për kompjuter, depoja përmban një motor inference të shkruar nga e para në Rust, dhe `corbul`, vijën e tij të komandës dhe serverin lokal (në stilet OpenAI, Ollama dhe Anthropic, me një ndërfaqe web te `/`). Nuk e zëvendëson colibri në aplikacion.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Gjendja e sinqertë:** testuar vetëm me modele sintetike të vogla dhe me skedarë referencë të tokenizuesit (12 familje modelesh, 46 nga 46 raste të barabarta me të dhënat referencë të llama.cpp). Asnjë model i vërtetë i shkarkuar, asnjë GPU dhe asnjë makinë Windows, macOS ose ARM nuk e ka ekzekutuar ende; shpejtësitë janë vlerësime. Modelet dense dhe mixture-of-experts ngarkohen; Mamba, RWKV dhe Jamba/Bamba ekzekutohen si vazhdim i thjeshtë; vëmendja në stilin DeepSeek (attention), imazhet, zëri dhe GPU nuk janë të disponueshme në `corbul`; embeddings funksionon, dhe reranking funksionon me një BERT cross-encoder përmes `--encoder`. i-quants përveç IQ4_NL dhe IQ4_XS, dhe enkoderët (encoders) në stilin RoBERTa, nuk mbështeten.

Dokumentacioni (për momentin në anglisht, përkthimet në përgatitje): [çfarë është dhe çfarë nuk bën](docs/engine/ENGINE.md) · [nisja e shpejtë dhe çdo flamur](docs/engine/QUICKSTART.md) · [veçoritë që janë ndryshe](docs/engine/INNOVATIONS.md) · [procesi clean-room](docs/engine/CLEANROOM.md) · [ndryshimet e sigurisë](docs/engine/CHANGES-SECURITY.md).

## Licencat

- Ky projekt: Apache-2.0 (`LICENSE`, `NOTICE`), si colibri.
- Varësitë: vetëm licenca lejuese, të kontrolluara me `cargo deny check licenses` (`deny.toml`); lista e plotë te `THIRD_PARTY_LICENSES.md`. Shkronjat: Inter, JetBrains Mono dhe Atkinson Hyperlegible (SIL OFL 1.1, te `licenses/`).
- Modelet kanë licencat e tyre; aplikacioni i shfaq ato dhe kërkon konfirmim përpara shkarkimit.

## Platformat

Linux (x86-64, ARM64; Wayland dhe X11), Windows 10/11 dhe macOS (Intel dhe Apple Silicon) — një bazë kodi, vizatim OpenGL (funksionon në karta grafike të vjetra dhe në makina virtuale). `.github/workflows/build.yml` ndërton dhe teston çdo variant dhe prodhon arkiva gati për shpërndarje. Në Linux, `packaging/linux/install.sh` e shton aplikacionin në menu. Shkallëzim HiDPI, shkurtore Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, dhe Esc, dhe mbështetje për lexues ekrani (AccessKit). Ndërtimet dhe testet e automatizuara mbulojnë të tria sistemet; testimi manual në kompjuterë të vërtetë Windows dhe macOS është ende i kufizuar, dhe etiketat e lexuesit të ekranit (AccessKit) nuk janë provuar me lexues ekrani të vërtetë.

Linux më i vjetër (Debian 8+, Ubuntu 14.04+, CentOS 7+): ndërtime shtesë `linux-x86_64-glibc2.17` dhe `linux-aarch64-glibc2.17` janë lidhur me glibc 2.17; CI kontrollon bazën e simboleve dhe e ngarkon programin në Ubuntu 16.04. Bibliotekat e dritareve dhe të grafikës vijnë ende nga sistemi juaj.

## Gjuhët

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — zgjidhen te Settings, me `--lang en|ro|fr|it|es|pt|de|hu`, ose sipas gjuhës së sistemit në nisjen e parë. Përkthimet ndodhen te `crates/app/src/i18n.rs` (çelësi është teksti anglisht); një test kontrollon që çdo tekst i ndërfaqes ka të gjitha përkthimet. U bënë me ndihmën e IA-së dhe nuk janë rishikuar nga folës amtarë.

## Zhvillimi

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
