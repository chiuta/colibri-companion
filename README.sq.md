# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Shqip**

**Faqja e internetit: https://colibri-companion.chiuta.ro** — shkarkim, video-udhëzues, ndihmë. Gjithashtu: një krahasim me aplikacione të tjera të IA-së lokale dhe një mënyrë diapozitivësh (butoni **Diapozitivë**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Një aplikacion desktop miqësor për [colibri](https://github.com/JustVugg/colibri): zgjidh një model që i përshtatet kompjuterit tënd, shkarkoje me një klik, pastaj bisedo — modeli punon në kompjuterin tënd; pa llogari, pa shërbim në re.

## Ekzekutimi

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Katër hapat

(1) gjen Python dhe colibri (dhe ofron ta shkarkojë colibri nëse mungon), (2) të lejon të zgjedhësh një model (ata që nuk hyjnë në RAM-in tënd fshihen; i rekomanduari është i shënuar), (3) shkarkon dhe instalon me progres, ndalim dhe vazhdim, (4) nis serverin dhe hap bisedën.

Biseda: përgjigje në rrjedhë të drejtpërdrejtë, Stop i menjëhershëm, Markdown, arsyetim që mund të palohet, biseda të ruajtura, stil (I saktë / I ekuilibruar / Krijues), kopjim dhe rigjenerim; kërko në bisedat e tua (Ctrl/⌘+K), riemërtoji (klik me të djathtën), ndrysho mesazhin e fundit, hidh skedarë teksti në mesazh dhe ruaj një bisedë si skedar .md. Temat: e çelët, e errët, me kontrast të lartë.

**Dokumente dhe mjete:** shto skedarë (**More → Documents**) dhe bëj pyetje rreth tyre: aplikacioni i kërkon në kompjuterin tënd (kërkim me fjalë kyçe, pa re kompjuterike) dhe tregon pasazhet që përdori nën çdo përgjigje. **More → MCP tools** lidh serverë MCP që i shton dhe i nis vetë; modeli mund të kërkojë të përdorë një mjet dhe çdo thirrje kërkon miratimin tënd (veçori e hershme, varet nga sa e ndjek modeli formatin).

Modelet: mbaj disa në kompjuter, kalo nga njëri te tjetri ose shto të tjerë nga një dritare e vetme (**Models**), me modelin më të aftë që kompjuteri yt mund të ekzekutojë të sugjeruar i pari (kompjuterët me pak RAM i transmetojnë ekspertët nga SSD-ja). Shpejtësia: CUDA për NVIDIA, Vulkan për çipa të tjerë grafikë, përndryshe procesori, e zgjedhur automatikisht. **Resources** tregon drejtpërdrejt përdorimin e procesorit, memories, kartës grafike dhe diskut, plus provën që asgjë nuk del nga kompjuteri yt (çdo lidhje e hapur e aplikacionit dhe e motorit, me komandën për ta kontrolluar vetë). Nëse colibri mungon, shkarkohet për ty (nuk duhet git). Versionet e reja të colibri ose të këtij aplikacioni kërkohen vetëm kur shtyp «Kërko version të ri» te Cilësimet (kjo kontakton api.github.com, i cili sheh adresën tënde IP); aty mund të ndezësh një kontroll ditor, i fikur si parazgjedhje.

**Kompjuteri yt, i analizuar:** në **Resources**, aplikacioni gjen vetë kartat e tua grafike dhe thotë me fjalë të thjeshta nëse modeli hyn në memorie dhe pse mund të jetë i ngadaltë (swap, programe të tjera, një kartë e papërdorur). Vetëm këshillon; nuk ndryshon vetë asnjë cilësim.

**Mjete më të reja (të gjitha të provuara pa një model real, shih faqen e internetit për atë që është dhe çfarë nuk është verifikuar):** një interval shpejtësie nën çdo model para se ta shkarkosh (nga memoria jote, disku dhe katalogu; kurrë një matje) dhe regjistrimi ROUTE_TRACE me një analizë të asaj që do të kursente lexime nga disku; akordim automatik i memories së ngjitur dhe i fijeve (**Resources**); **Light models for your memory** në dritaren Models (11 modele të vogla, filtër për thirrje mjetesh të dokumentuar, kopjo komandën `ollama run`); **Check citations** dhe **Scanned files (LegatorOCR)** në dritaren Documents (i dyti kërkon programin e veçantë LegatorOCR, licencë Apache-2.0; teksti OCR nuk është një transkriptim i verifikuar); dhe një panel **Usage** pranë çdo përgjigjeje (koha, tokeni i parë, tokenët hyrës dhe dalës, shpejtësia tani, mesatarja dhe kulmi, konteksti i përdorur, procesori, memoria, swap-i dhe karta grafike e këtij kompjuteri; shifrat me ≈ janë vlerësime). Seksioni **Bibliography** i dritares Documents konverton BibTeX, RIS dhe CSL JSON dhe kopjon një listë referencash (APA, Harvard, IEEE); provuar vetëm me shënime të gjeneruara. E njëjta dritare tani ka **Research tools**: kërkim me numra faqesh, kontrollin e citimeve me faqe reale, dëftesa origjine dhe kontrollin e tyre, një deklaratë të përdorimit të IA-së në 8 gjuhë dhe një matje të kërkimit; Bibliography ruan gjithashtu skedarë, bashkon dyfishat, kontrollon DOI/ISBN/ISSN/ORCID dhe shkruan citime brenda tekstit. Kërkimi sipas kuptimit funksionon edhe në dritare nëse nis vetë një server embeddings (për shembull `corbul serve --encoder`); është provuar vetëm me një server zëvendësues, dhe stilet e citimit tani përfshijnë Chicago dhe Vancouver. E gjithë kjo është provuar me skedarë të vegjël të gjeneruar, jo me teza reale. Më shumë në `docs/`, çdo skedar në të tetë gjuhët (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). E re në alpha.7: një seksion **Citations** në dritaren Documents i jep çdo dokumenti një citim (`[@name]`) që Check citations e njeh, dhe kopjon gjithë listën si BibTeX, RIS, CSL JSON, APA, Harvard ose IEEE; dritaret nuk e kalojnë më kurrë ekranin (përmbajtja lëviz dhe shiriti i titullit me butonin e mbylljes mbetet i arritshëm) dhe Esc mbyll dritaren e hapur edhe nga një kuti teksti.

**Çdo model në diskun tënd, dhe historiku yt:** **Models** liston edhe modelet që colibri nuk i shkarkoi (një dosje me `config.json` dhe pesha, për shembull Gemma, shfaqet si „Local copy“; aplikacioni nuk i fshin kurrë). **Load models from a folder** kujton dosjet që shton (me shteg ose duke i tërhequr), liston skedarët .gguf në to dhe **Convert and use** konverton dhe nis një prej tyre. Në shiritin anësor, **History: export / import** ruan të gjitha bisedat si një skedar JSON në një format të hapur ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), i lexuar edhe nga CartaColibri) ose si një skedar Markdown për bisedë, dhe i importon përsëri (një kopje më e re zëvendëson një më të vjetër, kurrë e kundërta). Provuar vetëm me skedarë të simuluar, jo me një model real.

**corbul në aplikacion (alpha.20):** te **Models**, çdo hyrje e „Recommended for the corbul engine“ ka një buton shkarkimi (kërkon Python 3.10 ose më të ri): merr skedarët e listuar për modelin nga depoja e tij në Hugging Face në dosjen e modeleve të caktuar te Cilësimet (`<models folder>/<owner>__<name>`), kontrollon hapësirën e lirë, tregon progresin, mund të anulohet, vazhdon një skedar të shkruar përgjysmë dhe kontrollon madhësitë me listën e depos. Një **çelës motori** (Models dhe Cilësimet) zgjedh nëse një `.gguf` ekzekutohet në corbul (parazgjedhja kur është i instaluar) apo në colibri (konverton së pari). **Choose folder…** hap dialogun e dosjeve të vetë sistemit, dhe **Load models from a folder** skanon një dosje arkivi (dhe dosjet nën të) dhe liston modelet në të. corbul tani përgjigjet në adresën nga Cilësimet (`server_url`, parazgjedhja `http://127.0.0.1:8000`), ndaj CartaColibri dhe programe të tjera mund ta shohin; nëse ai port është i zënë, corbul përdor një tjetër dhe aplikacioni e thotë. Skedarët HQQ `view_as_float` tani hapen. Ende të pa verifikuara: një desktop real (dialogu i dosjeve), një shkarkim nga vetë Hugging Face dhe shpejtësia në një kartë grafike.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Si funksionon

Aplikacioni nuk e përfshin colibri. Ekzekuton komandat JSON të colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) dhe flet me portën e tij të përputhshme me OpenAI në `127.0.0.1`. Nuk instalon kurrë paketa të sistemit: nëse diçka mungon, të tregon komandën për ta kopjuar. Të dhënat e tua (cilësimet, bisedat) mbeten lokale në dosjen e të dhënave të përdoruesit; `COLIBRI_COMPANION_HOME` mund ta ndryshojë.

**E re në alpha.28:** Pesha ternare (TQ2_0) — [docs/TERNARY.sq.md](docs/TERNARY.sq.md)

**E re në alpha.27:** Gemma 4 tani e lexon pyetjen në pjesë deri në 256 tokenë, jo një token në herë, dhe e ruan në disk gjendjen e një teksti të gjatë, që pyetja pasuese për të mos e rilexojë. `corbul bench` mat shpejtësinë e leximit dhe të shkrimit në kompjuterin tënd. Deri tani është matur vetëm në një matricë të një kompjuteri të vogël, jo në një model real. E re në alpha.27: për një pyetje të gjatë aplikacioni provon si kartën grafike, ashtu edhe procesorin te copat e para, mban më të shpejtin dhe e fik kartën nëse përgjigjja e saj ndryshon nga ajo e procesorit; `CORBUL_PREFILL_DEVICE=gpu` ose `=cpu` e detyron njërën anë. Sa më i shpejtë është në një kompjuter real nuk është matur ende.

![corbul bench](assets/bench.svg)

*Matur, jo i vlerësuar: `corbul bench` në katër modele reale, në një kompjuter të vogël me 2 bërthama pa kartë grafike (alpha.27). Një ekzekutim për model; nuk është krahasim me programe të tjera. Detaje: docs/BENCHMARKS.md.*

## corbul: motori clean-room (alfa)

Përveç aplikacionit desktop, depoja përmban një motor inferencë të shkruar nga e para në Rust, dhe `corbul`, linjën e tij të komandave dhe serverin lokal (në stilet OpenAI, Ollama dhe Anthropic, me një ndërfaqe uebi te `/`). Nuk e zëvendëson colibri në aplikacion.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Gjendja e ndershme:** provuar vetëm me modele sintetike shumë të vogla dhe me skedarë referencë të tokenizuesit (12 familje modelesh, 46 nga 46 raste të barabarta me të dhënat referencë të llama.cpp). Modelet reale kanë punuar deri tani vetëm në kompjuterin Windows të një testuesi (Gemma 4 nga skedarë GGUF, pjesërisht në një kartë grafike), ngadalë dhe me ngecje që ende i ndjekim; asnjë makinë macOS ose ARM nuk e ka ekzekutuar; shpejtësitë janë vlerësime. Ngarkohen modele të dendura dhe mixture-of-experts; Mamba, RWKV dhe Jamba/Bamba ekzekutohen si vazhdim i thjeshtë; vëmendja e stilit DeepSeek, të gjitha i-quants (IQ1–IQ4) dhe enkoderët RoBERTa/XLM-R janë zbatuar, dhe `corbul serve` pranon imazhe (`--mmproj`) dhe transkripton zërin WAV (`--whisper`), por asnjëra prej tyre nuk ka punuar me skedar real; GPU përdoret në `corbul` vetëm pjesërisht. Embeddings funksionojnë, dhe rirenditja funksionon me një cross-encoder BERT ose RoBERTa nëpërmjet `--encoder`.

Dokumentacioni (për momentin në anglisht, përkthimet në përgatitje): [çfarë është dhe çfarë nuk bën](docs/engine/ENGINE.md) · [nisje e shpejtë dhe çdo flamur](docs/engine/QUICKSTART.md) · [veçoritë që janë ndryshe](docs/engine/INNOVATIONS.md) · [procesi clean-room](docs/engine/CLEANROOM.md) · [ndryshimet e sigurisë](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Cilësia dhe siguria

- **Raportimi i cenueshmërive:** shihni `SECURITY.md`.
- **Përditësimet e varësive:** Dependabot është i aktivizuar (`.github/dependabot.yml`).

Hollësitë e kontrolleve më të fundit (formatimi, linting, testet, auditimi i varësive) gjenden në README-n kryesor.
<!-- fff:quality:end -->

## Licencat

- Ky projekt: Apache-2.0 (`LICENSE`, `NOTICE`), si colibri.
- Varësitë: vetëm licenca lejuese, të kontrolluara me `cargo deny check licenses` (`deny.toml`); lista e plotë në `THIRD_PARTY_LICENSES.md`. Shkronjat: Inter, JetBrains Mono dhe Atkinson Hyperlegible (SIL OFL 1.1, në `licenses/`).
- Modelet kanë licencat e tyre; aplikacioni i shfaq dhe kërkon konfirmim para shkarkimit.

## Platformat

Linux (x86-64, ARM64; Wayland dhe X11), Windows 10/11 dhe macOS (Intel dhe Apple Silicon) — një bazë kodi, vizatim OpenGL (punon në karta grafike të vjetra dhe në makina virtuale). `.github/workflows/build.yml` ndërton dhe teston çdo variant dhe prodhon arkiva gati për shpërndarje. Në Linux, `packaging/linux/install.sh` e shton aplikacionin në meny. Shkallëzim HiDPI, shkurtore Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, dhe Esc, dhe mbështetje për lexuesit e ekranit (AccessKit). Ndërtimet dhe testet e automatizuara mbulojnë të tre sistemet; testimi manual në kompjuterë realë Windows dhe macOS është ende i kufizuar, dhe etiketat për lexuesit e ekranit (AccessKit) nuk janë provuar me lexues realë të ekranit.

Linux më i vjetër (Debian 8+, Ubuntu 14.04+, CentOS 7+): ndërtimet shtesë `linux-x86_64-glibc2.17` dhe `linux-aarch64-glibc2.17` janë të lidhura me glibc 2.17; CI kontrollon bazën e simboleve dhe e ngarkon programin në Ubuntu 16.04. Bibliotekat e dritareve dhe të grafikës vijnë prapë nga sistemi yt.

## Gjuhët

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — të zgjedhura te Cilësimet, me `--lang en|ro|fr|it|es|pt|de|hu`, ose sipas gjuhës së sistemit në nisjen e parë. Përkthimet ndodhen në `crates/app/src/i18n.rs` (çelësi është teksti anglisht); një test kontrollon që çdo tekst i ndërfaqes ka të gjitha përkthimet. Janë bërë me ndihmën e IA-së dhe nuk janë shqyrtuar nga folës amtarë.

## Zhvillimi

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
