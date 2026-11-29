# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · **Esperanto** · [Latina](README.la.md)

**Retejo: https://colibri-companion.chiuta.ro** — elŝuto, videaj lerniloj, helpo.

Amika labortabla aplikaĵo por [colibri](https://github.com/JustVugg/colibri): elektu modelon taŭgan por via komputilo, elŝutu ĝin per unu klako, poste babilu — la modelo funkcias en via komputilo; sen konto, sen nuba servo.

## Lanĉo

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### La kvar paŝoj

(1) trovas Python kaj colibri (kaj proponas elŝuti colibri se ĝi mankas), (2) lasas vin elekti modelon (tiuj, kiuj ne ekzistas en via RAM, estas kaŝitaj; la rekomendata estas markita), (3) elŝutas kaj instalas kun progreso, paŭzo kaj daŭrigo, (4) lanĉas la servilon kaj malfermas la babilon.

Babilo: fluantaj respondoj, tuja Halto, Markdown, faldebla rezonado, konservitaj konversacioj, stilo (Preciza / Ekvilibra / Krea), kopiado kaj regenerado; serĉu en viaj konversacioj (Ctrl/⌘+K), renomu ilin (dekstra klako), redaktu vian lastan mesaĝon, ŝovu tekstdosierojn en la mesaĝon kaj konservu konversacion kiel .md-dosieron. Etosoj: hela, malhela, alta kontrasto.

**Dokumentoj kaj iloj:** aldonu dosierojn (**More → Documents**) kaj faru demandojn pri ili: la aplikaĵo serĉas ilin en via komputilo (serĉo laŭ ŝlosilvortoj, sen nubo) kaj montras sub ĉiu respondo la pasaĵojn, kiujn ĝi uzis. **More → MCP tools** konektas MCP-servilojn, kiujn vi mem aldonas kaj lanĉas; la modelo povas peti uzi ilon, kaj ĉiu voko postulas vian aprobon (frua funkcio, dependas de tio, ĉu la modelo sekvas la formaton).

Modeloj: tenu plurajn en la komputilo, ŝanĝu inter ili aŭ aldonu pliajn el unu fenestro (**Models**), kun la plej kapabla modelo, kiun via komputilo povas funkciigi, sugestita unue (komputiloj kun malmulta RAM fluigas la spertulojn (experts) el la SSD). Rapido: CUDA por NVIDIA, Vulkan por aliaj grafikaj blatoj, alie la procesoro, elektita aŭtomate. **Resources** montras vive la uzon de procesoro, memoro, grafika karto kaj disko, plus la pruvon, ke nenio forlasas vian komputilon (ĉiu malfermita konekto de la aplikaĵo kaj de la motoro, kun la komando por kontroli mem). Se colibri mankas, ĝi estas elŝutata por vi (sen bezono de git), kaj kontrolo unufoje tage (malŝalteblas) sciigas vin, kiam colibri aŭ ĉi tiu aplikaĵo havas novan version.

**Via komputilo, analizita:** en **Resources**, la aplikaĵo mem trovas viajn grafikajn kartojn kaj diras per simplaj vortoj, ĉu la modelo konvenas en la memoron kaj kial ĝi povas esti malrapida (swap, aliaj programoj, neuzata karto). Ĝi nur konsilas; ĝi mem ŝanĝas neniun agordon.

**Pli novaj iloj (ĉiuj provitaj sen reala modelo, vidu la retejon pri tio, kio estas kaj kio ne estas kontrolita):** rapida amplekso sub ĉiu modelo antaŭ elŝuto (el via memoro, disko kaj la katalogo; neniam mezuro) kaj la registrado ROUTE_TRACE kun analizo de tio, kio ŝparus diskajn legojn; aŭtomata agordo de fiksita memoro (pinned) kaj fadenoj (**Resources**); **Light models for your memory** en la fenestro Models (11 malgrandaj modeloj, filtrilo por dokumentita ilvokado, kopiu la komandon `ollama run`); **Check citations** kaj **Scanned files (LegatorOCR)** en la fenestro Documents (la dua bezonas la apartan programon LegatorOCR, licenco MIT; OCR-teksto ne estas kontrolita transskribo); kaj panelo **Usage** apud ĉiu respondo (tempo, unua ĵetono, enirantaj kaj elirantaj ĵetonoj, nuna rapido, averaĝa kaj pinta, uzata kunteksto, procesoro, memoro, swap kaj grafika karto de ĉi tiu komputilo; nombroj kun ≈ estas taksoj). La sekcio **Bibliography** de la fenestro Documents konvertas BibTeX, RIS kaj CSL JSON kaj kopias liston de referencoj (APA, Harvard, IEEE); provita nur per generitaj enskriboj. La sama fenestro nun havas **Research tools**: serĉo kun paĝonumeroj, la kontrolo de citaĵoj kun realaj paĝoj, ricevoj pri deveno kaj ilia kontrolo, deklaro pri uzo de AI en 8 lingvoj kaj mezuro de la serĉo; la Bibliography ankaŭ konservas dosierojn, kunfandas duplikatojn, kontrolas DOI/ISBN/ISSN/ORCID kaj skribas ene-tekstajn citaĵojn. Serĉo laŭ senco funkcias ankaŭ en la fenestro, se vi mem lanĉas embeddings-servilon (ekzemple `corbul serve --encoder`); ĝi estas provita nur per anstataŭa servilo, kaj la citaĵaj stiloj nun inkluzivas Chicago kaj Vancouver. Ĉio estas provita per malgrandaj generitaj dosieroj, ne per realaj tezoj. Pli en `docs/`, ĉiu dosiero en ĉiuj ok lingvoj (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nova en alpha.7: sekcio **Citations** en la fenestro Documents donas al ĉiu dokumento citaĵon (`[@name]`), kiun Check citations rekonas, kaj kopias la tutan liston kiel BibTeX, RIS, CSL JSON, APA, Harvard aŭ IEEE; fenestroj neniam kreskas preter la ekrano (la enhavo rulumiĝas kaj la titolbreto kun la fermbutono restas atingebla) kaj Esc fermas la malfermitan fenestron eĉ el tekstokesto.

**Ĉiu modelo sur via disko, kaj via historio:** **Models** listigas ankaŭ la modelojn, kiujn colibri ne elŝutis (dosierujo kun `config.json` kaj pezoj, ekzemple Gemma, aperas kiel „Local copy“; la aplikaĵo neniam forigas tiujn). **Load models from a folder** memoras dosierujojn, kiujn vi aldonas (per vojo aŭ trenado), listigas la .gguf-dosierojn en ili kaj **Convert and use** konvertas kaj lanĉas unu. En la flanka kolumno, **History: export / import** konservas ĉiujn konversaciojn kiel unu JSON-dosieron en malferma formato ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), legata ankaŭ de CartaColibri) aŭ kiel unu Markdown-dosieron por babilo, kaj reenportas ilin (pli nova kopio anstataŭas pli malnovan, neniam inverse). Provita nur per simulitaj dosieroj, ne per reala modelo.

**corbul en la aplikaĵo (alpha.20):** en **Models**, ĉiu enskribo de „Recommended for the corbul engine“ havas elŝutan butonon (bezonas Python 3.10 aŭ pli novan): ĝi prenas la dosierojn listigitajn por la modelo el ĝia Hugging Face-deponejo en la modelan dosierujon agordita en Settings (`<models folder>/<owner>__<name>`), kontrolas liberan spacon, montras progreson, povas esti nuligita, daŭrigas duone skribitan dosieron kaj kontrolas grandojn kontraŭ la listo de la deponejo. **Motora ŝaltilo** (Models kaj Settings) elektas, ĉu `.gguf` funkcias per corbul (la defaŭlto kiam ĝi estas instalita) aŭ per colibri (konvertas unue). **Choose folder…** malfermas la propran dosierujan dialogon de la sistemo, kaj **Load models from a folder** skanas arĥivan dosierujon (kaj la dosierujojn sub ĝi) kaj listigas la modelojn en ĝi. corbul nun respondas ĉe la adreso el Settings (`server_url`, defaŭlte `http://127.0.0.1:8000`), do CartaColibri kaj aliaj programoj povas vidi ĝin; se tiu pordo estas okupita, corbul uzas alian kaj la aplikaĵo tion diras. HQQ-dosieroj `view_as_float` nun malfermiĝas. Ankoraŭ ne kontrolita: reala labortablo (la dosierujdialogo), elŝuto el Hugging Face mem kaj rapido sur grafika karto.

## Kiel ĝi funkcias

La aplikaĵo ne inkluzivas colibri. Ĝi lanĉas la JSON-komandojn de colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) kaj parolas kun ĝia OpenAI-kongrua enirejo ĉe `127.0.0.1`. Ĝi neniam instalas sistempakaĵojn: se io mankas, ĝi montras al vi la komandon por kopii. Viaj datumoj (agordoj, konversacioj) restas lokaj en la dosierujo de uzantaj datumoj; `COLIBRI_COMPANION_HOME` povas ŝanĝi ĝin.

## corbul: la „clean-room“ motoro (alpha)

Krom la labortabla aplikaĵo, la deponejo enhavas inferencan (inference) motoron skribitan de nulo en Rust, kaj `corbul`, ĝian komandlinion kaj lokan servilon (laŭ stiloj de OpenAI, Ollama kaj Anthropic, kun retinterfaco ĉe `/`). Ĝi ne anstataŭas colibri en la aplikaĵo.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Honesta stato:** provita nur per etaj sintezaj modeloj kaj per referencaj dosieroj de la tokenizilo (12 modelfamilioj, 46 el 46 kazoj egalaj al la referencaj datumoj de llama.cpp). Neniu reala elŝutita modelo, neniu GPU kaj neniu maŝino kun Windows, macOS aŭ ARM ankoraŭ funkciigis ĝin; rapidoj estas taksoj. Densaj (dense) kaj miksaĵ-de-spertuloj (mixture-of-experts) modeloj estas ŝargataj; Mamba, RWKV kaj Jamba/Bamba funkcias kiel simpla daŭrigo; atento (attention) laŭ stilo de DeepSeek, bildoj, sono kaj la GPU ne estas haveblaj en `corbul`; embeddings funkcias, kaj reranking funkcias per BERT cross-encoder per `--encoder`. la i-quants krom IQ4_NL kaj IQ4_XS, kaj kodiloj (encoders) laŭ stilo de RoBERTa, ne estas subtenataj.

Dokumentaro (angle nuntempe, tradukoj en preparo): [kio ĝi estas kaj kion ĝi ne faras](docs/engine/ENGINE.md) · [rapida komenco kaj ĉiu flago](docs/engine/QUICKSTART.md) · [funkcioj, kiuj estas malsamaj](docs/engine/INNOVATIONS.md) · [clean-room procezo](docs/engine/CLEANROOM.md) · [sekurecaj ŝanĝoj](docs/engine/CHANGES-SECURITY.md).

## Licencoj

- Ĉi tiu projekto: Apache-2.0 (`LICENSE`, `NOTICE`), kiel colibri.
- Dependecoj: nur permesemaj licencoj, kontrolitaj per `cargo deny check licenses` (`deny.toml`); plena listo en `THIRD_PARTY_LICENSES.md`. Tiparoj: Inter, JetBrains Mono kaj Atkinson Hyperlegible (SIL OFL 1.1, en `licenses/`).
- Modeloj havas siajn proprajn licencojn; la aplikaĵo montras ilin kaj petas konfirmon antaŭ elŝuto.

## Platformoj

Linux (x86-64, ARM64; Wayland kaj X11), Windows 10/11 kaj macOS (Intel kaj Apple Silicon) — unu kodbazo, OpenGL-bildigo (funkcias sur malnovaj grafikaj kartoj kaj en virtualaj maŝinoj). `.github/workflows/build.yml` konstruas kaj provas ĉiun varianton kaj produktas pretajn arĥivojn por disdono. Sur Linux, `packaging/linux/install.sh` aldonas la aplikaĵon al la menuo. HiDPI-skalado, ŝparklavoj Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, kaj Esc, kaj subteno de ekranlegiloj (AccessKit). Aŭtomataj konstruoj kaj provoj kovras ĉiujn tri sistemojn; mana testado sur realaj komputiloj kun Windows kaj macOS ankoraŭ estas limigita, kaj la etikedoj por ekranlegiloj (AccessKit) ne estis provitaj per realaj ekranlegiloj.

Pli malnova Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): kromaj konstruoj `linux-x86_64-glibc2.17` kaj `linux-aarch64-glibc2.17` estas ligitaj kun glibc 2.17; CI kontrolas la simbolan bazlinion kaj ŝargas la programon en Ubuntu 16.04. La fenestraj kaj grafikaj bibliotekoj ankoraŭ venas el via sistemo.

## Lingvoj

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — elektataj en Settings, per `--lang en|ro|fr|it|es|pt|de|hu`, aŭ laŭ la sistema lingvo ĉe la unua lanĉo. Tradukoj troviĝas en `crates/app/src/i18n.rs` (la ŝlosilo estas la angla teksto); testo kontrolas, ke ĉiu interfaca teksto havas ĉiujn tradukojn. Ili estis faritaj kun helpo de AI kaj ne estis reviziitaj de denaskaj parolantoj.

## Disvolvo

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
