# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Esperanto**

**Retejo: https://colibri-companion.chiuta.ro** — elŝuto, videaj lerniloj, helpo. Ankaŭ: komparo kun aliaj lokaj AI-aplikaĵoj kaj bilda reĝimo (butono **Bildoj**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Afabla labortabla aplikaĵo por [colibri](https://github.com/JustVugg/colibri): elektu modelon, kiu taŭgas por via komputilo, elŝutu ĝin per unu alklako, poste babilu — la modelo funkcias en via komputilo; sen konto, sen nuba servo.

## Ruli

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### La kvar paŝoj

(1) trovas Python kaj colibri (kaj proponas elŝuti colibri, se ĝi mankas), (2) lasas vin elekti modelon (tiuj, kiuj ne enpasas en via RAM, estas kaŝitaj; la rekomendita estas markita), (3) elŝutas kaj instalas kun progreso, paŭzo kaj daŭrigo, (4) startigas la servilon kaj malfermas la babilon.

Babilo: fluantaj respondoj, tuja Halti, Markdown, faldeblaj rezonadoj, konservitaj konversacioj, stilo (Preciza / Ekvilibra / Kreiva), kopiado kaj regenerado; serĉu viajn konversaciojn (Ctrl/⌘+K), renomu ilin (dekstra alklako), redaktu vian lastan mesaĝon, ĵetu tekstajn dosierojn en la mesaĝon, kaj konservu konversacion kiel dosieron .md. Temoj: hela, malhela, altkontrasta.

**Dokumentoj kaj iloj:** aldonu dosierojn (**Pli → Dokumentoj**) kaj faru demandojn pri ili: la aplikaĵo serĉas ilin en via komputilo (serĉo laŭ ŝlosilvortoj, sen nubo) kaj montras sub ĉiu respondo la pasaĵojn, kiujn ĝi uzis. **Pli → MCP-iloj** konektas MCP-servilojn, kiujn vi mem aldonas kaj startigas; la modelo povas peti uzi ilon, kaj ĉiu voko bezonas vian aprobon (frua funkcio, dependas de tio, ĉu la modelo sekvas la formaton).

Modeloj: tenu plurajn en la komputilo, ŝanĝu inter ili aŭ aldonu pliajn el unu fenestro (**Modeloj**), kun la plej kapabla modelo, kiun via komputilo povas ruli, sugestita unue (komputiloj kun malgranda RAM fluigas fakulojn el la SSD). Rapido: CUDA por NVIDIA, Vulkan por aliaj grafikaj blatoj, alie la procesoro, elektite aŭtomate. **Rimedoj** montras rekte la uzon de procesoro, memoro, grafika karto kaj disko, plie la pruvon, ke nenio forlasas vian komputilon (ĉiu malfermita konekto de la aplikaĵo kaj de la motoro, kun la komando por kontroli tion mem). Se colibri mankas, ĝi estas elŝutata por vi (sen bezono de git). Novajn versiojn de colibri aŭ de ĉi tiu aplikaĵo oni serĉas nur kiam vi premas „Serĉi novan version“ en Agordoj (tio kontaktas api.github.com, kiu vidas vian IP-adreson); tie eblas ŝalti ĉiutagan kontrolon, implicite malŝaltitan.

**Via komputilo, analizita:** en **Rimedoj**, la aplikaĵo mem trovas viajn grafikajn kartojn kaj diras per simplaj vortoj, ĉu la modelo enpasas en la memoron kaj kial ĝi povas esti malrapida (interŝanĝo, aliaj programoj, neuzata karto). Ĝi nur konsilas; ĝi mem ŝanĝas neniun agordon.

**Pli novaj iloj (ĉiuj provitaj sen reala modelo, vidu la retejon por tio, kio estas kaj ne estas kontrolita):** rapida intervalo sub ĉiu modelo antaŭ ol vi elŝutas ĝin (el via memoro, disko kaj la katalogo; neniam mezuro) kaj la registrado ROUTE_TRACE kun analizo de tio, kio ŝparus diskolegojn; aŭtomata agordo de fiksita memoro kaj fadenoj (**Rimedoj**); **Malpezaj modeloj por via memoro** en la fenestro Modeloj (11 malgrandaj modeloj, filtrilo por dokumentita vokado de iloj, kopiado de la komando `ollama run`); **Kontroli citaĵojn** kaj **Skanitaj dosieroj (LegatorOCR)** en la fenestro Dokumentoj (la dua bezonas la apartan programon LegatorOCR, licenco Apache-2.0; OCR-teksto ne estas kontrolita transskribo); kaj panelo **Uzo** apud ĉiu respondo (tempo, unua token, tokens enen kaj eksteren, nuna rapido, mezumo kaj pinto, uzita kunteksto, procesoro, memoro, interŝanĝo kaj grafika karto de ĉi tiu komputilo; ciferoj kun ≈ estas taksoj). La sekcio **Bibliografio** de la fenestro Dokumentoj konvertas BibTeX, RIS kaj CSL JSON kaj kopias referencliston (APA, Harvard, IEEE); provita nur sur generitaj enskriboj. La sama fenestro nun havas **Esplorilojn**: serĉo kun paĝnumeroj, la kontrolo de citaĵoj kun realaj paĝoj, kvitancoj de deveno kaj ilia kontrolo, deklaro pri uzo de AI en 8 lingvoj kaj mezuro de la serĉo; la Bibliografio ankaŭ konservas dosierojn, kunfandas duoblaĵojn, kontrolas DOI/ISBN/ISSN/ORCID kaj verkas citaĵojn en la teksto. Serĉo laŭ senco ankaŭ funkcias en la fenestro, se vi mem startigas servilon de enkonstruoj (ekzemple `corbul serve --encoder`); ĝi estas provita nur per anstataŭa servilo, kaj la citaj stiloj nun inkluzivas Chicago kaj Vancouver. Ĉio estas provita sur malgrandaj generitaj dosieroj, ne sur realaj tezoj. Pli en `docs/`, ĉiu dosiero en ĉiuj ok lingvoj (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nova en alpha.7: sekcio **Citaĵoj** en la fenestro Dokumentoj donas al ĉiu dokumento citaĵon (`[@name]`), kiun Kontroli citaĵojn rekonas, kaj kopias la tutan liston kiel BibTeX, RIS, CSL JSON, APA, Harvard aŭ IEEE; fenestroj neniam kreskas preter la ekrano (la enhavo rulumiĝas kaj la titolstango kun la fermbutono restas atingebla) kaj Esc fermas la malfermitan fenestron eĉ el tekstokesto.

**Ĉiu modelo en via disko, kaj via historio:** **Modeloj** listigas ankaŭ la modelojn, kiujn colibri ne elŝutis (dosierujo kun `config.json` kaj pezoj, ekzemple Gemma, aperas kiel «Loka kopio»; la aplikaĵo neniam forigas tiujn). **Ŝargi modelojn el dosierujo** memoras dosierujojn, kiujn vi aldonas (per vojo aŭ treŝovo), listigas la dosierojn .gguf en ili kaj **Konverti kaj uzi** konvertas kaj startigas unu. En la flanka kolumno, **Historio: eksporti / importi** konservas ĉiujn konversaciojn kiel unu JSON-dosieron en malferma formato ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), legata ankaŭ de CartaColibri) aŭ kiel unu Markdown-dosieron por ĉiu babilo, kaj importas ilin reen (pli nova kopio anstataŭas pli malnovan, neniam inverse). Provita nur per simulitaj dosieroj, ne per reala modelo.

**corbul en la aplikaĵo (alpha.20):** en **Modeloj**, ĉiu enskribo de «Rekomendita por la motoro corbul» havas elŝutan butonon (bezonas Python 3.10 aŭ pli novan): ĝi prenas la dosierojn listigitajn por la modelo el ĝia deponejo en Hugging Face en la modelan dosierujon starigitan en Agordoj (`<models folder>/<owner>__<name>`), kontrolas liberan spacon, montras progreson, povas esti nuligita, daŭrigas duone skribitan dosieron kaj kontrolas grandecojn kontraŭ la listo de la deponejo. **Motora ŝaltilo** (Modeloj kaj Agordoj) elektas, ĉu `.gguf` rulas en corbul (la implicita, kiam ĝi estas instalita) aŭ en colibri (konvertas unue). **Elekti dosierujon…** malfermas la propran dosierujdialogon de la sistemo, kaj **Ŝargi modelojn el dosierujo** skanas arkivan dosierujon (kaj la dosierujojn sub ĝi) kaj listigas la modelojn en ĝi. corbul nun respondas ĉe la adreso el Agordoj (`server_url`, implicite `http://127.0.0.1:8000`), do CartaColibri kaj aliaj programoj povas vidi ĝin; se tiu pordo estas okupata, corbul uzas alian kaj la aplikaĵo diras tion. Dosieroj HQQ `view_as_float` nun malfermiĝas. Ankoraŭ ne kontrolite: reala labortablo (dosierujdialogo), elŝuto el Hugging Face mem, kaj rapido en grafika karto.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Kiel ĝi funkcias

La aplikaĵo ne inkluzivas colibri. Ĝi rulas la JSON-komandojn de colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) kaj komunikas kun ĝia OpenAI-kongrua pordego en `127.0.0.1`. Ĝi neniam instalas sistemajn pakaĵojn: se io mankas, ĝi montras al vi la komandon por kopii. Viaj datumoj (agordoj, konversacioj) restas lokaj en la dosierujo de uzantodatumoj; `COLIBRI_COMPANION_HOME` povas ŝanĝi ĝin.

**Nova en alpha.28:** Triumaj pezoj (TQ2_0) — [docs/TERNARY.eo.md](docs/TERNARY.eo.md)

**Nova en alpha.27:** Gemma 4 nun legas vian demandon en pecoj ĝis 256 ĵetonoj anstataŭ unu ĵetono samtempe kaj konservas sur disko la staton de longa teksto, por ke la sekva demando pri ĝi ne relegu ĝin. `corbul bench` mezuras la rapidon de legado kaj skribado en via komputilo. Ĝis nun mezurite nur sur unu matrico de malgranda komputilo, ne sur reala modelo. Nova en alpha.27: ĉe longa demando la aplikaĵo provas sur la unuaj pecoj kaj la grafikan karton kaj la procesoron, konservas la pli rapidan kaj malŝaltas la karton se ĝia respondo diferencas de tiu de la procesoro; `CORBUL_PREFILL_DEVICE=gpu` aŭ `=cpu` altrudas unu flankon. Kiom pli rapide tio estas sur reala komputilo, ankoraŭ ne estis mezurita.

![corbul bench](assets/bench.svg)

*Mezurite, ne taksite: `corbul bench` je kvar realaj modeloj, sur malgranda komputilo kun 2 kernoj sen grafika karto (alpha.27). Unu ruliĝo por modelo; ne komparo kun aliaj programoj. Detaloj: docs/BENCHMARKS.md.*

## corbul: la motoro «clean-room» (alfa)

Krom la labortabla aplikaĵo, la deponejo enhavas inferencan motoron verkitan de nulo en Rust, kaj `corbul`, ĝian komandlinion kaj lokan servilon (stiloj de OpenAI, Ollama kaj Anthropic, kun retinterfaco ĉe `/`). Ĝi ne anstataŭas colibri en la aplikaĵo.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Honesta stato:** provita nur sur etaj sintezaj modeloj kaj sur referencaj dosieroj de tokenigilo (12 modelfamilioj, 46 el 46 kazoj egalaj al la referencaj datumoj de llama.cpp). Realaj modeloj ĝis nun rulis nur sur la Windows-komputilo de unu provanto (Gemma 4 el GGUF-dosieroj, parte sur grafika karto), malrapide kaj kun haltoj, kiujn ni ankoraŭ esploras; neniu maŝino kun macOS aŭ ARM rulis ĝin; rapidoj estas taksoj. Densaj modeloj kaj modeloj de miksaĵo de fakuloj estas ŝargitaj; Mamba, RWKV kaj Jamba/Bamba funkcias kiel simpla daŭrigo; atento de speco DeepSeek, ĉiuj i-kvantigoj (IQ1–IQ4) kaj kodiloj RoBERTa/XLM-R estas realigitaj, kaj `corbul serve` akceptas bildojn (`--mmproj`) kaj transskribas WAV-sonon (`--whisper`), sed nenio el tio funkciis per reala dosiero; la GPU estas uzata en `corbul` nur parte. Enkonstruoj funkcias, kaj reordigo funkcias per BERT- aŭ RoBERTa-kruckodilo per `--encoder`.

Dokumentaro (angle ĝis nun, tradukoj en preparo): [kio ĝi estas kaj kion ĝi ne faras](docs/engine/ENGINE.md) · [rapida komenco kaj ĉiu opcio](docs/engine/QUICKSTART.md) · [funkcioj, kiuj estas malsamaj](docs/engine/INNOVATIONS.md) · [procezo clean-room](docs/engine/CLEANROOM.md) · [sekurecaj ŝanĝoj](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Kvalito kaj sekureco

- **Raportado de vundeblecoj:** vidu `SECURITY.md`.
- **Ĝisdatigoj de dependecoj:** Dependabot estas ŝaltita (`.github/dependabot.yml`).

Detaloj pri la plej lastaj kontroloj (formatado, linting, testoj, revizio de dependecoj) troviĝas en la ĉefa README.
<!-- fff:quality:end -->

## Licencoj

- Ĉi tiu projekto: Apache-2.0 (`LICENSE`, `NOTICE`), kiel colibri.
- Dependecoj: nur permesemaj licencoj, kontrolitaj per `cargo deny check licenses` (`deny.toml`); plena listo en `THIRD_PARTY_LICENSES.md`. Tiparoj: Inter, JetBrains Mono kaj Atkinson Hyperlegible (SIL OFL 1.1, en `licenses/`).
- Modeloj havas siajn proprajn licencojn; la aplikaĵo montras ilin kaj petas konfirmon antaŭ la elŝuto.

## Platformoj

Linukso (x86-64, ARM64; Wayland kaj X11), Windows 10/11 kaj macOS (Intel kaj Apple Silicon) — unu kodbazo, bildigo per OpenGL (funkcias en malnovaj grafikaj kartoj kaj en virtualaj maŝinoj). `.github/workflows/build.yml` konstruas kaj testas ĉiun varianton kaj produktas pretajn liverarkivojn. En Linukso, `packaging/linux/install.sh` aldonas la aplikaĵon al la menuo. HiDPI-skalado, ŝparklavoj Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, kaj Esc, kaj subteno de ekranlegiloj (AccessKit). Aŭtomataj konstruoj kaj testoj kovras ĉiujn tri sistemojn; mana testado en realaj komputiloj kun Windows kaj macOS ankoraŭ estas limigita, kaj la etikedoj por ekranlegiloj (AccessKit) ne estis provitaj per realaj ekranlegiloj.

Pli malnova Linukso (Debian 8+, Ubuntu 14.04+, CentOS 7+): kromaj konstruoj `linux-x86_64-glibc2.17` kaj `linux-aarch64-glibc2.17` estas ligitaj kontraŭ glibc 2.17; CI kontrolas la bazlinion de simboloj kaj ŝargas la programon en Ubuntu 16.04. La fenestraj kaj grafikaj bibliotekoj tamen venas el via sistemo.

## Lingvoj

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — elektataj en Agordoj, per `--lang en|ro|fr|it|es|pt|de|hu`, aŭ laŭ la sistemlingvo ĉe la unua lanĉo. Tradukoj troviĝas en `crates/app/src/i18n.rs` (la ŝlosilo estas la angla teksto); testo kontrolas, ke ĉiu interfaca teksto havas ĉiujn tradukojn. Ili estis faritaj kun helpo de AI kaj ne estis reviziitaj de denaskaj parolantoj.

## Evoluigo

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
