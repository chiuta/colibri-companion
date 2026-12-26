# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Romani**

**Website: https://colibri-companion.chiuta.ro** — ladinipen, video tutorialurja, ažutor. Vi: paluvipen le aver aplikaciencar e lokale IA thaj slajdoskero modo (butoni **Slajdura**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Jekh lašo desktop aplikacija vaš [colibri](https://github.com/JustVugg/colibri): alosar jekh modeli so si lašo ko tiro kompjuteri, ladin les jekhe klikiha, pale vakeres le modelesa — o modeli kerel buči pe tiro kompjuteri; bi kont, bi cloud servisi.

## Startin

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### E štar pasurja

(1) arakhel Python thaj colibri (thaj del tut te ladines colibri te naj les), (2) mukhel tut te alosares jekh modeli (kola so na ačhen ande tiri RAM si garade; o sugerisardo si markisardo), (3) ladinel thaj instalisarel le progresiha, pauzaha thaj džal majdur, (4) startil o server thaj phundravel o chat.

Chat: javapa so avena andre trujal, Stop pe jekhvar, Markdown, gindipen so šaj te phandes, rakhle vakeripena, stilo (Precizo / Balansisardo / Kreativo), kopiripen thaj pale keripen; rod ande tire vakeripena (Ctrl/⌘+K), pharuv lengo nav (klik ko dešno buton), pharuv o paluno mesaži, ćhiv teksto fišierja ando mesaži, thaj rakh jekh vakeripen sar .md fišieri. Temi: svetlo, tamlo, bari kontrasto.

**Dokumentura thaj instrumentura:** thav fišierja (**Buteder → Dokumentura**) thaj phuč phučipena pe lende: i aplikacija rodel ande lende pe tiro kompjuteri (rodipen pe lava, bi cloud) thaj sikavel e kotora so hasnisardas tela sako javapi. **Buteder → MCP instrumentura** phandel MCP serverurja so tu korkoro thos thaj startines; o modeli šaj mangel te hasnisarel jekh instrumenti, thaj sako kolo mangel tiri aprobacija (rani funkcija, depandil te o modeli džal pale o format).

Modelja: rakh but pe kompjuteri, pharuv maškar lende vaj thav aver andar jekh prozori (**Modelja**), le maj zorale modelea so tiro kompjuteri šaj te startil sugerisardo angle (e kompjuterja le tikne RAM-eha genen e ekspertura andar o SSD). Sigipen: CUDA vaš NVIDIA, Vulkan vaš aver grafikane čipurja, aver o procesori, alosardo korkoro. **Resursa** sikavel trujal o procesori, i memorija, i grafikani karta thaj o disko, thaj i dovada kaj khanči ni džal avri andar tiro kompjuteri (sako phundrado konekcija la aplikacijaki thaj le motoreski, le komanda te dikhes korkoro). Te naj colibri, ladinel pe vaš tute (bi git). Nevi versiune vaš colibri vaj vaš kadi aplikacija roden pes numa kana dukhes „Rode nevi versiuni” ande Setări (kontaktuilpes o api.github.com, savo dikhel ćiri IP adresa); vi o dikhipen jekhvar ando dives šaj te pornisares othe, si ćhindo implicit.

**Tiro kompjuteri, analizisardo:** ando **Resursa**, i aplikacija arakhel korkoro tire grafikane kartele thaj phenel ande lokhe lava te ačhel o modeli ande memorija thaj sostar šaj te ovel pomalo (swap, aver programe, jekh karta so ni hasnisarol pe). Numa sikavel o drom; ni pharuvel korkoro khanči ande setari.

**Maj nevo instrumentura (sa probime bi čačo modeli, dikh o website te dikhes so si thaj so naj verifikisardo):** jekh rajon le sigipnaskoro tela sako modeli angla te ladines les (andar tiri memorija, o disko thaj o katalogo; khonikor ni merire) thaj o zapis ROUTE_TRACE le analizaha so šaj te sparil e genipena andar o disko; auto-tune vaš o pin-isardi memorija thaj e threadurja (**Resursa**); **Ušore modelja vaš tiri memorija** ando prozori Modelja (11 tikne modelja, filteri vaš dokumentisardo tool calling, kopirisar i komanda `ollama run`); **Dikh e citacije** thaj **Skanisarde fišierja (LegatorOCR)** ando prozori Dokumentura (o dujto trebul o aver program LegatorOCR, licenca Apache-2.0; o OCR teksto naj jekh verifikisardo transkripcija); thaj jekh panel **Hasnisaripen** paš sako javapi (o vakti, o jekhto token, tokens andre thaj avri, o sigipen akana, o maškaruno thaj o maksimum, o kontekst hasnisardo, o procesori, i memorija, swap thaj i grafikani karta kale kompjuterosko; e cifre le ≈ si kalkulo). I sekcija **Bibliografija** le prozorosko Dokumentura konvertil BibTeX, RIS thaj CSL JSON thaj kopirisarel jekh lista le referencijengiri (APA, Harvard, IEEE); probime numa pe generisarde ramipena. O isto prozori si les akana **Instrumentura vaš rodipen**: rodipen le numrurenca le paginengere, o dikhipen e citacijengo le čače paginenca, čekura le izvoreskere thaj lengo dikhipen, jekh deklaracija le AI-eskere hasnisaripnaskiri ande 8 čhiba thaj jekh merire le rodipnaskoro; i Bibliografija vi rakhel fišierja, phandel e dubluri, dikhel DOI/ISBN/ISSN/ORCID thaj ramol e citacije ando teksto. O rodipen pe značenje vi kerel buči ando prozori te startines korkoro jekh embeddings server (sar `corbul serve --encoder`); probime numa jekhe server-zamenaha, thaj e stilurja le citacijengere si les akana Chicago thaj Vancouver. Sa kada si probime pe tikne generisarde fišierja, na pe čače teze. Buteder ande `docs/`, sako fišieri ande sa e oxto čhiba (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nevo ande alpha.7: jekh sekcija **Citacije** ando prozori Dokumentura del sako dokumento jekh citacija (`[@name]`) so Dikh e citacije pindžarel la, thaj kopirisarel i sasti lista sar BibTeX, RIS, CSL JSON, APA, Harvard vaj IEEE; e prozorja ni bararen maj dur sar o ekrano (o kontinuto ćirdol thaj i linija le titlosko le butonesa vaš phandipen ačhel pašo) thaj Esc phandel o phundrado prozori vi andar jekh kutija le tekstosko.

**Sako modeli pe tiro disko, thaj tiri istorija:** **Modelja** kataloginel vi e modelja so colibri ni ladinda (jekh foldero le `config.json` thaj ponderi, sar Gemma, sikavel pe sar „Lokali kopija”; i aplikacija khonikor ni čhivel len avri). **Ladin modelja andar jekh foldero** rakhel pe godi e folderurja so tu thos (le drumeha vaj le ćirdipnaha), kataloginel e .gguf fišierja ande lende thaj **Konvertin thaj hasnisar** konvertil thaj startil jekh. Ando rig, **Istorija: export / import** rakhel sa e vakeripena sar jekh JSON fišieri ande jekh phundrado format ([docs/CHAT-HISTORY.rom.md](docs/CHAT-HISTORY.rom.md), genel les vi CartaColibri) vaj sar jekh Markdown fišieri vaš sako chat, thaj irinel len pale (jekh nevi kopija ćhivel pe pe jekh phuri, ni pale). Probime numa simulisarde fišierjenca, na jekhe čačo modelesa.

**corbul ande aplikacija (alpha.20):** ande **Modelja**, sako than andar „Sugerisarde vaš o motori corbul” si les jekh buton vaš ladinipen (trebul Python 3.10 vaj maj nevo): ladinel e fišierja kataloginime vaš o modeli andar lesko Hugging Face repozitorjo ando foldero le modelengo andar Setari (`<foldero le modelengo>/<owner>__<name>`), dikhel o slobodno than, sikavel o progresi, šaj te ačhel pe, džal majdur le jekhe fišierosa so sas ramome ni agorisardo thaj dikhel e mere le katalogosa le repozitorjosko. Jekh **prekidači le motoreskoro** (Modelja thaj Setari) alosarel te jekh `.gguf` phirel pe corbul (implicito te si instalisardo) vaj pe colibri (konvertil angluno). **Alosar foldero…** phundravel o dialogo le sistemosko vaš foldero, thaj **Ladin modelja andar jekh foldero** skanil jekh arhivosko foldero (thaj e folderurja tela leste) thaj kataloginel e modelja ande leste. corbul javapil akana pe adresa andar Setari (`server_url`, implicito `http://127.0.0.1:8000`), vaš kodo CartaColibri thaj aver programe šaj te dikhen les; te kova port si zaužimo, corbul hasnisarel aver thaj i aplikacija phenel kada. E fišierja HQQ `view_as_float` phundron pe akana. Dži akana ni verifikisardo: jekh čačo desktopi (dialogo le folderoskoro), jekh ladinipen andar Hugging Face korkoro, thaj o sigipen pe jekh grafikani karta.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Sar kerel buči

I aplikacija ni si le colibri andre. Startil e JSON komande le colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) thaj vakerel lesko OpenAI-kompatibilo gateway pe `127.0.0.1`. Khonikor ni instalisarel sistemo-paketurja: te naj nešto, sikavel tut i komanda te kopirisares la. Tire data (setari, vakeripena) ačhen lokale ando foldero le userosko; `COLIBRI_COMPANION_HOME` šaj te pharuvel les.

**Neve ando alpha.28:** Ternarne pharimata (TQ2_0) — [docs/TERNARY.rom.md](docs/TERNARY.rom.md)

**Neve ando alpha.27:** Gemma 4 akana cinel o puchipen ando kotora ji ki 256 tokenura, na jekh token jekhe-jekhe, thaj rakhel pe disko o than le baro lekhipnasko, so o aver puchipen pe leste te na cinel les pale. `corbul bench` maril sar sigo cinel thaj ladinel pe ti kompjuteri. Maripen dino dur numa pe jekh matritsa pe jekh cikno kompjuteri, na pe chacho model. Neve ando alpha.27: kana si bari puchipe i aplikacija probil pe e angluno kotora haj e grafikani karta haj o procesori, rakhel e maj zoralo thaj mudarel i karta te lakoro ćaćipen si aver katar o procesori; `CORBUL_PREFILL_DEVICE=gpu` vaj `=cpu` zorarel jekh rig. Keci maj zoralo si pe ćaćimos kompjutera, ni mothodilo hari.

![corbul bench](assets/bench.svg)

*Mothodilo, na ginadilo: `corbul bench` pe štar ćaće modelurja, pe mikli kompjutera le 2 kokalenca bi grafikane kartako (alpha.27). Jekh kerdipen vaś o model; na si paruvipen aver programencar. Detalja: docs/BENCHMARKS.md.*

## corbul: o motori „clean-room” (alfa)

Avri andar i desktop aplikacija, o repozitorjo si les jekh motori vaš inferenca ramome katar o začetko ande Rust, thaj `corbul`, lesko linija de komande thaj lokalo server (stilurja OpenAI, Ollama thaj Anthropic, le web interfejsosa ko `/`). Ni thol colibri ande aplikacija.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Čačipen vaš o status:** probime numa pe tikne sintetike modelja thaj pe referencija fišierja le tokenizeroskere (12 familije le modelengiri, 46 andar 46 testura jekhe le referencija datenca le llama.cpp). Čače modelja dži akana phirde samo pe jekhe testerosko Windows kompjuteri (Gemma 4 katar GGUF fišierja, kotor pe grafikako karta), simen thaj le astarimasa save ašte phenas; khanči macOS vaj ARM mašina ni startisardas les; e sigipena si kalkulo. E modelja dense thaj mixture-of-experts si ladine; Mamba, RWKV thaj Jamba/Bamba phiren sar sasto kontinuo; attention sar DeepSeek, sa e i-kvantizacije (IQ1–IQ4) thaj e encoderurja RoBERTa/XLM-R si kerde, thaj `corbul serve` lel slike (`--mmproj`) thaj ramolel o glaso WAV (`--whisper`), ali khanči katar odola ni phirda pe čačipnaskero fišieri; i GPU si ande `corbul` xasno kotor. E embeddings keren buči, thaj o reranking kerel buči le BERT vaj RoBERTa cross-encoderosa prekal `--encoder`.

Dokumentacija (dži akana ande English, e tradukcije si ande kerdipen): [so si thaj so na kerel](docs/engine/ENGINE.md) · [jekhto start thaj sako flag](docs/engine/QUICKSTART.md) · [funkcije so si aver](docs/engine/INNOVATIONS.md) · [clean-room procesi](docs/engine/CLEANROOM.md) · [pharuvipena le sigurancako](docs/engine/CHANGES-SECURITY.md).

## Licence

- Kada proiekti: Apache-2.0 (`LICENSE`, `NOTICE`), sar colibri.
- Dependencije: numa permisive licence, dikhle le `cargo deny check licenses` (`deny.toml`); i sasti lista si ande `THIRD_PARTY_LICENSES.md`. Fontura: Inter, JetBrains Mono thaj Atkinson Hyperlegible (SIL OFL 1.1, ande `licenses/`).
- E modelja si le peskire licence; i aplikacija sikavel len thaj mangel konfirmacija angla o ladinipen.

## Platforme

Linux (x86-64, ARM64; Wayland thaj X11), Windows 10/11 thaj macOS (Intel thaj Apple Silicon) — jekh kodo-baza, OpenGL rendering (kerel buči pe phure grafikane kartele thaj ande virtuale mašine). `.github/workflows/build.yml` kerel thaj testil sako varianta thaj kerel arhivurja gata vaš bičhaviben. Pe Linux, `packaging/linux/install.sh` thol i aplikacija ando meni. HiDPI scaling, shortcuturja Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, thaj Esc, thaj suporti vaš čitači e ekranosko (AccessKit). E automatike buildurja thaj e testurja ankalen sa e trin sistemurja; o manualo testisaripen pe čače Windows thaj macOS kompjuterja si dži akana limitisardo, thaj e etikete vaš čitači e ekranosko (AccessKit) dži akana ni sas probime le čače čitačenca e ekranosko.

Phuro Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): e buildurja extra `linux-x86_64-glibc2.17` thaj `linux-aarch64-glibc2.17` si phandle le glibc 2.17; CI dikhel i bazno linija le simbolengi thaj ladinel o program ande Ubuntu 16.04. E bibliotekurja le prozorengere thaj le grafikake avena dži akana andar tiro sistemi.

## Čhiba

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — alosarde ando Setari, le `--lang en|ro|fr|it|es|pt|de|hu`, vaj le čhibaha le sistemosko ando jekhto start. E tradukcije si ande `crates/app/src/i18n.rs` (o čabi si o English teksto); jekh test dikhel te sako teksto le interfejsosko si les sa e tradukcije. Kerde pe le AI ažutoriha thaj ni dikhle le manušenge so vakeren len sar dajakiri čhib.

## Development

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
