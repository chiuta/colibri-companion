# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · **Romani čhib** · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Sajto: https://colibri-companion.chiuta.ro** — te ladin, videoi sikljovipen, zhutipen.

Jekh lashi aplikacia pe kompjuteri pala [colibri](https://github.com/JustVugg/colibri): alosar jekh model so ashal ando kompjuteri, ladin les jekhe klikosa, pala adaja vakeren ando chat — o model kerel buti pe ćiro kompjuteri; bi akaunto, bi cloud servisi.

## Te startuis

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Shtar pasha

(1) arakhel o Python thaj o colibri (thaj kamel te ladinel o colibri te nai les), (2) mukhel tut te alosarés jekh model (kodola so nashti ashen ando RAM garude si; o sikavdo si phandlo), (3) ladinel thaj instalinel le dikhipnaha, le ushtipnaha thaj le dromardipnaha, (4) startuil o server thaj putrel o chat.

Chat: zhanglo-zhanglo pakhlaripena (streaming), akanutni Ashav, Markdown, pherdo-zhutipen so ashel te ankalel, rakhle vakeripena, stilo (Chiache / Balansime / Kreativo), kopiyuipen thaj nevo kerdipen; rodipen ande ćire vakeripena (Ctrl/⌘+K), nevo anav lenge (zeralo klik), ćirdipen le agorutne mesazhesko, shutipen texto dosiye ande mesazhi thaj rakhipen le vakeripnaskoro sar .md dosia. Temi: ćikni, kali, bari kontrast.

**Dokumentia thaj instrumentia:** thov dosie (**Maj but → Dokumentia**) thaj puchh pa lende: i aplikacia rodel ande lende pe ćiro kompjuteri (rodipen pala fundamentale lava, bi cloud) thaj sikavel tela sa o pakhlaripen kodola kotora so xasnisardas. **Maj but → Instrumentia MCP** phandel MCP servera so ti thos thaj ti startuis korkoro; o model shaj mangel te xasnisarel jekh instrumento, thaj sa o akharipen mangel ćiro lashipen (zorali funkcia, ashel pe kodoleste te o model mukhel o formati).

Modelia: rakh but modelia pe kompjuteri, ghur-ghur maškar lende vaj thov nevé ande jekh vindoso (**Modelia**), le maj zoralone modelosa so shaj startuil ćiro kompjuteri sikavdo si sa angluno (kompjuteria le cikne RAM-esa ladin le ekspertos andar o SSD). Spidi: CUDA pala NVIDIA, Vulkan pala aver grafike chipia, avrigodi o procesori, alosardo korkoro. **Resursia** sikaven dzhivde o xasnaripen le procesorosko, le memoriako, le grafike kartako thaj le diskosko, thaj dokazi kaj khanchi na nikliol andar ćiro kompjuteri (sa putrdi phandipen le aplikaciako thaj le motorosko, le komandasa te dikhes les korkoro). Te naj o colibri, ladinel pe pala tute (naj nevoja pala git), thaj jekh dikhipen jekh data o ghes (shaj te mulavel pe) phenel tuke kana si nevi versia le colibriesko vaj kadale aplikaciako.

**Ćiro kompjuteri, analizime:** ande **Resursia** i aplikacia arakhel korkori ćire grafike karti thaj phenel le sasto lavenca te o model ashal ande memoria thaj sosa shaj te avel pharo (swap, aver programi, karta so na xasnil pe). Del samo godi; korkori khanchi ni ćirdel andar o setari.

**Maj nevé instrumentia (sa taste bi chiache model, dikh ando sajto so si thaj so naj verificime):** jekh spidi-interval tela sa o model angla o ladipen (andar ćiri memoria, ćiro disko thaj o katalogo; ni kana jekh masurimos) thaj o ROUTE_TRACE zapisipen jekhe analizasa so ashundjol so zhutil te na si but zhanglipen andar o disko; auto-setuipen le phandle memoriako thaj le thredurengo (**Resursia**); **Lashe modelia ćiri memoriake** ando vindoso Modelia (11 cikne modelia, filtri pala dokumentime akharipena le instrumentongo, kopiyuipen le komandako `ollama run`); **Dikh le citatonge** thaj **Skanime dosie (LegatorOCR)** ando vindoso Dokumentia (o dujto mangel o alag programo LegatorOCR, licenca MIT; o OCR texto naj verificime transkripcia); thaj jekh panelo **Xasnaripen** paš sa o pakhlaripen (vrema, o anglutno token, tokenia andre thaj avri, spidi akana, maj mediu thaj maj bari, xasnisardo kontekst, procesori, memoria, swap thaj grafika karta kadale kompjuteriesko; o shtara le ≈-sa si shindine). O kotor **Bibliografia** ando vindoso Dokumentia ćhinel BibTeX, RIS thaj CSL JSON thaj kopiyuil jekh lista le literaturako (APA, Harvard, IEEE); taste samo pe kerde zapisia. O isto vindoso akana si les **Instrumentia pala rodipen**: rodipen le numerosa le phagenge, o dikhipen le citatongo le chiache phagenge, chinipena le originako thaj lengo dikhipen, jekh deklaracia pa xasnaripen le AI pe 8 chhiba thaj jekh masuripen le rodipnasko; i Bibliografia vi rakhel dosie, ekhetanel duplikatia, dikhel DOI/ISBN/ISSN/ORCID thaj ćhinel citatia ande texto. O rodipen pala zhanglipen vi kerel buti ando vindoso te startuis korkoro jekh server pala embeddings (sar misal `corbul serve --encoder`); taste samo jekhe server-thagarimasa, thaj o stilia le citatongo akana si vi Chicago thaj Vancouver. Sa si taste pe cikne kerde dosie, na pe chiache tezi. Maj but ande `docs/`, sa dosia pe sa o oxto chhiba (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nevo ande alpha.7: o kotor **Citatia** ando vindoso Dokumentia del sa dokumentoske jekh citato (`[@name]`) so o Dikh le citatonge zhanel les, thaj kopiyuil i sasti lista sar BibTeX, RIS, CSL JSON, APA, Harvard vaj IEEE; o vindosa ni nakhen kana o ekrano (o shtar ćirdel pe, thaj i linia le titloski le buton pala phandipen ashel dikhli) thaj o Esc phandel o putrdo vindoso vi andar jekh texto-kutija.

**Sa o modelia pe ćiro disko thaj ćiri historia:** **Modelia** sikavel vi le modelia so o colibri na ladinda (jekh papka le `config.json` thaj le zorasa, sar misal Gemma, sikavdol sar “Lokalno kopia”; i aplikacia ni mekhel len ni kana). **Ladin modelia andar jekh papka** perel pe godi le papkenge so thos (le drom vaj ghuravipnaha), sikavel le .gguf dosie ande lende thaj **Ćhin thaj xasnisar** ćhinel thaj startuil jekh. Ando disho panelo **Historia: eksporto / importo** rakhel sa o vakeripena sar jekh JSON dosia ande putrdo formati ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), vi CartaColibri genel les) vaj sar jekh Markdown dosia pala sa chat, thaj importil len palpale (i maj nevi kopia ćhidel i purani, ni kana o opposito). Taste samo le simulime dosienca, na jekhe chiache modelosa.

**corbul ande aplikacia (alpha.20):** ande **Modelia**, sa kotor le “Sikavdo pala o motori corbul” si les jekh buton te ladines (mangel Python 3.10 vaj maj nevo): lel o dosie so si ande lista pala o model andar lesko repozitori Hugging Face ando papka le modelongo thodi ando Setaria (`<models folder>/<owner>__<name>`), dikhel o xalado than, sikavel o dikhipen, shaj te mulavel pe, dromardel jekh dosia so sas pe jumate ćhindo, thaj dikhel o baripen le dosienge le listasa le repozitoriesko. Jekh **mutatori le motorosko** (Modelia thaj Setaria) alosarel te jekh `.gguf` kerel buti pe corbul (sar ashel les instalime) vaj pe colibri (ćhinel angluno). **Alosar papka…** putrel o korkoro dialogo le sistemako pala papka, thaj **Ladin modelia andar jekh papka** skanuil jekh arhivo papka (thaj le papkes tela lei) thaj sikavel le modelien ande lei. O corbul akana pakhlarel pe adresa andar o Setaria (`server_url`, o sar si `http://127.0.0.1:8000`), te o CartaColibri thaj aver programi te dikhen les; te si phandlo kodoleste o portu, o corbul xasnil aver thaj i aplikacia phenel kadava. O dosie HQQ `view_as_float` akana putren pe. Ande na verificime: jekh chiacho desktop (dialogo le papkako), jekh ladipen andar o Hugging Face korkoro thaj i spidi pe jekh grafika karta.

## Sar kerel buti

I aplikacia naj la o colibri ande late. Kerel le JSON komandes le colibriesko (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) thaj vakerel lesko OpenAI-kompatibilo gateway pe `127.0.0.1`. Ni kana instalil sistemako pakete: te trubul vareso, sikavel tuke i komanda te kopiyuis. Ćire datiya (setaria, vakeripena) ashen lokalo ando papka le datienge le xasnaritoresko; o `COLIBRI_COMPANION_HOME` shaj ćirdel les.

## corbul: o clean-room motori (alpha)

Pashal i desktop aplikacia, o repozitori si les jekh motori pala inferenca ćhindo katar o zero ando Rust, thaj o `corbul`, lesko komanda-rindo thaj lokalo server (ande stilia OpenAI, Ollama thaj Anthropic, jekhe web interfaceosa pe `/`). Ni ćhidel o colibri ande aplikacia.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Chiacho than:** taste samo pe cikne sintetike modelia thaj pe referenca dosie le tokenizeroske (12 familie modeliengi, 46 andar 46 kazuri barabar le referenca datienca le llama.cpp). Khonik chiacho ladino model, khonik GPU thaj khonik mashina Windows, macOS vaj ARM na startuisardas les ghela; i spidi si shindine. Dense thaj mixture-of-experts modelia ladin pe; Mamba, RWKV thaj Jamba/Bamba keren buti sar sasto dromardipen; i attention sar DeepSeek, o fotografiji, o glaso thaj o GPU naj ande `corbul`; o embeddings kerel buti, thaj o reranking kerel buti jekhe BERT cross-encoder-esa pala `--encoder`. O i-kvantizaciji avri katar IQ4_NL thaj IQ4_XS, thaj o enkoderi sar RoBERTa, naj thode.

Dokumentacia (akana ando anglikano, i terchimata ashen te kerdon): [so si thaj so na kerel](docs/engine/ENGINE.md) · [lokho start thaj sa flago](docs/engine/QUICKSTART.md) · [funkcii so si aver](docs/engine/INNOVATIONS.md) · [o proceso clean-room](docs/engine/CLEANROOM.md) · [ćirdipena pala siguranca](docs/engine/CHANGES-SECURITY.md).

## Licenci

- Kadava projekto: Apache-2.0 (`LICENSE`, `NOTICE`), sar o colibri.
- Zavisnosti: samo permisive licenci, dikhle le `cargo deny check licenses` (`deny.toml`) thaj sasti lista ande `THIRD_PARTY_LICENSES.md`. Shrifturi: Inter, JetBrains Mono thaj Atkinson Hyperlegible (SIL OFL 1.1, ande `licenses/`).
- O modelia si len peskre licenci; i aplikacia sikavel len thaj mangel lashipen angla o ladipen.

## Platformi

Linux (x86-64, ARM64; Wayland thaj X11), Windows 10/11 thaj macOS (Intel thaj Apple Silicon) — jekh kodo-baza, OpenGL sikavipen (kerel buti pe purane grafike karti thaj ande virtuale mashini). `.github/workflows/build.yml` kerel thaj dikhel sa varianta thaj kerel arhivia gata pala te del len avri. Pe Linux, `packaging/linux/install.sh` thol i aplikacia ando meniu. HiDPI skalipen, shortcut-i Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, thaj Esc, thaj zhutipen pala ekrano-genibe (AccessKit). Le automatike kerdipena thaj taste len le trin sistemes; o manuale tasteipen pe chiache kompjuteria Windows thaj macOS ashel ancho limitime, thaj le etiketi pala ekrano-genibe (AccessKit) naj sprobime le chiache ekrano-genibensa.

Maj purano Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): le maj but kerdipena `linux-x86_64-glibc2.17` thaj `linux-aarch64-glibc2.17` si phandle le glibc 2.17; o CI dikhel i bazalo linia le simbolengi thaj ladinel o programo ande Ubuntu 16.04. O bibliotekes le vindosongo thaj le grafikako avena ancho andar ćiro sistemo.

## Chhiba

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — alosarde ande Setaria, le `--lang en|ro|fr|it|es|pt|de|hu`, vaj pala i chhib le sistemako ando angluno startuipen. O terchimata si ando `crates/app/src/i18n.rs` (o alav si o anglikano texto); jekh test dikhel te sa o texto le interfaceosko si les sa o terchimata. Kerde sas le AI zhutipnaha thaj ni dikhle le manusha so vakeren e chhib katar bijandipen.

## Developmento

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
