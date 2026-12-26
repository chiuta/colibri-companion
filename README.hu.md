# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · **Magyar**

**Weboldal: https://colibri-companion.chiuta.ro** — letöltés, videós útmutatók, segítség. Továbbá: összehasonlítás más helyi MI-alkalmazásokkal és diamód (a **Diák** gomb).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Egyszerű asztali alkalmazás a [colibrihez](https://github.com/JustVugg/colibri): válassz a számítógépedhez illő modellt, töltsd le egy kattintással, majd csevegj — a modell a saját gépeden fut, fiók és felhőszolgáltatás nélkül.

## Indítás

```bash
cargo run --release -p colibri-companion            # a valódi alkalmazás
cargo run --release -p colibri-companion -- --demo  # demó, colibri nélkül
# kapcsolók: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### A négy lépés

(1) megkeresi a Pythont és a colibrit (és felajánlja a colibri letöltését, ha hiányzik), (2) lehetővé teszi a modell kiválasztását (amelyik nem fér a RAM-ba, el van rejtve; az ajánlott meg van jelölve), (3) letölt és telepít folyamatjelzéssel, szünettel és folytatással, (4) elindítja a szervert, és megnyitja a csevegést.

Csevegés: folyamatos válaszok, azonnali leállítás, Markdown, összecsukható gondolkodás, mentett beszélgetések, stílus (Pontos / Kiegyensúlyozott / Kreatív), másolás és újragenerálás. Témák: világos, sötét, nagy kontraszt.

**Minden modell a lemezeden, és az előzményeid:** A **Modellek** azokat a modelleket is felsorolja, amelyeket a colibri nem töltött le (egy `config.json`-t és súlyokat tartalmazó mappa, például a Gemma, „Helyi másolat” néven jelenik meg; az alkalmazás ezeket soha nem törli). A **Modellek betöltése mappából** megjegyzi a hozzáadott mappákat (útvonallal vagy húzással), felsorolja a bennük lévő .gguf fájlokat, az **Átalakítás és használat** pedig átalakít és elindít egyet. Az oldalsávban az **Előzmények: export / import** az összes beszélgetést egyetlen JSON-fájlba menti nyílt formátumban ([docs/CHAT-HISTORY.hu.md](docs/CHAT-HISTORY.hu.md), a CartaColibri is olvassa) vagy csevegésenként egy Markdown-fájlba, és vissza is importálja őket (az újabb példány felülírja a régebbit, soha fordítva). Csak szimulált fájlokkal tesztelve, valódi modellel nem.

**corbul az alkalmazásban (alpha.20):** a **Modellek** között a „Ajánlott a corbul motorhoz” minden tételéhez letöltés gomb tartozik (Python 3.10 vagy újabb kell hozzá): a modellhez felsorolt fájlokat a Hugging Face tárolójából a Beállításokban megadott modellmappába tölti (`<modellmappa>/<tulajdonos>__<név>`), ellenőrzi a szabad helyet, mutatja az előrehaladást, megszakítható, folytatja a félig megírt fájlt, és a méreteket a tároló listájával veti össze. A **motorváltó** (Modellek és Beállítások) dönti el, hogy egy `.gguf` corbulon (alapértelmezés, ha telepítve van) vagy colibrin fut-e (az előbb konvertál). A **Mappa kiválasztása…** megnyitja a rendszer saját mappaválasztóját, a **Modellek betöltése mappából** pedig átvizsgál egy archív mappát (és az alatta lévőket), és kilistázza a talált modelleket. A corbul mostantól a Beállításokban megadott címen válaszol (`server_url`, alapértelmezetten `http://127.0.0.1:8000`), így a CartaColibri és más programok is látják; ha a port foglalt, a corbul másikat használ, és az alkalmazás jelzi. A `view_as_float` HQQ-fájlok mostantól megnyílnak. Még nincs ellenőrizve: valódi asztali gép (mappaválasztó), letöltés magáról a Hugging Facéről, és a sebesség videokártyán.

**Újdonság az alpha.23-ban:** az alkalmazás ablakai és gombjai mostantól **27 nyelven** érhetők el (MI segítségével fordítva, anyanyelvi ellenőrzés nélkül; a jiddis jobbról balra íródik, de csak a rövid feliratok vannak megjelenítési sorrendben). A corbulnak saját csevegőformátuma van a Gemma 4-hez, a válaszokat már nem vágja le 512 tokennél, és az ismétlődő modellt leállítja. A **könnyű modellek** Ollama nélkül, közvetlenül a Hugging Face-ről letölthetők, a memóriába férő legjobb kvantálásban (Q8_0, Q6_K vagy Q4_K_M). A **Beállítások > Mappák** elfogadja a `.gguf` modellarchívumokat.

## Hogyan működik

Az alkalmazás nem tartalmazza a colibrit. A colibri JSON-parancsait futtatja (`setup --list --json`, `status --json`, `setup`, `start`, `stop`), és a `127.0.0.1`-en lévő OpenAI-kompatibilis átjárójával beszélget. Soha nem telepít rendszercsomagokat: ha valami hiányzik, megmutatja a másolható parancsot. Az adataid (beállítások, beszélgetések) helyben maradnak a felhasználói adatmappában; a `COLIBRI_COMPANION_HOME` ezt megváltoztathatja.

**Újdonság az alpha.28-ban:** Ternáris súlyok (TQ2_0) — [docs/TERNARY.hu.md](docs/TERNARY.hu.md)

**Újdonság az alpha.27-ban:** A Gemma 4 mostantól legfeljebb 256 tokenes darabokban olvassa a kérdést, nem token-token után, és a lemezen tartja egy hosszú szöveg állapotát, így a következő kérdés nem olvassa újra. A `corbul bench` megméri az olvasási és írási sebességet a gépeden. Eddig csak egy mátrixon mértük egy kis gépen, nem valódi modellen. Újdonság az alpha.27-ben: hosszú kérdésnél az alkalmazás az első darabokon a videokártyát és a processzort is kipróbálja, a gyorsabbat tartja meg, és kikapcsolja a kártyát, ha a válasza eltér a processzoréétől; a `CORBUL_PREFILL_DEVICE=gpu` vagy `=cpu` az egyik oldalt kényszeríti. Hogy ez egy valódi gépen mennyivel gyorsabb, azt még nem mértük.

![corbul bench](assets/bench.svg)

*Mért, nem becsült: a `corbul bench` négy valódi modellen, egy kis, 2 magos, videokártya nélküli gépen (alpha.27). Modellenként egy futás; nem összehasonlítás más programokkal. Részletek: docs/BENCHMARKS.md.*

## corbul: a clean-room motor (alfa)

Az asztali alkalmazás mellett a tároló tartalmaz egy nulláról, Rustban írt következtető motort, valamint a `corbul` programot, annak parancssorát és helyi szerverét (OpenAI-, Ollama- és Anthropic-stílusban, a `/` címen elérhető webes felülettel). Nem váltja le a colibrit az alkalmazásban.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # mi működik és mi nem
corbul generate ./model --prompt "Hello"     # safetensors mappa vagy .gguf fájl
```

**Őszinte állapot:** csak apró szintetikus modelleken és tokenizáló-referenciafájlokon teszteltük (12 modellcsalád, 46 eset 46-ból egyezik a llama.cpp referenciaadataival). Valódi modellek eddig csak egy tesztelő Windows-gépén futottak (Gemma 4 GGUF-fájlokból, részben videókártyán), lassan és olyan megakadásokkal, amelyeket még keresünk; macOS vagy ARM gépen nem futott; a sebességek becslések. A sűrű és a szakértők keverékét használó modelleket betölti; a Mamba, az RWKV és a Jamba/Bamba sima folytatásként fut; a DeepSeek-stílusú figyelem, az összes i-kvantum (IQ1–IQ4) és a RoBERTa/XLM-R kódolók megvalósultak, a `corbul serve` pedig képeket fogad (`--mmproj`) és átírja a WAV hangot (`--whisper`), de ezek egyike sem futott valódi fájlon; a GPU-t a `corbul` csak részben használja. A beágyazások működnek, az újrarangsorolás pedig BERT vagy RoBERTa keresztenkóderrel az `--encoder` kapcsolón át.

Dokumentáció (magyarul is): [mi ez és mit nem tud](docs/engine/ENGINE.hu.md) · [gyorsindítás és minden kapcsoló](docs/engine/QUICKSTART.hu.md) · [a különleges képességek](docs/engine/INNOVATIONS.hu.md) · [clean-room folyamat](docs/engine/CLEANROOM.hu.md) · [biztonsági változtatások](docs/engine/CHANGES-SECURITY.hu.md).

<!-- fff:quality:start -->
## Minőség és biztonság

- **Sebezhetőségek jelentése:** lásd a `SECURITY.md` fájlt.
- **Függőségfrissítések:** a Dependabot be van kapcsolva (`.github/dependabot.yml`).

A legutóbbi ellenőrzések (formázás, linting, tesztek, függőségi audit) részletei a fő README-ben találhatók.
<!-- fff:quality:end -->

## Licencek

- Ez a projekt: Apache-2.0 (`LICENSE`, `NOTICE`), mint a colibri.
- Függőségek: csak megengedő licencek, a `cargo deny check licenses` (`deny.toml`) ellenőrzi; a teljes lista a `THIRD_PARTY_LICENSES.md` fájlban. Betűtípusok: Inter és JetBrains Mono (SIL OFL 1.1, a `licenses/` mappában).
- A modelleknek saját licencük van; az alkalmazás megmutatja, és letöltés előtt megerősítést kér.

## Platformok

Linux (x86-64, ARM64; Wayland és X11), Windows 10/11 és macOS (Intel és Apple Silicon) — egyetlen forráskód, OpenGL-megjelenítés (régi videókártyán és virtuális gépben is fut). A `.github/workflows/build.yml` minden változatot lefordít és tesztel, és kiadásra kész archívumokat készít. Linuxon a `packaging/linux/install.sh` felveszi az alkalmazást a menübe. HiDPI-skálázás, Ctrl/⌘+N, Ctrl/⌘+, és Esc billentyűk, képernyőolvasó-támogatás (AccessKit). Az automatikus fordítás és tesztelés mindhárom rendszerre kiterjed; a valódi Windows- és macOS-gépeken végzett kézi tesztelés még korlátozott, és a képernyőolvasó-címkéket (AccessKit) még nem próbáltuk ki valódi képernyőolvasóval.

Régebbi Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): kiegészítő buildek `linux-x86_64-glibc2.17` és `linux-aarch64-glibc2.17` néven, glibc 2.17-hez linkelve; a CI ellenőrzi a szimbólumalapot, és betölti a programot Ubuntu 16.04-ben. Az ablakkezelő és grafikus könyvtárak továbbra is a te rendszeredből jönnek.

**Dokumentumok és eszközök:** adj hozzá fájlokat (**Továbbiak → Dokumentumok**), és kérdezz róluk: az alkalmazás a számítógépeden keresi őket (kulcsszavak, felhő nélkül), és a válasz alatt megmutatja a felhasznált részeket. A **Továbbiak → MCP-eszközök** az általad hozzáadott és elindított MCP-szervereket köti be; a modell eszközt kérhet, és minden hívás a te jóváhagyásodat kéri (korai funkció, függ attól, hogy a modell követi-e a formátumot).

Modellek: tarts több modellt a számítógépeden, válts közöttük, vagy adj hozzá újakat egyetlen ablakból (**Modellek**); először a számítógéped által futtatható legképesebb modellt javasolja (kevés RAM esetén a szakértőket az SSD-ről olvassa). Sebesség: CUDA az NVIDIA-hoz, Vulkan más grafikus chipekhez, különben a processzor, automatikusan választva. Az **Erőforrások** élőben mutatja a processzor-, memória-, videokártya- és lemezhasználatot, valamint a bizonyítékot, hogy semmi sem hagyja el a számítógépedet (az alkalmazás és a motor minden nyitott kapcsolata, és a parancs, amellyel magad ellenőrizheted). Ha a colibri hiányzik, az alkalmazás letölti neked (git nélkül). A colibri vagy az alkalmazás új verzióit csak akkor keresi, ha a Beállításokban megnyomod az „Új verzió keresése” gombot (ez az api.github.com címmel veszi fel a kapcsolatot, amely látja az IP-címedet); ott napi ellenőrzés is bekapcsolható, alapból ki van kapcsolva.

**A számítógéped elemzése:** az **Erőforrások** ablakban az alkalmazás magától megtalálja a videokártyákat, és egyszerűen megmondja, elfér-e a modell a memóriában, és miért lehet lassú (swap, más programok, kihasználatlan kártya). Csak tanácsot ad; magától nem módosít beállítást.

**Újabb eszközök (mind valódi modell nélkül tesztelve; a weboldal megmondja, mi ellenőrzött és mi nem):** sebességtartomány minden modell alatt letöltés előtt (a memóriádból, a meghajtóból és a katalógusból; sosem mérés) és a ROUTE_TRACE felvétel elemzéssel arról, mi spórolna meghajtóolvasást; a rögzített memória és a szálak automatikus hangolása (**Erőforrások**); **Könnyű modellek a memóriádhoz** a Modellek ablakban (11 kis modell, szűrő a dokumentált eszközhíváshoz, az `ollama run` parancs másolása); **Hivatkozások ellenőrzése** és **Beszkennelt fájlok (LegatorOCR)** a Dokumentumok ablakban (az utóbbihoz kell a különálló LegatorOCR program, Apache-2.0 licenc; az OCR-szöveg nem ellenőrzött átirat); valamint egy **Fogyasztás** panel minden válasz mellett (idő, első token, bemeneti és kimeneti tokenek, pillanatnyi, átlagos és csúcssebesség, felhasznált kontextus, ennek a számítógépnek a processzora, memóriája, swapja és videókártyája; a ≈ jelű számok becslések). Az Iratok ablak **Irodalomjegyzék** szakasza átalakítja a BibTeX-, RIS- és CSL JSON-fájlokat, és hivatkozási listát másol (APA, Harvard, IEEE); csak generált bejegyzéseken tesztelve. Ugyanebben az ablakban most **Kutatóeszközök** is vannak: keresés oldalszámokkal, hivatkozás-ellenőrzés valódi oldalakkal, származási igazolások és ellenőrzésük, MI-használati nyilatkozat 8 nyelven és a keresés mérése; a Bibliográfia fájlokat is ment, egyesíti a duplikátumokat, ellenőrzi a DOI/ISBN/ISSN/ORCID számokat és hivatkozásokat ír a szövegbe. A jelentés alapú keresés az ablakban is működik, ha magad indítasz egy embedding-kiszolgálót (például `corbul serve --encoder`); csak helyettesítő kiszolgálóval tesztelt, és a hivatkozási stílusok között már a Chicago és a Vancouver is szerepel. Minden kis, generált fájlokon tesztelve, nem valódi dolgozatokon. Több a `docs/` mappában, minden fájl mind a nyolc nyelven (`NÉV.md`, `NÉV.ro.md`, `NÉV.fr.md`, `NÉV.it.md`, `NÉV.es.md`, `NÉV.pt.md`, `NÉV.de.md`, `NÉV.hu.md`). Újdonság az alpha.7-ben: a Dokumentumok ablak **Hivatkozások** szakasza minden dokumentumhoz hivatkozást ad (`[@név]`), amelyet a hivatkozás-ellenőrzés felismer, és a teljes listát BibTeX, RIS, CSL JSON, APA, Harvard vagy IEEE formában másolja; az ablakok már nem lógnak ki a képernyőről (a tartalom görget, a címsor a bezáró gombbal mindig elérhető), és az Esc a szövegmezőből is bezárja a nyitott ablakot.

## Nyelvek

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — a Beállításokban választható, a `--lang en|ro|fr|it|es|pt|de|hu` kapcsolóval, vagy első induláskor a rendszernyelv szerint. A fordítások a `crates/app/src/i18n.rs` fájlban vannak (a kulcs az angol szöveg); egy teszt ellenőrzi, hogy a felület minden szövegének megvan az összes fordítása. MI segítségével készültek, anyanyelvi beszélők nem ellenőrizték őket.

## Fejlesztés

```bash
cargo test --workspace   # tartalmaz egy végponttól végpontig tartó tesztet egy hamis `coli`-val (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Új: keresés a beszélgetésekben (Ctrl/⌘+K), átnevezés (jobb klikk), az utolsó üzenet szerkesztése, szövegfájlok behúzása az üzenetbe és mentés .md fájlként.
