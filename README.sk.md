# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Slovenčina**

**Web: https://colibri-companion.chiuta.ro** – stiahnutie, videonávody, pomoc. Navyše: porovnanie s inými aplikáciami lokálnej AI a režim snímok (tlačidlo **Snímky**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Prívetivá desktopová aplikácia pre [colibri](https://github.com/JustVugg/colibri): vyberiete model, ktorý sa hodí na váš počítač, stiahnete ho jedným kliknutím a potom chatujete – model beží na vašom počítači; bez účtu, bez cloudovej služby.

## Spustenie

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Štyri kroky

(1) nájde Python a colibri (a ponúkne stiahnutie colibri, ak chýba), (2) nechá vás vybrať model (tie, ktoré sa nezmestia do vašej pamäte RAM, sú skryté; odporúčaný je označený), (3) stiahne a nainštaluje s ukazovateľom priebehu, pozastavením a pokračovaním, (4) spustí server a otvorí chat.

Chat: odpovede po častiach, okamžité zastavenie, Markdown, zbaliteľné uvažovanie, uložené rozhovory, štýl (Presný / Vyvážený / Tvorivý), kopírovanie a opätovné vygenerovanie; vyhľadávanie v rozhovoroch (Ctrl/⌘+K), ich premenovanie (pravé tlačidlo), úprava poslednej správy, pretiahnutie textových súborov do správy a uloženie rozhovoru ako súboru .md. Vzhľady: svetlý, tmavý, vysokokontrastný.

**Dokumenty a nástroje:** pridajte súbory (**Viac → Dokumenty**) a pýtajte sa na ne: aplikácia v nich hľadá na vašom počítači (vyhľadávanie podľa kľúčových slov, bez cloudu) a pod každou odpoveďou ukáže pasáže, ktoré použila. **Viac → Nástroje MCP** pripája servery MCP, ktoré si sami pridáte a spustíte; model môže požiadať o použitie nástroja a každé volanie vyžaduje váš súhlas (raná funkcia, závisí od toho, či model dodržiava formát).

Modely: na počítači môžete mať viac modelov, prepínať medzi nimi alebo pridávať ďalšie z jedného okna (**Modely**), pričom ako prvý sa navrhuje najschopnejší model, aký váš počítač zvládne (počítače s malou pamäťou RAM streamujú expertov z SSD). Rýchlosť: CUDA pre NVIDIA, Vulkan pre ostatné grafické čipy, inak procesor, vyberá sa automaticky. **Zdroje** zobrazujú priebežné využitie procesora, pamäte, grafickej karty a disku, plus dôkaz, že nič neopúšťa váš počítač (každé otvorené spojenie aplikácie a motora, s príkazom, ktorým to môžete overiť sami). Ak colibri chýba, stiahne sa za vás (bez potreby git). Nové verzie colibri alebo tejto aplikácie sa hľadajú len vtedy, keď v Nastaveniach stlačíte „Vyhľadať novú verziu“ (spojí sa to s api.github.com, ktorý vidí vašu IP adresu); tam možno zapnúť dennú kontrolu, predvolene je vypnutá.

**Váš počítač, analyzovaný:** v **Zdrojoch** aplikácia sama nájde vaše grafické karty a jednoduchými slovami povie, či sa model zmestí do pamäte a prečo môže byť pomalý (swap, iné programy, nepoužitá karta). Iba radí; sama nemení žiadne nastavenie.

**Novšie nástroje (všetky otestované bez skutočného modelu, na webe nájdete, čo je a čo nie je overené):** rozsah rýchlosti pod každým modelom pred jeho stiahnutím (z vašej pamäte, disku a katalógu; nikdy nie meranie) a nahrávka ROUTE_TRACE s analýzou toho, čo by ušetrilo čítania z disku; automatické ladenie pripnutej pamäte a vlákien (**Zdroje**); **Ľahké modely pre vašu pamäť** v okne Modely (11 malých modelov, filter na zdokumentované volanie nástrojov, kopírovanie príkazu `ollama run`); **Skontrolovať citácie** a **Naskenované súbory (LegatorOCR)** v okne Dokumenty (druhé vyžaduje samostatný program LegatorOCR, licencia Apache-2.0; text z OCR nie je overený prepis); a panel **Využitie** vedľa každej odpovede (čas, prvý token, tokeny na vstupe a výstupe, aktuálna, priemerná a najvyššia rýchlosť, využitý kontext, procesor, pamäť, swap a grafická karta tohto počítača; údaje so znakom ≈ sú odhady). Časť **Bibliografia** v okne Dokumenty prevádza BibTeX, RIS a CSL JSON a kopíruje zoznam literatúry (APA, Harvard, IEEE); otestované len na vygenerovaných záznamoch. To isté okno má teraz **Výskumné nástroje**: vyhľadávanie s číslami strán, kontrolu citácií so skutočnými stranami, potvrdenky o pôvode a ich kontrolu, vyhlásenie o použití AI v 8 jazykoch a mieru kvality vyhľadávania; Bibliografia tiež ukladá súbory, zlučuje duplicity, kontroluje DOI/ISBN/ISSN/ORCID a zapisuje citácie v texte. Vyhľadávanie podľa významu funguje v okne tiež, ak si sami spustíte server embeddingov (napríklad `corbul serve --encoder`); je otestované len so zástupným serverom a štýly citácií teraz zahŕňajú Chicago a Vancouver. Všetko je otestované na malých vygenerovaných súboroch, nie na skutočných prácach. Viac v `docs/`, každý súbor vo všetkých ôsmich jazykoch (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nové v alpha.7: časť **Citácie** v okne Dokumenty dáva každému dokumentu citáciu (`[@name]`), ktorú Skontrolovať citácie rozpozná, a kopíruje celý zoznam ako BibTeX, RIS, CSL JSON, APA, Harvard alebo IEEE; okná nikdy nepresiahnu obrazovku (obsah sa posúva a záhlavie s tlačidlom na zatvorenie zostáva dosiahnuteľné) a Esc zatvorí otvorené okno aj z textového poľa.

**Každý model na vašom disku a vaša história:** **Modely** vypisuje aj modely, ktoré colibri nestiahol (priečinok so súborom `config.json` a váhami, napríklad Gemma, sa zobrazí ako „Lokálna kópia“; aplikácia ich nikdy nemaže). **Načítať modely z priečinka** si pamätá priečinky, ktoré pridáte (cestou alebo pretiahnutím), vypisuje v nich súbory .gguf a **Previesť a použiť** jeden z nich prevedie a spustí. V bočnom paneli **História: export / import** uloží všetky rozhovory ako jeden súbor JSON v otvorenom formáte ([docs/CHAT-HISTORY.sk.md](docs/CHAT-HISTORY.sk.md), číta ho aj CartaColibri) alebo ako jeden súbor Markdown na chat a importuje ich späť (novšia kópia nahradí staršiu, nikdy naopak). Otestované len so simulovanými súbormi, nie so skutočným modelom.

**corbul v aplikácii (alpha.20):** v **Modely** má každá položka „Odporúčané pre motor corbul“ tlačidlo na stiahnutie (vyžaduje Python 3.10 alebo novší): stiahne súbory uvedené pre model z jeho repozitára na Hugging Face do priečinka modelov nastaveného v Nastaveniach (`<models folder>/<owner>__<name>`), skontroluje voľné miesto, ukáže priebeh, dá sa zrušiť, pokračuje v nedokončenom súbore a porovná veľkosti so zoznamom v repozitári. **Prepínač motora** (Modely a Nastavenia) určuje, či sa `.gguf` spustí na corbul (predvolené, ak je nainštalovaný) alebo na colibri (najprv prevedie). **Vybrať priečinok…** otvorí vlastný dialóg systému na výber priečinka a **Načítať modely z priečinka** prehľadá archívny priečinok (a priečinky v ňom) a vypíše modely, ktoré v ňom nájde. corbul teraz odpovedá na adrese z Nastavení (`server_url`, predvolene `http://127.0.0.1:8000`), takže ho môže vidieť CartaColibri a ďalšie programy; ak je tento port obsadený, corbul použije iný a aplikácia to oznámi. Súbory HQQ `view_as_float` sa teraz otvoria. Stále neoverené: skutočný desktop (dialóg priečinka), sťahovanie priamo z Hugging Face a rýchlosť na grafickej karte.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Ako to funguje

Aplikácia neobsahuje colibri. Spúšťa príkazy JSON programu colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) a komunikuje s jeho bránou kompatibilnou s OpenAI na `127.0.0.1`. Nikdy neinštaluje systémové balíky: ak niečo chýba, ukáže vám príkaz na skopírovanie. Vaše údaje (nastavenia, rozhovory) zostávajú lokálne v používateľskom dátovom priečinku; `COLIBRI_COMPANION_HOME` ho môže zmeniť.

**Nové v alpha.28:** Ternárne váhy (TQ2_0) — [docs/TERNARY.sk.md](docs/TERNARY.sk.md)

**Nové v alpha.27:** Gemma 4 teraz číta otázku po častiach do 256 tokenov namiesto token po tokene a uchováva na disku stav dlhého textu, aby ho ďalšia otázka znova nečítala. `corbul bench` zmeria rýchlosť čítania a písania na vašom počítači. Zatiaľ zmerané len na jednej matici malého počítača, nie na skutočnom modeli. Novinka v alpha.27: pri dlhej otázke aplikácia na prvých kusoch vyskúša grafickú kartu aj procesor, ponechá rýchlejšiu stranu a kartu vypne, ak sa jej odpoveď líši od odpovede procesora; `CORBUL_PREFILL_DEVICE=gpu` alebo `=cpu` vynúti jednu stranu. O koľko je to rýchlejšie na skutočnom počítači, zatiaľ nebolo zmerané.

![corbul bench](assets/bench.svg)

*Zmerané, nie odhadnuté: `corbul bench` na štyroch skutočných modeloch, na malom počítači s 2 jadrami bez grafickej karty (alpha.27). Jedno spustenie na model; nie je to porovnanie s inými programami. Podrobnosti: docs/BENCHMARKS.md.*

## corbul: motor vytvorený „clean-room“ (alfa)

Okrem desktopovej aplikácie obsahuje repozitár inferenčný motor napísaný od základu v jazyku Rust a `corbul`, jeho príkazový riadok a lokálny server (v štýloch OpenAI, Ollama a Anthropic, s webovým rozhraním na `/`). V aplikácii colibri nenahrádza.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Úprimný stav:** otestované len na drobných syntetických modeloch a referenčných súboroch tokenizéra (12 rodín modelov, 46 zo 46 prípadov zhodných s referenčnými údajmi llama.cpp). Skutočné modely zatiaľ bežali len na počítači s Windows jedného testera (Gemma 4 zo súborov GGUF, čiastočne na grafickej karte), pomaly a so zasekávaním, ktoré stále sledujeme; počítač s macOS ani ARM ho nespustil; rýchlosti sú odhady. Načítavajú sa husté modely aj modely typu zmes expertov; Mamba, RWKV a Jamba/Bamba bežia ako obyčajné pokračovanie textu; pozornosť v štýle DeepSeek, všetky i-kvanty (IQ1–IQ4) a kódovače RoBERTa/XLM-R sú implementované a `corbul serve` prijíma obrázky (`--mmproj`) a prepisuje zvuk WAV (`--whisper`), ale nič z toho zatiaľ nebolo spustené na skutočnom súbore; GPU sa v `corbul` využíva len čiastočne. Embeddingy fungujú a reranking funguje s krížovým kódovačom BERT alebo RoBERTa cez `--encoder`.

Dokumentácia (zatiaľ po anglicky, preklady sa pripravujú): [čo to je a čo nerobí](docs/engine/ENGINE.md) · [rýchly štart a každý prepínač](docs/engine/QUICKSTART.md) · [funkcie, ktoré sú iné](docs/engine/INNOVATIONS.md) · [postup clean-room](docs/engine/CLEANROOM.md) · [bezpečnostné zmeny](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Kvalita a bezpečnosť

- **Hlásenie zraniteľností:** pozri `SECURITY.md`.
- **Aktualizácie závislostí:** Dependabot je zapnutý (`.github/dependabot.yml`).

Podrobnosti o posledných kontrolách (formátovanie, linting, testy, audit závislostí) sú v hlavnom README.
<!-- fff:quality:end -->

## Licencie

- Tento projekt: Apache-2.0 (`LICENSE`, `NOTICE`), rovnako ako colibri.
- Závislosti: iba liberálne licencie, overené príkazom `cargo deny check licenses` (`deny.toml`); úplný zoznam v `THIRD_PARTY_LICENSES.md`. Písma: Inter, JetBrains Mono a Atkinson Hyperlegible (SIL OFL 1.1, v `licenses/`).
- Modely majú vlastné licencie; aplikácia ich zobrazí a pred stiahnutím žiada o potvrdenie.

## Platformy

Linux (x86-64, ARM64; Wayland a X11), Windows 10/11 a macOS (Intel a Apple Silicon) – jedna kódová základňa, vykresľovanie cez OpenGL (funguje na starých grafických kartách aj vo virtuálnych strojoch). `.github/workflows/build.yml` zostavuje a testuje každý variant a vytvára archívy pripravené na distribúciu. Na Linuxe `packaging/linux/install.sh` pridá aplikáciu do ponuky. Škálovanie HiDPI, skratky Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, a Esc a podpora čítačiek obrazovky (AccessKit). Automatizované zostavenia a testy pokrývajú všetky tri systémy; manuálne testovanie na skutočných počítačoch s Windows a macOS je stále obmedzené a označenia pre čítačky obrazovky (AccessKit) neboli vyskúšané so skutočnými čítačkami obrazovky.

Staršie Linuxy (Debian 8+, Ubuntu 14.04+, CentOS 7+): dodatočné zostavenia `linux-x86_64-glibc2.17` a `linux-aarch64-glibc2.17` sú prepojené s glibc 2.17; CI kontroluje základnú úroveň symbolov a načíta program v Ubuntu 16.04. Knižnice pre okná a grafiku stále pochádzajú z vášho systému.

## Jazyky

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar – vyberajú sa v Nastaveniach, voľbou `--lang en|ro|fr|it|es|pt|de|hu` alebo podľa jazyka systému pri prvom spustení. Preklady sú v `crates/app/src/i18n.rs` (kľúčom je anglický text); test kontroluje, že každý text rozhrania má všetky preklady. Vznikli s pomocou umelej inteligencie a neskontrolovali ich rodení hovorcovia.

## Vývoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
