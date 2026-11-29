# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · **Slovenčina** · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Webová stránka: https://colibri-companion.chiuta.ro** — stiahnutie, videonávody, pomoc.

Prívetivá desktopová aplikácia pre [colibri](https://github.com/JustVugg/colibri): vyberte si model, ktorý sa hodí na váš počítač, stiahnite ho jedným kliknutím a potom chatujte — model beží na vašom počítači; bez účtu, bez cloudovej služby.

## Spustenie

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Štyri kroky

(1) nájde Python a colibri (a ponúkne stiahnutie colibri, ak chýba), (2) umožní vybrať model (tie, ktoré sa nezmestia do vašej pamäte RAM, sú skryté; odporúčaný je označený), (3) stiahne a nainštaluje s ukazovateľom priebehu, pozastavením a pokračovaním, (4) spustí server a otvorí chat.

Chat: odpovede v prúde (streaming), okamžité zastavenie, Markdown, zbaliteľné uvažovanie, uložené konverzácie, štýl (Presný / Vyvážený / Kreatívny), kopírovanie a opätovné vygenerovanie; vyhľadávanie v konverzáciách (Ctrl/⌘+K), premenovanie (pravé kliknutie), úprava poslednej správy, pretiahnutie textových súborov do správy a uloženie konverzácie ako súboru .md. Témy: svetlá, tmavá, vysoký kontrast.

**Dokumenty a nástroje:** pridávajte súbory (**Viac → Dokumenty**) a pýtajte sa na ne otázky: aplikácia v nich vyhľadáva na vašom počítači (vyhľadávanie podľa kľúčových slov, bez cloudu) a pod každou odpoveďou zobrazí pasáže, ktoré použila. **Viac → Nástroje MCP** pripája servery MCP, ktoré si sami pridáte a spustíte; model môže požiadať o použitie nástroja a každé volanie vyžaduje váš súhlas (skorá funkcia, závisí od toho, či model dodržiava formát).

Modely: majte na počítači niekoľko modelov, prepínajte medzi nimi alebo pridávajte ďalšie z jedného okna (**Modely**); ako prvý sa navrhne najschopnejší model, aký váš počítač dokáže spustiť (počítače s malou pamäťou RAM streamujú expertov z SSD). Rýchlosť: CUDA pre NVIDIA, Vulkan pre ostatné grafické čipy, inak procesor, vyberá sa automaticky. **Zdroje** zobrazujú naživo využitie procesora, pamäte, grafickej karty a disku, ako aj dôkaz, že z vášho počítača nič neodchádza (každé otvorené spojenie aplikácie a enginu spolu s príkazom, ktorým si to môžete overiť sami). Ak colibri chýba, stiahne sa za vás (git nie je potrebný) a raz denne sa vykoná kontrola (dá sa vypnúť), ktorá vás upozorní, keď má colibri alebo táto aplikácia novú verziu.

**Váš počítač, analyzovaný:** v **Zdrojoch** aplikácia sama nájde vaše grafické karty a jednoduchými slovami povie, či sa model zmestí do pamäte a prečo môže byť pomalý (swap, iné programy, nevyužitá karta). Iba radí; sama nemení žiadne nastavenie.

**Novšie nástroje (všetky otestované bez skutočného modelu, na webovej stránke nájdete, čo je a čo nie je overené):** rozsah rýchlosti pod každým modelom pred stiahnutím (z vašej pamäte, disku a katalógu; nikdy nie meranie) a záznam ROUTE_TRACE s analýzou toho, čo by ušetrilo čítania z disku; automatické ladenie pripnutej pamäte a vlákien (**Zdroje**); **Ľahké modely pre vašu pamäť** v okne Modely (11 malých modelov, filter na zdokumentované volanie nástrojov, kopírovanie príkazu `ollama run`); **Kontrola citácií** a **Skenované súbory (LegatorOCR)** v okne Dokumenty (druhé vyžaduje samostatný program LegatorOCR, licencia MIT; text OCR nie je overený prepis); a panel **Využitie** vedľa každej odpovede (čas, prvý token, tokeny na vstupe a výstupe, aktuálna, priemerná a najvyššia rýchlosť, využitý kontext, procesor, pamäť, swap a grafická karta tohto počítača; hodnoty so znakom ≈ sú odhady). Sekcia **Bibliografia** v okne Dokumenty konvertuje BibTeX, RIS a CSL JSON a kopíruje zoznam literatúry (APA, Harvard, IEEE); otestované iba na vygenerovaných záznamoch. To isté okno má teraz **Výskumné nástroje**: vyhľadávanie s číslami strán, kontrolu citácií so skutočnými stranami, potvrdenia o pôvode a ich kontrolu, vyhlásenie o používaní AI v 8 jazykoch a meranie vyhľadávania; Bibliografia tiež ukladá súbory, zlučuje duplikáty, kontroluje DOI/ISBN/ISSN/ORCID a píše citácie v texte. Vyhľadávanie podľa významu funguje v okne tiež, ak si sami spustíte server embeddingov (napríklad `corbul serve --encoder`); je otestované iba so zástupným serverom a citačné štýly teraz zahŕňajú Chicago a Vancouver. Všetko je otestované na malých vygenerovaných súboroch, nie na skutočných dizertáciách. Viac v `docs/`, každý súbor vo všetkých ôsmich jazykoch (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nové v alpha.7: sekcia **Citácie** v okne Dokumenty dáva každému dokumentu citáciu (`[@name]`), ktorú Kontrola citácií rozpozná, a kopíruje celý zoznam ako BibTeX, RIS, CSL JSON, APA, Harvard alebo IEEE; okná nikdy nepresiahnu obrazovku (obsah sa posúva a záhlavie s tlačidlom zatvorenia zostáva dostupné) a Esc zatvorí otvorené okno aj z textového poľa.

**Každý model na vašom disku a vaša história:** **Modely** uvádzajú aj modely, ktoré colibri nestiahol (priečinok s `config.json` a váhami, napríklad Gemma, sa zobrazí ako „Lokálna kópia“; aplikácia ich nikdy nemaže). **Načítať modely z priečinka** si pamätá priečinky, ktoré pridáte (cestou alebo pretiahnutím), uvádza v nich súbory .gguf a **Konvertovať a použiť** jeden z nich skonvertuje a spustí. Na bočnom paneli **História: export / import** uloží všetky konverzácie ako jeden súbor JSON v otvorenom formáte ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), číta ho aj CartaColibri) alebo ako jeden súbor Markdown na chat a importuje ich späť (novšia kópia nahradí staršiu, nikdy naopak). Otestované iba so simulovanými súbormi, nie so skutočným modelom.

**corbul v aplikácii (alpha.20):** v **Modeloch** má každá položka „Odporúčané pre engine corbul“ tlačidlo na stiahnutie (vyžaduje Python 3.10 alebo novší): stiahne súbory uvedené pre model z jeho repozitára Hugging Face do priečinka modelov nastaveného v Nastaveniach (`<models folder>/<owner>__<name>`), skontroluje voľné miesto, zobrazí priebeh, dá sa zrušiť, obnoví napoly zapísaný súbor a skontroluje veľkosti voči zoznamu v repozitári. **Prepínač enginu** (Modely a Nastavenia) určuje, či `.gguf` beží na corbul (predvolene, ak je nainštalovaný), alebo na colibri (najprv konvertuje). **Vybrať priečinok…** otvorí vlastný systémový dialóg výberu priečinka a **Načítať modely z priečinka** prehľadá archívny priečinok (a priečinky v ňom) a uvedie modely, ktoré sú v ňom. corbul teraz odpovedá na adrese z Nastavení (`server_url`, predvolene `http://127.0.0.1:8000`), takže ho môžu vidieť CartaColibri a iné programy; ak je tento port obsadený, corbul použije iný a aplikácia to oznámi. Súbory HQQ `view_as_float` sa teraz otvárajú. Stále neoverené: skutočná pracovná plocha (dialóg výberu priečinka), stiahnutie priamo z Hugging Face a rýchlosť na grafickej karte.

## Ako to funguje

Aplikácia neobsahuje colibri. Spúšťa príkazy JSON programu colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) a komunikuje s jeho bránou kompatibilnou s OpenAI na `127.0.0.1`. Nikdy neinštaluje systémové balíky: ak niečo chýba, zobrazí vám príkaz na skopírovanie. Vaše údaje (nastavenia, konverzácie) zostávajú lokálne v používateľskom priečinku údajov; `COLIBRI_COMPANION_HOME` ho môže zmeniť.

## corbul: engine clean-room (alpha)

Okrem desktopovej aplikácie repozitár obsahuje inferenčný engine napísaný od základov v Ruste a `corbul`, jeho príkazový riadok a lokálny server (v štýloch OpenAI, Ollama a Anthropic, s webovým rozhraním na `/`). V aplikácii colibri nenahrádza.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Úprimný stav:** otestované iba na drobných syntetických modeloch a na referenčných súboroch tokenizéra (12 rodín modelov, 46 zo 46 prípadov zhodných s referenčnými údajmi llama.cpp). Žiadny skutočný stiahnutý model, žiadny GPU ani žiadny počítač s Windows, macOS alebo ARM ho ešte nespustil; rýchlosti sú odhady. Husté modely a modely so zmesou expertov sa načítavajú; Mamba, RWKV a Jamba/Bamba bežia ako obyčajné pokračovanie; pozornosť v štýle DeepSeek, obrázky, zvuk a GPU nie sú v `corbul` dostupné; embeddingy fungujú a reranking funguje s BERT cross-encoderom cez `--encoder`. i-kvantizácie okrem IQ4_NL a IQ4_XS a enkodéry v štýle RoBERTa nie sú podporované.

Dokumentácia (zatiaľ po anglicky, preklady sa pripravujú): [čo to je a čo nerobí](docs/engine/ENGINE.md) · [rýchly štart a každý prepínač](docs/engine/QUICKSTART.md) · [funkcie, ktoré sú iné](docs/engine/INNOVATIONS.md) · [postup clean-room](docs/engine/CLEANROOM.md) · [bezpečnostné zmeny](docs/engine/CHANGES-SECURITY.md).

## Licencie

- Tento projekt: Apache-2.0 (`LICENSE`, `NOTICE`), rovnako ako colibri.
- Závislosti: iba povoľujúce licencie, skontrolované pomocou `cargo deny check licenses` (`deny.toml`); úplný zoznam v `THIRD_PARTY_LICENSES.md`. Písma: Inter, JetBrains Mono a Atkinson Hyperlegible (SIL OFL 1.1, v `licenses/`).
- Modely majú vlastné licencie; aplikácia ich zobrazuje a pred stiahnutím žiada o potvrdenie.

## Platformy

Linux (x86-64, ARM64; Wayland a X11), Windows 10/11 a macOS (Intel a Apple Silicon) — jedna kódová základňa, vykresľovanie OpenGL (funguje na starých grafických kartách a vo virtuálnych strojoch). `.github/workflows/build.yml` zostavuje a testuje každý variant a vytvára archívy pripravené na distribúciu. V Linuxe `packaging/linux/install.sh` pridá aplikáciu do ponuky. Škálovanie HiDPI, skratky Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, a Esc a podpora čítačiek obrazovky (AccessKit). Automatizované zostavenia a testy pokrývajú všetky tri systémy; manuálne testovanie na skutočných počítačoch s Windows a macOS je stále obmedzené a štítky pre čítačky obrazovky (AccessKit) neboli vyskúšané so skutočnými čítačkami obrazovky.

Starší Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): extra zostavenia `linux-x86_64-glibc2.17` a `linux-aarch64-glibc2.17` sú prepojené s glibc 2.17; CI kontroluje základnú úroveň symbolov a načíta program v Ubuntu 16.04. Knižnice pre okná a grafiku stále pochádzajú z vášho systému.

## Jazyky

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — vyberajú sa v Nastaveniach, pomocou `--lang en|ro|fr|it|es|pt|de|hu` alebo podľa jazyka systému pri prvom spustení. Preklady sú v `crates/app/src/i18n.rs` (kľúčom je anglický text); test kontroluje, že každý text rozhrania má všetky preklady. Boli vytvorené s pomocou AI a nekontrolovali ich rodení hovoriaci.

## Vývoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
