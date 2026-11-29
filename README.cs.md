# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · **Čeština** · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Web: https://colibri-companion.chiuta.ro** — stažení, videonávody, nápověda.

Přátelská desktopová aplikace pro [colibri](https://github.com/JustVugg/colibri): vyberte model, který se hodí pro váš počítač, stáhněte jej jedním kliknutím a pak si povídejte — model běží na vašem počítači; bez účtu, bez cloudové služby.

## Spuštění

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Čtyři kroky

(1) najde Python a colibri (a nabídne stažení colibri, pokud chybí), (2) nechá vás vybrat model (ty, které se nevejdou do vaší paměti RAM, jsou skryty; doporučený je označen), (3) stáhne a nainstaluje s ukazatelem průběhu, pozastavením a pokračováním, (4) spustí server a otevře chat.

Chat: průběžně se zobrazující odpovědi (streaming), okamžité zastavení (Stop), Markdown, sbalitelné uvažování, uložené konverzace, styl (Přesný / Vyvážený / Kreativní), kopírování a opětovné generování; hledání v konverzacích (Ctrl/⌘+K), přejmenování (pravé tlačítko), úprava poslední zprávy, přetažení textových souborů do zprávy a uložení konverzace jako souboru .md. Motivy: světlý, tmavý, vysoký kontrast.

**Dokumenty a nástroje:** přidejte soubory (**More → Documents**) a ptejte se na jejich obsah: aplikace je prohledává na vašem počítači (hledání podle klíčových slov, bez cloudu) a pod každou odpovědí zobrazí použité pasáže. **More → MCP tools** připojí servery MCP, které sami přidáte a spustíte; model může požádat o použití nástroje a každé volání vyžaduje vaše schválení (raná funkce, závisí na tom, zda model dodrží formát).

Modely: držte jich na počítači několik, přepínejte mezi nimi nebo další přidávejte z jednoho okna (**Models**); nejschopnější model, který váš počítač zvládne, je navržen jako první (počítače s malou pamětí RAM streamují experty (experts) z SSD). Rychlost: CUDA pro NVIDIA, Vulkan pro ostatní grafické čipy, jinak procesor, vybráno automaticky. **Resources** živě ukazuje využití procesoru, paměti, grafické karty a disku a také důkaz, že nic neopouští váš počítač (každé otevřené spojení aplikace a enginu spolu s příkazem, kterým si to můžete ověřit sami). Pokud colibri chybí, stáhne se za vás (git není potřeba) a kontrola jednou denně (lze vypnout) vám řekne, kdy má colibri nebo tato aplikace novou verzi.

**Váš počítač, analyzovaný:** v **Resources** aplikace sama najde vaše grafické karty a prostými slovy řekne, zda se model vejde do paměti a proč může být pomalý (swap, jiné programy, nevyužitá karta). Pouze radí; sama žádné nastavení nemění.

**Novější nástroje (všechny otestované bez skutečného modelu, co je a co není ověřeno, najdete na webu):** rozmezí rychlosti pod každým modelem před stažením (z vaší paměti, disku a katalogu; nikdy to není měření) a záznam ROUTE_TRACE s rozborem toho, co by ušetřilo čtení z disku; automatické ladění připnuté paměti a vláken (**Resources**); **Lehké modely pro vaši paměť** v okně Models (11 malých modelů, filtr pro zdokumentované volání nástrojů, kopírování příkazu `ollama run`); **Check citations** a **Scanned files (LegatorOCR)** v okně Documents (druhé vyžaduje samostatný program LegatorOCR, licence MIT; text z OCR není ověřený přepis); a panel **Usage** vedle každé odpovědi (čas, první token, vstupní a výstupní tokeny, aktuální rychlost, průměrná a nejvyšší, využitý kontext, procesor, paměť, swap a grafická karta tohoto počítače; hodnoty s ≈ jsou odhady). Sekce **Bibliography** okna Documents převádí BibTeX, RIS a CSL JSON a kopíruje seznam literatury (APA, Harvard, IEEE); testováno jen na vygenerovaných záznamech. Totéž okno nyní obsahuje **Research tools**: hledání s čísly stran, kontrolu citací se skutečnými stranami, potvrzení o původu a jejich kontrolu, prohlášení o použití AI v 8 jazycích a měření hledání; Bibliography také ukládá soubory, slučuje duplicity, kontroluje DOI/ISBN/ISSN/ORCID a zapisuje citace v textu. Hledání podle významu funguje v okně také, pokud sami spustíte server vektorových reprezentací (embeddings) (například `corbul serve --encoder`); je testováno jen se zástupným serverem a citační styly nyní zahrnují Chicago a Vancouver. Vše je testováno na malých vygenerovaných souborech, ne na skutečných disertacích. Více v `docs/`, každý soubor ve všech osmi jazycích (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Novinka v alpha.7: sekce **Citations** v okně Documents dá každému dokumentu citaci (`[@name]`), kterou Check citations rozpozná, a zkopíruje celý seznam jako BibTeX, RIS, CSL JSON, APA, Harvard nebo IEEE; okna už nikdy nepřerostou obrazovku (obsah se posouvá a záhlaví s tlačítkem zavřít zůstává dosažitelné) a Esc zavře otevřené okno i z textového pole.

**Každý model na vašem disku a vaše historie:** **Models** uvádí i modely, které colibri nestáhl (složka s `config.json` a váhami, například Gemma, se zobrazí jako „Local copy“; aplikace je nikdy nemaže). **Load models from a folder** si pamatuje složky, které přidáte (cestou nebo přetažením), vypíše v nich soubory .gguf a **Convert and use** jeden z nich převede a spustí. V postranním panelu **History: export / import** uloží všechny konverzace jako jeden soubor JSON v otevřeném formátu ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), čte jej i CartaColibri) nebo jako jeden soubor Markdown na chat a naimportuje je zpět (novější kopie nahradí starší, nikdy naopak). Testováno jen se simulovanými soubory, ne se skutečným modelem.

**corbul v aplikaci (alpha.20):** v **Models** má každá položka „Recommended for the corbul engine“ tlačítko pro stažení (vyžaduje Python 3.10 nebo novější): stáhne soubory uvedené pro model z jeho repozitáře na Hugging Face do složky modelů nastavené v Settings (`<models folder>/<owner>__<name>`), zkontroluje volné místo, ukazuje průběh, lze jej zrušit, naváže na napůl zapsaný soubor a porovná velikosti se seznamem repozitáře. **Přepínač enginu** (Models a Settings) určuje, zda se `.gguf` spustí v corbulu (výchozí, je-li nainstalován), nebo v colibri (nejprve převede). **Choose folder…** otevře vlastní systémový dialog pro výběr složky a **Load models from a folder** prohledá archivní složku (i složky v ní) a vypíše modely v ní. corbul nyní odpovídá na adrese z Settings (`server_url`, výchozí `http://127.0.0.1:8000`), takže jej vidí CartaColibri i jiné programy; pokud je port obsazen, corbul použije jiný a aplikace to oznámí. Soubory HQQ `view_as_float` se nyní otevřou. Stále neověřeno: skutečná pracovní plocha (dialog složky), stažení ze samotného Hugging Face a rychlost na grafické kartě.

## Jak to funguje

Aplikace neobsahuje colibri. Spouští JSON příkazy colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) a komunikuje s jeho bránou (gateway) kompatibilní s OpenAI na `127.0.0.1`. Nikdy neinstaluje systémové balíčky: pokud něco chybí, ukáže vám příkaz ke zkopírování. Vaše data (nastavení, konverzace) zůstávají lokálně ve složce uživatelských dat; `COLIBRI_COMPANION_HOME` ji může změnit.

## corbul: engine vytvořený metodou clean-room (alfa)

Kromě desktopové aplikace repozitář obsahuje inferenční engine napsaný od nuly v Rustu a `corbul`, jeho příkazový řádek a lokální server (ve stylu OpenAI, Ollama a Anthropic, s webovým rozhraním na `/`). V aplikaci colibri nenahrazuje.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Upřímný stav:** testováno jen na drobných syntetických modelech a na referenčních souborech tokenizéru (12 rodin modelů, 46 ze 46 případů shodných s referenčními daty llama.cpp). Zatím ho nespustil žádný skutečný stažený model, žádné GPU ani žádný počítač s Windows, macOS nebo ARM; rychlosti jsou odhady. Načítají se husté (dense) modely i modely směsi expertů (mixture-of-experts); Mamba, RWKV a Jamba/Bamba běží jako prosté pokračování; pozornost ve stylu DeepSeek, obrázky, zvuk a GPU nejsou v `corbul` k dispozici; vektorové reprezentace (embeddings) fungují a přeřazování (reranking) funguje s křížovým kodérem BERT přes `--encoder`. i-kvanty jiné než IQ4_NL a IQ4_XS a kodéry ve stylu RoBERTa nejsou podporovány.

Dokumentace (zatím anglicky, překlady se připravují): [co to je a co to nedělá](docs/engine/ENGINE.md) · [rychlý start a každý přepínač](docs/engine/QUICKSTART.md) · [funkce, které jsou jiné](docs/engine/INNOVATIONS.md) · [postup clean-room](docs/engine/CLEANROOM.md) · [bezpečnostní změny](docs/engine/CHANGES-SECURITY.md).

## Licence

- Tento projekt: Apache-2.0 (`LICENSE`, `NOTICE`), stejně jako colibri.
- Závislosti: pouze permisivní licence, ověřené příkazem `cargo deny check licenses` (`deny.toml`); úplný seznam v `THIRD_PARTY_LICENSES.md`. Písma: Inter, JetBrains Mono a Atkinson Hyperlegible (SIL OFL 1.1, v `licenses/`).
- Modely mají vlastní licence; aplikace je zobrazí a před stažením požádá o potvrzení.

## Platformy

Linux (x86-64, ARM64; Wayland a X11), Windows 10/11 a macOS (Intel a Apple Silicon) — jedna kódová základna, vykreslování OpenGL (funguje na starých grafických kartách i ve virtuálních strojích). `.github/workflows/build.yml` sestaví a otestuje každou variantu a vytvoří archivy připravené k distribuci. V Linuxu `packaging/linux/install.sh` přidá aplikaci do nabídky. Škálování HiDPI, zkratky Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, a Esc a podpora čteček obrazovky (AccessKit). Automatizovaná sestavení a testy pokrývají všechny tři systémy; ruční testování na skutečných počítačích s Windows a macOS je stále omezené a popisky pro čtečky obrazovky (AccessKit) nebyly vyzkoušeny se skutečnými čtečkami obrazovky.

Starší Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): doplňková sestavení `linux-x86_64-glibc2.17` a `linux-aarch64-glibc2.17` jsou slinkována proti glibc 2.17; CI kontroluje základní úroveň symbolů a načítá program v Ubuntu 16.04. Knihovny pro okna a grafiku stále pocházejí z vašeho systému.

## Jazyky

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — vybírají se v Settings, pomocí `--lang en|ro|fr|it|es|pt|de|hu`, nebo podle jazyka systému při prvním spuštění. Překlady jsou v `crates/app/src/i18n.rs` (klíčem je anglický text); test kontroluje, že každý text rozhraní má všechny překlady. Vznikly s pomocí AI a nebyly zkontrolovány rodilými mluvčími.

## Vývoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
