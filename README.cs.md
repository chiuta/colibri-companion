# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Čeština**

**Web: https://colibri-companion.chiuta.ro** — stažení, videonávody, nápověda. Navíc: srovnání s jinými aplikacemi lokální AI a režim snímků (tlačítko **Snímky**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Přívětivá desktopová aplikace pro [colibri](https://github.com/JustVugg/colibri): vyberte model, který se vejde do vašeho počítače, jedním kliknutím ho stáhněte a pak chatujte — model běží na vašem počítači; žádný účet, žádná cloudová služba.

## Spuštění

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Čtyři kroky

(1) najde Python a colibri (a nabídne stažení colibri, pokud chybí), (2) nechá vás vybrat model (ty, které se nevejdou do vaší RAM, jsou skryté; doporučený je označen), (3) stáhne a nainstaluje s ukazatelem průběhu, pozastavením a obnovením, (4) spustí server a otevře chat.

Chat: odpovědi průběžně po částech, okamžité zastavení, Markdown, sbalitelné úvahy modelu, uložené konverzace, styl (Přesný / Vyvážený / Kreativní), kopírování a opětovné vygenerování; hledání v konverzacích (Ctrl/⌘+K), jejich přejmenování (pravé tlačítko), úprava poslední zprávy, vložení textových souborů do zprávy přetažením a uložení konverzace jako souboru .md. Motivy: světlý, tmavý, vysoký kontrast.

**Dokumenty a nástroje:** přidejte soubory (**Více → Dokumenty**) a ptejte se na ně: aplikace je prohledává na vašem počítači (hledání podle klíčových slov, bez cloudu) a pod každou odpovědí ukáže pasáže, které použila. **Více → Nástroje MCP** připojuje servery MCP, které sami přidáte a spustíte; model může požádat o použití nástroje a každé volání vyžaduje váš souhlas (raná funkce, závisí na tom, zda model dodržuje formát).

Modely: mějte jich v počítači několik, přepínejte mezi nimi nebo další přidávejte z jednoho okna (**Modely**); jako první se navrhuje nejschopnější model, jaký váš počítač zvládne (počítače s malou RAM streamují experty z SSD). Rychlost: CUDA pro NVIDIA, Vulkan pro ostatní grafické čipy, jinak procesor, vybírá se automaticky. **Zdroje** ukazují využití procesoru, paměti, grafické karty a disku naživo, plus důkaz, že z vašeho počítače nic neodchází (každé otevřené spojení aplikace a enginu, s příkazem, kterým si to můžete ověřit sami). Pokud colibri chybí, stáhne se vám (git není potřeba). Nové verze colibri nebo této aplikace se hledají jen tehdy, když v Nastavení stisknete „Vyhledat novou verzi“ (spojí se to s api.github.com, který vidí vaši IP adresu); tam lze zapnout denní kontrolu, ve výchozím stavu je vypnutá.

**Váš počítač, rozebraný:** v **Zdrojích** aplikace sama najde vaše grafické karty a srozumitelně řekne, zda se model vejde do paměti a proč může být pomalý (swap, jiné programy, nevyužitá karta). Jen radí; žádné nastavení sama nezmění.

**Novější nástroje (všechny vyzkoušeny bez skutečného modelu, co je a co není ověřeno, viz web):** rozsah rychlosti pod každým modelem před jeho stažením (z vaší paměti, disku a katalogu; nikdy ne měření) a záznam ROUTE_TRACE s analýzou toho, co by ušetřilo čtení z disku; automatické ladění připnuté paměti a vláken (**Zdroje**); **Lehké modely pro vaši paměť** v okně Modely (11 malých modelů, filtr pro zdokumentované volání nástrojů, kopírování příkazu `ollama run`); **Zkontrolovat citace** a **Skenované soubory (LegatorOCR)** v okně Dokumenty (druhé vyžaduje samostatný program LegatorOCR, licence Apache-2.0; text z OCR není ověřený přepis); a panel **Využití** vedle každé odpovědi (čas, první token, tokeny na vstupu a výstupu, aktuální, průměrná a špičková rychlost, využitý kontext, procesor, paměť, swap a grafická karta tohoto počítače; hodnoty s ≈ jsou odhady). Sekce **Bibliografie** v okně Dokumenty převádí BibTeX, RIS a CSL JSON a kopíruje seznam literatury (APA, Harvard, IEEE); vyzkoušeno jen na vygenerovaných záznamech. Totéž okno má nyní **Výzkumné nástroje**: hledání s čísly stránek, kontrolu citací se skutečnými stránkami, potvrzení původu a jejich kontrolu, prohlášení o použití AI v 8 jazycích a míru kvality hledání; Bibliografie také ukládá soubory, slučuje duplicity, kontroluje DOI/ISBN/ISSN/ORCID a zapisuje citace v textu. Hledání podle významu funguje v okně také, pokud sami spustíte server pro embeddingy (například `corbul serve --encoder`); vyzkoušeno jen s náhradním serverem a styly citací nyní zahrnují Chicago a Vancouver. Všechno je vyzkoušeno na malých vygenerovaných souborech, ne na skutečných pracích. Více v `docs/`, každý soubor ve všech osmi jazycích (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Novinka v alpha.7: sekce **Citace** v okně Dokumenty přidělí každému dokumentu citaci (`[@name]`), kterou Zkontrolovat citace rozpozná, a zkopíruje celý seznam jako BibTeX, RIS, CSL JSON, APA, Harvard nebo IEEE; okna už nikdy nepřerostou obrazovku (obsah se posouvá a záhlaví s tlačítkem pro zavření zůstává dosažitelné) a Esc zavře otevřené okno, i když jste v textovém políčku.

**Každý model na vašem disku a vaše historie:** **Modely** vypisují i modely, které colibri nestáhl (složka s `config.json` a váhami, například Gemma, se zobrazí jako „Místní kopie“; aplikace je nikdy nemaže). **Načíst modely ze složky** si pamatuje složky, které přidáte (cestou nebo přetažením), vypíše v nich soubory .gguf a **Převést a použít** jeden převede a spustí. V postranním panelu **Historie: export / import** uloží všechny konverzace jako jeden soubor JSON v otevřeném formátu ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), čte ho i CartaColibri) nebo jako jeden soubor Markdown na chat a importuje je zpět (novější kopie nahradí starší, nikdy naopak). Vyzkoušeno jen se simulovanými soubory, ne se skutečným modelem.

**corbul v aplikaci (alpha.20):** v **Modelech** má každá položka „Doporučeno pro engine corbul“ tlačítko stažení (vyžaduje Python 3.10 nebo novější): stáhne soubory uvedené pro daný model z jeho repozitáře na Hugging Face do složky modelů nastavené v Nastavení (`<models folder>/<owner>__<name>`), zkontroluje volné místo, ukazuje průběh, lze ho zrušit, naváže na napůl zapsaný soubor a zkontroluje velikosti podle výpisu repozitáře. **Přepínač enginu** (Modely a Nastavení) určuje, zda `.gguf` poběží na corbul (výchozí, je-li nainstalován), nebo na colibri (nejdřív převede). **Vybrat složku…** otevře systémový dialog složky a **Načíst modely ze složky** prohledá archivní složku (a složky pod ní) a vypíše v ní modely. corbul nyní odpovídá na adrese z Nastavení (`server_url`, výchozí `http://127.0.0.1:8000`), takže ho vidí CartaColibri a další programy; pokud je tento port obsazen, corbul použije jiný a aplikace to oznámí. Soubory HQQ `view_as_float` se nyní otevřou. Stále neověřeno: skutečný desktop (dialog složky), stažení přímo z Hugging Face a rychlost na grafické kartě.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Jak to funguje

Aplikace colibri neobsahuje. Spouští příkazy colibri s výstupem JSON (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) a komunikuje s jeho bránou kompatibilní s OpenAI na `127.0.0.1`. Nikdy neinstaluje systémové balíčky: pokud něco chybí, ukáže vám příkaz ke zkopírování. Vaše data (nastavení, konverzace) zůstávají lokálně ve složce uživatelských dat; `COLIBRI_COMPANION_HOME` ji může změnit.

**Nové v alpha.28:** Ternární váhy (TQ2_0) — [docs/TERNARY.cs.md](docs/TERNARY.cs.md)

**Nové v alpha.27:** Gemma 4 nyní čte otázku po částech do 256 tokenů místo token po tokenu a uchovává na disku stav dlouhého textu, aby ho další otázka znovu nečetla. `corbul bench` změří rychlost čtení a psaní na vašem počítači. Zatím změřeno jen na jedné matici malého počítače, ne na skutečném modelu. Novinka v alpha.27: u dlouhé otázky aplikace na prvních kusech vyzkouší grafickou kartu i procesor, ponechá rychlejší a kartu vypne, pokud se její odpověď liší od odpovědi procesoru; `CORBUL_PREFILL_DEVICE=gpu` nebo `=cpu` vynutí jednu stranu. O kolik je to rychlejší na skutečném počítači, zatím nebylo změřeno.

![corbul bench](assets/bench.svg)

*Změřeno, ne odhadnuto: `corbul bench` na čtyřech skutečných modelech, na malém počítači se 2 jádry bez grafické karty (alpha.27). Jedno spuštění na model; není to srovnání s jinými programy. Podrobnosti: docs/BENCHMARKS.md.*

## corbul: engine napsaný od základů (alpha)

Kromě desktopové aplikace obsahuje repozitář inferenční engine napsaný od základů v Rustu a `corbul`, jeho příkazovou řádku a lokální server (styly OpenAI, Ollama a Anthropic, s webovým rozhraním na `/`). V aplikaci colibri nenahrazuje.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Upřímný stav:** vyzkoušeno jen na drobných syntetických modelech a na referenčních souborech tokenizeru (12 rodin modelů, 46 z 46 případů shodných s referenčními daty llama.cpp). Skutečné modely zatím běžely jen na počítači s Windows jednoho testera (Gemma 4 ze souborů GGUF, částečně na grafické kartě), pomalu a se zasekáváním, které stále sledujeme; počítač s macOS ani ARM na něm nebyl spuštěn; rychlosti jsou odhady. Načítají se husté modely i modely typu mixture-of-experts; Mamba, RWKV a Jamba/Bamba běží jako prosté pokračování textu; pozornost ve stylu DeepSeek, všechny i-kvantizace (IQ1–IQ4) a enkodéry RoBERTa/XLM-R jsou implementovány a `corbul serve` přijímá obrázky (`--mmproj`) a přepisuje zvuk WAV (`--whisper`), ale nic z toho zatím nebylo spuštěno na skutečném souboru; GPU je v `corbul` využita jen částečně. Embeddingy fungují a přeřazování funguje s křížovým enkodérem BERT nebo RoBERTa přes `--encoder`.

Dokumentace (zatím anglicky, překlady se připravují): [co to je a co to neumí](docs/engine/ENGINE.md) · [rychlý start a všechny přepínače](docs/engine/QUICKSTART.md) · [funkce, které jsou jiné](docs/engine/INNOVATIONS.md) · [postup clean-room](docs/engine/CLEANROOM.md) · [bezpečnostní změny](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Kvalita a bezpečnost

- **Hlášení zranitelností:** viz `SECURITY.md`.
- **Aktualizace závislostí:** Dependabot je zapnutý (`.github/dependabot.yml`).

Podrobnosti o posledních kontrolách (formátování, linting, testy, audit závislostí) jsou v hlavním README.
<!-- fff:quality:end -->

## Licence

- Tento projekt: Apache-2.0 (`LICENSE`, `NOTICE`), stejně jako colibri.
- Závislosti: pouze svolné licence, ověřeno příkazem `cargo deny check licenses` (`deny.toml`); úplný seznam v `THIRD_PARTY_LICENSES.md`. Písma: Inter, JetBrains Mono a Atkinson Hyperlegible (SIL OFL 1.1, v `licenses/`).
- Modely mají vlastní licence; aplikace je zobrazí a před stažením požádá o potvrzení.

## Platformy

Linux (x86-64, ARM64; Wayland a X11), Windows 10/11 a macOS (Intel i Apple Silicon) — jeden zdrojový kód, vykreslování přes OpenGL (funguje na starých grafických kartách i ve virtuálních strojích). `.github/workflows/build.yml` sestaví a otestuje každou variantu a vytvoří archivy připravené k distribuci. Na Linuxu přidá aplikaci do nabídky `packaging/linux/install.sh`. Škálování HiDPI, zkratky Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, a Esc a podpora čteček obrazovky (AccessKit). Automatizovaná sestavení a testy pokrývají všechny tři systémy; ruční testování na skutečných počítačích s Windows a macOS je stále omezené a popisky pro čtečky obrazovky (AccessKit) nebyly vyzkoušeny se skutečnými čtečkami obrazovky.

Starší Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): doplňková sestavení `linux-x86_64-glibc2.17` a `linux-aarch64-glibc2.17` jsou linkována proti glibc 2.17; CI kontroluje základní úroveň symbolů a načte program v Ubuntu 16.04. Knihovny pro okna a grafiku se stále berou z vašeho systému.

## Jazyky

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — vybírá se v Nastavení, pomocí `--lang en|ro|fr|it|es|pt|de|hu` nebo podle jazyka systému při prvním spuštění. Překlady jsou v `crates/app/src/i18n.rs` (klíčem je anglický text); test kontroluje, že každý text rozhraní má všechny překlady. Vznikly s pomocí AI a rodilí mluvčí je nekontrolovali.

## Vývoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
