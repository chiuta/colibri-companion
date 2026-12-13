# Integrace LegatorOCR

Stav: knihovna v `crates/core/src/legatorocr.rs`, zapojená do okna Dokumenty
v `crates/app/src/ocr_ui.rs` (sekce „Skenované soubory (LegatorOCR)“). Vyzkoušeno se skutečným binárním souborem `legatorocr 0.2.0-pre.65` na jedné vygenerované stránce
čistého syntetického textu; nikdy na skutečném skenu knihy.

## Co dělá

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) mění skeny na prohledávatelné PDF nebo text.
Colibri Companion (Apache-2.0) jeho kód nikdy nelinkuje ani nekopíruje; pouze spouští program jako
externí příkaz, což obě licence dovolují.

1. `locate` / `locate_in`: hledá spustitelný soubor `legatorocr` (složka zadaná uživatelem, pak
   složka aplikace, pak `PATH`). Pouze souborový systém, žádná síť.
2. `version`: spustí `legatorocr --version`; odpověď musí začínat `legatorocr`, aby
   nesouvisející soubor stejného jména nebyl za něj považován.
3. `collect_inputs`: jeden obrázek nebo PDF, nebo obrázky a PDF přímo ve složce, v pořadí
   podle názvu (nejvýše 2000).
4. `read_scan`: spustí `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` pro rumunštinu) přes `proc::run_capture` s časovým
   limitem, pak text načte zpět (nejvýše 32 MB).
5. `ingest_scan`: přidá tento text do sbírky dokumentů (`rag::Library::add_document`) pod
   názvem `<file or folder> (OCR)`. Lokální model pak odpovídá podle skenu a pasáže se
   citují tímto názvem jako jakýkoli jiný dokument.

Bezpečnost: argumenty se předávají po jednom (bez shellu); vstupy se převádějí na absolutní cesty, aby se soubor
nazvaný `-x.png` nemohl číst jako přepínač; kód jazyka se kontroluje (`clean_lang`); výstup je
omezen; běh, který neskončí, se ukončí násilně; selhání se vracejí s posledními řádky
chybového výstupu programu; nic se nespustí, dokud se to nezavolá.

## Upřímná omezení

- Text je OCR. Není to ověřený přepis a kvalita OCR (a které jazyky fungují)
  závisí na LegatorOCR a nainstalovaných jazykových balíčcích Tesseract: `legatorocr --doctor` je vypíše
  (na testovacím stroji chyběly modely pro rumunštinu a maďarštinu).
- Čísla stránek se ztrácejí: celý sken je jeden dokument, takže citace uvádí sken, ne stránku.
- Hledání v knihovně je založeno na klíčových slovech (BM25), jako u každého dokumentu.
- Okno zobrazí sekci jen tehdy, když je program nalezen (hledá se jednou, na
  pozadí, při otevření okna; nic se samo nestahuje ani nespouští). Bez něj se objeví jen
  nápověda s `github.com/chiuta/LegatorOCR` a tlačítko „Hledat znovu“.
- Běh je vlákno na pozadí s tlačítkem Stop; LegatorOCR neposkytuje údaj o průběhu, takže
  okno ukazuje uplynulé sekundy, ne procenta. Zavření celé aplikace během běhu se
  nijak zvlášť neošetřuje.
- Seznam jazyků je 8 jazyků aplikace převedených na kódy Tesseract; zda některý funguje, závisí
  na datech nainstalovaných pro LegatorOCR (`legatorocr --doctor`). Aplikace to předem
  nekontroluje: chybějící jazyk se vrátí jako vlastní chybová zpráva programu.
- Přetažené obrázky stránek (ne PDF) jdou do pole skenu, když je program nalezen.

## Vyzkoušejte

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
