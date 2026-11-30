# Integrácia LegatorOCR

Stav: knižnica v `crates/core/src/legatorocr.rs`, zapojená do okna Documents cez
`crates/app/src/ocr_ui.rs` (sekcia „Scanned files (LegatorOCR)“). Testované proti skutočnému binárnemu súboru `legatorocr 0.2.0-pre.65` na jednej vygenerovanej strane
čistého syntetického textu; nikdy na skutočnom skene knihy.

## Čo robí

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) mení skeny na PDF alebo text s možnosťou vyhľadávania.
Colibri Companion (Apache-2.0) nikdy nelinkuje ani nekopíruje jeho kód; iba spúšťa program ako
externý príkaz, čo povoľujú obe licencie.

1. `locate` / `locate_in`: hľadajú spustiteľný súbor `legatorocr` (priečinok zadaný používateľom,
   potom priečinok aplikácie, potom `PATH`). Iba súborový systém, bez siete.
2. `version`: spustí `legatorocr --version`; odpoveď musí začínať `legatorocr`, aby sa
   nepríbuzný súbor rovnakého mena nezamenil za neho.
3. `collect_inputs`: jeden obrázok alebo PDF, alebo obrázky a PDF priamo v priečinku, v poradí
   podľa názvu (najviac 2000).
4. `read_scan`: spustí `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (pre rumunčinu navyše `--clean-text`) cez `proc::run_capture` s časovým
   limitom a potom text načíta späť (najviac 32 MB).
5. `ingest_scan`: pridá tento text do zbierky dokumentov (`rag::Library::add_document`) pod
   názvom `<file or folder> (OCR)`. Lokálny model potom odpovedá zo skenu a pasáže sa
   citujú pod týmto názvom ako akýkoľvek iný dokument.

Bezpečnosť: argumenty sa odovzdávajú jeden po druhom (žiadny shell); vstupy sa menia na absolútne cesty, aby sa súbor s názvom
`-x.png` nedal prečítať ako voľba; kód jazyka sa kontroluje (`clean_lang`); výstup je
obmedzený; beh, ktorý neskončí, sa ukončí; zlyhania sa vracajú s poslednými riadkami
chybového výstupu programu; nič sa nespustí, pokiaľ sa to nevolá.

## Úprimné obmedzenia

- Text je OCR. Nie je to overený prepis a kvalita OCR (a ktoré jazyky fungujú)
  závisí od LegatorOCR a nainštalovaných jazykových balíkov Tesseract: `legatorocr --doctor` ich vypíše
  (na testovacom stroji chýbali modely pre rumunčinu a maďarčinu).
- Čísla strán sa strácajú: celý sken je jeden dokument, takže citácia uvádza sken, nie stranu.
- Vyhľadávanie v knižnici je založené na kľúčových slovách (BM25), ako pri každom dokumente.
- Okno zobrazí sekciu iba vtedy, keď sa program nájde (hľadá sa raz, na
  pozadí, keď sa okno otvorí; nič sa samo nesťahuje ani nespúšťa). Bez neho sa objaví iba
  tip s `github.com/chiuta/LegatorOCR` a tlačidlo „Look again“.
- Beh je vlákno na pozadí s tlačidlom Stop; LegatorOCR neposkytuje údaj o priebehu, takže
  okno ukazuje uplynuté sekundy, nie percentá. Zatvorenie celej aplikácie počas behu
  sa osobitne neošetruje.
- Zoznam jazykov je 8 jazykov aplikácie namapovaných na kódy Tesseract; či jeden funguje, závisí
  od dát nainštalovaných pre LegatorOCR (`legatorocr --doctor`). Aplikácia to vopred
  nekontroluje: chýbajúci jazyk sa vráti ako vlastná chybová správa programu.
- Presunuté obrázky strán (nie PDF) idú do poľa skenu, keď sa program nájde.

## Vyskúšajte

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
