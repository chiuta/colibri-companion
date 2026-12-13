# Integrácia LegatorOCR

Stav: knižnica v `crates/core/src/legatorocr.rs`, zapojená do okna Dokumenty cez
`crates/app/src/ocr_ui.rs` (časť „Naskenované súbory (LegatorOCR)“). Otestované so skutočným binárnym súborom `legatorocr 0.2.0-pre.65` na jednej vygenerovanej stránke
čistého syntetického textu; nikdy na skutočnom skene knihy.

## Čo robí

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) mení skeny na PDF alebo text s možnosťou vyhľadávania.
Colibri Companion (Apache-2.0) nikdy neprepája ani nekopíruje jeho kód; spúšťa program
len ako externý príkaz, čo obe licencie dovoľujú.

1. `locate` / `locate_in`: hľadajú spustiteľný súbor `legatorocr` (priečinok zadaný používateľom, priečinok
   aplikácie, potom `PATH`). Iba súborový systém, žiadna sieť.
2. `version`: spustí `legatorocr --version`; odpoveď musí začínať `legatorocr`, aby sa
   nepríbuzný súbor s rovnakým názvom nepovažoval za LegatorOCR.
3. `collect_inputs`: jeden obrázok alebo PDF, alebo obrázky a PDF priamo v priečinku, v poradí
   podľa názvu (najviac 2000).
4. `read_scan`: spustí `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` pre rumunčinu) cez `proc::run_capture` s časovým
   limitom a potom text načíta späť (najviac 32 MB).
5. `ingest_scan`: pridá tento text do zbierky dokumentov (`rag::Library::add_document`) pod
   názvom `<file or folder> (OCR)`. Lokálny model potom odpovedá zo skenu a pasáže sa
   citujú podľa tohto názvu ako každý iný dokument.

Bezpečnosť: argumenty sa odovzdávajú jeden po druhom (bez shellu); vstupy sa robia absolútnymi, aby sa súbor
nazvaný `-x.png` nemohol čítať ako voľba; kód jazyka sa kontroluje (`clean_lang`); výstup je
obmedzený; beh, ktorý sa neskončí, sa ukončí násilne; zlyhania sa vracajú spolu s poslednými riadkami
chybového výstupu programu; nič sa nespustí, pokiaľ sa to nezavolá.

## Úprimné obmedzenia

- Text je OCR. Nie je to overený prepis a kvalita OCR (a ktoré jazyky fungujú)
  závisí od LegatorOCR a nainštalovaných jazykových balíkov Tesseract: `legatorocr --doctor` ich vypíše
  (na testovacom stroji chýbali modely pre rumunčinu a maďarčinu).
- Čísla strán sa strácajú: celý sken je jeden dokument, takže citácia uvádza sken, nie stranu.
- Vyhľadávanie v knižnici je založené na kľúčových slovách (BM25), ako pri každom dokumente.
- Okno zobrazí časť len vtedy, keď sa program nájde (hľadá sa raz, na
  pozadí, pri otvorení okna; nič sa nesťahuje ani nespúšťa samo). Bez neho sa objaví len
  nápoveda s `github.com/chiuta/LegatorOCR` a tlačidlo „Hľadať znova“.
- Beh je vlákno na pozadí s tlačidlom Zastaviť; LegatorOCR neposkytuje údaj o priebehu, takže
  okno ukazuje uplynuté sekundy, nie percentá. Zatvorenie celej aplikácie počas behu
  sa osobitne neošetruje.
- Zoznam jazykov je 8 jazykov aplikácie namapovaných na kódy Tesseract; či jeden z nich funguje, závisí
  od dát nainštalovaných pre LegatorOCR (`legatorocr --doctor`). Aplikácia to vopred
  nekontroluje: chýbajúci jazyk sa vráti ako vlastná chybová správa programu.
- Pretiahnuté obrázky stránok (nie PDF) idú do poľa skenu, keď sa program nájde.

## Vyskúšajte

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
