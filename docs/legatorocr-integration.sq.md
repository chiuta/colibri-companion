# Integrimi i LegatorOCR

Gjendja: biblioteka te `crates/core/src/legatorocr.rs`, e lidhur me dritaren Dokumentet nga `crates/app/src/ocr_ui.rs` (seksioni "Skedarë të skanuar (LegatorOCR)"). Testuar kundrejt një binari real `legatorocr 0.2.0-pre.65` në një faqe të gjeneruar me tekst sintetik të pastër; kurrë në një skanim real libri.

## Çfarë bën

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) i kthen skanimet në PDF ose tekst të kërkueshëm. Colibri Companion (Apache-2.0) nuk e lidh dhe nuk e kopjon kurrë kodin e tij; thjesht e ekzekuton programin si komandë të jashtme, gjë që e lejojnë të dyja licencat.

1. `locate` / `locate_in`: kërkojnë një ekzekutues `legatorocr` (një dosje e dhënë nga përdoruesi, dosja e aplikacionit, pastaj `PATH`). Vetëm sistemi i skedarëve, pa rrjet.
2. `version`: ekzekuton `legatorocr --version`; përgjigjja duhet të fillojë me `legatorocr`, kështu që një skedar i palidhur me të njëjtin emër nuk merret për të.
3. `collect_inputs`: një imazh ose PDF, ose imazhet dhe PDF-të drejtpërdrejt brenda një dosjeje, sipas rendit të emrave (më së shumti 2000).
4. `read_scan`: ekzekuton `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` për rumanishten) përmes `proc::run_capture` me kufi kohe, pastaj e lexon tekstin prapa (më së shumti 32 MB).
5. `ingest_scan`: e shton atë tekst në një koleksion dokumentesh (`rag::Library::add_document`) me emrin `<file or folder> (OCR)`. Modeli lokal pastaj përgjigjet nga skanimi, dhe pasazhet citohen me atë emër si çdo dokument tjetër.

Siguria: argumentet kalohen një nga një (pa shell); hyrjet bëhen absolute që një skedar me emër `-x.png` të mos lexohet si opsion; kodi i gjuhës kontrollohet (`clean_lang`); dalja kufizohet; një ekzekutim që nuk mbaron vritet; dështimet kthehen me rreshtat e fundit të daljes së gabimeve të programit; asgjë nuk nis nëse nuk thirret.

## Kufizime të ndershme

- Teksti është OCR. Nuk është një transkriptim i verifikuar, dhe cilësia e OCR-it (dhe cilat gjuhë funksionojnë) varet nga LegatorOCR dhe paketat e gjuhëve Tesseract të instaluara: `legatorocr --doctor` i liston (në makinën e testit mungonin modelet e rumanishtes dhe hungarishtes).
- Numrat e faqeve humbasin: i gjithë skanimi është një dokument, kështu që një citim emërton skanimin, jo faqen.
- Kërkimi në bibliotekë bazohet në fjalë kyçe (BM25), si për çdo dokument.
- Dritarja e shfaq seksionin vetëm kur programi gjendet (kërkohet një herë, në sfond, kur hapet dritarja; asgjë nuk shkarkohet apo nisur vetë). Pa të shfaqet vetëm një sugjerim me `github.com/chiuta/LegatorOCR` dhe një buton "Kërko sërish".
- Ekzekutimi është një fije në sfond me buton Ndalo; LegatorOCR nuk jep shifër ecurie, kështu që dritarja shfaq sekondat e kaluara, jo përqindje. Mbyllja e gjithë aplikacionit gjatë një ekzekutimi nuk trajtohet posaçërisht.
- Lista e gjuhëve është 8 gjuhët e aplikacionit të hartuara te kodet Tesseract; nëse njëra funksionon varet nga të dhënat e instaluara për LegatorOCR (`legatorocr --doctor`). Aplikacioni nuk e kontrollon paraprakisht: një gjuhë që mungon kthehet si mesazhi i vetë programit të gabimit.
- Imazhet e faqeve të hedhura aty (jo PDF-të) shkojnë te fusha e skanimit kur programi gjendet.

## Provojeni

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
