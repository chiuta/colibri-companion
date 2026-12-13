# Integrimi me LegatorOCR

Statusi: biblioteka në `crates/core/src/legatorocr.rs`, e lidhur me dritaren Documents nga `crates/app/src/ocr_ui.rs` (seksioni „Scanned files (LegatorOCR)“). Provuar me një binar real `legatorocr 0.2.0-pre.65` në një faqe të gjeneruar me tekst sintetik të pastër; kurrë me një skanim real libri.

## Çfarë bën

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) i kthen skanimet në PDF ose tekst të kërkueshëm. Colibri Companion (Apache-2.0) nuk e lidh kurrë dhe nuk e kopjon kodin e tij; vetëm e ekzekuton programin si komandë të jashtme, gjë që e lejojnë të dyja licencat.

1. `locate` / `locate_in`: kërkon një ekzekutues `legatorocr` (një dosje e dhënë nga përdoruesi, dosja e aplikacionit, pastaj `PATH`). Vetëm sistemi i skedarëve, pa rrjet.
2. `version`: ekzekuton `legatorocr --version`; përgjigjja duhet të fillojë me `legatorocr`, ndaj një skedar i palidhur me të njëjtin emër nuk merret për të.
3. `collect_inputs`: një imazh ose PDF, ose imazhet dhe PDF-të drejtpërdrejt brenda një dosjeje, sipas renditjes së emrit (maksimumi 2000).
4. `read_scan`: ekzekuton `legatorocr <pages> --ocr --lang <code> --txt <file> --format none --out-dir <dir>` (plus `--clean-text` për rumanishten) nëpërmjet `proc::run_capture` me një kufi kohe, pastaj e lexon tekstin prapa (maksimumi 32 MB).
5. `ingest_scan`: e shton atë tekst te një koleksion dokumentesh (`rag::Library::add_document`) me emrin `<file or folder> (OCR)`. Modeli lokal atëherë përgjigjet nga skanimi, dhe pasazhet citohen me atë emër si çdo dokument tjetër.

Siguria: argumentet kalohen një nga një (pa shell); hyrjet bëhen absolute që një skedar me emrin `-x.png` të mos lexohet si opsion; kodi i gjuhës kontrollohet (`clean_lang`); dalja kufizohet; një ekzekutim që nuk mbaron vritet; dështimet kthehen me rreshtat e fundit të daljes së gabimit të programit; asgjë nuk nis nëse nuk thirret.

## Kufizime të ndershme

- Teksti është OCR. Nuk është një transkriptim i verifikuar, dhe cilësia e OCR-së (dhe cilat gjuhë funksionojnë) varet nga LegatorOCR dhe paketat gjuhësore të Tesseract të instaluara: `legatorocr --doctor` i liston (në makinën e provës mungonin modelet e rumanishtes dhe hungarishtes).
- Numrat e faqeve humbasin: gjithë skanimi është një dokument, ndaj një citim emërton skanimin, jo faqen.
- Kërkimi në bibliotekë bazohet në fjalë kyçe (BM25), si për çdo dokument.
- Dritarja e shfaq seksionin vetëm kur programi gjendet (kërkohet një herë, në sfond, kur hapet dritarja; asgjë nuk shkarkohet ose nis vetë). Pa të shfaqet vetëm një sugjerim me `github.com/chiuta/LegatorOCR` dhe një buton „Look again“.
- Ekzekutimi është një fije në sfond me një buton Stop; LegatorOCR nuk jep shifër progresi, ndaj dritarja tregon sekondat e kaluara, jo një përqindje. Mbyllja e gjithë aplikacionit gjatë një ekzekutimi nuk trajtohet posaçërisht.
- Lista e gjuhëve përbëhet nga 8 gjuhët e aplikacionit të përafruara me kodet e Tesseract; nëse njëra funksionon varet nga të dhënat e instaluara për LegatorOCR (`legatorocr --doctor`). Aplikacioni nuk e kontrollon këtë paraprakisht: një gjuhë që mungon kthehet si mesazhi i gabimit të vetë programit.
- Imazhet e faqeve të hedhura (jo PDF) shkojnë te fusha e skanimit kur programi gjendet.

## Provoje

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
