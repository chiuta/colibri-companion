# LegatorOCR integracia

Status: biblioteka ande `crates/core/src/legatorocr.rs`, phandli ando prozoro Documents prin
`crates/app/src/ocr_ui.rs` (sekcia "Scanned files (LegatorOCR)"). Probime pe jekh ćaćo `legatorocr 0.2.0-pre.65` binary pe jekh generime phurd le
ćisto sintetiko lilvaresko; ni kana pe jekh ćaći scan katar jekh lil.

## So kerel

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) kerel katar scan-ura jekh PDF vaj lilvaro save šaj te rodelpe.
Colibri Companion (Apache-2.0) ni kana na phandel vaj na kopiinel lesko kodo; ćelel o program numa
sar avrijal komanda, so dujenge licenci mukhen.

1. `locate` / `locate_in`: rodel jekh `legatorocr` executable (jekh dosar dino katar o manuš, o dosar
   le aplikaciako, atunči `PATH`). Numa file system, bi network.
2. `version`: ćelel `legatorocr --version`; e rezposta si te lel angluno `legatorocr`, aleske jekh
   fișieri bi relacia le isto anavesa na lelpe pala les.
3. `collect_inputs`: jekh fotografia vaj PDF, vaj e fotografie thaj PDF-ura direkt andre ando dosar, ande anavesko
   rendo (maj but dži ke 2000).
4. `read_scan`: ćelel `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` pala Romanes) prin `proc::run_capture` le jekh vaxtosko
   limita, atunči genel pale o lilvaro (maj but dži ke 32 MB).
5. `ingest_scan`: čhivel kodo lilvaro ande jekh kolekcia dokumentongiri (`rag::Library::add_document`) tele e
   anav `<file or folder> (OCR)`. O lokalo model atunči del rezposta katar e scan, thaj e kotora si
   citime le kodole anavesa sar sako aver dokumento.

Siguranca: e argumenti si dine jekh pala jekh (bi shell); e inputi si kerde absolutne te jekh fișieri
anavesa `-x.png` te na šaj te genelpe sar opcia; e čhibako kodo si dikhlo (`clean_lang`); o output si
limitime; jekh ćelo save na agorilo si mudardo; e greši si bičhade le palutne rindurenca katar
e greši le programoskere; khanči na startinel te na akharelpe.

## Ćaće limiti

- O lilvaro si OCR. Na si jekh verifikuime transkripcia, thaj e kvalitate le OCR (thaj save čhiba kerenbuti)
  dependinel katar LegatorOCR thaj katar e Tesseract čhibakere pakete instalime: `legatorocr --doctor` ginavel
  len (pe e probakiri mašina e Romane thaj Ungrike modelura na sas).
- E numere le phurdengere našalonpe: sasti scan si jekh dokumento, aleske jekh citacia phenel e scan, na e phurd.
- O rodipe ande biblioteka si pala lava (BM25), sar pala sako dokumento.
- O prozoro sikavel e sekcia numa kana o program si arakhlo (rodino jekhvar, ando
  fono, kana putrelpe o prozoro; khanči na telejarelpe vaj na startinelpe korkoro). Bi les si numa
  jekh hint le `github.com/chiuta/LegatorOCR`-ske thaj jekh buton "Look again".
- O ćelo si jekh thread ando fono le jekh buton Stop; LegatorOCR na del progreso gindo, aleske
  o prozoro sikavel e sekunde so nakhle, na procento. Te phandes sasti e aplikacia ande ćelo,
  na si dikhlo ćande.
- E lista le čhibengiri si e 8 čhiba le aplikaciake phandle ke e Tesseract kodura; te kerel buti jekh
  dependinel katar e data instalime pala LegatorOCR (`legatorocr --doctor`). E aplikacia na dikhel kado
  anglal: jekh čhib so naštik avel pale e greša le programoskiri korkori.
- E fotografie čhivde (na PDF-ura) džan ando than le scan-oskoro kana o program si arakhlo.

## Probin les

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
