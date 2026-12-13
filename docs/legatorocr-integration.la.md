# Integratio LegatorOCR

Status: bibliotheca in `crates/core/src/legatorocr.rs`, in fenestram Documentorum per `crates/app/src/ocr_ui.rs` inserta (sectio “Scanned files (LegatorOCR)”). Cum binario vero `legatorocr 0.2.0-pre.65` in una pagina generata textus puri syntheticis probata; numquam in vera scansione libri.

## Quid faciat

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) scansiones in PDF quaerabile vel textum vertit. Colibri Companion (Apache-2.0) codicem eius numquam nectit nec exscribit; solum programma ut mandatum externum currit, quod ambae licentiae permittunt.

1. `locate` / `locate_in`: executabile `legatorocr` quaerit (plica ab usore data, deinde plica programmatis, deinde `PATH`). Solum systema fasciculorum, nullum rete.
2. `version`: `legatorocr --version` curret; responsum a `legatorocr` incipere debet, itaque fasciculus non cognatus eiusdem nominis pro eo non sumitur.
3. `collect_inputs`: una imago vel PDF, vel imagines et PDF directe intra plicam, ordine nominum (usque ad 2000).
4. `read_scan`: `legatorocr <pages> --ocr --lang <code> --txt <file> --format none --out-dir <dir>` curret (praeterea `--clean-text` pro Romanice) per `proc::run_capture` cum limite temporis, deinde textum relegit (usque ad 32 MB).
5. `ingest_scan`: textum illum ad collectionem documentorum addit (`rag::Library::add_document`) sub nomine `<file or folder> (OCR)`. Exemplar locale tum ex scansione respondet, et loci eo nomine citantur sicut quodvis aliud documentum.

Securitas: argumenta singillatim traduntur (nulla shell); inputa absoluta fiunt ut fasciculus `-x.png` appellatus pro optione legi non possit; codex linguae verificatur (`clean_lang`); exitus circumscribitur; cursus qui non finit interficitur; defectus cum ultimis lineis exitus erroris programmatis redduntur; nihil incipit nisi vocatum.

## Limites sinceri

- Textus est OCR. Non est transcriptio verificata, et qualitas OCR (et quae linguae operentur) pendet ex LegatorOCR et fasciculis linguarum Tesseract institutis: `legatorocr --doctor` eos recensat (in machina probationis exemplaria Romanica et Hungarica deerant).
- Numeri paginarum amittuntur: tota scansio est unum documentum, itaque citatio scansionem nominat, non paginam.
- Quaestio bibliothecae per verba fit (BM25), sicut pro omni documento.
- Fenestra sectionem solum ostendit cum programma inventum est (semel quaesitum, in tergo, cum fenestra aperitur; nihil sponte deponitur vel incipitur). Sine eo solum monitum cum `github.com/chiuta/LegatorOCR` et tessera “Look again” apparent.
- Cursus est filum in tergo cum tessera Stop; LegatorOCR numerum progressus non dat, itaque fenestra secundas elapsas ostendit, non centesimam. Totum programma intra cursum claudere speciatim non tractatur.
- Index linguarum sunt 8 linguae programmatis ad codices Tesseract mappatae; num una operetur ex datis pro LegatorOCR institutis pendet (`legatorocr --doctor`). Programma hoc ante non verificat: lingua deficiens ut nuntius erroris ipsius programmatis redit.
- Imagines paginarum traductae (non PDF) ad campum scansionis eunt cum programma inventum est.

## Tempta

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
