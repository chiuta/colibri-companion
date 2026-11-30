# Integratio LegatorOCR

Status: bibliotheca in `crates/core/src/legatorocr.rs`, in fenestram Documentorum per
`crates/app/src/ocr_ui.rs` (sectio "Scanned files (LegatorOCR)") inserta. Probata contra verum binarium `legatorocr 0.2.0-pre.65` in una pagina generata
textus synthetici puri; numquam in vera scansione libri.

## Quid faciat

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) scansiones in PDF vel textum quaerabilem vertit.
Colibri Companion (Apache-2.0) codicem eius numquam nectit nec copiat; solum programma
ut mandatum externum currit, quod ambae licentiae permittunt.

1. `locate` / `locate_in`: exsecutabile `legatorocr` quaerit (directorium a usore datum,
   directorium applicationis, deinde `PATH`). Solum systema fasciculorum, nullum rete.
2. `version`: `legatorocr --version` currit; responsum a `legatorocr` incipere debet, ita ut
   fasciculus non cognatus eiusdem nominis pro eo non sumatur.
3. `collect_inputs`: una imago vel PDF, vel imagines et PDF directe intra directorium, ordine
   nominum (ad summum 2000).
4. `read_scan`: currit `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` pro Romanice) per `proc::run_capture` cum limite
   temporis, deinde textum relegit (ad summum 32 MB).
5. `ingest_scan`: textum illum in collectionem documentorum (`rag::Library::add_document`) addit sub
   nomine `<file or folder> (OCR)`. Exemplum locale tunc e scansione respondet, et loci
   eo nomine citantur ut quodvis aliud documentum.

Securitas: argumenta singillatim traduntur (nulla shell); inputs absoluti fiunt ut
fasciculus `-x.png` appellatus pro optione legi non possit; codex linguae inspicitur (`clean_lang`); output
limitatur; cursus qui non finitur necatur; defectus cum ultimis lineis outputus erroris programmatis
redduntur; nihil incipit nisi vocatum.

## Limites sinceri

- Textus est OCR. Non est transcriptio verificata, et qualitas OCR (et quae linguae operentur)
  a LegatorOCR et sarcinis linguarum Tesseract installatis pendet: `legatorocr --doctor` eas enumerat
  (in machina probationis exempla Romanica et Hungarica deerant).
- Numeri paginarum perduntur: tota scansio unum documentum est, ita ut citatio scansionem nominet, non paginam.
- Inquisitio bibliothecae verbis clavibus nititur (BM25), ut pro omni documento.
- Fenestra sectionem solum ostendit cum programma inventum est (semel quaesitum, in
  fundo, cum fenestra aperitur; nihil sponte deponitur nec incipitur). Sine eo solum
  monitum cum `github.com/chiuta/LegatorOCR` et pulsator "Look again" apparent.
- Cursus est filum in fundo cum pulsatore Stop; LegatorOCR nullum numerum progressus dat, itaque
  fenestra secundas elapsas ostendit, non centesimam. Applicationem totam inter cursum claudere
  non peculiariter tractatur.
- Index linguarum est 8 linguae applicationis in codices Tesseract mappatae; utrum una operetur
  a datis pro LegatorOCR installatis pendet (`legatorocr --doctor`). Applicatio hoc non
  ante inspicit: lingua deficiens ut nuntius erroris ipsius programmatis redit.
- Imagines paginarum (non PDF) in campum scansionis demissae eunt cum programma inventum est.

## Tenta

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
