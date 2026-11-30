# Integriĝo de LegatorOCR

Stato: biblioteko en `crates/core/src/legatorocr.rs`, ligita al la fenestro Documents per
`crates/app/src/ocr_ui.rs` (sekcio "Scanned files (LegatorOCR)"). Provita kontraŭ reala binaro `legatorocr 0.2.0-pre.65` sur unu generita paĝo de
pura sinteza teksto; neniam sur reala skanaĵo de libro.

## Kion ĝi faras

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) konvertas skanaĵojn en serĉeblan PDF aŭ tekston.
Colibri Companion (Apache-2.0) neniam ligas nek kopias ĝian kodon; ĝi nur ruligas la programon kiel
eksteran komandon, kion ambaŭ licencoj permesas.

1. `locate` / `locate_in`: serĉi ruleblan `legatorocr` (dosierujo donita de la uzanto, la
   dosierujo de la aplikaĵo, poste `PATH`). Nur dosiersistemo, neniu reto.
2. `version`: ruligas `legatorocr --version`; la respondo devas komenciĝi per `legatorocr`, tiel ke
   senrilata dosiero de la sama nomo ne estas konfuzata kun ĝi.
3. `collect_inputs`: unu bildo aŭ PDF, aŭ la bildoj kaj PDF-oj rekte en dosierujo, laŭ
   nomordo (maksimume 2000).
4. `read_scan`: ruligas `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` por la rumana) per `proc::run_capture` kun tempolimo,
   poste relegas la tekston (maksimume 32 MB).
5. `ingest_scan`: aldonas tiun tekston al dokumentokolekto (`rag::Library::add_document`) sub la
   nomo `<file or folder> (OCR)`. La loka modelo tiam respondas el la skanaĵo, kaj la trairejoj estas
   citataj per tiu nomo kiel ajna alia dokumento.

Sekureco: argumentoj estas pasataj unuope (neniu ŝelo); enigoj fariĝas absolutaj, tiel ke dosiero nomita
`-x.png` ne povas esti legata kiel opcio; la lingva kodo estas kontrolata (`clean_lang`); eligo estas
limigita; ruligo, kiu ne finiĝas, estas mortigata; malsukcesoj estas redonataj kun la lastaj linioj de la
erara eligo de la programo; nenio startas se ne vokita.

## Honestaj limoj

- La teksto estas OCR. Ĝi ne estas kontrolita transskribo, kaj la kvalito de OCR (kaj kiuj lingvoj funkcias)
  dependas de LegatorOCR kaj la instalitaj lingvopakoj de Tesseract: `legatorocr --doctor` listigas
  ilin (en la testa maŝino mankis la rumana kaj hungara modeloj).
- Paĝnumeroj perdiĝas: la tuta skanaĵo estas unu dokumento, do citaĵo nomas la skanaĵon, ne la paĝon.
- La biblioteka serĉo baziĝas sur ŝlosilvortoj (BM25), kiel por ĉiu dokumento.
- La fenestro montras la sekcion nur kiam la programo estas trovita (serĉite unufoje, en la
  fono, kiam la fenestro malfermiĝas; nenio estas elŝutata aŭ startata memstare). Sen ĝi aperas nur
  sugesto kun `github.com/chiuta/LegatorOCR` kaj butono "Look again".
- La ruligo estas fona fadeno kun butono Stop; LegatorOCR ne donas progresan nombron, do la
  fenestro montras pasintajn sekundojn, ne procenton. Fermo de la tuta aplikaĵo dum ruligo ne
  estas speciale pritraktata.
- La lingva listo estas la 8 aplikaĵaj lingvoj mapitaj al kodoj de Tesseract; ĉu unu funkcias dependas
  de la datumoj instalitaj por LegatorOCR (`legatorocr --doctor`). La aplikaĵo ne kontrolas tion
  antaŭe: mankanta lingvo revenas kiel la propra erarmesaĝo de la programo.
- Demetitaj paĝaj bildoj (ne PDF-oj) iras al la skana kampo kiam la programo estas trovita.

## Provu

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
