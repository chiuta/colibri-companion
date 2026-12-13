# Integriĝo de LegatorOCR

Stato: biblioteko en `crates/core/src/legatorocr.rs`, ligita al la fenestro Dokumentoj per
`crates/app/src/ocr_ui.rs` (sekcio «Skanitaj dosieroj (LegatorOCR)»). Provita kontraŭ reala binaro `legatorocr 0.2.0-pre.65` sur unu generita paĝo de
pura sinteza teksto; neniam sur reala skanaĵo de libro.

## Kion ĝi faras

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) igas skanaĵojn serĉeblaj PDF aŭ teksto.
Colibri Companion (Apache-2.0) neniam ligas aŭ kopias ĝian kodon; ĝi nur rulas la programon kiel
eksteran komandon, kion ambaŭ licencoj permesas.

1. `locate` / `locate_in`: serĉas plenumeblan `legatorocr` (dosierujo donita de la uzanto, la
   dosierujo de la aplikaĵo, poste `PATH`). Nur dosiersistemo, neniu reto.
2. `version`: rulas `legatorocr --version`; la respondo devas komenciĝi per `legatorocr`, do
   senrilata dosiero kun la sama nomo ne estas konfuzata kun ĝi.
3. `collect_inputs`: unu bildo aŭ PDF, aŭ la bildoj kaj PDF rekte ene de dosierujo, laŭ
   nomordo (maksimume 2000).
4. `read_scan`: rulas `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plie `--clean-text` por la rumana) per `proc::run_capture` kun tempolimo,
   poste relegas la tekston (maksimume 32 MB).
5. `ingest_scan`: aldonas tiun tekston al dokumenta kolekto (`rag::Library::add_document`) sub la
   nomo `<file or folder> (OCR)`. La loka modelo tiam respondas laŭ la skanaĵo, kaj la pasaĵoj estas
   citataj per tiu nomo kiel ajna alia dokumento.

Sekureco: argumentoj estas pasataj unuope (sen ŝelo); enigoj fariĝas absolutaj, por ke dosiero nomata
`-x.png` ne povu esti legata kiel opcio; la lingva kodo estas kontrolata (`clean_lang`); eligo estas
limigita; rulado, kiu ne finiĝas, estas mortigata; malsukcesoj estas redonataj kun la lastaj linioj de
la erareligo de la programo; nenio startas, se ne vokite.

## Honestaj limoj

- La teksto estas OCR. Ĝi ne estas kontrolita transskribo, kaj la kvalito de OCR (kaj kiuj lingvoj funkcias)
  dependas de LegatorOCR kaj la instalitaj lingvopakoj de Tesseract: `legatorocr --doctor` listigas
  ilin (en la testa maŝino la modeloj de la rumana kaj hungara mankis).
- Paĝnumeroj perdiĝas: la tuta skanaĵo estas unu dokumento, do citaĵo nomas la skanaĵon, ne la paĝon.
- La biblioteka serĉo baziĝas sur ŝlosilvortoj (BM25), kiel por ĉiu dokumento.
- La fenestro montras la sekcion nur kiam la programo estas trovita (serĉita unufoje, en la
  fono, kiam la fenestro malfermiĝas; nenio estas elŝutata aŭ startigata mem). Sen ĝi aperas nur
  helpeto kun `github.com/chiuta/LegatorOCR` kaj butono «Rigardi denove».
- La rulado estas fona fadeno kun butono Halti; LegatorOCR ne donas progresan ciferon, do la
  fenestro montras pasintajn sekundojn, ne procenton. Fermo de la tuta aplikaĵo dum rulado ne
  estas aparte pritraktata.
- La lingva listo estas la 8 aplikaĵaj lingvoj mapitaj al kodoj de Tesseract; ĉu unu funkcias dependas
  de la datumoj instalitaj por LegatorOCR (`legatorocr --doctor`). La aplikaĵo ne kontrolas tion
  antaŭe: mankanta lingvo revenas kiel la propra erarmesaĝo de la programo.
- Enĵetitaj paĝaj bildoj (ne PDF) iras al la skana kampo, kiam la programo estas trovita.

## Provu ĝin

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
