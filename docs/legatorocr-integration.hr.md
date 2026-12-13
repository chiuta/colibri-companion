# Integracija s LegatorOCR

Status: biblioteka u `crates/core/src/legatorocr.rs`, povezana s prozorom Dokumenti putem
`crates/app/src/ocr_ui.rs` (odjeljak „Skenirane datoteke (LegatorOCR)“). Testirano sa stvarnom binarnom datotekom `legatorocr 0.2.0-pre.65` na jednoj generiranoj stranici
čistog sintetičkog teksta; nikad na stvarnom skenu knjige.

## Što radi

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) pretvara skenove u PDF s mogućnošću pretraživanja ili u tekst.
Colibri Companion (Apache-2.0) nikad ne povezuje niti kopira njegov kod; samo pokreće program kao
vanjsku naredbu, što dopuštaju obje licencije.

1. `locate` / `locate_in`: traže izvršnu datoteku `legatorocr` (mapa koju zada korisnik, zatim
   mapa aplikacije, zatim `PATH`). Samo datotečni sustav, bez mreže.
2. `version`: pokreće `legatorocr --version`; odgovor mora počinjati s `legatorocr`, pa se
   nepovezana datoteka istog imena ne uzima za njega.
3. `collect_inputs`: jedna slika ili PDF, ili slike i PDF-ovi izravno u mapi, po abecednom
   redoslijedu imena (najviše 2000).
4. `read_scan`: pokreće `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` za rumunjski) putem `proc::run_capture` s vremenskim
   ograničenjem, zatim čita tekst natrag (najviše 32 MB).
5. `ingest_scan`: dodaje taj tekst zbirci dokumenata (`rag::Library::add_document`) pod
   imenom `<file or folder> (OCR)`. Lokalni model tada odgovara prema skenu, a odlomci se
   citiraju tim imenom kao i svaki drugi dokument.

Sigurnost: argumenti se prosljeđuju jedan po jedan (bez ljuske); ulazi se pretvaraju u apsolutne putanje pa se datoteka zvana
`-x.png` ne može pročitati kao opcija; kôd jezika se provjerava (`clean_lang`); izlaz je
ograničen; pokretanje koje ne završi se prekida; neuspjesi se vraćaju s posljednjim recima
izlaza pogrešaka programa; ništa se ne pokreće dok se ne pozove.

## Iskrena ograničenja

- Tekst je OCR. Nije provjeren prijepis, a kvaliteta OCR-a (i koji jezici rade)
  ovisi o programu LegatorOCR i instaliranim jezičnim paketima Tesseracta: `legatorocr --doctor` ih navodi
  (na probnom računalu nedostajali su rumunjski i mađarski modeli).
- Brojevi stranica se gube: cijeli sken je jedan dokument, pa citat navodi sken, a ne stranicu.
- Pretraživanje biblioteke temelji se na ključnim riječima (BM25), kao i za svaki dokument.
- Prozor prikazuje odjeljak samo kad je program pronađen (traži se jednom, u
  pozadini, kad se prozor otvori; ništa se samo od sebe ne preuzima niti pokreće). Bez njega
  prikazuju se samo savjet s `github.com/chiuta/LegatorOCR` i gumb „Potraži ponovno“.
- Pokretanje je pozadinska dretva s gumbom Stop; LegatorOCR ne daje podatak o napretku, pa
  prozor prikazuje proteklih sekundi, a ne postotak. Zatvaranje cijele aplikacije tijekom pokretanja
  nije posebno obrađeno.
- Popis jezika je 8 jezika aplikacije preslikanih u Tesseractove kodove; radi li neki od njih ovisi
  o podacima instaliranima za LegatorOCR (`legatorocr --doctor`). Aplikacija to ne provjerava
  unaprijed: jezik koji nedostaje vraća se kao vlastita poruka o pogrešci programa.
- Ispuštene slike stranica (ne PDF-ovi) idu u polje za sken kad je program pronađen.

## Isprobajte

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
