# Integracija s LegatorOCR-om

Status: biblioteka u `crates/core/src/legatorocr.rs`, povezana s prozorom Documents preko
`crates/app/src/ocr_ui.rs` (odjeljak „Scanned files (LegatorOCR)”). Testirano na pravom binarnom `legatorocr 0.2.0-pre.65` na jednoj generiranoj stranici
čistog sintetičkog teksta; nikada na pravom skenu knjige.

## Što radi

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) pretvara skenove u PDF ili tekst koji se može pretraživati.
Colibri Companion (Apache-2.0) nikada ne povezuje niti kopira njegov kôd; program samo pokreće kao
vanjsku naredbu, što dopuštaju obje licence.

1. `locate` / `locate_in`: traže izvršnu datoteku `legatorocr` (mapa koju zada korisnik, zatim
   mapa aplikacije, zatim `PATH`). Samo datotečni sustav, bez mreže.
2. `version`: pokreće `legatorocr --version`; odgovor mora početi s `legatorocr`, pa se
   nepovezana datoteka istog imena ne uzima za njega.
3. `collect_inputs`: jedna slika ili PDF, ili slike i PDF-ovi izravno u mapi, po
   redoslijedu imena (najviše 2000).
4. `read_scan`: pokreće `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` za rumunjski) preko `proc::run_capture` s vremenskim
   ograničenjem, zatim čita tekst natrag (najviše 32 MB).
5. `ingest_scan`: dodaje taj tekst u zbirku dokumenata (`rag::Library::add_document`) pod
   imenom `<file or folder> (OCR)`. Lokalni model tada odgovara iz skena, a odlomci se
   navode tim imenom kao i svaki drugi dokument.

Sigurnost: argumenti se prosljeđuju jedan po jedan (bez ljuske); ulazi se pretvaraju u apsolutne putanje pa se datoteka
nazvana `-x.png` ne može pročitati kao opcija; jezični kôd se provjerava (`clean_lang`); izlaz je
ograničen; pokretanje koje ne završi prekida se; neuspjesi se vraćaju sa zadnjim recima
izlaza pogrešaka programa; ništa se ne pokreće dok se ne pozove.

## Iskrena ograničenja

- Tekst je OCR. Nije provjeren prijepis, a kvaliteta OCR-a (i koji jezici rade)
  ovisi o LegatorOCR-u i instaliranim jezičnim paketima Tesseracta: `legatorocr --doctor` ih navodi
  (na testnom računalu nedostajali su rumunjski i mađarski modeli).
- Brojevi stranica se gube: cijeli sken je jedan dokument, pa navod imenuje sken, a ne stranicu.
- Pretraga knjižnice temelji se na ključnim riječima (BM25), kao za svaki dokument.
- Prozor prikazuje odjeljak samo kada se program pronađe (traži se jednom, u
  pozadini, kada se prozor otvori; ništa se ne preuzima niti pokreće samo od sebe). Bez njega
  pojavljuju se samo savjet s `github.com/chiuta/LegatorOCR` i gumb „Look again”.
- Pokretanje je pozadinska dretva s gumbom Stop; LegatorOCR ne daje podatak o napretku, pa
  prozor prikazuje protekle sekunde, a ne postotak. Zatvaranje cijele aplikacije tijekom pokretanja
  ne obrađuje se posebno.
- Popis jezika su 8 jezika aplikacije preslikanih na Tesseractove kôdove; radi li neki,
  ovisi o podacima instaliranima za LegatorOCR (`legatorocr --doctor`). Aplikacija to ne provjerava
  unaprijed: jezik koji nedostaje vraća se kao vlastita poruka o pogrešci programa.
- Ispuštene slike stranica (ne PDF-ovi) idu u polje za sken kada se program pronađe.

## Isprobajte

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
