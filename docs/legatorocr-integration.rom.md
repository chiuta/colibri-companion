# Integracija le LegatorOCR

Status: biblioteka ande `crates/core/src/legatorocr.rs`, phandli ando prozori Dokumentura le `crates/app/src/ocr_ui.rs` (sekcija „Skanisarde fišierja (LegatorOCR)”). Probime pe jekh čačo binari `legatorocr 0.2.0-pre.65` pe jekh generisardi pagina le uje sintetike tekstosko; khonikor pe jekh čačo skan le lilesko.

## So kerel

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) kerel le skanura PDF vaj teksto so šaj te ovel rodlo. Colibri Companion (Apache-2.0) khonikor ni phandel vaj kopirisarel lesko kodo; numa startil o program sar jekh avri komanda, so dujen licence mukhen.

1. `locate` / `locate_in`: rodel jekh `legatorocr` executabilo (jekh foldero so del o manuš, o foldero le aplikaciako, pale `PATH`). Numa fišierurja ande sistemi, bi reta.
2. `version`: startil `legatorocr --version`; o javapi mešarel te začinel le `legatorocr`, vaš kodo jekh fišieri bi legatura le isto nav ni lelpe vaš les.
3. `collect_inputs`: jekh slika vaj PDF, vaj e slike thaj e PDF-urja direkto ande jekh foldero, ande ordine le navengo (maksimum 2000).
4. `read_scan`: startil `legatorocr <pages> --ocr --lang <code> --txt <file> --format none --out-dir <dir>` (thaj `--clean-text` vaš e rumunikani čhib) prekal `proc::run_capture` le jekh limiti le vaktoskoro, pale genel o teksto pale (maksimum 32 MB).
5. `ingest_scan`: thol kova teksto ande jekh kolekcija le dokumenturengi (`rag::Library::add_document`) tela o nav `<fišieri vaj foldero> (OCR)`. O lokalo modeli pale javapil andar o skan, thaj e kotora si citisarde le kova nav sar sako aver dokumento.

Sigurancako: e argumenturja si dine jekh pa jekh (bi shell); e inputurja si kerde absolute vaš kodo jekh fišieri le nav `-x.png` te na genel pe sar jekh opcija; o kodo le čhibako si dikhlo (`clean_lang`); o output si limitisardo; jekh startipen so ni agorisarel pe si mudardo; e greški si irinde le paluni riga le erroroskere le programoskere; khanči ni startil te na kerel pe vaš kodo.

## Čačune limiturja

- O teksto si OCR. Naj jekh verifikisardo transkripcija, thaj i kvaliteta le OCR-esko (thaj save čhiba keren buči) depandil katar LegatorOCR thaj e Tesseract čhibakere pachetura instalisarde: `legatorocr --doctor` kataloginel len (pe mašina le testosko e modelja vaš rumunikani thaj ungrika čhib naj sas).
- E numera le paginengere našavon: o sasto skan si jekh dokumento, vaš kodo jekh citacija phenel o skan, na i pagina.
- O rodipen ande biblioteka si pe lava (BM25), sar vaš sako dokumento.
- O prozori sikavel i sekcija numa kana o program si arakhlo (rodlo jekhvar, ando fundo, kana phundrol o prozori; khanči ni ladinel pe vaj ni startil pe korkoro). Bi leste avel numa jekh sugestija le `github.com/chiuta/LegatorOCR` thaj jekh buton „Dikh pale”.
- O startipen si jekh thread ando fundo le jekh buton Stop; LegatorOCR ni del jekh cifra le progresiako, vaš kodo o prozori sikavel e sekunde so geline, na jekh procento. Te phandes i sasti aplikacija dok si jekh startipen, ni si rezolvisardo specialo.
- I lista le čhibengiri si e 8 čhiba le aplikaciake phandle le Tesseract kodurenca; sode kerel buči depandil katar e data instalisarde vaš LegatorOCR (`legatorocr --doctor`). I aplikacija ni dikhel kada angluno: jekh čhib so naj irinel pe sar o error le programoskoro korkoro.
- E slike le paginengere (na PDF-urja) so si ćhivde upro prozori džan ke o than le skanosko kana o program si arakhlo.

## Probin

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
