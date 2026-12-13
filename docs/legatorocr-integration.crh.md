# LegatorOCR bütünleşüvi

Vaziyet: kitaphane `crates/core/src/legatorocr.rs` içinde, `crates/app/src/ocr_ui.rs` ile Documents penceresine bağlandı (“Scanned files (LegatorOCR)” bölümi). Real `legatorocr 0.2.0-pre.65` binary’sine qarşı tiz yaratılğan sintetik metinniñ bir sahifesinde sınaldı; real kitap skanında asla.

## Ne yapa

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) skanlarnı izlenebilgen PDF’ke yaki metinge çevire. Colibri Companion (Apache-2.0) onıñ kodunı asla bağlamay ya da köçürmey; yalñız programmanı tış komanda olaraq çalıştıra, ki ekisi de lisenziyalarğa köre mümkün.

1. `locate` / `locate_in`: `legatorocr` icra etilebilgen faylını izley (qullanıcı bergen papka, programma papkası, soñra `PATH`). Yalñız fayl sistemı, tarmaq yoq.
2. `version`: `legatorocr --version` çalıştıra; cevap `legatorocr` ile başlamaq kerek, şuña köre aynı adlı ilgisiz fayl ona alınmay.
3. `collect_inputs`: bir resim yaki PDF, yaki papkanıñ doğrudan içindeki resimler ve PDF’ler, ad sırası ile (eñ çoq 2000).
4. `read_scan`: `legatorocr <pages> --ocr --lang <code> --txt <file> --format none --out-dir <dir>` (ve romen tili içün `--clean-text`) `proc::run_capture` arqalı vaqıt sıñırı ile çalıştıra, soñra metinni qayta oquy (eñ çoq 32 MB).
5. `ingest_scan`: o metinni hüjjet toplamasına (`rag::Library::add_document`) `<file or folder> (OCR)` adı ile qoşa. Yerli model soñra skandan cevap bere, ve parçalar er başqa hüjjet kibi o ad ile atıf etile.

Emniyet: argumentler bir-birden keçirile (shell yoq); kirişler mutlaq yola çevirile, şuña köre `-x.png` adlı fayl ihtiyar olaraq oqulmay; til kodu teşkerile (`clean_lang`); çıqış sıñırlanğan; bitmegen çalıştırıv öldürile; muvafaqiyetsizlikler programmanıñ xata çıqışınıñ soñki satırları ile qaytarıla; çağırılmağanca hiç bir şey başlamay.

## Dürüst sıñırlar

- Metin OCR’dır. O teşkerilgen transkripsiya degil, ve OCR sıfatı (ve qaysı tillerniñ çalışqanı) LegatorOCR’ğa ve qurulğan Tesseract til paketlerine bağlı: `legatorocr --doctor` olarnı listeley (sınaq maşinasında romen ve macar modelleri yoq edi).
- Sahife nomerleri yoğala: bütün skan bir hüjjet, şuña köre atıf sahifeni degil, skannıñ adını ata.
- Kitaphane izlevi açar sözge köre (BM25), er hüjjet kibi.
- Pencere bölümni yalñız programma tapılğanda köstere (pencere açılğanda bir kere, arqa planda izlene; hiç bir şey özü endirilmey yaki başlatılmay). Onsız yalñız `github.com/chiuta/LegatorOCR` ile bir ima ve bir "Look again" düymesi çıqa.
- Çalıştırıv — Stop düymeli arqa plan thread’i; LegatorOCR cereyan rakamı bermey, şuña köre pencere faiz degil, keçken saniyelerni köstere. Çalıştırıv vaqtında bütün programmanı qapatmaq ayrıca işlenmey.
- Til listesi 8 programma tilini Tesseract kodlarına eşleştirgen; birinıñ çalışıp-çalışmağanı LegatorOCR içün qurulğan malümatqa bağlı (`legatorocr --doctor`). Programma bunı evelden teşkermey: yoq til programmanıñ öz xata haberi olaraq qayta.
- Sürüklengen sahife resimleri (PDF degil) programma tapılğanda skan alanına bara.

## Sınañız

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
