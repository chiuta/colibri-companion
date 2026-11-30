# LegatorOCR entegratsiyası

Hal: kütüphane `crates/core/src/legatorocr.rs` içinde, `crates/app/src/ocr_ui.rs` vasıtasınen
Documents penceresine bağlanğan (bölük "Scanned files (LegatorOCR)"). Aqiqiy bir `legatorocr 0.2.0-pre.65` ikilik dosyesine qarşı, temiz sintetik metinniñ bir yaratılğan saifesinde sınalğan; kitapnıñ aqiqiy skanında aslâ.

## Ne yapa

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) skanlarnı qıdırılabilir PDF'ke yaki metinge çevire.
Colibri Companion (Apache-2.0) onıñ kodını aslâ bağlamay ve köçürmey; yalıñız programmanı
tışqı komanda olaraq çalıştıra, ki bunı eki lisenziya da ruhsat bere.

1. `locate` / `locate_in`: `legatorocr` icra etilebilir dosyesini qıdıra (qullanıcı bergen papka,
   ilâveniñ papkası, soñra `PATH`). Yalıñız dosye sistemasi, ağ yoq.
2. `version`: `legatorocr --version`'nı çalıştıra; cevap `legatorocr` ile başlamalı, şuña köre
   aynı adlı bağlantısız dosye onıñ yerine alınmay.
3. `collect_inputs`: bir resim yaki PDF, yaki papkanıñ tamam içindeki resimler ve PDF'ler, ad
   sırası ile (en çoq 2000).
4. `read_scan`: `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` komandasını (romence içün `--clean-text` qoşulıp) `proc::run_capture` vasıtasınen vaqıt
   çeklemesi ile çalıştıra, soñra metinni keri oquy (en çoq 32 MB).
5. `ingest_scan`: o metinni hüjjet toplamasına (`rag::Library::add_document`) 
   `<file or folder> (OCR)` adı ile qoşa. Soñra yerli model skandan cevap bere, ve parçalar
   er hangi başqa hüjjet kibi o adnen keltirile.

Emniyet: argumentler bir-birler olaraq keçirile (qabuq yoq); kirdiler mutlaq yola çevirile, şuña köre
`-x.png` adlı dosye saylav olaraq oqulmay; til kodı tekşerile (`clean_lang`); çıqtı
çeklengen; bitmegen çalıştırma öldürile; muvafaqiyetsizlikler programmanıñ hata çıqtısınıñ soñki
satırları ile qaytarıla; çağırılmağanca eç bir şey başlanmay.

## Dürüst çeklemeler

- Metin OCR'dır. O tekşerilgen transkriptsiya degil, ve OCR keyfiyeti (ve qaysı tillerniñ çalışqanı)
  LegatorOCR'ğa ve qurulğan Tesseract til paketlerine bağlı: `legatorocr --doctor` olarnı
  sanalay (sınav maşinasında romen ve macar modelleri yoq edi).
- Saife numaraları kete: bütün skan bir hüjjet, şuña köre keltirme saifeni degil, skanıñ adını ayta.
- Kütüphane qıdıruvı açar sözlerge dayana (BM25), er hüjjet içün kibi.
- Pencere bölükni yalıñız programma tapılğanda köstere (pencere açılğanda arqa planda
  bir kere qıdırıla; özbaşına eç bir şey yüklenmey yaki başlatılmay). Onsız yalıñız
  `github.com/chiuta/LegatorOCR` ile bir ima ve "Look again" töşmesi körüne.
- Çalıştırma arqa planda bir ipçik ve Stop töşmesi bar; LegatorOCR ilerlev sanı bermey,
  şuña köre pencere fayız degil, keçken saniyelerni köstere. Çalıştırma esnasında bütün ilâveni qapatmaq
  ayrıca işlenmey.
- Til cedveli 8 ilâve tilini Tesseract kodlarına eşleştire; birisiniñ çalışıp çalışmağanı
  LegatorOCR içün qurulğan malümatqa bağlı (`legatorocr --doctor`). İlâve bunı
  evelden tekşermey: yoq til programmanıñ öz hata mesajı olaraq keri kele.
- Taşlanğan saife resimleri (PDF degil) programma tapılğanda skan saasına bara.

## Denep baq

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
