# LegatorOCR entegrasyonu

Durum: kütüphane `crates/core/src/legatorocr.rs` içinde, `crates/app/src/ocr_ui.rs` ile Belgeler penceresine bağlı (“Taranmış dosyalar (LegatorOCR)” bölümü). Gerçek bir `legatorocr 0.2.0-pre.65` ikilisine karşı, temiz sentetik metinden oluşan üretilmiş tek bir sayfada denendi; bir kitabın gerçek bir taramasında asla denenmedi.

## Ne yapar

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) taramaları aranabilir PDF'ye veya metne dönüştürür. Colibri Companion (Apache-2.0) onun koduna asla bağlanmaz veya kopyalamaz; programı yalnızca harici bir komut olarak çalıştırır, buna iki lisans da izin verir.

1. `locate` / `locate_in`: bir `legatorocr` çalıştırılabilir dosyası arar (kullanıcının verdiği bir klasör, uygulamanın klasörü, sonra `PATH`). Yalnızca dosya sistemi, ağ yok.
2. `version`: `legatorocr --version` çalıştırır; yanıt `legatorocr` ile başlamalıdır; böylece aynı adlı ilgisiz bir dosya onun yerine geçmez.
3. `collect_inputs`: tek bir görüntü veya PDF ya da bir klasörün doğrudan içindeki görüntüler ve PDF'ler, ad sırasıyla (en çok 2000).
4. `read_scan`: `legatorocr <pages> --ocr --lang <code> --txt <file> --format none --out-dir <dir>` komutunu (Romence için ek olarak `--clean-text`) bir zaman sınırıyla `proc::run_capture` üzerinden çalıştırır, sonra metni geri okur (en çok 32 MB).
5. `ingest_scan`: o metni bir belge koleksiyonuna (`rag::Library::add_document`) `<file or folder> (OCR)` adıyla ekler. Yerel model sonra yanıtları taramadan verir ve bölümler, diğer belgeler gibi o adla alıntılanır.

Güvenlik: bağımsız değişkenler tek tek geçirilir (kabuk yok); girdiler mutlak yapılır, böylece `-x.png` adlı bir dosya bir seçenek olarak okunamaz; dil kodu denetlenir (`clean_lang`); çıktı sınırlandırılır; sona ermeyen bir çalıştırma öldürülür; başarısızlıklar programın hata çıktısının son satırlarıyla döndürülür; çağrılmadıkça hiçbir şey başlamaz.

## Dürüst sınırlar

- Metin OCR'dir. Doğrulanmış bir transkripsiyon değildir ve OCR kalitesi (ve hangi dillerin çalıştığı) LegatorOCR'a ve kurulu Tesseract dil paketlerine bağlıdır: `legatorocr --doctor` bunları listeler (sınama makinesinde Romence ve Macarca modeller eksikti).
- Sayfa numaraları kaybolur: tarama bütünüyle tek bir belgedir; bu yüzden bir alıntı sayfayı değil taramayı adlandırır.
- Kütüphane araması, her belgede olduğu gibi anahtar sözcüğe dayalıdır (BM25).
- Pencere bölümü yalnızca program bulunduğunda gösterir (pencere açılırken bir kez, arka planda aranır; hiçbir şey kendiliğinden indirilmez veya başlatılmaz). Program olmadan yalnızca `github.com/chiuta/LegatorOCR` içeren bir ipucu ve bir “Yeniden bak” düğmesi görünür.
- Çalıştırma, Durdur düğmeli bir arka plan iş parçacığıdır; LegatorOCR bir ilerleme rakamı vermez; bu yüzden pencere yüzde değil, geçen saniyeleri gösterir. Bir çalıştırma sırasında uygulamanın tamamını kapatmak özel olarak ele alınmaz.
- Dil listesi, Tesseract kodlarına eşlenmiş 8 uygulama dilidir; birinin çalışıp çalışmadığı LegatorOCR için kurulu verilere bağlıdır (`legatorocr --doctor`). Uygulama bunu önceden denetlemez: eksik bir dil, programın kendi hata iletisi olarak döner.
- Bırakılan sayfa görüntüleri (PDF'ler değil), program bulunduğunda tarama alanına gider.

## Deneyin

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
