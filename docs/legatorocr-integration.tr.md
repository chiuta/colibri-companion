# LegatorOCR entegrasyonu

Durum: kütüphane `crates/core/src/legatorocr.rs` içinde, `crates/app/src/ocr_ui.rs` tarafından Belgeler penceresine bağlanmıştır ("Scanned files (LegatorOCR)" bölümü). Temiz sentetik metinden oluşturulmuş tek bir sayfa üzerinde gerçek bir `legatorocr 0.2.0-pre.65` ikili dosyasına karşı denenmiştir; bir kitabın gerçek taramasında asla.

## Ne yapar

LegatorOCR (github.com/chiuta/LegatorOCR, **MIT**) taramaları aranabilir PDF'ye ya da metne dönüştürür.
Colibri Companion (Apache-2.0) onun kodunu asla bağlamaz ya da kopyalamaz; programı yalnızca
harici bir komut olarak çalıştırır, ki bunu iki lisans da izin verir.

1. `locate` / `locate_in`: bir `legatorocr` yürütülebilir dosyası arar (kullanıcının verdiği bir klasör, uygulamanın
   klasörü, sonra `PATH`). Yalnızca dosya sistemi, ağ yok.
2. `version`: `legatorocr --version` çalıştırır; yanıt `legatorocr` ile başlamalıdır, böylece
   aynı adlı ilgisiz bir dosya onun yerine geçmez.
3. `collect_inputs`: tek bir görüntü ya da PDF, ya da bir klasörün doğrudan içindeki görüntüler ve PDF'ler, ad
   sırasıyla (en fazla 2000).
4. `read_scan`: `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` komutunu (Rumence için ek olarak `--clean-text`) `proc::run_capture` aracılığıyla süre
   sınırıyla çalıştırır, sonra metni geri okur (en fazla 32 MB).
5. `ingest_scan`: bu metni bir belge koleksiyonuna (`rag::Library::add_document`)
   `<file or folder> (OCR)` adıyla ekler. Yerel model bunun üzerine taramadan yanıt verir ve pasajlar
   diğer her belge gibi bu adla alıntılanır.

Güvenlik: bağımsız değişkenler tek tek geçirilir (kabuk yok); girdiler mutlak yapılır, böylece
`-x.png` adlı bir dosya seçenek olarak okunamaz; dil kodu denetlenir (`clean_lang`); çıktı
sınırlandırılır; bitmeyen bir çalıştırma öldürülür; hatalar programın hata çıktısının son satırlarıyla
döndürülür; çağrılmadıkça hiçbir şey başlamaz.

## Dürüst sınırlar

- Metin OCR'dır. Doğrulanmış bir çeviriyazı değildir ve OCR kalitesi (ve hangi dillerin çalıştığı)
  LegatorOCR'a ve kurulu Tesseract dil paketlerine bağlıdır: `legatorocr --doctor` bunları listeler
  (test makinesinde Rumence ve Macarca modeller eksikti).
- Sayfa numaraları kaybolur: tüm tarama tek bir belgedir; bu yüzden bir alıntı sayfayı değil taramayı adlandırır.
- Kütüphane araması, her belgede olduğu gibi anahtar sözcüğe dayalıdır (BM25).
- Pencere bu bölümü yalnızca program bulunduğunda gösterir (pencere açıldığında arka planda bir kez
  aranır; hiçbir şey kendiliğinden indirilmez ya da başlatılmaz). Program yoksa yalnızca
  `github.com/chiuta/LegatorOCR` içeren bir ipucu ve bir "Look again" düğmesi görünür.
- Çalıştırma, Stop düğmeli bir arka plan iş parçacığıdır; LegatorOCR ilerleme rakamı vermez,
  bu yüzden pencere yüzde değil geçen saniyeleri gösterir. Bir çalıştırma sırasında tüm uygulamanın
  kapatılması özel olarak ele alınmaz.
- Dil listesi, Tesseract kodlarına eşlenen 8 uygulama dilidir; birinin çalışıp çalışmadığı
  LegatorOCR için kurulu verilere bağlıdır (`legatorocr --doctor`). Uygulama bunu önceden
  denetlemez: eksik bir dil, programın kendi hata iletisi olarak geri döner.
- Bırakılan sayfa görüntüleri (PDF değil), program bulunduğunda tarama alanına gider.

## Deneyin

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
