# Güvenlik ve sağlamlık değişiklikleri

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md)

Diğer belgeler: [ENGINE.md](ENGINE.tr.md) · [QUICKSTART.md](QUICKSTART.tr.md)

Bu sayfa, motorun ve `corbul`'un düşmanca (adversarial) incelemesinde nelerin bulunduğunu ve bunlar için ne yapıldığını listeler; böylece bir özelliğe ne kadar güvenebileceğinize karar verebilirsiniz. Bu bir düzeltmeler ve sınırlar listesidir, güvenlik belgesi değildir: burada anlatılanların hiçbiri üçüncü bir tarafça denetlenmedi.

## Sunucu

- **Siteler arası istekler.** Durumu değiştiren çağrılar `Origin` başlığını denetler ve JSON türünde bir `Content-Type` ister; böylece ziyaret ettiğiniz bir web sayfası, tarayıcınızın yerel bir `corbul serve`'e veri göndermesini sağlayamaz. Tarayıcılara yalnızca `--cors` ile belirttiğiniz kaynaklardan (origin) izin verilir.
- **Yönetici yolları.** `/api/create`, `/api/delete`, `/models/load` ve `/models/unload` ana belirteci (master token) ister. API anahtarı sahipleri bunları yalnızca sunucuyu `--allow-admin` ile başlattıysanız kullanabilir.
- **Gizli bilgiler komut satırının dışında.** `--token-file`, `--key-file`, `--receipt-key-file` ve `CORBUL_TOKEN` ile `CORBUL_MESH_KEY` değişkenleri, gizli bilgileri işlem listesinin dışında tutar. Düz `--token`, `--key` ve `--receipt-key` hâlâ çalışır ve makinenin diğer kullanıcılarınca görülebilir.
- **Kaynak sınırları.** `--max-kv`, KV önbelleği çok büyük olacak istekleri reddeder (varsayılan 8g); `--max-heavy`, eşzamanlı belirteçleme, şablon ve doğrulama isteklerini sınırlar (varsayılan 4); `--keys-file` ile verilen hız sınırları, hesaplama gerektiren her yolu kapsar; parçalı (chunked) gövde çözücü doğrusaldır; `POST /v1/quotes/verify`, metin ve kaynak boyutlarına üst sınır koyar.
- **Günlükler.** `--log-prompts` verilmedikçe istem metni günlüğe yazılmaz; `--no-log` günlüğü kapatır.
- **Web arayüzü.** Sayfanın kendisi herkese açıktır (gizli bilgi içermez); yaptığı her çağrı belirteç ister.
- **Kalan sınır:** sunucu düz HTTP konuşur. Onu `127.0.0.1`'e bağlayın (varsayılan) veya önüne TLS koyun.

## Mesh

- En az 8 karakterlik ortak bir anahtarla karşılıklı HMAC-SHA256 el sıkışması, her çerçevede (frame) bir MAC, el sıkışma ve çerçeve boyutlarına üst sınırlar.
- UDP keşfi isteğe bağlıdır (`--discovery`, `--discovery-port`) ve yanıtlar yoklamadan büyük değildir; böylece bir çalışan (worker) yükseltici olarak kullanılamaz.
- **Kalan sınır:** trafik doğrulanır ama şifrelenmez; anahtarı mesh'teki herkes paylaşır; yalnızca loopback üzerinde denendi.

## Dosyalar, indirmeler ve birleştirmeler

- GGUF ayrıştırma gerçek dosya uzunluğunu alır (`parse_with_len`); belirteçleyici (tokenizer) oluşturma, parça boyutuna üst sınırı olan bir trie kullanır; kesik ve bozuk dosyalar düşmanca testlerde hata döndürür.
- İndirmeler: commit-SHA sabitleme, boyut üst sınırları, düz http'ye yönlendirmelerin reddi, anonim `wget` yedeği (belirteç ona asla geçirilmez), SHA-256 denetimleri.
- Birleştirmeler sembolik bağları izlemez ve `--overwrite` verilmedikçe bir çıktının üzerine yazmayı reddeder; yazmadan önce şekiller ve aralıklar denetlenir.
- Görüntü kod çözücüleri bellek ayırmadan önce `Limits` uygular ve deflate genişlemesini sınırlar; WAV okuyucusunun düşmanca dosyalara karşı sınırları vardır.

## Kod çözme ve doğrulama

- Dilbilgisi (grammar), düzenli ifade ve JSON şeması ile kod çözmenin iş bütçeleri vardır; alıntı kilidi (quote lock) üst sınırlarla doğrusaldır ve bir sınır onu durdurduğunda `limit_hit` bildirir.
- Makbuzların (receipt) boyut üst sınırları vardır; anlık görüntüler (snapshot) anahtarlı bir HMAC ile mühürlenebilir; makbuzlar ve anlık görüntüler SHA-256 zincirleri kullanır.
- İncelemede bulunan doğruluk düzeltmeleri: top-k/top-p sonrası eskimiş olasılıklar (artık yeniden normalleştiriliyor), `typ_p` takma adı, sayı işlemede ondalık virgüller, bağlamın ötesindeki ileri bakış (lookahead) sınırları, DeepSeek-V2 grup puanı, niceleştirilmiş toplu işlem tam eşitliği (`exact_batch`).

## Yapılmayanlar veya doğrulanmayanlar

- Üçüncü taraf denetimi yok, deponun düşmanca testleri dışında bir fuzzing kampanyası yok, `corbul serve` için sızma testi yok.
- `ToolStream::push` arabelleğini tekrar tekrar yeniden tarayabilir (çıktı uzunluğuyla, `--max-tokens` değerine kadar ikinci dereceden).
- `GrammarCache` var ama komut satırı onu henüz kullanmıyor.
- Bağımlılık lisansları en son b496ba5 commit'inde `cargo-deny` ile denetlendi.
- CI iş akışları hiç çalışmadı; ARM, macOS ve Windows kod yolları burada çalıştırılmadı.
