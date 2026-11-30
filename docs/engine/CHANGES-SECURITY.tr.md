# Güvenlik ve sağlamlık değişiklikleri

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · **Türkçe** · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Diğer belgeler: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Bu sayfa, motorun ve `corbul`'un düşmanca incelemesinde nelerin bulunduğunu ve bunlar için ne yapıldığını listeler; böylece bir özelliğe ne kadar güveneceğinize karar verebilirsiniz. Bir düzeltmeler ve sınırlar listesidir, güvenlik sertifikası değildir: buradaki hiçbir şey üçüncü bir taraf tarafından denetlenmedi.

## Sunucu

- **Siteler arası istekler.** Durum değiştiren çağrılar `Origin` değerini denetler ve JSON `Content-Type` ister; böylece ziyaret ettiğiniz bir web sayfası tarayıcınızın yerel bir `corbul serve`'e gönderi yapmasını sağlayamaz. Tarayıcılara yalnızca `--cors` ile listelediğiniz kaynaklardan izin verilir.
- **Yönetici yolları.** `/api/create`, `/api/delete`, `/models/load` ve `/models/unload` ana belirteci gerektirir. API anahtarı sahipleri bunları yalnızca sunucuyu `--allow-admin` ile başlatırsanız kullanabilir.
- **Gizli bilgiler komut satırı dışında.** `--token-file`, `--key-file`, `--receipt-key-file` ve `CORBUL_TOKEN` ile `CORBUL_MESH_KEY` değişkenleri gizli bilgileri işlem listesinden uzak tutar. Düz `--token`, `--key` ve `--receipt-key` hâlâ çalışır ve makinenin diğer kullanıcılarına görünür.
- **Kaynak sınırları.** `--max-kv`, KV önbelleği çok büyük olacak istekleri reddeder (varsayılan 8g); `--max-heavy` eşzamanlı belirteçleme, şablon ve doğrulama isteklerini sınırlar (varsayılan 4); `--keys-file` içindeki hız sınırları hesaplama maliyeti olan her yolu kapsar; parçalı gövde çözücüsü doğrusaldır; `POST /v1/quotes/verify` metin ve kaynak boyutlarında sınırlara sahiptir.
- **Günlükler.** `--log-prompts` verilmedikçe istem metni günlüğe yazılmaz; `--no-log` günlüğü kapatır.
- **Web arayüzü.** Sayfanın kendisi herkese açıktır (gizli bilgi içermez); yaptığı her çağrı belirteç gerektirir.
- **Kalan sınır:** sunucu düz HTTP konuşur. Onu `127.0.0.1`'e bağlayın (varsayılan) ya da önüne TLS koyun.

## Örgü

- En az 8 karakterlik ortak bir anahtarla karşılıklı HMAC-SHA256 el sıkışması, her çerçevede bir MAC, el sıkışma ve çerçeve boyutlarında sınırlar.
- UDP keşfi isteğe bağlıdır (`--discovery`, `--discovery-port`) ve yanıtlar yoklamadan büyük değildir; böylece bir çalışan yükseltici olarak kullanılamaz.
- **Kalan sınır:** trafik kimlik doğrulamalıdır ama şifreli değildir; anahtar örgüdeki herkes tarafından paylaşılır; yalnızca geri döngüde denenmiştir.

## Dosyalar, indirmeler ve birleştirmeler

- GGUF ayrıştırması gerçek dosya uzunluğunu alır (`parse_with_len`); belirteçleyici yapımı parça boyutunda sınırı olan bir trie kullanır; kesik ve bozuk dosyalar düşmanca testlerde hata döndürür.
- İndirmeler: commit-SHA sabitleme, boyut tavanları, düz http'ye yönlendirmelerin reddi, anonim `wget` yedeği (belirteç ona asla geçirilmez), SHA-256 denetimleri.
- Birleştirmeler sembolik bağları izlemez ve `--overwrite` verilmedikçe bir çıktının üzerine yazmayı reddeder; şekiller ve aralıklar yazmadan önce denetlenir.
- Görüntü kod çözücüleri ayırmadan önce `Limits` uygular ve deflate genişlemesini sınırlar; WAV okuyucusunda düşmanca dosya sınırları vardır.

## Kod çözme ve doğrulama

- Dilbilgisi, düzenli ifade ve JSON şeması kod çözmenin iş bütçeleri vardır; alıntı kilidi sınırlarla doğrusaldır ve bir sınır onu durdurduğunda `limit_hit` bildirir.
- Makbuzların boyut sınırları vardır; anlık görüntüler anahtarlı bir HMAC ile mühürlenebilir; makbuzlar ve anlık görüntüler SHA-256 zincirleri kullanır.
- İncelemede bulunan doğruluk düzeltmeleri: top-k/top-p sonrası bayat olasılıklar (artık yeniden normalleştirilir), `typ_p` takma adı, sayı işlemede ondalık virgüller, bağlamı aşan ileri bakış sınırları, DeepSeek-V2 grup skoru, nicemlenmiş küme kesinliği (`exact_batch`).

## Yapılmayan ya da doğrulanmayanlar

- Üçüncü taraf denetimi yok, deponun düşmanca testlerinin ötesinde fuzzing kampanyası yok, `corbul serve` için sızma testi yok.
- `ToolStream::push` arabelleğini tekrar tekrar yeniden tarayabilir (`--max-tokens`'a kadar çıktı uzunluğunda ikinci dereceden).
- `GrammarCache` vardır ama CLI tarafından henüz kullanılmaz.
- Bağımlılık lisansları en son commit b496ba5'te `cargo-deny` ile denetlendi.
- CI iş akışları hiç çalışmadı; ARM, macOS ve Windows kod yolları burada yürütülmedi.
