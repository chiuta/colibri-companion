# Küçültülmüş paketler ve önbellek eşlemeleri

Bağlam paketlerinin ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), yalnızca corbul motoru; sıfırdan yazılmış, özgün kod) iki uzantısı.

## Küçültülmüş paketler

Metinler ve soru birlikte modelin penceresine sığmadığında paketler reddedilir. Küçültmeyle ise bunun yerine kısaltılırlar: `corbul packs --shrink auto` (yalnızca gerektiği kadar küçült) ya da `--shrink R` (her paketin satırlarının yaklaşık `R` oranını, 0,1 ile 1 arasında, her zaman koru). Aynısı `/v1/packs/complete` için `"shrink": "auto"` (ya da bir sayı) alanı için de geçerlidir; yanıt bu durumda nelerin küçültüldüğünü listeler (`"shrunk"`).

Nasıl: bir paketin son `--shrink-window` belirteci (varsayılan 16) yeniden okunur ve korunacak satırlar için oy kullanır (SnapKV); ilk satırlar her zaman korunur (dikkat orada birikir); kalan değerler yeniden uydurulur ([KV-FIT.md](KV-FIT.md); `--no-refit` bunu kapatır). Korunan anahtarlar daha sonra yeni yuvalarının konumlarına döndürülür; böylece paket *tam olarak kısaltılmış metninin önbelleği* olur: diğer her paket gibi eklenebilir ve onarılabilir ve tam onarımla yanıt, kısaltılmış metnin düz bir ön doldurmasına eşit olur. İlk `--shrink-skip` metin (varsayılan 1, normalde yönergeler) bütün bırakılır. Küçültme, paketler bir araya getirilirken olur; raf tam paketleri saklar.

Colibri Companion'da: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Sınırlar: bilgi kaybolur, ne kadarı modele ve metne bağlıdır (`corbul kvfit` ya da *Measure cache shrinking…* penceresiyle ölçün); kayan pencereli katmanları olan modeller, Q8 önbellekleri ve hızlandırıcı önbellekleri reddedilir; metinler küçültülebilir her metin çıkarılsa bile sığmıyorsa istek başarısız olur. Şimdiye kadar yalnızca küçük rastgele modellerde denenmiştir.

## Farklı modeller arasında önbellek eşlemeleri

Bir modelin yazdığı paket başka bir model için işe yaramaz. İkisi aynı belirteçleyiciyi paylaşıyorsa, *aynı belirteçler* için önbellek satırları ilişkilendirilebilir: `corbul map-fit SRC DST --text FILE --out MAP`, metni iki modelle okur ve her katman için SRC'nin anahtar ve değer satırlarından DST'ninkilere doğrusal bir eşleme (ortalamalı, ridge en küçük kareler) uydurur. Anahtarlar konumları olmadan karşılaştırılır (0'a geri döndürülür ve girişte yeniden döndürülür); böylece dönüş tabloları ve kafa boyutları farklı olabilir; katmanlar göreli derinliğe göre eşleştirilir. Uydurmanın dışında bırakılan satırlardaki hatayı, ortalamayı tahmin etmenin hatasının yanında yazdırır ve eşleme daha iyi değilse uyarır.

`corbul map-check SRC DST --map MAP --text FILE --question Q`, metni SRC tarafından yazılmış iki pakete böler, bunları eşleme aracılığıyla DST'ye getirir ve üç yoldan yanıtlar: DST'nin kendi tam ön doldurması (gerçek), olağan onarımlı eşlenmiş önbellek (`--tolerance`, varsayılan 0,02) ve onarımsız eşlenmiş önbellek. Yeniden hesaplanan satırları ve her yanıtın gerçeğe ne kadar uzak olduğunu yazdırır.

Eşlenmiş bir satır yalnızca bir tahmindir: içe aktarılan satırlar yaklaşık olarak işaretlenir ve onarım gerektiği kadarını yeniden hesaplar (tolerans 0 ile hepsini, ki bu düz bir ön doldurmaya eşittir). Kötü bir eşleme bu nedenle zamana mal olur, doğruluğa asla. Kütüphane giriş noktası `ctxpack::compose_mapped`'dir.

Sınırlar: belirteçleyiciler aynı kimlikleri vermelidir (denetlenir, aksi hâlde hiçbir şey uydurulmaz); eşleme tek bir model çifti içindir (parmak izleri denetlenir); boyutu `kd × kd' × layers × 8` bayttır; uydurma, kalibrasyon satırlarını bellekte tutar (`--rows`, varsayılan 1024). İlgisiz modellerin önbellekleri arasındaki doğrusal bir eşleme çok iyi olmayabilir; çiftiniz için işe yarayıp yaramadığı ancak ölçülerek anlaşılabilir. Henüz sunucuda ya da Companion'da yok ve gerçek bir model çiftinde hiçbir şey ölçülmedi.
