# Küçültülmüş paketler ve önbellek haritaları

Bağlam paketlerinin iki uzantısı ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), yalnızca corbul motoru; temiz oda, özgün kod).

## Küçültülmüş paketler

Metinler ve soru birlikte modelin penceresine sığmadığında paketler reddedilir. Küçültmeyle bunun yerine kısaltılırlar: `corbul packs --shrink auto` (yalnızca gerektiği kadar küçült) veya `--shrink R` (her zaman yaklaşık `R` kesrini tut, her paketin satırlarının 0,1 ile 1'i arası). Aynısı `/v1/packs/complete` isteğinin `"shrink": "auto"` (veya bir sayı) alanı için de geçerlidir; yanıt bu durumda nelerin küçültüldüğünü listeler (`"shrunk"`).

Nasıl: bir paketin son `--shrink-window` token'ı (varsayılan 16) yeniden okunur ve tutulacak satırlar için oy kullanır (SnapKV); ilk satırlar her zaman tutulur (dikkat orada birikir); kalan değerler yeniden uydurulur ([KV-FIT.md](KV-FIT.md); `--no-refit` bunu kapatır). Tutulan anahtarlar sonra yeni yuvalarının konumlarına döndürülür; böylece paket *kısaltılmış metninin tam önbelleği* olur: diğer paketler gibi eklenebilir ve onarılabilir ve tam onarımla yanıt, kısaltılmış metnin düz bir ön doldurmasına (prefill) eşit olur. İlk `--shrink-skip` metin (varsayılan 1, normalde talimatlar) bütün bırakılır. Küçültme paketler bir araya getirilirken yapılır; raf tam paketleri tutar.

Colibri Companion'da: *Belgeler → Bağlam paketleri (corbul)* → *Çok uzun metinleri küçült*.

Sınırlar: bilgi kaybolur, ne kadar olduğu modele ve metne bağlıdır (bunu `corbul kvfit` ile veya *Önbellek küçültmeyi ölç…* penceresiyle ölçün); kayan pencereli katmanları olan modeller, Q8 önbellekleri ve hızlandırıcı önbellekleri reddedilir; metinler küçültülebilir her metin çıkarılsa bile sığmıyorsa istek başarısız olur. Şimdiye dek yalnızca küçük rastgele modellerde denendi.

## Farklı modeller arasında önbellek haritaları

Bir modelin yazdığı paket başka bir modele işe yaramaz. İkisi aynı belirteçleyiciyi (tokenizer) paylaşıyorsa, *aynı token'lar* için önbellek satırları ilişkilendirilebilir: `corbul map-fit SRC DST --text FILE --out MAP` metni her iki modelle okur ve katman başına, SRC'nin anahtar ve değer satırlarından DST'ninkilere doğrusal bir harita (ortalamalı sırt en küçük kareler) uydurur. Anahtarlar konumları olmadan karşılaştırılır (0'a geri döndürülür ve girişte yeniden döndürülür); bu yüzden döner tablolar ve kafa boyutları farklı olabilir; katmanlar göreli derinliğe göre eşlenir. Uydurmanın dışında tutulan satırlardaki hatayı, ortalamayı tahmin etmenin hatasının yanında yazdırır ve harita daha iyi değilse uyarır.

`corbul map-check SRC DST --map MAP --text FILE --question Q` metni SRC'nin yazdığı iki pakete böler, bunları haritadan geçirerek DST'ye getirir ve üç yolla yanıt verir: DST'nin kendi tam ön doldurması (gerçek), olağan onarımlı eşlenmiş önbellek (`--tolerance`, varsayılan 0,02) ve onarımsız eşlenmiş önbellek. Yeniden hesaplanan satırları ve her yanıtın gerçeğe ne kadar uzak olduğunu yazdırır.

Eşlenmiş bir satır yalnızca bir tahmindir: içe alınan satırlar yaklaşık olarak işaretlenir ve onarım gerektiği kadarını yeniden hesaplar (tolerans 0 ise hepsini, ki bu düz bir ön doldurmaya eşittir). Kötü bir harita bu yüzden zamana mal olur, doğruluğa asla. Kütüphane giriş noktası `ctxpack::compose_mapped`'dir.

Sınırlar: belirteçleyiciler aynı kimlikleri vermelidir (denetlenir, aksi hâlde hiçbir şey uydurulmaz); harita tek bir model çifti içindir (parmak izleri denetlenir); boyutu `kd × kd' × layers × 8` bayttır; uydurma kalibrasyon satırlarını bellekte tutar (`--rows`, varsayılan 1024). İlgisiz modellerin önbellekleri arasındaki doğrusal bir harita pekâlâ kötü olabilir; çiftiniz için kârlı olup olmadığı yalnızca ölçülerek anlaşılır. Henüz sunucuda veya Companion'da yoktur ve gerçek bir model çiftinde hiçbir şey ölçülmedi.
