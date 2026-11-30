# Bu motorun farkı nedir

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · **Türkçe** · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Diğer yerel motorların çoğunda bulunmayan özellikler üzerine sade dille notlar. Her biri ne yaptığını, nereden ulaşılacağını ve neyi yapamayacağını söyler. Hepsi yalnızca sentetik modellerde denendi; yazarlar hiçbirini gerçek bir kontrol noktasında çalıştırmadı. "`corbul` içinde" bugün bir komutun ya da bayrağın var olduğu anlamına gelir (`corbul help`); "yalnızca kütüphane" komutsuz Rust kodu demektir. Bkz. [ENGINE.md](ENGINE.md) ve [QUICKSTART.md](QUICKSTART.md).

## Bütünlük, donanım ve bellek

### LAN örgüsü

`mesh` modülü. `corbul` içinde: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Tek bir makineye sığmayan model, her bilgisayara bir tane düşecek şekilde katman aralıklarına bölünür. Aralarında yalnızca gizli durum dolaşır. Makineler ortak bir anahtara sahip olduklarını kanıtlar (karşılıklı HMAC-SHA256), her çerçeve bir MAC taşır, el sıkışma boyutları sınırlıdır, ölen bir çalışan düşürülür ve katmanları yeniden dağıtılır. Yoğun f32 logitler tek makineye eşittir. UDP keşfi isteğe bağlıdır: bir çalışan yoklamalara yalnızca `--discovery` ya da `--discovery-port` ile başlatıldığında yanıt verir (`--no-discovery` onu kapatmaya zorlar) ve koordinatörün `--discover` seçeneği bir yoklama yayınlar ve aynı modeli tutan çalışanların yanıtlarını bekler. *Yapamaz:* şifreleme (güvenilir bir LAN ya da VPN kullanın); yalnızca geri döngüde denendi; tek makineye göre hız ölçülmedi.

### Katman akışı

`stream_layers` modülü. `corbul` içinde: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (tahminler için). RAM'den büyük yoğun bir modeli, bellekte küçük bir katman penceresi tutarak ve bir arka plan iş parçacığında önceden getirerek çalıştırır. Sonuçlar RAM içindeki modele eşittir. *Yapamaz:* her belirteç her katmanı okur, bu yüzden hız disk hızıyla sınırlıdır; yalnızca yoğun katmanlar (uzman karışımı modeller bunun yerine yönlendirilen uzmanlarını `--ram-budget` ile akıtır).

### Alıntı kilitli atıflar

`quotelock` modülü. `corbul` içinde: `--sources FILE` (yinelenebilir), `--no-lock`, `--citations FILE`; sunucu `sources` kabul eder ve `POST /v1/quotes/verify` sunar. Kod çözme sırasında « ve » arasındaki metin bir kaynağın harfi harfine bir pasajı olmalıdır (büyük/küçük harfe, boşluğa, tırnak biçimlerine ve Rumen aksanlı harflerine toleranslı); `[S3]«` bir alıntıyı 3. kaynakla sınırlar. Bir doğrulayıcı sonra her alıntıyı sınıflandırır (harfi harfine, yanlış kaynak, kesik, değiştirilmiş, birleştirilmiş, desteksiz) ve alıntıların dışındaki cümleleri puanlar; rapor bir iş sınırına ulaşıldığında bunu söyler (`limit_hit`). *Yapamaz:* alıntıların çevresindeki metni doğru yapamaz; akışlı yanıtlar atıf bloğu taşımaz.

### Planlayıcı, vali ve enerji ölçer

`governor` modülü (ve `plan`, `hw`). `corbul` içinde: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Yüklemeden önce modelin sığıp sığmadığını, akıp akmadığını, yavaş çalışıp çalışmadığını ya da hiç çalışamayıp çalışamadığını tahmini bir hızla söyler. Çalışırken vali sıcaklığı, belleği ve bataryayı okur (Linux) ve salınım yapmadan iş parçacıkları ve duraklamalar hakkında öneri verir. *Yapamaz:* hızlar tahmindir (`--calibrate` makinenizi yaklaşık bir saniye süreyle zamanlar); bir RAPL sayacı okunabilir olmadıkça enerji bir varsayımdır; karbon yoğunluğu (400 g/kWh) bir yer tutucudur.

### KV önbelleği ilkeleri ve oturum anlık görüntüleri

`kvpolicy`, `snapshot` modülleri. `corbul` içinde: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Uzun sohbetleri bir bellek bütçesi içinde tutar (dikkat çukurları, ağır vuranlar, istem sıkıştırma) ve bir konuşmayı sağlama toplamlı bir dosyadan kaydeder ya da sürdürür; kaydedilmiş en uzun öneki yeniden kullanır. Anlık görüntüler anahtarlı bir HMAC taşıyabilir. *Yapamaz:* çıkarma tasarım gereği kayıplıdır; `--kv-policy` ve `--session` birleştirilemez; çok uzun sohbetler eğitilmiş bağlamı aşabilir.

### Yeniden üretilebilir kip ve makbuzlar

`simd` (anahtar), `receipt` modülleri. `corbul` içinde: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Bir makbuz modeli (ağırlıkların bir Merkle parmak izi), belirteçleyiciyi, örnekleyici ayarlarını, istemi ve çıktıyı bir özet zinciriyle kaydeder; SHA-256 ve isteğe bağlı bir HMAC anahtarıyla mühürlenir; `replay` onu yeniden çalıştırır. Hasarlı ağırlıklar bir tensöre ve parçaya yerelleştirilir. *Yapamaz:* HMAC anahtarı ya da yeniden çalıştırma olmadan bir yabancıya hiçbir şeyi kanıtlayamaz (açık anahtarlı imza yok); MoE ve durum uzayı modelleri reddedilir; ARM denenmedi; yeniden üretilebilir kip hızdan yer.

### Önce Rumence dil araçları

`lang` modülü. `corbul` içinde: `lang detect`, `lang normalize`, `--lang CODE` (sunucuda yok). ș/ț ve ş/ţ'yi normalleştirir, mojibake'yi onarır, 27 dili tanır, kod çözme sırasında yabancı yazıları yasaklar (Rumence: ş ţ yok), Rumence sayıları, parayı ve tarihleri biçimlendirir, eksik aksanlı harfleri her kuşkulu sözcükte bir işaretle geri getirir. *Yapamaz:* geri getirme yaklaşık 650 biçimlik bir sözlük kullanır ve bir derlemde ölçülmedi; belirsiz sözcükler birkaç bağlam kuralıyla çözülür; dil tanıma yaklaşık beş sözcük gerektirir.

### Belirsizlik analitiği

`confidence` modülü. Yalnızca kütüphane (`confidence_demo` demo örneği). Bir ısı haritası için belirteç, sözcük, cümle ve yanıt başına istatistikler, şeffaf bir halüsinasyon riski sezgiseli, öz tutarlılık skorları ve kalibrasyon araçları. *Yapamaz:* risk skoru bir sezgiseldir, doğruluk dedektörü değil.

## Test zamanı hesabı, ayarlama, getirme

### Arama ve ileri bakış

`search` modülü. `corbul` içinde: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) ve `generate` üzerinde `--lookahead` (`--ngram-min`, `--ngram-max`). Işın araması, best-of-N, öz tutarlılık oylaması, bir konuşma ağacı (kütüphane), istem aramalı spekülatif kod çözme. *Yapamaz:* ileri bakış yalnızca metin daha önceki metni tekrarladığında yardımcı olur; best-of-N iyi bir puanlayıcı gerektirir.

### Spekülatif kod çözme

`spec`, `selfspec` modülleri. `corbul` içinde: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Daha az tam geçişle aynı açgözlü yanıt ve aynı örnekleme dağılımı; çıktı sonda görünür. Yalnızca `--temperature`, `--top-k`, `--top-p`; yapılandırılmış çıktı, makbuzlar, oturumlar ya da örgü ile değil. *Yapamaz:* hız artışı vaat edemez; öz-spekülasyon, taşacak kayan pencere halkaları, sıkıştırılmış önbellekler ve boşaltılmış katmanlar için düz adımlara döner.

### Otomatik karma nicemleme ve nicemleyici

`autoquant`, `quantize` modülleri. `corbul` içinde: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) ve `quantize IN OUT.gguf --type NAME | --recipe FILE`. Her biçimde tensör grubu başına ağırlık hatasını ölçer ve bir boyut bütçesi altında biçimleri seçer (kesin sırt çantası ya da açgözlü). *Yapamaz:* yanıt kalitesini değil ağırlık hatasını tahmin eder; hasarların toplandığını varsayar; i-nicemlemeler yoktur.

### Yönlendirme vektörleri ve logit merceği

`steer` modülü. `corbul` içinde: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). İki istem kümesinden bir yön öğrenir ve ağırlıkları değiştirmeden artık akışa ekler; mercek her katmanın ne tahmin edeceğini gösterir. *Yapamaz:* durum uzayı modelleri, yapılandırılmış çıktı, spekülasyon, makbuzlar ya da oturumlarla çalışamaz; bir ince ayardan gelen vektör aynı şekle sahip bir başkası tarafından kabul edilir.

### Yerel getirme

`rag` modülü. `corbul` içinde: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Rumenceye duyarlı parçalama, düz Rust'ta bir HNSW dizini, aksanlı harf katlamalı BM25, sıra birleştirme, alıntı kilitli atıfları besleyen `[S1]…` numaralı pasajlar, sağlama toplamlı dosyalar. *Yapamaz:* varsayılan gömücü bir özet gömücüsüdür (sözcükler ve sözcük parçaları, anlam değil); `--embed-model` üretken bir modelin gizli durumlarını kullanır (zayıf); CLI her çağrıda yeniden dizinler ve düz metin okur, PDF ya da Office dosyalarını değil (kütüphanede içe alma yardımcıları var).

### Model birleştirme

`merge` modülü. `corbul` içinde: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Doğrusal, SLERP, görev aritmetiği, TIES, DARE (tohumlu) ve katman dilimleri, her seferinde bir tensör. Şekiller ve aralıklar yazmadan önce denetlenir; sembolik bağlar izlenmez. *Yapamaz:* kaliteyi garanti edemez; yalnızca safetensors ağırlıkları yazar, asla nicemlenmiş değil ve `config.json` ile belirteçleyiciyi kendiniz kopyalarsınız.

### Metin damgası

`watermark` modülü. `corbul` içinde: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) ve `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Anahtarlı bir "yeşil liste" eğilimi ve bir z-skoru dedektörü. *Yapamaz:* kanıt veremez; kısa metinler, kod ve alıntılar az sinyal taşır; başka sözcüklerle ifade onu siler; anahtarı olan sahteleyebilir; damga yokluğu insan yazarlığını kanıtlamaz.

## Çok kipli (yalnızca kütüphane)

### Görü

`vision`, `imageio` modülleri. CLIP/SigLIP tarzı bir kodlayıcı, izdüşümcü, döşeme ve gömmeleri bir isteme beslemek için bir `Model::forward_segments` kancası; belirtimlerden yazılmış PNG, JPEG (temel ve aşamalı), BMP ve PNM kod çözücüleri, boyut sınırlarıyla. *Yapamaz:* `corbul`'dan kullanılamaz (yalnızca metin); gerçek bir kontrol noktası çalıştırılmadı.

### Ses

`audio` modülü. WAV okuma ve yazma, yeniden örnekleme, FFT, log-mel özellikleri, ses etkinliği algılama, bir Whisper düzeni çalıştırıcısı. *Yapamaz:* `corbul`'dan kullanılamaz; gerçek bir Whisper kontrol noktası çalıştırılmadı.

## Durum uzayı, melez ve GPU (bkz. ENGINE.md)

`ssm`, `hybrid`, `mla` modülleri ve `companion-engine-gpu` kasası, sınırlarıyla birlikte ENGINE.md içinde anlatılmıştır.
