# Bu motoru farklı kılan nedir

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md)

Diğer yerel motorların çoğunda bulunmayan özelliklere dair sade dilde notlar. Her biri ne yaptığını, ona nereden ulaşılacağını ve neyi yapamadığını söyler. Hepsi yalnızca sentetik modellerde denendi; hiçbiri yazarlarca gerçek bir kontrol noktasında (checkpoint) çalıştırılmadı. “`corbul`'da” bugün bir komutun veya bayrağın var olduğu anlamına gelir (`corbul help`); “yalnızca kütüphane” ise komutu olmayan Rust kodu demektir. Bkz. [ENGINE.md](ENGINE.tr.md) ve [QUICKSTART.md](QUICKSTART.tr.md).

## Bütünlük, donanım ve bellek

### LAN mesh

`mesh` modülü. `corbul`'da: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Tek makineye sığmayacak kadar büyük bir model, her bilgisayara bir tane düşecek şekilde katman aralıklarına bölünür. Aralarında yalnızca gizli durum dolaşır. Makineler bir anahtarı paylaştıklarını kanıtlar (karşılıklı HMAC-SHA256), her çerçeve (frame) bir MAC taşır, el sıkışma boyutlarına üst sınır konur, ölen bir çalışan (worker) düşürülür ve katmanları yeniden dağıtılır. Yoğun (dense) f32 logit'leri tek makineyle eşittir. UDP keşfi isteğe bağlıdır: bir çalışan yoklamalara yalnızca `--discovery` veya `--discovery-port` ile başlatıldığında yanıt verir (`--no-discovery` onu zorla kapatır) ve koordinatörün `--discover`'ı bir yoklama yayınlar ve aynı modeli tutan çalışanların yanıtlarını bekler. *Yapamayanlar:* şifreleme (güvenilir bir LAN veya bir VPN kullanın); yalnızca loopback üzerinde denendi; tek makineye göre hız ölçülmedi.

### Katman akışı

`stream_layers` modülü. `corbul`'da: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (kestirimler için). Belleğte küçük bir katman penceresi tutarak ve bir arka plan iş parçacığında önceden getirerek RAM'den büyük yoğun bir modeli çalıştırır. Sonuçlar bellekteki modelle eşittir. *Yapamayanlar:* her belirteç her katmanı okur, bu yüzden hız disk hızıyla sınırlıdır; yalnızca yoğun katmanlar (uzman karışımı modeller bunun yerine yönlendirilmiş uzmanlarını `--ram-budget` ile akıtır).

### Alıntı kilitli atıflar

`quotelock` modülü. `corbul`'da: `--sources FILE` (tekrarlanabilir), `--no-lock`, `--citations FILE`; sunucu `sources` kabul eder ve `POST /v1/quotes/verify` sunar. Kod çözme sırasında « ile » arasındaki metin bir kaynağın birebir pasajı olmalıdır (büyük/küçük harfe, boşluğa, tırnak biçimlerine ve Rumence aksan işaretlerine hoşgörülü); `[S3]«` bir alıntıyı 3. kaynakla sınırlar. Sonra bir doğrulayıcı her alıntıyı sınıflandırır (birebir, yanlış kaynak, kesik, değiştirilmiş, birleştirilmiş, desteksiz) ve alıntıların dışındaki cümleleri puanlar; rapor bir iş sınırına ulaşıldığını söyler (`limit_hit`). *Yapamayanlar:* alıntıların çevresindeki metni doğru kılmak; akış yanıtlarında atıf bloğu bulunmaz.

### Planlayıcı, vali (governor) ve enerji ölçer

`governor` modülü (ve `plan`, `hw`). `corbul`'da: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Yüklemeden önce modelin sığıp sığmadığını, akıp akmadığını, yavaş çalışıp çalışmadığını veya çalışamayacağını, kestirilen bir hızla söyler. Çalışırken vali sıcaklığı, belleği ve pili (Linux) okur ve salınım yapmadan iş parçacığı ve duraklama önerir. *Yapamayanlar:* hızlar kestirimdir (`--calibrate` makinenizi yaklaşık bir saniye ölçer); bir RAPL sayacı okunabilir olmadıkça enerji bir varsayımdır; karbon yoğunluğu (400 g/kWh) bir yer tutucudur.

### KV önbelleği politikaları ve oturum anlık görüntüleri

`kvpolicy`, `snapshot` modülleri. `corbul`'da: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Uzun sohbetleri bir bellek bütçesi içinde tutar (dikkat çukurları (attention sinks), ağır vuranlar (heavy hitters), istem sıkıştırma) ve bir sohbeti sağlama toplamlı bir dosyadan kaydeder veya sürdürür; kaydedilmiş en uzun önek yeniden kullanılır. Anlık görüntüler anahtarlı bir HMAC taşıyabilir. *Yapamayanlar:* çıkarma tasarım gereği kayıplıdır; `--kv-policy` ve `--session` birlikte kullanılamaz; çok uzun sohbetler eğitilmiş bağlamı aşabilir.

### Tekrarlanabilir kip ve makbuzlar

`simd` (anahtar), `receipt` modülleri. `corbul`'da: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Bir makbuz (receipt), modeli (ağırlıkların bir Merkle parmak izi), belirteçleyiciyi, örnekleyici ayarlarını, istemi ve çıktıyı bir karma zinciriyle kaydeder; SHA-256 ve isteğe bağlı bir HMAC anahtarıyla mühürlenir; `replay` onu yeniden çalıştırır. Hasarlı ağırlıklar bir tensöre ve parçaya (chunk) kadar yerelleştirilir. *Yapamayanlar:* HMAC anahtarı veya yeniden çalıştırma olmadan bir yabancıya hiçbir şeyi kanıtlamak (açık anahtarlı imza yok); MoE ve durum uzayı (state-space) modelleri reddedilir; ARM sınanmadı; tekrarlanabilir kip hız pahasına gelir.

### Önce Rumence dil araçları

`lang` modülü. `corbul`'da: `lang detect`, `lang normalize`, `--lang CODE` (sunucuda yok). ș/ț ve ş/ţ'yi normalleştirir, bozuk karakterleri (mojibake) onarır, 27 dili tanır, kod çözme sırasında yabancı yazıları yasaklar (Rumence: ş ţ yok), Rumence sayıları, parayı ve tarihleri biçimlendirir, eksik aksan işaretlerini geri getirir ve her belirsiz sözcüğü işaretler. *Yapamayanlar:* geri getirme yaklaşık 650 biçimlik bir sözlük kullanır ve bir derlemde ölçülmedi; belirsiz sözcükler birkaç bağlam kuralıyla çözülür; dil tanıma yaklaşık beş sözcük gerektirir.

### Belirsizlik analitiği

`confidence` modülü. Yalnızca kütüphane (`confidence_demo` demo örneği). Bir ısı haritası için belirteç, sözcük, cümle ve yanıt başına istatistikler, şeffaf bir halüsinasyon riski sezgiseli, kendi kendine tutarlılık puanları ve kalibrasyon araçları. *Yapamayanlar:* risk puanı bir sezgiseldir, doğruluk dedektörü değildir.

## Test zamanı hesaplaması, ayarlama, bilgi getirme

### Arama ve ileri bakış

`search` modülü. `corbul`'da: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) ve `generate` üzerinde `--lookahead` (`--ngram-min`, `--ngram-max`). Işın (beam) araması, en iyi N (best-of-N), kendi kendine tutarlılık oylaması, bir sohbet ağacı (kütüphane), istem aramalı spekülatif kod çözme. *Yapamayanlar:* ileri bakış yalnızca metin daha önceki metni tekrarladığında yardım eder; best-of-N iyi bir puanlayıcı gerektirir.

### Spekülatif kod çözme

`spec`, `selfspec` modülleri. `corbul`'da: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Aynı açgözlü (greedy) yanıt ve aynı örnekleme dağılımı, daha az tam geçişle; çıktı sonunda görünür. Yalnızca `--temperature`, `--top-k`, `--top-p`; yapılandırılmış çıktı, makbuzlar, oturumlar veya mesh ile birlikte olmaz. *Yapamayanlar:* hızlanma vaat etmek; kendi kendine spekülasyon, başa sarılacak kayan pencere halkaları, sıkıştırılmış önbellekler ve boşaltılmış katmanlar için düz adımlara geri döner.

### Otomatik karma niceleme ve nicelleyici

`autoquant`, `quantize` modülleri. `corbul`'da: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) ve `quantize IN OUT.gguf --type NAME | --recipe FILE`. Her biçimde tensör grubu başına ağırlık hatasını ölçer ve bir boyut bütçesi altında biçimleri seçer (kesin sırt çantası veya açgözlü). *Yapamayanlar:* yanıt kalitesini değil, ağırlık hatasını kestirir; zararların toplandığını varsayar; i-nicelemeler yoktur.

### Yönlendirme vektörleri ve logit merceği

`steer` modülü. `corbul`'da: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). İki istem kümesinden bir yön öğrenir ve ağırlıkları değiştirmeden bunu artık akışa (residual stream) ekler; mercek her katmanın ne kestireceğini gösterir. *Yapamayanlar:* durum uzayı modelleri, yapılandırılmış çıktı, spekülasyon, makbuzlar veya oturumlarla çalışmak; bir ince ayardan (fine-tune) çıkan vektör, aynı şekle sahip bir başkası tarafından kabul edilir.

### Yerel bilgi getirme

`rag` modülü. `corbul`'da: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Rumenceyi bilen parçalama, düz Rust'ta bir HNSW dizini, aksan işareti katlamalı BM25, sıra birleştirme, alıntı kilitli atıfları besleyen `[S1]…` numaralı pasajlar, sağlama toplamlı dosyalar. *Yapamayanlar:* varsayılan gömücü bir karma (hashing) gömücüsüdür (sözcükler ve sözcük parçaları, anlam değil); `--embed-model` üretken bir modelin gizli durumlarını kullanır (zayıf); CLI her çağrıda yeniden dizinler ve düz metin okur, PDF veya Office dosyası okumaz (kütüphanede içe alma yardımcıları vardır).

### Model birleştirme

`merge` modülü. `corbul`'da: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Doğrusal, SLERP, görev aritmetiği, TIES, DARE (tohumlu) ve katman dilimleri, her seferinde bir tensör. Yazmadan önce şekiller ve aralıklar denetlenir; sembolik bağlar izlenmez. *Yapamayanlar:* kaliteyi garanti etmek; yalnızca safetensors ağırlıkları yazar, hiçbir zaman nicelenmiş değil ve `config.json` ile belirteçleyiciyi kendiniz kopyalarsınız.

### Metin filigranı

`watermark` modülü. `corbul`'da: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) ve `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Anahtarlı bir “yeşil liste” önyargısı (bias) ve bir z-skoru dedektörü. *Yapamayanlar:* kanıt vermek; kısa metinler, kod ve alıntılar az sinyal taşır; başka sözcüklerle ifade etme (paraphrase) onu siler; anahtarı olan herkes onu taklit edebilir; işaretin olmaması insan yazarlığını kanıtlamaz.

## Çok kipli (yalnızca kütüphane)

### Görüntü

`vision`, `imageio` modülleri. CLIP/SigLIP tarzı bir kodlayıcı, izdüşümcü (projector), döşeme (tiling) ve gömmeleri bir isteme vermek için bir `Model::forward_segments` kancası; şartnamelerden yazılmış PNG, JPEG (temel ve aşamalı), BMP ve PNM kod çözücüleri, boyut sınırlarıyla. *Yapamayanlar:* `corbul`'dan kullanılmak (yalnızca metin); gerçek hiçbir kontrol noktası çalıştırılmadı.

### Ses

`audio` modülü. WAV okuma ve yazma, yeniden örnekleme, FFT, log-mel özellikleri, ses etkinliği algılama, Whisper düzenli bir çalıştırıcı. *Yapamayanlar:* `corbul`'dan kullanılmak; gerçek hiçbir Whisper kontrol noktası çalıştırılmadı.

## Durum uzayı, melez ve GPU (bkz. ENGINE.md)

`ssm`, `hybrid`, `mla` modülleri ve `companion-engine-gpu` kasası, sınırlarıyla birlikte ENGINE.md içinde anlatılır.
