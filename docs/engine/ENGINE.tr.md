# Temiz oda (clean-room) motoru (`companion-engine` ve `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md)

Diğer belgeler: [INNOVATIONS.md](INNOVATIONS.tr.md) · [QUICKSTART.md](QUICKSTART.tr.md) · [CLEANROOM.md](CLEANROOM.tr.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.tr.md)

**Durum: alfa.** Aşağıdakilerin hepsi küçük sentetik kontrol noktalarında (checkpoint), belirteçleyici (tokenizer) referans dosyalarında ve kaydedilmiş örnek metinlerde denendi. **Hugging Face'ten indirilmiş gerçek hiçbir model, yazarlar tarafından bu motordan geçirilmedi**, bir grafik kartı onu yalnızca bir test kullanıcısının günlüğünde çalıştırdı (RTX 2080: bir Gemma 4 modelinin matrislerinin bir kısmı; CPU'ya göre doğruluk ve hız ölçülmedi) ve ARM, macOS ve Windows kod yolları burada çalıştırılmadı. Bir iddiaya güvenmeden önce “Doğrulananlar ve doğrulanmayanlar” bölümünü okuyun. `corbul capabilities`, aynı sınırları doğrudan ikili dosyanın kendisinden yazdırır.

## Nedir

Dil modelleri için, herkese açık dosya biçimi açıklamalarından ve yayımlanmış makalelerden yola çıkılarak sıfırdan Rust ile yazılmış yerel bir çıkarım motoru.

| Kasa (crate) | Nedir |
|---|---|
| `crates/engine` (`companion-engine`) | Kütüphane: dosya biçimleri, belirteçleyici, niceleme (quantisation), ileri geçişler, örnekleme ve INNOVATIONS.md içindeki ek araçlar. Çalışma zamanı bağımlılıkları: yalnızca `serde_json` ve `memmap2`. |
| `crates/engine-cli` (`corbul`) | Komut satırı ve yerleşik bir web arayüzü olan, OpenAI / Ollama / Anthropic uyumlu yerel bir sunucu. Kütüphaneye ve `serde_json`'a bağlıdır. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL çekirdekleri (kernel) ve bunların bir CPU öykünmesi. Aygıt çalıştırıcısı (`wgpu`, `pollster`), varsayılan olarak kapalı olan `wgpu` cargo özelliğinin arkasındadır. **`corbul`'un yayımlanan sürümleri `--features wgpu` ile derlenir: yoğun modeller ve Gemma 4, büyük matrislerini bir bellek bütçesi içinde (kartın %90'ı, her zaman 1,5 GB boş bırakarak) karta koyar, geri kalanını CPU'da tutar; bu özellik olmadan `corbul doctor` yalnızca yetenek raporunu yazdırır.** |

Colibri Companion masaüstü uygulamasından ayrıdır ve onun yerini almaz; uygulama hâlâ JustVugg'un colibri'sini kullanır. Bu motoru uygulamanın alternatif bir arka ucu olarak kullanmak planlanmıştır, yapılmış değildir.

## Neleri destekler

**Dosyalar.** GGUF v2 ve v3 (başlık ve tensör tablosu, ağırlıklara dokunulmadan okunur); RAM'den büyük çıktılar için akışlı bir GGUF yazıcı; safetensors, tek parça veya bir dizinle parçalı; Hugging Face `config.json`, `tokenizer.json` ve sohbet şablonları; bir model indirici (`hub` modülü, `curl` üzerinden, anonim yedek olarak `wget`; sürdürme, SHA-256 denetimleri, commit'e sabitlenmiş indirmeler, boyut üst sınırları, düz http'ye yönlendirmelerin reddi).

**Niceleme.** Kodu çözülenler: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tür). Aynı türler için kodlayıcılar vardır; önem matrisi ağırlıklandırması ve tensör başına tarifler desteklenir. Ağırlıklar bellekte nicelenmiş kalır; matris–vektör çarpımı tüm matrisi hiçbir zaman açmaz. **Desteklenmeyenler:** arama ızgaraları burada üretilmeyen diğer i-nicelemeler (IQ1, IQ2, IQ3) ve listede olmayan her tür. IQ4_NL ve IQ4_XS biçim açıklamasından yazıldı ve elle yapılmış bloklarla denetlendi; başka bir araçla üretilmiş hiçbir dosya okunmadı.

**Mimariler.**

| Aile | `corbul`'daki durum |
|---|---|
| Yoğun (dense) kod çözücüler: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 ve benzerleri (RMS veya katman normu, GQA/MQA, RoPE (doğrusal, Llama-3, YaRN ve LongRoPE ölçekleme ve kısmi döndürme ile), QK-norm, ek girdiler (bias), yumuşak sınırlama (soft-capping), kayan pencereler, kapılı veya düz MLP) | Yüklenir ve çalışır (sohbet şablonu, serve, tüm seçenekler) |
| Uzman karışımı (mixture of experts): Mixtral, Qwen-MoE, GGUF yığılmış uzmanlar, paylaşılan uzmanlar, LRU önbelleğiyle diskten akıtılan yönlendirilmiş uzmanlar | Yüklenir ve çalışır |
| Durum uzayı (state-space): Mamba-1, Mamba-2, RWKV-6, RWKV-7 (`ssm` modülü) | `generate` ve `chat` ile **düz metin devamı** olarak çalışır: sohbet şablonu yok, yapılandırılmış çıktı yok, `serve` yok. GGUF biçimindeki RWKV desteklenmez (yalnızca safetensors) |
| Melez (hybrid): Jamba ve Bamba (`hybrid` modülü) | Durum uzayı satırıyla aynı. Zamba ve Zamba2 desteklenmez |
| Çok başlı örtük dikkat (multi-head latent attention) (DeepSeek-V2/V3, Kimi-K2; `mla` modülü) | **Yalnızca kütüphane.** Blok vardır ve iç tutarlılık açısından sınanmıştır, ancak `corbul` böyle bir modeli bir araya getirmez (`corbul capabilities` hayır der) |
| Görüntü kodlayıcı (ViT, CLIP, SigLIP; `vision` modülü, kod çözücüler `imageio` içinde) ve konuşma ön ucu ile Whisper düzenli bir çalıştırıcı (`audio` modülü) | **Yalnızca kütüphane.** `corbul` yalnızca metin kabul eder |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, kodlayıcı-kod çözücü modeller (T5…), RoBERTa/XLM-R ve BERT olmayan diğer kodlayıcılar | Desteklenmez; `corbul` tahmin yürütmek yerine bunu söyler |
| BERT ailesi kodlayıcılar (BERT, MiniLM, bge, e5, ms-marco çapraz kodlayıcıları; `bert`, `wordpiece` modülleri) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Yalnızca Hugging Face klasörleri. Düz bir f64 referansına karşı ve WordPiece belirteçleyicisi llama.cpp'nin BERT referansına karşı denetlendi (46 durumun 46'sı); gerçek hiçbir kontrol noktası çalıştırılmadı |
| Gömme (embeddings) uç noktaları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Çalışır: havuzlanmış son gizli durumlar (ortalama, son veya ilk), varsayılan olarak birim uzunlukta |
| Yeniden sıralama (reranking) uç noktaları | 501 yanıtı verir (uygulanmadı) |

**Belirteçleyici.** Bayt düzeyinde BPE ve SentencePiece tarzı modeller, 12 aile için ön belirteçleme kuralları, eklenmiş belirteçler, bayta geri dönüş, `tokenizer_config.json` ve GGUF üst verisinden gelen şablonlar. WordPiece'in (BERT ailesi) `wordpiece` modülünde kendi belirteçleyicisi vardır: Hugging Face `tokenizer.json` ve GGUF `bert` sözcük dağarcıkları, 46 durumun 46'sı llama.cpp'nin BERT referansına eşit.

**Örnekleme.** Sıcaklık, top-k, top-p, min-p, typical-p, tekrar / varlık / sıklık cezaları, Mirostat 1 ve 2, DRY, XTC, bir JSON örnekleyici tanımı, tohumlu rastgelelik; JSON, JSON Schema, düzenli ifade veya GBNF dilbilgisi ile kısıtlı kod çözme (düşmanca bir dilbilgisi süreci kilitleyemesin diye iş bütçeleriyle); sunucu üzerinden logit önyargısı (bias) ve durdurma dizeleri. Spekülatif kod çözme: taslak model, istem araması, kendi kendine spekülasyon (bkz. INNOVATIONS.md).

**Sunucu.** `corbul serve` şunları sunar: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` ve `/v1/messages/count_tokens` (Anthropic tarzı), Ollama uç noktaları `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, model yönetimi `/models`, `/models/load`, `/models/unload`, ayrıca `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` ve `/` ile `/ui` adreslerinde web arayüzü (sekiz dil). Araç çağırma sohbet şablonları üzerinden desteklenir. Gömme yolları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`), son katmanın son normlanmış gizli durumlarından girdi başına bir vektör döndürür; gövde şunları alır: `input` (bir dize, belirteç kimlikleri veya bunlardan birinin listesi; en çok 64 girdi ve 65.536 belirteç), `pooling` (`mean` varsayılan, `last`, `first`), `normalize` (varsayılan true), `dimensions`, `truncate` ve `encoding_format` (`float` veya `base64`). Bunlar kod çözücü modeller için düşünülmüştür; bu modellerin vektörleri kullanılabilir ama bilgi getirme (retrieval) için eğitilmemiştir. `--encoder FOLDER` ile (bir BERT ailesi klasörü), `model` o klasörün adı olduğunda veya hiç kod çözücü yüklü olmadığında aynı yollar o kodlayıcıdan yanıt verir ve eğitildiği havuzlamayı kullanır (`pooling` `cls` veya `mean` olabilir); `/v1/rerank` ve `/rerank` ise `documents` öğelerini `query`'ye karşı bir çapraz kodlayıcıyla puanlar (`top_n`, `return_documents`). `--encoder` olmadan yeniden sıralama yolları 501 yanıtı verir; sınıflandırma başlığı olmayan bir kodlayıcı 400 yanıtı verir. Akış yanıtlarında alıntı bloğu bulunmaz.

**Donanım.** CPU çekirdekleri çalışma zamanında seçilir: skaler, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon ve neon+dotprod (aarch64); `ENGINE_SIMD` birini zorlar. Kalıcı bir iş parçacığı havuzu, donanım ve NUMA algılama ve bir planlayıcı (`corbul plan`, `corbul doctor`) nelerin RAM'de kalacağına karar verir. GPU çekirdekleri hiçbir GPU'da çalışmadı (aşağıya bakın).

## Kesinlik (exactness)

- **Yoğun f32 ağırlıklar:** toplu ve tek belirteçli yollar, mesh, katman akışı ve önbellekler bit bit aynı logit'leri verir.
- **Nicelenmiş ağırlıklar:** toplu ve tek belirteçli değerlendirme arasındaki bit eşitliği yalnızca `exact_batch` açıkken geçerlidir. Doğrulama, kendi kendine spekülatif doğrulama turları ve toplu işlem yürütücüsü bunu açar. Sıradan ön doldurma (prefill) daha hızlı bir aç-sonra-döşe yolu kullanır ve tek belirteçli değerlendirmeden yalnızca yuvarlama gürültüsü kadar farklıdır.
- **Tekrarlanabilir kip** (`--reproducible` veya `ENGINE_REPRODUCIBLE=1`): sınayabildiğimiz x86 çekirdek çeşitleri ve iş parçacığı sayıları arasında aynı sonuçlar. ARM sınanmadı. Hız pahasına gelir.
- Mirostat 1, kestiriminde sözcük dağarcığı boyutunu değil, kalan aday sayısını kullanır (belgelenmiş sapma).

## Doğrulananlar ve doğrulanmayanlar

| Alan | Durum |
|---|---|
| Sentetik kontrol noktalarında birim, bütünleştirme, düşmanca ve fuzz testleri (Linux x86-64). Sayılar her commit'te değişir; güncel sayı için `cargo test --workspace` çalıştırın | Son tam çalıştırmada geçiyor. Düşmanca ve kesik dosyalar hata döndürür. |
| Belirteçleyici, llama.cpp referans dosyalarına karşı, 12 aile | 46 durumun 46'sı eşit (referans dosyaları GitHub'dan alındı; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Yalnızca belirteçleyici, tüm modeller değil. |
| `corbul` üzerinden gerçek bir Hugging Face modeli (herhangi bir aile) | **Yazarlarca çalıştırılmadı.** Derleme ortamı (sandbox) huggingface.co'ya ulaşamadı. Elle başlatılan bir CI işi, CLI üzerinden küçük bir llama GGUF'u (`stories260K`) çalıştırır; henüz çalışmadı |
| llama.cpp tarzı Q/K satır permütasyonu, GGUF üst veri çeşitleri | Herkese açık açıklamalardan uygulandı; gerçek dosyalarda denetlenmedi |
| Nicelleyiciler ve nicelik çözücüler | Elle hesaplanmış bloklar ve gidiş-dönüşler; başka araçların yazdığı dosyalarla karşılaştırılmadı |
| GPU çalıştırması | **Kısmen çalıştırıldı.** Çekirdekleri `naga` ve bir Rust öykünmesi doğrular; `corbul` kartta bir kendi kendine sınamayla başlar ve çekirdeği olmayan matrisler için CPU'ya döner. Bir test kullanıcısının günlüğü (RTX 2080) kartta 329 matrisin 181'ini gösterir; hız, CPU'ya göre doğruluk ve diğer üreticiler doğrulanmadı |
| ARM / NEON, macOS, Windows | **Burada çalıştırılmadı.** Yoklamalar kaydedilmiş örnek metinlerde sınanır. CI iş akışında bunlar için bir matris var ama hiç çalışmadı |
| Mamba, RWKV, Jamba/Bamba, MLA, görüntü, ses | Yalnızca iç tutarlılık testleri; gerçek kontrol noktası kullanılmadı |
| Mesh | Yalnızca loopback; doğrulanmış, şifrelenmemiş; hız ölçümü yok |
| Hız | **Güvenilir sayı yok.** Derleme makinesinin paylaşımlı iki çekirdeği vardı. Otopilot hızları kestirimdir |
| Bağımlılık lisansları | b496ba5 commit'inde `cargo-deny` ile denetlendi; sonraki değişiklikler yeniden denetlenmedi |
| Belgelerin çevirileri | Makine destekli; henüz anadili konuşanlarca gözden geçirilmedi |

## Ortam değişkenleri

| Değişken | Etki |
|---|---|
| `COLIBRI_THREADS` | Genel iş parçacığı havuzunun boyutu (varsayılan: kullanılabilir çekirdekler). Önce kütüphane okur |
| `ENGINE_SIMD` | Bir çekirdek çeşidini adıyla zorlar (kıyaslamalar, hata raporları) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` veya `on`: baştan tekrarlanabilir kip |
| `ENGINE_BACKEND` | `cpu`, `gpu` veya `auto` (ayarsız = auto). `corbul` da okur: `ENGINE_BACKEND=cpu` her şeyi CPU'da tutar (hızları karşılaştırmak veya grafik kartını devre dışı bırakmak için yararlı) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | GPU kasası için bağdaştırıcı seçimi: dizin, grafik API'si, yazılım bağdaştırıcısına izin. `corbul doctor` yetenek raporu tarafından okunur; motorun kendisi bağdaştırıcıyı varsayılan kurallarına göre seçer |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Kapılı (gated) depolar için erişim belirteci (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Hugging Face sunucusunun yansısı (mirror) |
| `CORBUL_TOKEN` | `corbul serve`'ün ortak taşıyıcı (bearer) belirteci (`--token` ile aynı) |
| `CORBUL_MESH_KEY` | `worker` ve `--workers`/`--discover` için mesh anahtarı (`--key` ile aynı) |
| `CORBUL_CONFIG_DIR` | `POST /api/create` ile oluşturulan Modelfile'ların tutulduğu yer (`--config-dir` ile aynı; varsayılan `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Diskte tutulan soru denetim noktalarının klasörü (`--state-dir` ile aynı; uygulama bunu verilerindeki `state` klasörüne ayarlar; boyut sınırı `--state-max`, varsayılan 2 GB). Durumunu yalnızca Gemma 4 kaydeder |
| `CORBUL_PREFILL_DEVICE` | `gpu` veya `cpu`: uzun bir istemi kimin okuyacağı (varsayılan: ilk parçalar ikisinde de ölçülür ve hızlı olan kalır; günlük hangisi olduğunu söyler) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Windows'ta donanım yoklaması tarafından okunur; siz ayarlamazsınız |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Test paketi denetimleri: sözcük dağarcığı klasörü, aileleri kısıtlama, atlanan bir testi başarısız saydırma, eksik `curl`/`wget`'i başarısız saydırma, altın karmaları yeniden üretme, düşmanca çalıştırmanın boyutu |

## Temiz oda beyanı

Bu motor yazılırken colibri'nin, llama.cpp'nin veya başka herhangi bir çıkarım motorunun hiçbir kodu okunmadı ya da kopyalanmadı. Biçimler ve algoritmalar herkese açık şartnamelerden, makalelerden ve dosya düzenlerinden gelir. Kodu yazan model, bu tür projeleri içerebilecek herkese açık metinlerle eğitildi; süreç ve sınırları için [CLEANROOM.md](CLEANROOM.tr.md) belgesine bakın.

## Diğer yerel motorlarla karşılaştırması

Yüz yüze bir kıyaslama (benchmark) yapmadık; bu yüzden burada hız veya kalite iddiası yoktur.

- Yerleşik motorlar (llama.cpp, Ollama, mistral.rs, vLLM) binlerce gerçek kontrol noktasında çalıştırılmıştır, çalışan GPU arka uçları vardır, i-nicelemeler dahil daha çok mimariyi ve niceleme biçimini kapsar ve görüntü modellerini işler. Bu motorun henüz bu kanıtların hiçbiri yok. Belirli bir büyük modelde bugün çalışan bir şeye ihtiyacınız varsa onlardan birini kullanın.
- Bu motorun farklı yapmaya çalıştığı şeyler: yerleşik bütünlük araçları (alıntı kilitli atıflar, makbuzlu tekrarlanabilir kip, belirsizlik analitiği, çökmek yerine “bu çalışmaz” diyen bir planlayıcı), önce Rumence dil araçları, RAM'inizden veya makinenizden büyük modeller, iki kütüphane bağımlılığı olan küçük bir Rust kod tabanı ve yalnızca izin verici lisanslar.
- alpha.26'dan beri motor uzun bir soruyu en çok 256 belirteçlik parçalarla okur, ağır çarpımları ekran kartına verebilir (iki tarafı ölçer ve hızlı olanı tutar; yanlış yanıt veren kart devre dışı bırakılır) ve tekrarlanan soru yeniden okunmasın diye uzun soruların denetim noktalarını diskte saklar. Bunların hiçbiri llama.cpp, Ollama veya LM Studio ile karşılaştırılarak ölçülmedi. Onların ekran kartında okuması (CUDA, Vulkan, ROCm) olgundur ve aynı bilgisayarda daha hızlı olduğu varsayılmalıdır. Kendi bilgisayarınızda ölçmek için `corbul bench model.gguf` çalıştırın.

## Kütüphane haritası

Biçimler ve yükleme: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeller: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Çalışma zamanı: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Ayırt edici özellikler: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Test zamanı hesaplaması, ayarlama, bilgi getirme: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Çok kipli: `vision`, `audio`. `corbul`'un bunlardan hangilerine ulaştığı INNOVATIONS.md içinde listelenir; kütüphane API'leri değişebilir.
