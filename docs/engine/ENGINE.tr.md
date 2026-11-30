# Sıfırdan yazılmış motor (`companion-engine` ve `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · **Türkçe** · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Diğer belgeler: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Durum: alfa.** Aşağıdakilerin hepsi küçük sentetik kontrol noktalarında, belirteçleyici başvuru dosyalarında ve kaydedilmiş örnek metinlerde denendi. **Yazarlar, Hugging Face'ten indirilmiş hiçbir gerçek modeli bu motordan geçirmedi**, hiçbir GPU bunların hiçbirini yürütmedi ve ARM, macOS ve Windows kod yolları burada çalıştırılmadı. Bir iddiaya güvenmeden önce "Doğrulananlar ve doğrulanmayanlar" bölümünü okuyun. `corbul capabilities` aynı sınırları ikili dosyanın kendisinden yazdırır.

## Nedir

Dil modelleri için, kamuya açık dosya biçimi tanımlarından ve yayımlanmış makalelerden sıfırdan Rust'ta yazılmış yerel bir çıkarım motoru.

| Kasa | Nedir |
|---|---|
| `crates/engine` (`companion-engine`) | Kütüphane: dosya biçimleri, belirteçleyici, nicemleme, ileri geçişler, örnekleme ve INNOVATIONS.md içindeki ek araçlar. Çalışma zamanı bağımlılıkları: yalnızca `serde_json` ve `memmap2`. |
| `crates/engine-cli` (`corbul`) | Komut satırı ve yerleşik web arayüzü olan, OpenAI / Ollama / Anthropic uyumlu yerel bir sunucu. Kütüphaneye ve `serde_json`'a bağlıdır. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL çekirdekleri ve bunların bir CPU öykünmesi. Aygıt çalıştırıcısı (`wgpu`, `pollster`), varsayılan olarak kapalı olan `wgpu` cargo özelliğinin arkasındadır. **`corbul` onun üzerinde çalışmaz; `--features gpu` ile derlendiğinde `corbul doctor` yalnızca yetenek raporunu yazdırır.** |

JustVugg'ın colibri'sini hâlâ süren Colibri Companion masaüstü uygulamasından ayrıdır ve onun yerini almaz. Bu motoru uygulamanın alternatif bir arka ucu olarak kullanmak planlanmıştır, yapılmamıştır.

## Neleri destekler

**Dosyalar.** GGUF v2 ve v3 (başlık ve tensör tablosu ağırlıklara dokunmadan okunur); RAM'den büyük çıktılar için akışlı bir GGUF yazıcısı; safetensors, tek ya da bir dizinle parçalı; Hugging Face `config.json`, `tokenizer.json` ve sohbet şablonları; bir model indirici (`hub` modülü, `curl` aracılığıyla, anonim bir yedek olarak `wget`; sürdürme, SHA-256 denetimleri, commit'e sabitlenmiş indirmeler, boyut tavanları, düz http'ye yönlendirmelerin reddi).

**Nicemleme.** Kod çözülenler: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tür). Aynı türler için, önem matrisi ağırlıklandırması ve tensör başına tariflerle kodlayıcılar vardır. Ağırlıklar bellekte nicemlenmiş kalır; matris–vektör çarpımı tüm matrisi asla açmaz. **Desteklenmeyenler:** arama ızgaraları burada yeniden üretilmeyen diğer i-nicemlemeler (IQ1, IQ2, IQ3) ve listede olmayan her tür. IQ4_NL ve IQ4_XS biçim tanımından yazıldı ve elle yapılmış bloklarla denetlendi; başka bir araçla yapılmış hiçbir dosya okunmadı.

**Mimariler.**

| Aile | `corbul` içindeki durum |
|---|---|
| Yoğun kod çözücüler: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 ve benzerleri (RMS ya da katman normu, GQA/MQA, doğrusal, Llama-3, YaRN ve LongRoPE ölçekli ve kısmi dönüşlü RoPE, QK-norm, ek terimler, yumuşak sınırlama, kayan pencereler, kapılı ya da düz MLP) | Yüklenir ve çalışır (sohbet şablonu, serve, tüm seçenekler) |
| Uzman karışımı: Mixtral, Qwen-MoE, GGUF yığılmış uzmanlar, paylaşılan uzmanlar, LRU önbellekli diskten akıtılan yönlendirilmiş uzmanlar | Yüklenir ve çalışır |
| Durum uzayı: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (`ssm` modülü) | `generate` ve `chat` tarafından **düz metin devamı** olarak çalıştırılır: sohbet şablonu yok, yapılandırılmış çıktı yok, `serve` yok. GGUF biçiminde RWKV desteklenmez (yalnızca safetensors) |
| Melez: Jamba ve Bamba (`hybrid` modülü) | Durum uzayı satırıyla aynı. Zamba ve Zamba2 desteklenmez |
| Çok kafalı örtük dikkat (DeepSeek-V2/V3, Kimi-K2; `mla` modülü) | **Yalnızca kütüphane.** Blok vardır ve iç tutarlılık için denenmiştir, ancak `corbul` böyle bir modeli bir araya getirmez (`corbul capabilities` hayır der) |
| Görü kodlayıcısı (ViT, CLIP, SigLIP; `vision` modülü, kod çözücüler `imageio` içinde) ve konuşma ön ucu artı bir Whisper düzeni çalıştırıcısı (`audio` modülü) | **Yalnızca kütüphane.** `corbul` yalnızca metin kabul eder |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, kodlayıcı-kod çözücü modeller (T5…), RoBERTa/XLM-R ve BERT olmayan diğer kodlayıcılar | Desteklenmez; `corbul` tahmin etmek yerine bunu söyler |
| BERT ailesi kodlayıcılar (BERT, MiniLM, bge, e5, ms-marco çapraz kodlayıcılar; `bert`, `wordpiece` modülleri) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Yalnızca Hugging Face klasörleri. Düz bir f64 başvurusuna karşı ve WordPiece belirteçleyicisi llama.cpp'nin BERT başvurusuna karşı denetlendi (46 örneğin 46'sı); gerçek bir kontrol noktası çalıştırılmadı |
| Gömme uç noktaları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Çalışır: havuzlanmış son gizli durumlar (ortalama, son ya da ilk), varsayılan olarak birim uzunlukta |
| Yeniden sıralama uç noktaları | 501 yanıtlar (uygulanmadı) |

**Belirteçleyici.** Bayt düzeyinde BPE ve SentencePiece tarzı modeller, 12 aile için ön belirteçleme kuralları, eklenmiş belirteçler, bayt yedeği, `tokenizer_config.json` ve GGUF üst verisinden şablonlar. WordPiece (BERT ailesi) `wordpiece` modülünde kendi belirteçleyicisine sahiptir: Hugging Face `tokenizer.json` ve GGUF `bert` sözlükleri, llama.cpp'nin BERT başvurusuna eşit 46 örneğin 46'sı.

**Örnekleme.** Sıcaklık, top-k, top-p, min-p, typical-p, tekrar / varlık / sıklık cezaları, Mirostat 1 ve 2, DRY, XTC, bir JSON örnekleyici belirtimi, tohumlu rastgelelik; JSON, JSON Şeması, düzenli ifade ya da GBNF dilbilgisi ile kısıtlı kod çözme (düşmanca bir dilbilgisinin işlemi kilitleyememesi için iş bütçeleriyle); sunucu üzerinden logit eğilimi ve durdurma dizeleri. Spekülatif kod çözme: taslak model, istem arama, öz-spekülasyon (bkz. INNOVATIONS.md).

**Sunucu.** `corbul serve`, `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` ve `/v1/messages/count_tokens` (Anthropic tarzı), Ollama uç noktaları `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, model yönetimi `/models`, `/models/load`, `/models/unload`, ayrıca `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` ve `/` ile `/ui` adresindeki web arayüzünü (sekiz dilde) sunar. Araç çağırma sohbet şablonları üzerinden desteklenir. Gömme yolları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`), son katmanın son normlanmış gizli durumlarından girdi başına bir vektör döndürür; gövde `input` (bir dize, belirteç kimlikleri ya da ikisinden birinin listesi; en fazla 64 girdi ve 65.536 belirteç), `pooling` (`mean` varsayılan, `last`, `first`), `normalize` (varsayılan true), `dimensions`, `truncate` ve `encoding_format` (`float` ya da `base64`) alır. Kod çözücü modeller için tasarlanmıştır; vektörleri kullanılabilirdir ama getirme için eğitilmemiştir. `--encoder FOLDER` ile (bir BERT ailesi klasörü) `model` onun klasör adı olduğunda ya da hiçbir kod çözücü yüklü olmadığında aynı yollar o kodlayıcıdan yanıt verir ve eğitildiği havuzlamayı kullanır (`pooling` `cls` ya da `mean` olabilir); `/v1/rerank` ve `/rerank` sonra `documents` öğelerini `query` karşısında bir çapraz kodlayıcıyla puanlar (`top_n`, `return_documents`). `--encoder` olmadan yeniden sıralama yolları 501 yanıtlar; sınıflandırma başlığı olmayan bir kodlayıcı 400 yanıtlar. Akışlı yanıtlar alıntı atıf bloğu taşımaz.

**Donanım.** CPU çekirdekleri çalışma zamanında seçilir: skaler, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon ve neon+dotprod (aarch64); `ENGINE_SIMD` birini zorlar. Kalıcı bir iş parçacığı havuzu, donanım ve NUMA algılama ve bir planlayıcı (`corbul plan`, `corbul doctor`) neyin RAM'de kalacağına karar verir. GPU çekirdekleri hiçbir GPU'da çalışmadı (aşağıya bakın).

## Kesinlik

- **Yoğun f32 ağırlıklar:** toplu ve tek belirteçli yollar, örgü, katman akışı ve önbellekler bit özdeş logitler verir.
- **Nicemlenmiş ağırlıklar:** toplu ve tek belirteçli değerlendirme arasında bit özdeşliği yalnızca `exact_batch` açıkken geçerlidir. Doğrulama, öz-spekülatif doğrulama turları ve toplulaştırma yürütücüsü onu açar. Olağan ön doldurma daha hızlı bir nicemlemeyi-aç-sonra-döşe yolu kullanır ve tek belirteçli değerlendirmeden yalnızca yuvarlama gürültüsüyle ayrılır.
- **Yeniden üretilebilir kip** (`--reproducible` ya da `ENGINE_REPRODUCIBLE=1`): sınayabildiğimiz x86 çekirdek çeşitleri ve iş parçacığı sayıları arasında özdeş sonuçlar. ARM sınanmadı. Hızdan yer.
- Mirostat 1, tahmininde sözcük dağarcığı boyutunu değil kalan aday sayısını kullanır (belgelenmiş sapma).

## Doğrulananlar ve doğrulanmayanlar

| Alan | Durum |
|---|---|
| Sentetik kontrol noktalarında birim, bütünleştirme, düşmanca ve fuzz testleri (Linux x86-64). Sayılar her commit ile değişir; güncel sayı için `cargo test --workspace` çalıştırın | Son tam çalıştırmada geçiyor. Düşmanca ve kesik dosyalar hata döndürür. |
| Belirteçleyicinin llama.cpp başvuru dosyalarına karşı denetimi, 12 aile | 46 örneğin 46'sı eşit (başvuru dosyaları GitHub'dan alındı; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Yalnızca belirteçleyici, tüm modeller değil. |
| `corbul` üzerinden gerçek Hugging Face modeli (herhangi bir aile) | **Yazarlarca çalıştırılmadı.** Derleme korumalı alanı huggingface.co'ya erişemedi. Elle başlatılan bir CI işi küçük bir llama GGUF'unu (`stories260K`) CLI'dan geçirir; henüz çalışmadı |
| llama.cpp tarzı Q/K satır permütasyonu, GGUF üst veri çeşitleri | Kamuya açık tanımlardan uygulandı; gerçek dosyalarda denetlenmedi |
| Nicemleyiciler ve nicemleme açıcılar | Elle hesaplanmış bloklar ve gidiş-dönüşler; başka araçlarca yazılmış dosyalarla karşılaştırılmadı |
| GPU yürütmesi | **Çalıştırılmadı.** Çekirdekler yalnızca `naga` ve bir Rust öykünmesiyle doğrulanır; `corbul` onları kullanmaz |
| ARM / NEON, macOS, Windows | **Burada çalıştırılmadı.** Yoklamalar kaydedilmiş örnek metinde sınanır. CI iş akışında bunlar için bir matris vardır ama hiç çalışmadı |
| Mamba, RWKV, Jamba/Bamba, MLA, görü, ses | Yalnızca iç tutarlılık testleri; gerçek kontrol noktası kullanılmadı |
| Örgü | Yalnızca geri döngü; kimlik doğrulamalı, şifreli değil; hız ölçümü yok |
| Hız | **Güvenilir sayı yok.** Derleme makinesinin iki paylaşımlı çekirdeği vardı. Otopilot hızları tahmindir |
| Bağımlılık lisansları | Commit b496ba5'te `cargo-deny` ile denetlendi; sonraki değişiklikler yeniden denetlenmedi |
| Belge çevirileri | Makine destekli; henüz anadil incelemesi yok |

## Ortam değişkenleri

| Değişken | Etki |
|---|---|
| `COLIBRI_THREADS` | Genel iş parçacığı havuzunun boyutu (varsayılan: kullanılabilir çekirdekler). Önce kütüphane tarafından okunur |
| `ENGINE_SIMD` | Bir çekirdek çeşidini adıyla zorlar (kıyaslamalar, hata raporları) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` ya da `on`: baştan yeniden üretilebilir kip |
| `ENGINE_BACKEND` | `cpu`, `gpu` ya da `auto` (ayarsız = auto). `corbul` her iki durumda da CPU'da çalışır |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | GPU kasası için bağdaştırıcı seçimi: dizin, grafik API'si, yazılım bağdaştırıcısına izin ver. `corbul` tarafından kullanılmaz |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Kısıtlı depolar için erişim belirteci (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Hugging Face ana makinesinin yansısı |
| `CORBUL_TOKEN` | `corbul serve` için paylaşılan taşıyıcı belirteç (`--token` ile aynı) |
| `CORBUL_MESH_KEY` | `worker` ve `--workers`/`--discover` için örgü anahtarı (`--key` ile aynı) |
| `CORBUL_CONFIG_DIR` | `POST /api/create` ile oluşturulan Modelfile'ların tutulduğu yer (`--config-dir` ile aynı; varsayılan `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Windows'ta donanım yoklaması tarafından okunur; siz ayarlamazsınız |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Test paketi denetimleri: sözcük dağarcığı klasörü, aileleri kısıtla, atlanan bir testi başarısız say, eksik `curl`/`wget`'i başarısız say, altın özetleri yeniden üret, düşmanca çalıştırmanın boyutu |

## Clean-room beyanı

Bu motor yazılırken colibri, llama.cpp ya da başka hiçbir çıkarım motorundan kod okunmadı ya da kopyalanmadı. Biçimler ve algoritmalar kamuya açık belirtimlerden, makalelerden ve dosya düzenlerinden gelir. Kodu yazan model, bu tür projeleri içerebilecek kamuya açık metinle eğitildi; süreç ve sınırları için bkz. [CLEANROOM.md](CLEANROOM.md).

## Diğer yerel motorlarla karşılaştırması

Başa baş bir kıyaslama yapmadık, bu yüzden burada hız ya da kalite iddiası yoktur.

- Yerleşik motorlar (llama.cpp, Ollama, mistral.rs, vLLM) binlerce gerçek kontrol noktasında çalıştırıldı, çalışan GPU arka uçlarına sahip, i-nicemlemeler dahil daha fazla mimari ve nicemleme biçimini kapsıyor ve görü modellerini işliyor. Bu motorun henüz bunların hiçbirine dair kanıtı yok. Belirli bir büyük modelde bugün çalışan bir şeye ihtiyacınız varsa onlardan birini kullanın.
- Bu motorun farklı yapmaya çalıştığı: yerleşik bütünlük araçları (alıntı kilitli atıflar, makbuzlu yeniden üretilebilir kip, belirsizlik analitiği, çökmek yerine "bu çalışmaz" diyen bir planlayıcı), önce Rumence dil araçları, RAM'inizden ya da makinenizden büyük modeller, iki kütüphane bağımlılığı olan küçük bir Rust kod tabanı ve yalnızca izin verici lisanslar.

## Kütüphane haritası

Biçimler ve yükleme: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeller: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Çalışma zamanı: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Ayırt edici özellikler: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Test zamanı hesabı, ayarlama, getirme: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Çok kipli: `vision`, `audio`. `corbul`'un bunlardan hangilerine ulaştığı INNOVATIONS.md içinde listelenmiştir; kütüphane API'leri hâlâ değişebilir.
