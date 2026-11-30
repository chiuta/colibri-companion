# Clean-room motor (`companion-engine` ve `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · **Qırımtatarca** · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Diger hüjjetler: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Hal: alpha.** Aşağıdaki er şey kiçik sintetik checkpoint'lerde, tokenizer kaynaq dosyelerinde ve yazılğan nümune metinde sınalğan. **Hugging Face'ten yüklengen eç bir aqiqiy model bu motor ile müelliflerce çalıştırılmağan**, eç bir GPU bunlarnıñ eç birini icra etmegen, ve ARM, macOS ve Windows kod yolları bu yerde çalıştırılmağan. Bir da'vağa ışanmazdan evel "Verified and unverified"ni oqu. `corbul capabilities` aynı çeklemelerni ikilik dosyeniñ özünden bastıra.

## O nedir

Public dosye-format tasvirlerinden ve neşir etilgen makalelerden Rust'ta sıfırdan yazılğan til modelleri içün yerli çıqarım motorı.

| Crate | O nedir |
|---|---|
| `crates/engine` (`companion-engine`) | Kütüphane: dosye formatları, tokenizer, quantizatsiya, ileri keçüvler, örnekleme ve INNOVATIONS.md'deki qoşımça aletler. Çalışqan vaqıt bağlılıqları: yalıñız `serde_json` ve `memmap2`. |
| `crates/engine-cli` (`corbul`) | Komanda satırı ve OpenAI / Ollama / Anthropic-uyumlı yerli server, ic qurulğan veb interfeysi ile. Kütüphaneden ve `serde_json`'dan bağlı. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL yadroları ve olarnıñ CPU taqlidi. Cihaz çalıştırğıçı (`wgpu`, `pollster`) kelişken olaraq ketkizilgen `wgpu` cargo özelligi artında. **`corbul` onıñ üzerinde çalışmay; `--features gpu` ile qurulğanda `corbul doctor` yalıñız onıñ imkân esabatını bastıra.** |

O, JustVugg'nıñ colibri'sini daa da yürgizgen Colibri Companion masaüstü ilâvesinden ayrıdır ve onıñ yerine geçmey. Bu motornı ilâveniñ alternativ arqa ucu olaraq qullanmaq planlaştırılğan, yapılmağan.

## Ne destekley

**Dosyeler.** GGUF v2 ve v3 (başlıq ve tensor cedveli ağırlıqlarğa tiymeden oqula); RAM'den büyük çıqtılar içün aqımlı GGUF yazıcısı; safetensors, tek yaki indeksli parçalı; Hugging Face `config.json`, `tokenizer.json` ve chat şablonları; model yükleyici (`hub` moduli, `curl` vasıtasınen, anonim yedek olaraq `wget` ile; devam ettirüv, SHA-256 tekşerüvleri, commit-sabitlengen yüklemeler, büyüklik tavanları, adiy http'ge yönlendirmelerni reddetüv).

**Quantizatsiya.** Deşifrlene: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tür). Aynı türler içün, ehemiyet-matritsa ağırlıqlaması ve tensor başına reçetelernen kodlayıcılar bar. Ağırlıqlar hafızada quantizatsiyalanğan qala; matritsa–vektor çarpımı bütün matritsanı aslâ kenişletmey. **Desteklenmey:** diger i-quant'lar (IQ1, IQ2, IQ3), olarnıñ baqış kafesleri bu yerde tekrarlanmağan, ve cedvelde olmağan er tür. IQ4_NL ve IQ4_XS format tasvirinden yazılğan ve qol ile quruğan bloklarnen tekşerilgen; başqa bir alet yaratqan eç bir dosye oqulmağan.

**Mimariler.**

| Aile | `corbul`'daki hal |
|---|---|
| Yoğun deşifrleyiciler: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 ve beñzerleri (RMS yaki layer norm, GQA/MQA, lineyniy, Llama-3, YaRN ve LongRoPE ölçeklemeli ve qısmen aylanuvlı RoPE, QK-norm, biaslar, yumşaq çeklemeler, sürüşken pencereler, qapılı yaki adiy MLP) | Yüklene ve çalışa (chat şablonı, serve, barlıq saylavlar) |
| Uzmanlar qarışığı: Mixtral, Qwen-MoE, GGUF yığılğan uzmanlar, ortaq uzmanlar, LRU cache ile diskten aqıtılğan yönlendirilgen uzmanlar | Yüklene ve çalışa |
| Vaziyet-fezalı: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (`ssm` moduli) | `generate` ve `chat` ile **adiy metin devamı** olaraq çalışa: chat şablonı yoq, strukturlı çıqtı yoq, `serve` yoq. GGUF şeklinde RWKV desteklenmey (yalıñız safetensors) |
| Melez: Jamba ve Bamba (`hybrid` moduli) | Vaziyet-fezalı satır kibi. Zamba ve Zamba2 desteklenmey |
| Çoq-başlı gizli diqqat (DeepSeek-V2/V3, Kimi-K2; `mla` moduli) | **Yalıñız kütüphane.** Blok bar ve ic tutarlılıq içün sınalğan, amma `corbul` beñzer modelni cıymay (`corbul capabilities` yoq deye) |
| Körüv kodlayıcısı (ViT, CLIP, SigLIP; `vision` moduli, `imageio` içinde dekoderler) ve söz ön qısmı ile Whisper-qurulışlı çalıştırğıç (`audio` moduli) | **Yalıñız kütüphane.** `corbul` yalıñız metinni qabul ete |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, kodlayıcı-deşifrleyici modeller (T5…), RoBERTa/XLM-R ve diger BERT olmağan kodlayıcılar | Desteklenmey; `corbul` tahmin etmek yerine bunı ayta |
| BERT-ailesi kodlayıcıları (BERT, MiniLM, bge, e5, ms-marco cross-encoder'ler; `bert`, `wordpiece` modulleri) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Yalıñız Hugging Face papkaları. Adiy f64 esasına qarşı tekşerilgen, ve WordPiece tokenizer llama.cpp'niñ BERT esasına qarşı (46 vaqıanıñ 46'sı); eç bir aqiqiy checkpoint çalıştırılmağan |
| Embedding nöqtaları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Çalışa: birleştirilgen soñki gizli vaziyetler (ortalama, soñki yaki ilk), kelişken olaraq birlik uzunlıqta |
| Rerank nöqtaları | 501 ile cevap bere (icra etilmegen) |

**Tokenizer.** Bayt-seviyeli BPE ve SentencePiece-üslüplı modeller, 12 aile içün ön-tokenizer qaideleri, qoşulğan token'ler, bayt yedegi, `tokenizer_config.json`'dan ve GGUF metamalümatından şablonlar. WordPiece (BERT ailesi) `wordpiece` modulinde öz tokenizer'ine saip: Hugging Face `tokenizer.json` ve GGUF `bert` lüğatları, llama.cpp'niñ BERT esasına teñ 46 vaqıanıñ 46'sı.

**Örnekleme.** Temperatura, top-k, top-p, min-p, typical-p, tekrar / mevcutlıq / sıqlıq cezaları, Mirostat 1 ve 2, DRY, XTC, JSON sampler şartnamesi, tohumlı tesadüfiylik; JSON, JSON Schema, muntazam ifade yaki GBNF grammatikası ile çeklengen deşifrleme (düşmancıl grammatika işlemni donduramasın dep iş büdcelari ile); server vasıtasınen logit meyli ve toqtav satırları. Speculative decoding: taslaq model, prompt qarap, öz-speculation (INNOVATIONS.md'ge baq).

**Server.** `corbul serve` `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` ve `/v1/messages/count_tokens` (Anthropic üslübi), Ollama nöqtaları `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, model idaresi `/models`, `/models/load`, `/models/unload`, ve de `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` ve `/` ile `/ui` adreslerindeki veb interfeysni (sekiz til) ofere. Alet çağırışı chat şablonları vasıtasınen desteklene. Embedding yolları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) soñki qatlamnıñ soñki-norma gizli vaziyetlerinden er kirdi içün bir vektor qaytara; beden `input` (bir satır, token id'leri yaki ikisiniñ cedveli; en çoq 64 kirdi ve 65,536 token), `pooling` (`mean` kelişken, `last`, `first`), `normalize` (kelişken true), `dimensions`, `truncate` ve `encoding_format` (`float` yaki `base64`) qabul ete. Olar deşifrleyici modeller içün mebnidir, olarnıñ vektorları qullanışlı, amma tapuv içün oqutılmağan. `--encoder FOLDER` ile (BERT-ailesi papkası) aynı yollar `model` onıñ papka adı olğanda yaki deşifrleyici yüklenmegen olsa o kodlayıcıdan cevap bere, o oqutılğan birleştirüvni qullanıp (`pooling` `cls` yaki `mean` ola bile); `/v1/rerank` ve `/rerank` soñra `documents`'ni `query`ge qarşı cross-encoder ile baalay (`top_n`, `return_documents`). `--encoder`sız rerank yolları 501 ile cevap bere; sınıflandırma başlığı olmağan kodlayıcı 400 ile. Aqımlı cevaplarda alıntı-keltirme bloğı yoq.

**Aparat.** CPU yadroları çalışqan vaqıtta saylana: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon ve neon+dotprod (aarch64); `ENGINE_SIMD` birini mecbur ete. Daimiy ipçik havuzı, aparat ve NUMA tanuvı, ve planlayıcı (`corbul plan`, `corbul doctor`) neniñ RAM'de qalğanını qarar bere. GPU yadroları aslâ GPU'da çalışmağan (aşağığa baq).

## Doğrulıq

- **Yoğun f32 ağırlıqlar:** toplu ve tek-token yolları, mesh, qatlam aqımı ve cache'ler bit-bit aynı logitler bere.
- **Quantizatsiyalanğan ağırlıqlar:** toplu ve tek-token baalav arasında bit-bit aynılıq yalıñız `exact_batch` açıq olğanda doğru. Tekşerüv, öz-speculative tekşerüv turları ve toplulama icracısı onı aça. Adiy prefill daa tez dekvantizatsiya-soñra-plitka yolını qullana ve tek-token baalavdan yalıñız yuvarlaqlav gürültüsi ile farq ete.
- **Tekrarlanuvçı usul** (`--reproducible` yaki `ENGINE_REPRODUCIBLE=1`): sınap bilgen x86 yadro variantları ve ipçik sayıları arasında aynı neticeler. ARM sınalmağan. O tezlikke mal ola.
- Mirostat 1 baalavında lüğat büyüklügini degil, qalğan namzetler sanını qullana (hüjjetlengen farq).

## Tekşerilgen ve tekşerilmegen

| Saha | Hal |
|---|---|
| Sintetik checkpoint'lerde (Linux x86-64) birim, entegratsiya, düşmancıl ve fuzz sınavları. Sanlar er commit ile deñişe; cari sannı `cargo test --workspace` ile çalıştır | Soñki tam çalıştırmada geçti. Düşmancıl ve kesilgen dosyeler hata qaytara. |
| llama.cpp kaynaq dosyelerine qarşı tokenizer, 12 aile | 46 vaqıanıñ 46'sı teñ (kaynaq dosyeler GitHub'tan alınğan; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Yalıñız tokenizer, bütün modeller degil. |
| `corbul` vasıtasınen aqiqiy Hugging Face modeli (er hangi aile) | **Müelliflerce çalıştırılmağan.** Qurma qum qutusı huggingface.co'ğa ulaşa bilmedi. Qolnen çalışqan bir CI işi kiçik bir llama GGUF'ını (`stories260K`) CLI vasıtasınen çalıştıra; o daa çalışmağan |
| llama.cpp-üslüplı Q/K satır almaştırması, GGUF metamalümat variantları | Açıq tasvirlerden icra etilgen; aqiqiy dosyelerde tekşerilmegen |
| Quantizatorlar ve dekvantizatorlar | Qol ile esaplanğan bloklar ve devir-keri aylanuvlar; başqa aletler yazğan dosyelerge qarşı qıyaslanmağan |
| GPU icrası | **Çalışmağan.** Yadrolar yalıñız `naga` ve Rust taqlidi ile tekşerilgen; `corbul` olarnı qullanmay |
| ARM / NEON, macOS, Windows | **Bu yerde çalışmağan.** Tanuvlar yazılğan nümune metinde sınalğan. CI workflow'ınıñ olar içün matritsası bar, amma aslâ çalışmağan |
| Mamba, RWKV, Jamba/Bamba, MLA, körüv, ses | Yalıñız ic tutarlılıq sınavları; eç bir aqiqiy checkpoint qullanılmağan |
| Mesh | Yalıñız loopback; tasdıqlana, şifrelenmey; tezlik ölçüvi yoq |
| Tezlik | **Işanılır sanlar yoq.** Qurma maşinasında eki ortaq yadro bar edi. Avtopilot tezlikleri tahmin |
| Bağlılıq lisenziyaları | b496ba5 commit'inde `cargo-deny` ile tekşerilgen; soñraki deñişiklikler tekrar tekşerilmegen |
| Hüjjetlerniñ tercimeleri | Maşina yardımlı; daa ana tilli tekşerüv yoq |

## Ortam deñişkenleri

| Deñişken | Tesir |
|---|---|
| `COLIBRI_THREADS` | Ümumiy ipçik havuzınıñ büyüklügi (kelişken: qullanılışlı yadrolar). Evel kütüphane tarafından oqula |
| `ENGINE_SIMD` | Yadro variantını ad ile mecbur et (benchmark'lar, hata esabatları) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` yaki `on`: tekrarlanuvçı usul başından |
| `ENGINE_BACKEND` | `cpu`, `gpu` yaki `auto` (qoyulmağan = auto). `corbul` er ekisinde de CPU'da çalışa |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | GPU crate'i içün adapter saylavı: indeks, grafika API'si, yazılım adapterine izin. `corbul` tarafından qullanılmay |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Qapalı depositoriyler içün erişim token'ı (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Hugging Face hostınıñ aynası |
| `CORBUL_TOKEN` | `corbul serve`'niñ ortaq bearer token'ı (`--token` ile aynı) |
| `CORBUL_MESH_KEY` | `worker` ve `--workers`/`--discover` içün mesh açarı (`--key` ile aynı) |
| `CORBUL_CONFIG_DIR` | `POST /api/create` yarattığı Modelfile'lerniñ saqlanğan yeri (`--config-dir` ile aynı; kelişken `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Windows'ta aparat tanuvı tarafından oqula; siz qoymaysıñız |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Sınav toplamı idaresi: lüğat papkası, aileler çeklevi, atlanğan sınavnı muvafaqiyetsiz etmek, yoq `curl`/`wget`'ni muvafaqiyetsiz etmek, altın heşlerni tekrar yaratmaq, düşmancıl çalıştırma büyüklügi |

## Clean-room beyanı

Bu motor yazılğanda colibri, llama.cpp yaki başqa er hangi çıqarım motorınıñ kodı oqulmadı ve köçürilmedi. Formatlar ve algoritmalar açıq şartnamelerden, makalelerden ve dosye qurulışlarından kele. Kodnı yazğan model beñzer proyektlerni de içine ala bilgen açıq metin üzerinde oqutılğan; usul ve onıñ çeklemeleri içün [CLEANROOM.md](CLEANROOM.md)'ge baq.

## Diger yerli motorlar ile qıyas

Baş-başa eç bir benchmark çalıştırmadıq, şuña köre bu yerde tezlik yaki keyfiyet da'valarımız yoq.

- Yerleşken motorlar (llama.cpp, Ollama, mistral.rs, vLLM) binlerce aqiqiy checkpoint'te çalıştırılğan, çalışqan GPU arqa uçlarına saip, daa çoq mimariyanı ve i-quant'lar da dail quantizatsiya formatlarını qapsay ve körüv modellerni işley. Bu motorda bunlarnıñ eç birisiniñ dellili daa yoq. Belli bir büyük modelde bugün çalışqan bir şey kerek olsa, olardan birini qullan.
- Bu motor neni farqlı yapmağa tırışa: ic qurulğan bütünlik aletleri (alıntı qulüplı keltirmeler, makbuzlı tekrarlanuvçı usul, şübe tahlili, çöküv yerine "bu çalışmaycaq" deyip aytqan planlayıcı), romence evelki til aletleri, RAM'iñizden yaki maşinañızdan büyük modeller, eki kütüphane bağlılığı olğan kiçik Rust kod bazası, ve yalıñız müsaadeli lisenziyalar.

## Kütüphane haritası

Formatlar ve yüklev: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeller: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Çalışqan vaqıt: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Ayrıt imkânlar: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Sınav-vaqıtı esaplavı, ayarlav, tapuv: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Çoq vasıtalı: `vision`, `audio`. Bunlardan qaysılarına `corbul`'nıñ ulaşqanı INNOVATIONS.md'de sanalğan; kütüphane API'leri daa deñiştirile bile.
