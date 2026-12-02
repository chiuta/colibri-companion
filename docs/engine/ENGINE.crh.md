# Clean-room motor (`companion-engine` ve `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Qırımtatarca**

Diger hüjjetler: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Vaziyet: alfa.** Aşağıdaki er şey kiçik sintetik checkpoint’lerde, tokenizer referans fayllarında ve yazılıp alınğan nümüne metinde sınaldı. **Hugging Face’ten endirilgen real bir model bu motordan müelliflernen çalıştırılmadı**, GPU onı yalñız bir tester’niñ jurnalında çalıştırdı (RTX 2080: Gemma 4 modeliniñ matritsalarınıñ bir qısmı; CPU’ğa köre aniqlıq ve tezlik ölçülmedi), ve ARM, macOS ve Windows kod yolları bu yerde çalıştırılmadı. Bir iddiağa ışanmazdan evel "Verified and unverified"ni oquñız. `corbul capabilities` aynı sıñırlarnı binarniñ öz içinden bastıra.

## Bu nedir

Til modelleri içün yerli bir çıqarım motorı; açıq fayl formatı tariflerinden ve neşir etilgen makalelerden Rust’ta sıfırdan yazılğan.

| Crate | Bu nedir |
|---|---|
| `crates/engine` (`companion-engine`) | Kitaphane: fayl formatları, tokenizer, kvantlaştırma, forward pass’ler, sampling ve INNOVATIONS.md’deki qoşma vastalar. İşleme vaqtı bağımlılıqları: yalñız `serde_json` ve `memmap2`. |
| `crates/engine-cli` (`corbul`) | Komanda satırı ve ic qurulğan veb arayüzlı, OpenAI / Ollama / Anthropic ile sığışqan yerli server. Kitaphanege ve `serde_json`ga bağlı. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL kernel’ler ve olarnıñ CPU emulyatsiyası. Cihaz çalıştırıcısı (`wgpu`, `pollster`) cargo feature `wgpu` artında, kendi ayarında qapalı. **`corbul`niñ çıqarılğan sürümleri `--features wgpu` ile qurula: yoğun ve Gemma 4 modelleri büyük matritsalarını kartağa memorya bütçesi çerçivesinde (kartanıñ 90 %, daima 1,5 GB serbest qaldırıp) yerleştire, qalğanını CPU’da tuta; feature olmasa `corbul doctor` yalñız imkânlar raporunı bastıra.** |

Bu, Colibri Companion masaüstü programmasından ayrıdır ve onı almaştırmay; programma daa JustVugg’nıñ colibri’ni işlete. Bu motornı programmanıñ alternativ arqa qatlamı olaraq qullanmaq planlaştırılğan, yapılmağan.

## Neni destekley

**Fayllar.** GGUF v2 ve v3 (başlıq ve tensor cedveli ağırlıqlarğa tiymeden oqula); RAM’dan büyük çıqışlar içün aqıtuvlı GGUF yazıcısı; safetensors, bir parça yaki indeksli bölünmiş; Hugging Face `config.json`, `tokenizer.json` ve chat template’ler; model endirgiçi (`hub` modülü, `curl` vastasınen, anonim fallback olaraq `wget`; devam etüv, SHA-256 teşkerüvleri, commit’ke bekitilgen endirmeler, ölçü tavanları, adiy http’ke yönelticilerniñ red etilüvi).

**Kvantlaştırma.** Çözülgenler: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tür). Aynı türler içün kodlayıcılar bar; importance-matrix ağırlıqlaması ve tensor başına reçeteler ile. Ağırlıqlar bellekte kvantlaşqan qala; matritsa–vektor çarpımı bütün matritsanı asla açmay. **Desteklenmey:** diger i-quant’lar (IQ1, IQ2, IQ3) — olarnıñ lookup cedvelleri bu yerde köçürilmedi — ve cedvelde olmağan er tür. IQ4_NL ve IQ4_XS format tarifinden yazıldı ve qol ile yapılğan bloklar ile teşkerildi; diger vasta tarafından yapılğan hiç bir fayl oqulmadı.

**Mimariyalar.**

| Aile | `corbul`’daki vaziyet |
|---|---|
| Qalın decoder’ler: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 ve oşağanlar (RMS yaki layer norm, GQA/MQA, linear, Llama-3, YaRN ve LongRoPE ölçekleri ve qısmiy rotary ile RoPE, QK-norm, biases, soft-capping, sliding window’lar, qapılı yaki adiy MLP) | Yüklene ve çalışa (chat template, serve, bütün opsiyalar) |
| Mixture of experts: Mixtral, Qwen-MoE, GGUF stacked experts, shared experts, LRU keşi ile diskten aqıtılğan routed experts | Yüklene ve çalışa |
| State-space: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (`ssm` modülü) | `generate` ve `chat` ile **adiy metin devamı** olaraq çalışa: chat template yoq, yapılı çıqış yoq, `serve` yoq. GGUF şeklindeki RWKV desteklenmey (yalñız safetensors) |
| Hybrid: Jamba ve Bamba (`hybrid` modülü) | State-space satırı kibi. Zamba ve Zamba2 desteklenmey |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; `mla` modülü) | **Yalñız kitaphane.** Blok bar ve ic tutarlılığı içün sınalğan, amma `corbul` bunday modelni qura bilmey (`corbul capabilities` "yoq" dey) |
| Vision encoder (ViT, CLIP, SigLIP; `vision` modülü, çözgüçler `imageio`’da) ve söz front-end’i ile Whisper şeklinde çalıştırıcı (`audio` modülü) | **Yalñız kitaphane.** `corbul` yalñız metin qabul ete |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, encoder-decoder modeller (T5…), RoBERTa/XLM-R ve diger BERT olmağan encoder’ler | Desteklenmey; `corbul` taxmin yürütmey, bunı ayta |
| BERT ailesi encoder’leri (BERT, MiniLM, bge, e5, ms-marco cross-encoder’ler; `bert`, `wordpiece` modülleri) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Yalñız Hugging Face papkaları. Adiy f64 referansına qarşı teşkerildi, ve WordPiece tokenizer’ı llama.cpp’niñ BERT referansına qarşı (46 hal içinde 46); hiç bir real checkpoint çalıştırılmadı |
| Embeddings endpoint’leri (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Çalışa: yığılğan soñki gizli vaziyetler (mean, last yaki first), kendi ayarında birlik uzunlıqta |
| Reranking endpoint’leri | 501 cevap bere (amelge keçmegen) |

**Tokenizer.** Byte-level BPE ve SentencePiece tarzı modeller, 12 aile içün pre-tokenizer qaideleri, qoşulğan token’ler, byte fallback, `tokenizer_config.json`dan ve GGUF metadata’sından template’ler. WordPiece’niñ (BERT ailesi) `wordpiece` modülünde öz tokenizer’ı bar: Hugging Face `tokenizer.json` ve GGUF `bert` leğatları, llama.cpp’niñ BERT referansına 46 hal içinde 46 teñ.

**Sampling.** Temperature, top-k, top-p, min-p, typical-p, repetition / presence / frequency penalty’ler, Mirostat 1 ve 2, DRY, XTC, JSON sampler spec, tohumlı tesadüfilik; JSON, JSON Schema, regular expression yaki GBNF grammar ile sıñırlı çözüv (yaramaz grammar prosesni asmasın dep iş büdceleri ile); server vastasınen logit bias ve stop string’ler. Speculative decoding: draft model, prompt lookup, self-speculation (INNOVATIONS.md’ge baqıñız).

**Server.** `corbul serve` `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` ve `/v1/messages/count_tokens` (Anthropic tarzı), Ollama endpoint’leri `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, model idaresi `/models`, `/models/load`, `/models/unload`, ayrıca `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` ve `/` ile `/ui` adreslerinde veb arayüzni (sekiz tilde) teklif ete. Tool calling chat template’ler vastasınen desteklene. Embedding yolları (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) soñki qatnıñ final-norm’lı gizli vaziyetlerinden er kiriş içün bir vektor qaytara; beden `input` (bir satır, token id’ler, yaki ikisinden birinden ibaret liste; eñ çoq 64 kiriş ve 65 536 token), `pooling` (`mean` kendi ayarı, `last`, `first`), `normalize` (kendi ayarı true), `dimensions`, `truncate` ve `encoding_format` (`float` yaki `base64`) qabul ete. Olar decoder modeller içün niyetlengen; olarnıñ vektorları qullanışlı, amma retrieval içün oquttırılmağan. `--encoder FOLDER` (BERT ailesi papkası) ile `model` onıñ papka adı olğanda yaki hiç bir decoder yüklenmegende aynı yollar o encoder’den cevap bere, o oquttırılğan pooling’ni qullanıp (`pooling` `cls` yaki `mean` ola bile); `/v1/rerank` ve `/rerank` o vaqıt `documents`ni `query`ge qarşı cross-encoder ile baalay (`top_n`, `return_documents`). `--encoder` olmasa rerank yolları 501 cevap bere; classification head’i olmağan encoder 400 cevap bere. Aqıtılğan cevaplarda alıntı bloku yoq.

**Cihaz.** CPU kernel’leri işleme vaqtında saylana: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon ve neon+dotprod (aarch64); `ENGINE_SIMD` birini mecburiy ete. Daimiy thread pool, cihaz ve NUMA tapuv, ve planlayıcı (`corbul plan`, `corbul doctor`) nelerniñ RAM’da qalacağını qarar bere. GPU kernel’leri hiç bir vaqıt GPU’da çalışmadı (aşağığa baqıñız).

## Aniqlıq

- **Qalın f32 ağırlıqlar:** batch’li ve bir token’li yollar, mesh, qat aqıtuvı ve keşler bit-bit birdey logit’ler bere.
- **Kvantlaşqan ağırlıqlar:** batch’li ve bir token’li esaplav arasındaki bit-bit birdeylik yalñız `exact_batch` açıq olğanda doğrudır. Teşkerüv, öz-özüne speculative teşkerüv turları ve batching executor onı açalar. Adiy prefill daa tez dequantise-soñra-tile yolunı qullana ve bir token’li esaplavdan yalñız yuvarlaqlav gürültüsi ile ferqlene.
- **Tekrarlanıp bilgen rejim** (`--reproducible` yaki `ENGINE_REPRODUCIBLE=1`): sınap bilgen x86 kernel variantlarında ve thread sayılarında birdey netice. ARM sınalmadı. Tezlik ağırına kele.
- Mirostat 1 öz taxminında leğat ölçüsini degil, qalğan namzetler sanını qullana (hüjjetlengen ferq).

## Verified and unverified

| Saha | Vaziyet |
|---|---|
| Sintetik checkpoint’lerde (Linux x86-64) unit, integration, adversarial ve fuzz sınaqları. Sanlar er commit ile deñişe; ağımdaki san içün `cargo test --workspace` çalıştırıñız | Soñki tam çalıştırmada geçti. Düşmanca ve kesilgen fayllar hata qaytara. |
| llama.cpp referans fayllarına qarşı tokenizer, 12 aile | 46 hal içinde 46 teñ (referans fayllar GitHub’dan alındı; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Yalñız tokenizer, bütün modeller degil. |
| `corbul` ile real Hugging Face modeli (er aile) | **Müelliflernen çalıştırılmadı.** Qurulış sandbox’ı huggingface.co’ğa çıqa bilmedi. Qolnen başlanğan bir CI işi kiçik llama GGUF’nı (`stories260K`) CLI ile çalıştıra; o daa çalışmadı |
| llama.cpp tarzı Q/K satır permutatsiyası, GGUF metadata variantları | Açıq tariflerden amelge keçirildi; real fayllarda teşkerilmedi |
| Kvantlaştırıcılar ve dekvantlaştırıcılar | Qol ile esaplanğan bloklar ve round trip’ler; diger vastalar yazğan fayllarnen qıyaslanmadı |
| GPU çalışuvı | **Qısmen çalıştı.** Kernel’ler `naga` ve Rust emulyatsiyası ile teşkerile; `corbul` kartada özünü teşkerüvden başlay ve kerneli olmağan matritsalar içün CPU’ğa qayta. Bir tester’niñ jurnalı (RTX 2080) kartada 329 matritsadan 181’ni köstere; tezlik, CPU’ğa köre aniqlıq ve diger istehsalcılar teşkerilmedi |
| ARM / NEON, macOS, Windows | **Bu yerde çalıştırılmadı.** Probe’lar yazılıp alınğan nümüne metinde sınaldı. CI iş akışında olar içün matritsa bar, amma hiç çalışmadı |
| Mamba, RWKV, Jamba/Bamba, MLA, vision, audio | Yalñız ic tutarlılıq sınaqları; hiç bir real checkpoint qullanılmadı |
| Mesh | Yalñız loopback; tasdıqlanğan, şifrelenmegen; tezlik ölçüvi yoq |
| Tezlik | **Işanılır sanlar yoq.** Qurulış maşinasında eki ortaq çekirdek bar edi. Autopilot tezlikleri taxminlerdir |
| Bağımlılıq lisenziyaları | Commit b496ba5’te `cargo-deny` ile teşkerildi; soñraki deñişiklikler yañıdan teşkerilmedi |
| Hüjjetlerniñ tercimeleri | Maşina yardımınen; daa ana tili olğan oquvçı tarafından teşkerilmedi |

## Muhit deñişkenleri

| Deñişken | Tesir |
|---|---|
| `COLIBRI_THREADS` | Global thread pool’nıñ ölçüsi (kendi ayarı: qullanıla bilgen çekirdeklar). Kitaphane tarafından evel oqula |
| `ENGINE_SIMD` | Kernel variantını adı ile mecburiy ete (benchmark’ler, hata raporları) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` yaki `on`: başından tekrarlanıp bilgen rejim |
| `ENGINE_BACKEND` | `cpu`, `gpu` yaki `auto` (qoyulmağan = auto). `corbul` onı da oquy: `ENGINE_BACKEND=cpu` er şeyni CPU’da tuta (tezliklerni deñeştirmek yaki grafik kartanı ğayrı etmek içün faydalı) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | GPU crate içün adapter saylavı: indeks, grafik API, software adapterge izin. `corbul doctor`nıñ imkânlar raporı oquy; motornıñ özü adapterni kendi ög belgilengen qaidelerine köre saylay |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Qapalı repozitoriyalar içün kirüv token’i (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Hugging Face hostunıñ aynası |
| `CORBUL_TOKEN` | `corbul serve`niñ ortaq bearer token’i (`--token` kibi) |
| `CORBUL_MESH_KEY` | `worker` ve `--workers`/`--discover` içün mesh açarı (`--key` kibi) |
| `CORBUL_CONFIG_DIR` | `POST /api/create` yaratqan Modelfile’lar qayda saqlana (`--config-dir` kibi; kendi ayarı `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Diskte saqlanğan suál kontrol noqtalarınıñ papkası (`--state-dir` kibi; ilova onı öz malümatınıñ `state` papkasına qoya; ölçü ğadı `--state-max`, kelişim boyunca 2 GB). Yalıñız Gemma 4 öz alını saqlay |
| `CORBUL_PREFILL_DEVICE` | `gpu` yaki `cpu`: uzun promptnı kim oquy (kelişim boyunca: ilk parçalar ekisinde de ölçüle ve daa tez taraf qala; jurnal angisi olğanını ayta) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Windows’ta cihaz probe’ı tarafından oqula; siz olarnı qoymaysıñız |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Sınaq paketi idaresi: leğat papkası, aileler ile sıñırlamaq, atlanğan sınaqnı muvafaqiyetsiz saymaq, eksik `curl`/`wget`ni muvafaqiyetsiz saymaq, golden hash’lerni yañıdan yaratmaq, adversarial çalışuvnıñ ölçüsi |

## Clean-room beyanatı

Bu motor yazılğanda colibri’niñ, llama.cpp’niñ yaki diger çıqarım motorınıñ hiç bir kodu oqulmadı ve köçürilmedi. Formatlar ve algoritmalar açıq spesifikatsiyalardan, makalelerden ve fayl ruylarından alındı. Kodnı yazğan model bunday proektlerni de ihtiva etken açıq metinlerde oquttırılğan ola bile; usul ve onıñ sıñırları içün [CLEANROOM.md](CLEANROOM.md)ge baqıñız.

## Diger yerli motorlarğa qıyaslanuvı

Doğrudan benchmark yapmadıq, şuña körä bu yerde tezlik yaki keyfiyet aqqında iddia yoq.

- Yerleşken motorlar (llama.cpp, Ollama, mistral.rs, vLLM) minglerce real checkpoint’te çalıştırıldı, çalışqan GPU arqa qatlamları bar, daa çoq mimariyanı ve kvantlaştırma formatını, i-quant’lar da kirgen, qaplay ve vision modellerni işley. Bu motorda bunıñ hiç biri içün daa delil yoq. Belli bir büyük modelde şimdi çalışqan bir şey kerek olsa, olarnıñ birini qullanıñız.
- Bu motor nelerni başqaca yapmağa tırışa: ic qurulğan dürüstlik vastaları (alıntığa bekitilgen sitatalar, qabzlı tekrarlanıp bilgen rejim, belgisizlik analitikası, çöküv yerine "bu çalışmaz" deycek planlayıcı), Romen tilini birinci orunğa qoyğan til vastaları, RAM’ıñızdan yaki maşinañızdan büyük modeller, eki kitaphane bağımlılığı olğan kiçik Rust kod bazası ve yalñız müsaadeli lisenziyalar.
- alpha.26'den berli motor uzun bir sualni 256 tokenge qadar parçalarnen oqur, avır çarpımlarnı video kartasına berip bilir (eki tarafnı ölçer ve tezini saqlar; yanlış cevap bergen karta ögüşilir) ve uzun suallerniñ kontrol noqtalarını diskte saqlar, tekrarlanğan sual yañıdan oqulmasın dep. Bunıñ ışbirisi llama.cpp, Ollama yaki LM Studio ile qarşılaştırılıp ölçülmedi. Olarnıñ video kartasında oquvı (CUDA, Vulkan, ROCm) olğun ve aynı kompyuterde daa tez olmasını añlamaq kerek. Öz kompyuteriñizde ölçmek içün `corbul bench model.gguf` çalıştırıñız.

## Kitaphane haritası

Formatlar ve yüklenüv: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeller: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. İşleme vaqtı: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Ayırıcı imkânlar: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Test-time compute, sazlav, retrieval: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Bulardan qaysılarına `corbul`nıñ yetişkeni INNOVATIONS.md’de sayılğan; kitaphane API’leri daa deñişe bilir.
