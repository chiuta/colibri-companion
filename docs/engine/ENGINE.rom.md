# O clean-room motori (`companion-engine` thaj `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Romani**

Aver dokumentura: [INNOVATIONS.md](INNOVATIONS.rom.md) · [QUICKSTART.md](QUICKSTART.rom.md) · [CLEANROOM.md](CLEANROOM.rom.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.rom.md)

**Status: alpha.** Sa so avela tela sas probime pe tikne sintetike checkpointurja, pe referencija fišierja le tokenizereske thaj pe zapisime sample teksto. **Khanči čačo modeli ladino andar Hugging Face ni sas startisardo prekal kada motori le autorenge peskere**, jekh grafikaki karta startisardas les numa ando jurnali jekhe testeroskoro (RTX 2080: jekh kotor le matricengere jekhe Gemma 4 modelestar; o čačipen paše o CPU thaj e sigipen ni sas merime), thaj e drumurja le kodosko vaš ARM, macOS thaj Windows ni sas startisarde kote. Genes “Verifikisardo thaj na-verifikisardo” angla te patives jekhe phenipnaske. `corbul capabilities` ramol avri e isto limiturja andar o binari korkoro.

## So si

Jekh lokalo inferenca motori vaš e čhibakere modelja, ramome katar o začetko ande Rust andar publike dikhipena le fišierengere formaturenge thaj publikisarde ramipena.

| Crate | So si |
|---|---|
| `crates/engine` (`companion-engine`) | I biblioteka: fišierengere formaturja, tokenizeri, kvantizacija, forward passes, sampling, thaj e extra instrumentura andar INNOVATIONS.md. Dependencije kana startil: numa `serde_json` thaj `memmap2`. |
| `crates/engine-cli` (`corbul`) | I komanda-riga thaj jekh lokalo server kompatibilo le OpenAI / Ollama / Anthropic le web interfejsosa andre. Depandil katar i biblioteka thaj `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL kernelja thaj jekh CPU emulacija lengiri. O runner vaš o device (`wgpu`, `pollster`) si palal o cargo feature `wgpu`, so si skindo implicito. **E publikime versie le `corbul` keren buči le `--features wgpu`: o dense modelja thaj o Gemma 4 thon e bare matrice pe karta andar jekh memoriako buџeto (90 % le kartaki, mekhen sempre 1,5 GB slobodo), thaj ledjon o aver pe CPU; bi kala funkcia `corbul doctor` ramol numa o raporti le kapacitetenge.** |

Si pašol, thaj ni thol ando than, i desktop aplikacija Colibri Companion, so vi akana ćhivel ando buči o colibri le JustVugg. O hasnisaripen kale motoreskoro sar jekh aver back end le aplikacijako si planisardo, na kerdo.

## So suportil

**Fišierja.** GGUF v2 thaj v3 (o header thaj i tabela le tensorengiri si genle bi te čhulas e ponderi); jekh streaming GGUF writer vaš e avri-fišierja maj bare sar i RAM; safetensors, jekhe fišierosa vaj ande kotora le indexosa; Hugging Face `config.json`, `tokenizer.json` thaj chat template-a; jekh ladinipnasko program le modelengo (modulo `hub`, prekal `curl`, le `wget` sar anonimo fallback; džal majdur kai ačhilas, verifikacije SHA-256, ladinipena pinime pe commit, limiturja pe baripen, mudaripen le redirecturenge pe sade http).

**Kvantizacija.** Dekodisarde: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tipurja). Si vi encoderja vaš e isto tipurja, le importance-matrix ponderaha thaj le recepturenca vaš sako tensori. E ponderi ačhen kvantizisarde ande memorija; o matrix–vector produkti ni baravel khonikor i sasti matrica. **Ni suportisarde:** e aver i-kvantizacije (IQ1, IQ2, IQ3), kaske lookup grida naj kerde pale kote, thaj sako tipo so naj ande lista. IQ4_NL thaj IQ4_XS sas ramome andar o dikhipen le formatoske thaj verifikisarde le vastenca kerde blokurenca; khanči fišieri kerdo katar aver instrumenti ni sas genlo.

**Arhitekturje.**

| Familija | Status ando `corbul` |
|---|---|
| Dense decoderja: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 thaj sar lende (RMS vaj layer norm, GQA/MQA, RoPE le linear, Llama-3, YaRN thaj LongRoPE scaling thaj partial rotary, QK-norm, biases, soft-capping, sliding windows, gated vaj sado MLP) | Ladine thaj startisarde (chat template, serve, sa e opcije) |
| Mixture of experts: Mixtral, Qwen-MoE, GGUF stacked experts, shared experts, routed experts ćirdime andar o disko le LRU cache | Ladine thaj startisarde |
| State-space: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulo `ssm`) | Startisarde le `generate` thaj `chat` sar **sado teksto so džal majdur**: bi chat template, bi structured output, bi `serve`. RWKV ande forma GGUF naj suportisardo (numa safetensors) |
| Hybrid: Jamba thaj Bamba (modulo `hybrid`) | Sar o rigo le state-space. Zamba thaj Zamba2 naj suportisarde |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modulo `mla`) | **Numa biblioteka.** O blok si thaj si probimo vaš o andralo jekhipen, ama `corbul` ni kerel jekh sar kava modeli (`corbul capabilities` phenel na) |
| Vision encoderi (ViT, CLIP, SigLIP; modulo `vision`, dekoderja ande `imageio`) thaj speech front-end thaj jekh runner le Whisper-layoutosa (modulo `audio`) | **Numa biblioteka.** `corbul` lel numa teksto |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, encoder-decoder modelja (T5…), RoBERTa/XLM-R thaj aver encoderja so naj BERT | Naj suportisarde; `corbul` phenel kada, na gindil |
| BERT-familijake encoderja (BERT, MiniLM, bge, e5, ms-marco cross-encoderja; modulja `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Numa foldera Hugging Face. Verifikisarde pale jekh sado f64 referencija, thaj o tokenizeri WordPiece pale i BERT referencija le llama.cpp (46 andar 46 cazuri); khanči čačo checkpoint ni sas startisardo |
| Embeddings endpointa (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Keren buči: pooled final hidden states (mean, last vaj first), implicito le lungimata jekh |
| Reranking endpointa | Del 501 (naj implementisardo) |

**Tokenizeri.** Byte-level BPE thaj modelja sar SentencePiece, pre-tokenizer regule vaš 12 familije, added tokens, byte fallback, template-a andar `tokenizer_config.json` thaj andar GGUF metadata. WordPiece (BERT-familija) si les peskoro tokenizeri ando modulo `wordpiece`: Hugging Face `tokenizer.json` thaj GGUF `bert` vocabularja, 46 andar 46 cazuri jekhe le BERT referencijasa le llama.cpp.

**Sampling.** Temperature, top-k, top-p, min-p, typical-p, repetition / presence / frequency penalties, Mirostat 1 thaj 2, DRY, XTC, jekh JSON sampler spec, seeded randomness; constrained decoding le JSON, JSON Schema, regular expression vaj GBNF grammar (le bugeturja vaš buči, aleske jekh dušmano grammar te na šaj te phandel o procesi); logit bias thaj stop strings prekal o server. Speculative decoding: draft modeli, prompt lookup, self-speculation (dikh INNOVATIONS.md).

**Server.** `corbul serve` del `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` thaj `/v1/messages/count_tokens` (stilo Anthropic), e Ollama endpointa `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, o management le modelengo `/models`, `/models/load`, `/models/unload`, thaj `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` thaj o web interfejso ko `/` thaj `/ui` (oxto čhiba). O tool calling si suportisardo prekal e chat template-a. E embedding drumurja (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) denas jekh vektori vaš sako input andar e final-normed hidden states le paluni layer; o body lel `input` (jekh string, token id-urja, vaj jekh lista le jekhe vaj le averestar; maximum 64 inputurja thaj 65,536 token-urja), `pooling` (`mean` implicito, `last`, `first`), `normalize` (implicito true), `dimensions`, `truncate` thaj `encoding_format` (`float` vaj `base64`). Si kerde vaš decoder modelja, kale vektorja si hasnisarde, ama naj sikade vaš rodipen. Le `--encoder FOLDER` (jekh foldero BERT-familijako) e isto drumurja javapin andar kova encoderi kana `model` si o nav le folderoskoro vaj kana naj ladino khanči decoder, le pooling-osa le so sas sikado leske (`pooling` šaj te ovel `cls` vaj `mean`); `/v1/rerank` thaj `/rerank` pale del score le `documents` pale `query` jekh cross-encoderesa (`top_n`, `return_documents`). Bi `--encoder` e rerank drumurja denas 501; jekh encoderi bi classification head del 400. E javapa le streaming ni lel khanči blok le citacijengo le quote.

**Hardware.** E CPU kernelja si alosarde kana startil: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon thaj neon+dotprod (aarch64); `ENGINE_SIMD` zorali jekh. Jekh thread pool so ačhel, detektipen le hardware-oskoro thaj le NUMA, thaj jekh planner (`corbul plan`, `corbul doctor`) alosaren so ačhel ande RAM. E GPU kernelja khonikor ni startisardine pe jekh GPU (dikh tele).

## Exactness

- **Dense f32 ponderi:** o batched thaj o single-token drum, o mesh, o layer streaming thaj e cache-ija denas logits bit-identike.
- **Kvantizisarde ponderi:** o bit-jekhipen maškar o batched thaj o single-token evaluacija si numa kana `exact_batch` si phundrado. I verifikacija, e self-speculative verifikacija rundurja thaj o batching executori phundren les. O sado prefill hasnisarel jekh maj sigo drum dequantise-pale-tile thaj si diferenci katar o single-token evaluacija numa le zumavipnaskere rounding.
- **Reproducible mod** (`--reproducible` vaj `ENGINE_REPRODUCIBLE=1`): jekh rezultati pe sa e x86 kernel varijantura thaj e numrura le threadurengere so šaj te probisardam. ARM ni sas probimo. Xarčil o sigipen.
- Mirostat 1 hasnisarel o numro le kandidatenge so ačhen, na o baripen le vocabularioskoro, ande peskoro kalkulo (dokumentisardi diferenca).

## Verifikisardo thaj na-verifikisardo

| Than | Status |
|---|---|
| Unit, integration, adversarial thaj fuzz testura pe sintetike checkpointurja (Linux x86-64). E numrura pharuven pe pale sako commit; startin `cargo test --workspace` vaš o akanutno numro | Kerdine buči ando paluno sasto start. E dušmane thaj ćhinde fišierja denas error. |
| Tokenizeri pale referencija fišierja le llama.cpp, 12 familije | 46 andar 46 cazuri jekhe (referencija fišierja ladine andar GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Numa o tokenizeri, na sasto modelja. |
| Čačo Hugging Face modeli prekal `corbul` (sako familija) | **Ni startisardo le autorenge.** O build sandbox ni šaja te dželas ko huggingface.co. Jekh manualo CI job startil jekh tikno llama GGUF (`stories260K`) prekal o CLI; ni startisardas pe dži akana |
| Permutacija le Q/K riglenge ande llama.cpp-stilo, GGUF metadata varijantura | Implementisardo andar publike dikhipena; ni verifikisardo pe čače fišierja |
| Kvantizerja thaj dekvantizerja | Blokurja kalkulime le vastenca thaj round-trip-urja; ni sas pe ćhivde pale fišierja ramome le averi instrumentenca |
| GPU execucija | **Startisardi pe kotor.** E kernelja si verifikisarde le `naga` thaj jekh Rust emulacija; `corbul` lel o ladipen le korkoro-kontrolosa pe karta thaj irinel pe CPU vaš e matrice bi kernel. O jurnali jekhe testeroskoro (RTX 2080) sikavel 181 andar 329 matrice pe karta; e sigipen, o čačipen paše o CPU thaj aver producentura na si verifikisarde |
| ARM / NEON, macOS, Windows | **Ni startisarde kote.** E probe si probime pe zapisime sample teksto. O CI workflow si les jekh matrica vaš len, ama khonikor ni startisardas pe |
| Mamba, RWKV, Jamba/Bamba, MLA, vision, audio | Numa testura le andralone jekhipnaske; khanči čačo checkpoint ni sas hasnisardo |
| Mesh | Numa loopback; autentifikisardo, ni kriptisardo; naj merimos le sigipnaskoro |
| Sigipen | **Naj pačivale numrura.** I mašina le build-oski sas les numa duj core so džanas len but userja. E sigipena le Autopilot si kalkulo |
| Licence le dependencijengere | Verifikisarde le `cargo-deny` ko commit b496ba5; e pharuvipena pala kova ni sas verifikisarde pale |
| Tradukcije le dokumentengere | Ažutime le mašinaha; dži akana naj kontrola katar jekh čhibako manuš so vakerel la sar dajaki čhib |

## Variabli le environmentoske

| Variabla | Efekti |
|---|---|
| `COLIBRI_THREADS` | Baripen le globalo thread pool (implicito: e core so šaj te hasnisares). Gelo angluno le bibliotekaha |
| `ENGINE_SIMD` | Zorali jekh varijanta le kernelosko pe nav (benchmark-urja, raporturja vaš bugi) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` vaj `on`: reproducible mod katar o začetko |
| `ENGINE_BACKEND` | `cpu`, `gpu` vaj `auto` (na-čhivdo = auto). Genel les vi `corbul`: `ENGINE_BACKEND=cpu` ankhel sa pe CPU (kamlo te sikaves e sigipena vaj te inkalaves avri e grafikaki karta) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Alosaripen le adapteroskoro vaš o GPU crate: index, grafikano API, ruslaripen le software adapteroskoro. Genel les o raporti le kapacitetenge andar `corbul doctor`; o motori korkoro alosarel o adaptero pal peske implicite regule |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Token le access vaš phandle repozitorja (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Mirror le Hugging Face host-oskoro |
| `CORBUL_TOKEN` | O maškarutno bearer token le `corbul serve` (sar `--token`) |
| `CORBUL_MESH_KEY` | O mesh kluči vaš `worker` thaj `--workers`/`--discover` (sar `--key`) |
| `CORBUL_CONFIG_DIR` | Kai ačhen e Modelfile kerde le `POST /api/create` (sar `--config-dir`; implicito `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | O dosie le kontrolnone punktenge le puchipnengere rakhle pe disko (sar `--state-dir`; i aplikatsia thovel les pe dosie `state` anglo peskere datenge; limit baripnasko `--state-max`, vi 2 GB). Numa Gemma 4 rakhel po than |
| `CORBUL_PREFILL_DEVICE` | `gpu` vaj `cpu`: kon cinel jekh dugo prompt (vi: o ichale kotora marenpe pe duj thaj ristil o maj sigo; o lekhipen phenel savo) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Genle pe Windows le hardware probe; tu ni čhives len |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Kontrole le test-suiteske: foldero le vocabularengo, limitil e familije, kerel jekh skipisardo test te pelel, kerel te pelel te naj `curl`/`wget`, kerel pale golden hash-urja, baripen le adversarial startipnaskoro |

## Clean-room phenipen

Khanči kodo andar colibri, llama.cpp vaj aver inference motori ni sas genlo vaj kopirisardo kana ramosas kada motori. E formaturja thaj e algoritmurja avena andar publike specifikacije, ramipena thaj fišierengere layouturja. O modeli so ramosas o kodo sas sikavdo pe publiko teksto so šaj te ovel kala proiekturenca; dikh [CLEANROOM.md](CLEANROOM.rom.md) vaš o procesi thaj lesko limiturja.

## Sar sikavel pe le aver lokale motorenca

Ni startisardam khanči head-to-head benchmark, aleske kote naj phenipena vaš sigipen vaj kvaliteti.

- E pindžarde motorja (llama.cpp, Ollama, mistral.rs, vLLM) sas startisarde pe milje čače checkpointurja, si len GPU back endurja so keren buči, keren buči le maj but arhitekturenca thaj kvantizacija formaturenca, le i-kvantizacijenca vi, thaj keren buči vi le vision modelenca. Kada motori ni si les khanči katar kala dokaza dži akana. Te trebul tut vareso so kerel buči adjes pe jekh konkreto baro modeli, hasnisar jekh lendar.
- So probil kada motori te kerel aver: integriteteske instrumentura andre (citacije le quote-lock, reproducible mod le receipturenca, uncertainty analitika, jekh planner so phenel “kada ni startil” ando than te del pe crash), Romanian-first čhibakere instrumentura, modelja maj bare sar i tiri RAM vaj sar o tiro kompjuteri, jekh tikno Rust kodo le duj bibliotekake dependencijenca, thaj numa permisive licence.
- Taro alpha.26 o motori genel jekh bari puchipe taro kotora dži ko 256 tokenuri, šaj del e phare produkturi e grafikane kartake (mothol e duj rig thaj rakhel e maj zoralo; i karta so del bokhalo ćaćipen mudardol) thaj rakhel pe diska kontrolo-ponturi e bare puchipnengere, so te na genel pes palpale i irinde puchipe. Ni jekh kodo na mothodilo maškar llama.cpp, Ollama vaj LM Studio. Lengo genipe pe grafikani karta (CUDA, Vulkan, ROCm) si phuredo thaj trubul te gindis kaj si maj zoralo pe ista kompjutera. Kerdan `corbul bench model.gguf` te mothoves pe ćiro kompjutera.

## Mapa le bibliotekaki

Formaturja thaj ladinipen: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modelja: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Runtime: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Funkcije so si aver: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Test-time compute, tuning, rodipen: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Savi lendar si ašili ando `corbul` si ramome ande INNOVATIONS.md; e API-urja le bibliotekake šaj te pharuven pe vi dži akana.
