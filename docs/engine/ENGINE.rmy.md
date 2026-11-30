# E clean-room motorka (`companion-engine` thaj `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · **Romani čhib** · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Aver dokumenti: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Status: alpha.** Sa so avel tele sas probime pe tikne sintetike checkpoint-ura, pe tokenizer referencia fișierura thaj pe ramome sample lilvaro. **Nijekh ćaćo model telejardo katar Hugging Face na sas ćelo prin kaja motorka le autorenge**, nijekh GPU na ćelda khanči katar lende, thaj e ARM, macOS thaj Windows kodo drumura na sas ćelde adaj. Gen "Verified and unverified" angla te pačas jekh phendipe. `corbul capabilities` ćhinel e isti limiti katar o binary korkoro.

## So si

Jekh lokalo inference motorka pala čhibakere modelura, ramome katar o začetko ande Rust katar publike formato ramome thaj publikime lila.

| Crate | So si |
|---|---|
| `crates/engine` (`companion-engine`) | E biblioteka: fișierengere formati, tokenizer, kvantizacia, forward passes, sampling, thaj e maj but instrumentura ande INNOVATIONS.md. Dependenci ando ćelo: numa `serde_json` thaj `memmap2`. |
| `crates/engine-cli` (`corbul`) | E komanda rindo thaj jekh OpenAI / Ollama / Anthropic-compatible lokalo serveri le jekh web interfasosa andre. Dependinel katar e biblioteka thaj `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL kernels thaj jekh CPU emulacia lengiri. O runner pala device (`wgpu`, `pollster`) si pale e cargo feature `wgpu`, save si ćhido avri kana na ginavel khanči. **`corbul` na ćelel pe leste; kerdo le `--features gpu`, `corbul doctor` ćhinel numa lesko capability raporto.** |

Si ćhido avri katar, thaj na ćhivel pale, e Colibri Companion desktop aplikacia, save ćelavel palpale o colibri le JustVugg-ostar. Te folosinel pes kaja motorka sar jekh aver back end le aplikaciako si planuime, na kerdo.

## So lel

**Fișierura.** GGUF v2 thaj v3 (o header thaj e tensor tabela si genle bi te dolpe e zora); jekh streaming GGUF writer pala output-ura maj bare sar e RAM; safetensors, jekh vaj ćhindo le jekh index; Hugging Face `config.json`, `tokenizer.json` thaj chat templates; jekh model telejaritori (modulo `hub`, prin `curl`, le `wget` sar anonimo fall-back; resume, SHA-256 dikhiben, commit-pinned telejaribe, tavana pe baripa, odhivipe le redirecturengoro ke sade http).

**Kvantizacia.** Dekodime: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 tipura). Encoderi si pala e isti tipura, le importance-matrix zoresko thaj recipe pala sako tensor. E zora ačhen kvantizime ande memorie; o matrix–vector product ni kana na bariarel sasti e matrix. **Na si lelo:** e avera i-quants (IQ1, IQ2, IQ3), save lengere lookup grids na si kerde adaj, thaj sako tipo save na si ande lista. IQ4_NL thaj IQ4_XS sas ramome katar o formato ramipe thaj dikhle le vastenca kerde blokurenca; nijekh fișieri kerdo katar aver instrument na sas genlo.

**Arhitekturi.**

| Familia | State ande `corbul` |
|---|---|
| Dense decoderi: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 thaj sikle (RMS vaj layer norm, GQA/MQA, RoPE le linear, Llama-3, YaRN thaj LongRoPE scaling thaj partial rotary, QK-norm, biases, soft-capping, sliding windows, gated vaj sade MLP) | Ladime thaj ćelde (chat template, serve, sa e opcie) |
| Mixture of experts: Mixtral, Qwen-MoE, GGUF stacked experts, shared experts, routed experts streamime katar disko le jekh LRU cache | Ladime thaj ćelde |
| State-space: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulo `ssm`) | Ćelde le `generate` thaj `chat` sar **kontinuacia le sade lilvareskiri**: bi chat template, bi structured output, bi `serve`. RWKV ando GGUF formato na si lelo (numa safetensors) |
| Hybrid: Jamba thaj Bamba (modulo `hybrid`) | Sar o rindo le state-space. Zamba thaj Zamba2 na si le |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modulo `mla`) | **Numa biblioteka.** O blok si thaj si probime pala andreskiri jekhipe, ali `corbul` na čhidel jekh adaleso model (`corbul capabilities` phenel na) |
| Vision encoder (ViT, CLIP, SigLIP; modulo `vision`, dekoderi ande `imageio`) thaj speech front-end plus jekh Whisper-layout runner (modulo `audio`) | **Numa biblioteka.** `corbul` lel numa lilvaro |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, encoder-decoder modelura (T5…), RoBERTa/XLM-R thaj avera non-BERT encoderi | Na si le; `corbul` phenel kodo ando than te gindol |
| BERT-familiake encoderi (BERT, MiniLM, bge, e5, ms-marco cross-encoderi; moduli `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Numa Hugging Face dosarura. Dikhle le jekh sado f64 referencia, thaj o WordPiece tokenizer le llama.cpp-eski BERT referencia (46 katar 46 cazuri); nijekh ćaćo checkpoint na sas ćelo |
| Embeddings endpoint-ura (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Kerenbuti: pooled agoresko hidden states (mean, last vaj first), unit lungimos kana na ginavel khanči |
| Reranking endpoint-ura | Den 501 (na si kerdo) |

**Tokenizer.** Byte-level BPE thaj SentencePiece-stilo modelura, pre-tokenizer rukha pala 12 familie, added tokens, byte fallback, templates katar `tokenizer_config.json` thaj GGUF metadata. WordPiece (BERT-familia) si le peskro tokenizer ando modulo `wordpiece`: Hugging Face `tokenizer.json` thaj GGUF `bert` vocabulary, 46 katar 46 cazuri jekh le llama.cpp-eski BERT referencia.

**Sampling.** Temperature, top-k, top-p, min-p, typical-p, repetition / presence / frequency penalties, Mirostat 1 thaj 2, DRY, XTC, jekh JSON sampler spec, seeded randomness; constrained decoding le JSON, JSON Schema, regular expression vaj GBNF grammar (le buti budgets te jekh dušmano grammar te na šaj te phandel o procesi); logit bias thaj stop strings prin o serveri. Speculative decoding: draft model, prompt lookup, self-speculation (dikh INNOVATIONS.md).

**Serveri.** `corbul serve` del `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` thaj `/v1/messages/count_tokens` (Anthropic stilo), e Ollama endpoint-ura `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, model management `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` thaj e web interfaso ke `/` thaj `/ui` (oxto čhiba). Tool calling si lelo prin e chat templates. E embedding drumura (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) den jekh vektori pala sako input katar e hidden states le agoresko norm le palutne layer; o body lel `input` (jekh string, token id-uri, vaj jekh lista katar jekh vaj o aver; maj but dži ke 64 input-ura thaj 65,536 tokenura), `pooling` (`mean` kana na ginavel khanči, `last`, `first`), `normalize` (kana na ginavel khanči true), `dimensions`, `truncate` thaj `encoding_format` (`float` vaj `base64`). Si kerde pala decoder modelura, save lengere vektori šaj te si folosime ali na si sikhade pala retrieval. Le `--encoder FOLDER` (jekh BERT-familiako dosar) e isti drumura den rezposta katar kodo encoder kana `model` si o anav le dosaroskoro vaj nijekh decoder na si ladime, le pooling le save sas sikhado (`pooling` šaj te si `cls` vaj `mean`); `/v1/rerank` thaj `/rerank` atunči den score pala `documents` pe `query` le jekh cross-encoder (`top_n`, `return_documents`). Bi `--encoder` e rerank drumura den 501; jekh encoder bi classification head del 400. E streaming rezposte na len jekh quote-citation blok.

**Hardware.** E CPU kernels si alosarde ando ćelo: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon thaj neon+dotprod (aarch64); `ENGINE_SIMD` mangel jekh. Jekh persistent thread pool, hardware thaj NUMA detection, thaj jekh planner (`corbul plan`, `corbul doctor`) alosaren so ačhel ande RAM. E GPU kernels ni kana na ćelde pe jekh GPU (dikh tele).

## Exactness

- **Dense f32 zora:** e batched thaj jekh-token drumura, e mesh, layer streaming thaj e cache-ura den bit-identike logits.
- **Kvantizime zora:** bit-identity maškar batched thaj jekh-token evaluation si ćaći numa kana `exact_batch` si ćelo. Verification, self-speculative verification ture thaj o batching executor ćelen les. Normalo prefill folosinel jekh maj užo dequantise-then-tile drom thaj si diferite katar jekh-token evaluation numa le rotunjipe zuralo.
- **Reproducible mode** (`--reproducible` vaj `ENGINE_REPRODUCIBLE=1`): jekhe rezultati pe e x86 kernel variantura thaj thread numere save šaj amen te probinas. ARM na sas probime. Ćhinel viteza.
- Mirostat 1 folosinel o numero le ačhade kandidatenge, na o baripa le vocabulary-esko, ande lesko kalkulimo (dokumentuime diferencia).

## Verified thaj unverified

| Than | State |
|---|---|
| Unit, integration, adversarial thaj fuzz testi pe sintetike checkpoint-ura (Linux x86-64). E numera paruven pe sako commit; ćel `cargo test --workspace` pala o akanutno numero | Nakhle ando palutno sasto ćelo. E dušmane thaj ćhinde fișierura den greši. |
| Tokenizer pala llama.cpp referencia fișierura, 12 familie | 46 katar 46 cazuri jekhe (referencia fișierura lele katar GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Numa o tokenizer, na sasti modelura. |
| Ćaćo Hugging Face model prin `corbul` (sako familia) | **Na ćelo le autorenge.** O build sandbox na šaj te ćhuvel ke huggingface.co. Jekh manualo CI buti ćelel jekh tikno llama GGUF (`stories260K`) prin o CLI; na ćelda dži akana |
| llama.cpp-stilo Q/K rindo permutacia, GGUF metadata variantura | Kerde katar publike ramome; na dikhle pe ćaće fișierura |
| Kvantizeri thaj dekvantizeri | Blokura kalkulime le vastenca thaj round trip-ura; na si pharade le fișierurenca ramome katar aver instrumentura |
| GPU execution | **Na ćelo.** E kernels si dikhle le `naga` thaj le jekh Rust emulacia numa; `corbul` na folosinel len |
| ARM / NEON, macOS, Windows | **Na ćelde adaj.** E probe-i si probime pe ramome sample lilvaro. O CI workflow si le jekh matrix pala lende ali ni kana na ćelda |
| Mamba, RWKV, Jamba/Bamba, MLA, vision, audio | Numa andreskere jekhipaskere testi; nijekh ćaćo checkpoint na sas folosime |
| Mesh | Numa loopback; autentifikuime, na kriptime; bi viteza ćhindi |
| Viteza | **Bi pačivale numera.** O build mašina sas le duj shared core-ura. E Autopilot vitezi si kalkulime |
| Licenci le dependenciengere | Dikhle le `cargo-deny` pe commit b496ba5; e paruvipa palal na si dikhle pale |
| Prevodura le dokumentengere | Ažutime katar mašina; nijekh review katar jekh manuš le čhibako dži akana |

## Environment variabli

| Variabli | Efekto |
|---|---|
| `COLIBRI_THREADS` | Baripa le globalone thread pool-esko (kana na ginavel khanči: e folosime core-ura). Genlo angluno katar e biblioteka |
| `ENGINE_SIMD` | Mang jekh kernel variant le anavesa (benchmarkura, raportura le bugurenge) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` vaj `on`: reproducible mode katar o začetko |
| `ENGINE_BACKEND` | `cpu`, `gpu` vaj `auto` (na čhido = auto). `corbul` ćelel pe CPU ni jekhe ni avereske |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Alosaripe le adapter-esko pala o GPU crate: index, graphics API, mukh jekh software adapter. Na folosime katar `corbul` |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Access token pala e repozitorie phandle (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Mirror le Hugging Face host-eskoro |
| `CORBUL_TOKEN` | Shared bearer token le `corbul serve`-eskoro (jekh le `--token`) |
| `CORBUL_MESH_KEY` | Mesh key pala `worker` thaj `--workers`/`--discover` (jekh le `--key`) |
| `CORBUL_CONFIG_DIR` | Kaj ačhen e Modelfile-ura kerde le `POST /api/create` (jekh le `--config-dir`; kana na ginavel khanči `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Genle pe Windows le hardware probe-esa; tu na ćhives len |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Test-suite kontroli: vocabulary dosar, limitin e familie, kerel jekh na-ćelo test te našalol, kerel te našalol te na si `curl`/`wget`, kerel pale e golden hash-ura, baripa le adversarial ćelo |

## Clean-room phendipe

Nijekh kodo katar colibri, llama.cpp vaj aver inference motorka na sas genlo vaj kopiime kana ramolas kaja motorka. E formati thaj e algoritmi avenpe katar publike specifikacie, lila thaj fișierengere layouturi. O model save ramolas o kodo sas sikado pe publiko lilvaro save šaj te lel kala projekturi; dikh [CLEANROOM.md](CLEANROOM.md) pala o procesi thaj lesko limiti.

## Sar si pharado le avere lokale motorenca

Na ćelam khanči head-to-head benchmark, aleske adaj nane phendipa pala viteza vaj kvalitate.

- E ćaće motorki (llama.cpp, Ollama, mistral.rs, vLLM) sas ćelde pe hazaria ćaće checkpoint-ura, si len GPU back end save kerenbuti, len maj but arhitekturi thaj kvantizacia formati le i-quants ni, thaj ćelen vision modelura. Kaja motorka na si khanči katar kodo dokazo dži akana. Te kames kodo so kerel buti adadives pe jekh anume baro model, folosin jekh katar lende.
- So probinel kaja motorka te kerel diferit: integritate instrumentura andre (quote-locked citacie, reproducible mode le receipt-urenca, analitika le na-ćaćipaskiri, jekh planner so phenel "kado na ćelel" ando than te phagel), čhibakere instrumentura le Romane anglal, modelura maj bare sar tiri RAM vaj tiri mašina, jekh tikno Rust kodo le duj biblioteka dependencienca, thaj numa permisive licenci.

## Biblioteka harta

Formati thaj ladipe: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modelura: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Runtime: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Diferite funkcie: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Test-time compute, tuning, retrieval: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Save katar kala `corbul` dolpe si ande INNOVATIONS.md; e biblioteka API šaj te paruvelpe pale.
