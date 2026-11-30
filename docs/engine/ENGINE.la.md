# Motor clean-room (`companion-engine` et `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · **Latina**

Alia documenta: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Status: alpha.** Omnia infra in parvis checkpoints syntheticis, in fasciculis referentiae tokenizeris et in textu exempli notato probata sunt. **Nullum verum exemplum ex Hugging Face depositum per hunc motorem ab auctoribus eius cursum est**, nulla GPU quidquam eorum exsecuta est, et itinera codicis ARM, macOS et Windows hic non cursa sunt. "Verified and unverified" lege antequam assertioni fidas. `corbul capabilities` easdem limitationes ex ipso binario imprimit.

## Quid sit

Motor inferentiae localis pro exemplis linguae, ab initio in Rust scriptus ex descriptionibus formatorum fasciculorum publicis et chartis publicatis.

| Crate | Quid sit |
|---|---|
| `crates/engine` (`companion-engine`) | Bibliotheca: formata fasciculorum, tokenizer, quantisatio, transitus anteriores, samplatio, et instrumenta addita in INNOVATIONS.md. Dependentiae cursus: solum `serde_json` et `memmap2`. |
| `crates/engine-cli` (`corbul`) | Linea mandati et servitor localis OpenAI / Ollama / Anthropic-compatibilis cum interfacie interretiali inserta. Ex bibliotheca et `serde_json` pendet. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Nuclea WGSL et aemulatio eorum in CPU. Cursor machinae (`wgpu`, `pollster`) post notam cargo `wgpu` est, praesumpto exstinctam. **`corbul` in ea non currit; cum `--features gpu` aedificatum, `corbul doctor` solum relationem facultatum eius imprimit.** |

Separatum est ab applicatione desktop Colibri Companion neque eam reponit, quae adhuc colibri JustVugg gubernat. Hunc motorem ut alterum back end applicationis adhibere dispositum est, non factum.

## Quid sustineat

**Fasciculi.** GGUF v2 et v3 (caput et tabula tensorum leguntur sine ponderibus tangendis); scriptor GGUF streaming pro outputs maioribus quam RAM; safetensors, singulum vel in partes divisum cum indice; Hugging Face `config.json`, `tokenizer.json` et exemplaria colloquii; depositor exemplorum (modulus `hub`, per `curl`, cum `wget` ut receptu anonymo; resumptio, inspectiones SHA-256, depositiones commit-fixae, culmina magnitudinis, recusatio redirectionum ad http simplex).

**Quantisatio.** Decodificata: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 genera). Encodificatores pro iisdem generibus exstant, cum pondere matricis momenti et receptis per tensorem. Pondera in memoria quantisata manent; productum matricis-vectoris numquam totam matricem expandit. **Non sustentata:** aliae i-quants (IQ1, IQ2, IQ3), quarum cratae quaestionis hic non reproducuntur, et quodvis genus quod in indice non est. IQ4_NL et IQ4_XS ex descriptione formati scripta et cum blocis manu factis inspecta sunt; nullus fasciculus ab alio instrumento factus lectus est.

**Architecturae.**

| Familia | Status in `corbul` |
|---|---|
| Decodificatores densi: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 et similia (norma RMS vel layer, GQA/MQA, RoPE cum scalatione linearis, Llama-3, YaRN et LongRoPE et rotario partiali, QK-norm, bias, soft-capping, fenestrae labentes, MLP portatum vel simplex) | Onerata et cursa (exemplar colloquii, serve, omnes optiones) |
| Mixture of experts: Mixtral, Qwen-MoE, periti GGUF stipati, periti communes, periti directi e disco fluentes cum cache LRU | Onerata et cursa |
| State-space: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulus `ssm`) | Per `generate` et `chat` ut **continuatio textus simplicis** cursa: nullum exemplar colloquii, nullum output structuratum, nullum `serve`. RWKV in forma GGUF non sustinetur (solum safetensors) |
| Hybrida: Jamba et Bamba (modulus `hybrid`) | Idem ac ordo state-space. Zamba et Zamba2 non sustinentur |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modulus `mla`) | **Solum bibliotheca.** Blocus exstat et pro consistentia interna probatur, sed `corbul` tale exemplum non componit (`corbul capabilities` dicit non) |
| Encoder visionis (ViT, CLIP, SigLIP; modulus `vision`, decodificatores in `imageio`) et front-end vocis cum cursore dispositionis Whisper (modulus `audio`) | **Solum bibliotheca.** `corbul` solum textum accipit |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, exempla encoder-decoder (T5…), RoBERTa/XLM-R et alii encoderes non-BERT | Non sustenta; `corbul` hoc dicit pro coniectura |
| Encoderes familiae BERT (BERT, MiniLM, bge, e5, cross-encoderes ms-marco; moduli `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Solum directoria Hugging Face. Contra referentiam f64 simplicem inspecta, et tokenizer WordPiece contra referentiam BERT llama.cpp (46 e 46 casibus); nullum verum checkpoint cursum est |
| Termini embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Operantur: status occulti finales in unum collecti (medium, ultimus vel primus), longitudine unitatis praesumpto |
| Termini reranking | Respondent 501 (non impleti) |

**Tokenizer.** Exempla BPE byte-level et generis SentencePiece, regulae pre-tokenizeris pro 12 familiis, tokena addita, receptus byte, exemplaria ex `tokenizer_config.json` et metadatis GGUF. WordPiece (familia BERT) tokenizerem suum in modulo `wordpiece` habet: `tokenizer.json` Hugging Face et vocabula GGUF `bert`, 46 e 46 casibus aequalia referentiae BERT llama.cpp.

**Samplatio.** Temperatura, top-k, top-p, min-p, typical-p, poenae repetitionis / praesentiae / frequentiae, Mirostat 1 et 2, DRY, XTC, specificatio samplatoris JSON, fortuita cum semine; decodificatio coacta per JSON, JSON Schema, expressionem regularem vel grammaticam GBNF (cum rationibus operis ne grammatica hostilis processum suspendat); logit bias et stop strings per servitorem. Decodificatio speculativa: exemplum schematis, prompt lookup, self-speculation (vide INNOVATIONS.md).

**Servitor.** `corbul serve` offert `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` et `/v1/messages/count_tokens` (stilo Anthropic), terminos Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, administrationem exemplorum `/models`, `/models/load`, `/models/unload`, praeterea `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` et interfaciem interretialem in `/` et `/ui` (octo linguae). Vocatio instrumentorum per exemplaria colloquii sustinetur. Viae embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) unum vectorem per input ex statibus occultis normatis ultimi strati reddunt; corpus accipit `input` (stringam, id tokenorum, vel indicem alterutrius; ad summum 64 inputs et 65,536 tokena), `pooling` (`mean` praesumptum, `last`, `first`), `normalize` (praesumptum verum), `dimensions`, `truncate` et `encoding_format` (`float` vel `base64`). Pro exemplis decodificatoribus destinantur, quorum vectores usui sunt sed ad repetitionem non exercitati sunt. Cum `--encoder FOLDER` (directorium familiae BERT) eaedem viae ex illo encodere respondent cum `model` est nomen directorii eius vel nullus decodificator oneratus est, pooling quo exercitatus est adhibens (`pooling` esse potest `cls` vel `mean`); `/v1/rerank` et `/rerank` tunc `documents` contra `query` cum cross-encodere aestimant (`top_n`, `return_documents`). Sine `--encoder` viae rerank 501 respondent; encoder sine capite classificationis 400 respondet. Responsa streaming blocum citationum non ferunt.

**Ferramenta.** Nuclea CPU tempore cursus eliguntur: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon et neon+dotprod (aarch64); `ENGINE_SIMD` unum cogit. Piscina filorum persistens, detectio ferramentorum et NUMA, et designator (`corbul plan`, `corbul doctor`) decernunt quid in RAM maneat. Nuclea GPU numquam in GPU cursa sunt (vide infra).

## Exactitudo

- **Pondera f32 densa:** itinera batched et unius tokeni, mesh, fluxus stratorum et cache logits bit pro bit identicos dant.
- **Pondera quantisata:** identitas bit pro bit inter evaluationem batched et unius tokeni solum valet cum `exact_batch` activum est. Verificatio, circuiti verificationis self-speculativi et exsecutor batching eum activant. Prefill ordinarium via celeriori dequantisandi-deinde-tegulandi utitur et ab evaluatione unius tokeni solum strepitu rotundationis differt.
- **Modus reproducibilis** (`--reproducible` vel `ENGINE_REPRODUCIBLE=1`): eventus identici inter variantes nuclei x86 et numeros filorum quos probare potuimus. ARM non probatum. Celeritatem constat.
- Mirostat 1 numerum candidatorum reliquorum, non magnitudinem vocabularii, in aestimatione sua adhibet (deviatio documentata).

## Verificata et non verificata

| Area | Status |
|---|---|
| Probationes unitatis, integrationis, adversariae et fuzz in checkpoints syntheticis (Linux x86-64). Numeri cum omni commit mutantur; `cargo test --workspace` curre pro numero currenti | Transeuntes in ultimo cursu pleno. Fasciculi hostiles et truncati errores reddunt. |
| Tokenizer contra fasciculos referentiae llama.cpp, 12 familiae | 46 e 46 casibus aequales (fasciculi referentiae ex GitHub allati; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Solum tokenizer, non exempla tota. |
| Verum exemplum Hugging Face per `corbul` (quaevis familia) | **Ab auctoribus non cursum.** Sandbox aedificationis huggingface.co attingere non potuit. Opus CI manuale parvum llama GGUF (`stories260K`) per CLI currit; nondum cucurrit |
| Permutatio linearum Q/K generis llama.cpp, variantes metadatorum GGUF | Ex descriptionibus publicis impleta; in veris fasciculis non inspecta |
| Quantisatores et dequantisatores | Blocos manu computati et itinera ibi et retro; cum fasciculis ab aliis instrumentis scriptis non comparati |
| Exsecutio GPU | **Non cursa.** Nuclea per `naga` et aemulationem Rust tantum validata; `corbul` ea non adhibet |
| ARM / NEON, macOS, Windows | **Hic non cursa.** Sondae in textu exempli notato probatae. Fluxus CI matricem pro eis habet sed numquam cucurrit |
| Mamba, RWKV, Jamba/Bamba, MLA, visio, sonus | Solum probationes consistentiae internae; nullum verum checkpoint adhibitum est |
| Mesh | Loopback tantum; authenticatum, non encryptum; nulla mensura celeritatis |
| Celeritas | **Nulli numeri fidi.** Machina aedificationis duos nucleos communes habebat. Celeritates Autopilot aestimationes sunt |
| Licentiae dependentiarum | Cum `cargo-deny` ad commit b496ba5 inspectae; mutationes posteriores non iterum inspectae |
| Translationes documentorum | Machina adiuvante; nulla recognitio a locutore nativo adhuc |

## Variabiles ambitus

| Variabilis | Effectus |
|---|---|
| `COLIBRI_THREADS` | Magnitudo piscinae filorum globalis (praesumptum: nuclei usabiles). A bibliotheca primum lecta |
| `ENGINE_SIMD` | Variantem nuclei per nomen cogere (benchmarks, relationes erroris) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` vel `on`: modus reproducibilis ab initio |
| `ENGINE_BACKEND` | `cpu`, `gpu` vel `auto` (non statutum = auto). `corbul` utroque modo in CPU currit |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Electio adaptatoris pro crate GPU: index, API graphicum, adaptatorem software permittere. A `corbul` non adhibitae |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Tokenus aditus pro repositoriis clausis (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Speculum hospitis Hugging Face |
| `CORBUL_TOKEN` | Tokenus bearer communis `corbul serve` (idem ac `--token`) |
| `CORBUL_MESH_KEY` | Clavis mesh pro `worker` et `--workers`/`--discover` (idem ac `--key`) |
| `CORBUL_CONFIG_DIR` | Ubi Modelfiles a `POST /api/create` creata servantur (idem ac `--config-dir`; praesumptum `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | In Windows a sonda ferramentorum lectae; non ab te statuuntur |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Regimina suitae probationum: directorium vocabulorum, familias restringere, probationem omissam deficere facere, `curl`/`wget` deficientes deficere facere, hashes aureos regenerare, magnitudinem cursus adversarii |

## Declaratio clean-room

Nullus codex ex colibri, llama.cpp vel alio motore inferentiae lectus vel copiatus est dum hic motor scribebatur. Formata et algorithmi ex specificationibus publicis, chartis et dispositionibus fasciculorum veniunt. Exemplum quod codicem scripsit in textu publico exercitatum est qui talia proiecta includere potest; vide [CLEANROOM.md](CLEANROOM.md) pro processu et limitibus eius.

## Quomodo cum aliis motoribus localibus comparetur

Nullum benchmark capite ad caput cucurrimus, itaque nullae assertiones celeritatis vel qualitatis hic sunt.

- Motores stabiliti (llama.cpp, Ollama, mistral.rs, vLLM) in milibus verorum checkpoints cursi sunt, back ends GPU operantes habent, plures architecturas et formata quantisationis cum i-quants tegunt, et exempla visionis tractant. Hic motor nihil horum testimonii adhuc habet. Si aliquid requiris quod hodie in certo exemplo magno operetur, uno eorum utere.
- Quid hic motor aliter facere conetur: instrumenta integritatis inserta (citationes quote-locked, modus reproducibilis cum apochis, analytica incertitudinis, designator qui dicit "hoc non curret" pro fragore), instrumenta linguae Romanicae primum, exempla maiora quam RAM tua vel machina tua, parva basis codicis Rust cum duabus dependentiis bibliothecae, et solae licentiae permissivae.

## Tabula bibliothecae

Formata et onerare: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Exempla: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Cursus: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Functiones distinctivae: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Computatio tempore probationis, accommodatio, repetitio: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodale: `vision`, `audio`. Quae horum `corbul` attingat in INNOVATIONS.md enumerantur; API bibliothecae adhuc mutari possunt.
