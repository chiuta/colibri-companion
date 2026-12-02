# Machina clean-room (`companion-engine` et `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Latina**

Alia documenta: [INNOVATIONS.md](INNOVATIONS.la.md) · [QUICKSTART.md](QUICKSTART.la.md) · [CLEANROOM.md](CLEANROOM.la.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.la.md)

**Status: alpha.** Omnia quae sequuntur probata sunt in parvis punctis salvis (checkpoints) syntheticis, in fasciculis referentiae tokenizatoris et in textu exempli notato. **Nullum exemplar verum ex Hugging Face depositum ab auctoribus per hanc machinam cucurrit**, carta graphica eam tantum in commentario unius probatoris cucurrit (RTX 2080: pars matricum exemplaris Gemma 4; exactitudo ad CPU relata et celeritas non mensae sunt), et viae codicis ARM, macOS et Windows hic non cucurrerunt. Lege “Verificata et non verificata” antequam assertioni ullae credas. `corbul capabilities` eosdem limites ex ipso binario imprimit.

## Quid sit

Machina inferentiae localis pro exemplaribus linguae, ab initio in Rust scripta ex descriptionibus publicis formarum fasciculorum et commentationibus editis.

| Crate | Quid sit |
|---|---|
| `crates/engine` (`companion-engine`) | Bibliotheca: formae fasciculorum, tokenizator, quantizatio, transitus prorsus (forward passes), sampling, et instrumenta addita in INNOVATIONS.md. Dependentiae tempore cursus: solum `serde_json` et `memmap2`. |
| `crates/engine-cli` (`corbul`) | Linea imperativa et servitor localis cum OpenAI / Ollama / Anthropic compatibilis, cum facie interretiali inclusa. A bibliotheca et `serde_json` pendet. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Nuclei WGSL et aemulatio eorum in processore. Cursor machinae (`wgpu`, `pollster`) post facultatem cargo `wgpu` est, quae ex defectu exstincta est. **Versiones editae `corbul` utuntur `--features wgpu`: exempla densa et Gemma 4 magnas matrices suas in charta ponunt intra modum memoriae (90 % chartae, semper 1,5 GB liberis relictis) et reliqua in CPU tenent; sine hac facultate `corbul doctor` tantum relationem facultatum imprimit.** |

Separata est ab applicatione scrinii Colibri Companion neque eam substituit; ea adhuc colibri JustVugg regit. Hanc machinam ut alterum finem posteriorem applicationis adhibere consilium est, non factum.

## Quid sustineat

**Fasciculi.** GGUF v2 et v3 (caput et tabula tensorum leguntur sine pondera tangendo); scriptor GGUF per fluxum pro exitibus memoria maioribus; safetensors, singuli vel in partes divisi cum indice; `config.json`, `tokenizer.json` et formulae colloquii Hugging Face; depositor exemplarium (modulus `hub`, per `curl`, cum `wget` anonymo ut subsidio; resumptio, verificationes SHA-256, depositiones ad commissionem pactae, limites magnitudinis, recusatio redirectionum ad http simplex).

**Quantizatio.** Decodificantur: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 genera). Encoders pro eisdem generibus exstant, cum pondere matricis momenti et recipis per tensorem. Pondera in memoria quantizata manent; productum matricis et vectoris numquam totam matricem expandit. **Non sustinentur:** reliqua i-quants (IQ1, IQ2, IQ3), quorum cancelli inquisitionis hic non reproducuntur, et omne genus quod in indice non est. IQ4_NL et IQ4_XS ex descriptione formae scripta sunt et cum blocis manu aedificatis verificata; nullus fasciculus ab alio instrumento factus lectus est.

**Architecturae.**

| Familia | Status in `corbul` |
|---|---|
| Decoders densi: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 et similes (norma RMS vel layer, GQA/MQA, RoPE cum scalis linearibus, Llama-3, YaRN et LongRoPE et rotatione partiali, QK-norm, biases, soft-capping, fenestrae labentes, MLP portatum vel simplex) | Onerati et currentes (formula colloquii, serve, omnes optiones) |
| Mixtura peritorum: Mixtral, Qwen-MoE, periti GGUF coacervati, periti communes, periti directi ex disco per fluxum cum cella LRU | Onerati et currentes |
| Spatium status: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulus `ssm`) | Currunt per `generate` et `chat` ut **continuatio textus simplicis**: nulla formula colloquii, nullus exitus structuratus, nullum `serve`. RWKV in forma GGUF non sustinetur (solum safetensors) |
| Hybrida: Jamba et Bamba (modulus `hybrid`) | Idem quod in ordine spatii status. Zamba et Zamba2 non sustinentur |
| Attentio latens multicapitata (DeepSeek-V2/V3, Kimi-K2; modulus `mla`) | **Solum bibliotheca.** Blocus exstat et de constantia interna probatus est, sed `corbul` tale exemplar non congregat (`corbul capabilities` negat) |
| Encoder visionis (ViT, CLIP, SigLIP; modulus `vision`, decoders in `imageio`) et pars prima soni cum cursore forma Whisper (modulus `audio`) | **Solum bibliotheca.** `corbul` solum textum accipit |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, exemplaria encoder-decoder (T5…), RoBERTa/XLM-R et alii encoders non-BERT | Non sustinentur; `corbul` id dicit pro eo ut coniciat |
| Encoders familiae BERT (BERT, MiniLM, bge, e5, cross-encoders ms-marco; moduli `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Solum plicae Hugging Face. Contra referentiam f64 simplicem verificati, et tokenizator WordPiece contra referentiam BERT llama.cpp (46 ex 46 casibus); nullum punctum salvum verum cucurrit |
| Termini embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Operantur: status occulti finales coniuncti (media, ultimus vel primus), ex defectu longitudinis unitariae |
| Termini reranking | Respondent 501 (non implementati) |

**Tokenizator.** BPE ad gradum byte et exemplaria stili SentencePiece, regulae pre-tokenizatoris pro 12 familiis, tokens additi, recidiva ad byte, formulae ex `tokenizer_config.json` et metadatis GGUF. WordPiece (familia BERT) tokenizatorem suum habet in modulo `wordpiece`: `tokenizer.json` Hugging Face et vocabularia GGUF `bert`, 46 ex 46 casibus aequales referentiae BERT llama.cpp.

**Sampling.** Temperatura, top-k, top-p, min-p, typical-p, poenae repetitionis / praesentiae / frequentiae, Mirostat 1 et 2, DRY, XTC, specificatio JSON samplatoris, fortuitum seminatum; decodificatio coacta per JSON, Schema JSON, expressionem regularem vel grammaticam GBNF (cum budgetis operis ne grammatica hostilis processum suspendat); logit bias et catenae sistentes per servitorem. Decodificatio speculativa: exemplar adumbrationis (draft), prompt lookup, self-speculation (vide INNOVATIONS.md).

**Servitor.** `corbul serve` praebet `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` et `/v1/messages/count_tokens` (stilus Anthropic), terminos Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, administrationem exemplarium `/models`, `/models/load`, `/models/unload`, praeterea `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` et faciem interretialem in `/` et `/ui` (octo linguae). Vocatio instrumentorum per formulas colloquii sustinetur. Viae embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) unum vectorem per ingressum reddunt ex statibus occultis finalibus normatis ultimae stratae; corpus accipit `input` (catenam, ids tokenum, vel indicem alterutrius; maxime 64 ingressus et 65 536 tokens), `pooling` (`mean` ex defectu, `last`, `first`), `normalize` (ex defectu verum), `dimensions`, `truncate` et `encoding_format` (`float` vel `base64`). Pro exemplaribus decoder destinatae sunt, quorum vectores usui sunt sed ad inquisitionem (retrieval) non exercitati. Cum `--encoder FOLDER` (plica familiae BERT) eaedem viae ex eo encoder respondent cum `model` nomen plicae eius est vel nullus decoder onustus est, coniunctione qua exercitatus est utens (`pooling` esse potest `cls` vel `mean`); `/v1/rerank` et `/rerank` tum `documents` contra `query` cum cross-encoder aestimant (`top_n`, `return_documents`). Sine `--encoder` viae rerank 501 respondent; encoder sine capite classificationis 400 respondet. Responsa per fluxum nullum blocum citationum quotae ferunt.

**Apparatus.** Nuclei CPU tempore cursus eliguntur: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon et neon+dotprod (aarch64); `ENGINE_SIMD` unum cogit. Piscina filorum perpetua, detectio apparatus et NUMA, et consiliator (`corbul plan`, `corbul doctor`) decernunt quid in RAM maneat. Nuclei GPU numquam in GPU cucurrerunt (vide infra).

## Exactitudo

- **Pondera f32 densa:** viae coacervatae et unius tokeni, mesh, fluxus stratarum et caches logits bit-identicos praebent.
- **Pondera quantizata:** bit-identitas inter aestimationem coacervatam et unius tokeni solum valet cum `exact_batch` accensum est. Verificatio, circuli verificationis self-speculativae et exsecutor coacervationis id accendunt. Prefill ordinarium via celeriore (dequantizare, deinde tegere) utitur et ab aestimatione unius tokeni solum strepitu rotundationis differt.
- **Modus reproducibilis** (`--reproducible` vel `ENGINE_REPRODUCIBLE=1`): eventus identici per varietates nucleorum x86 et numeros filorum quas probare potuimus. ARM non probatum est. Celeritatem constat.
- Mirostat 1 in aestimatione sua numero candidatorum reliquorum utitur, non magnitudine vocabulari (deviatio documentata).

## Verificata et non verificata

| Area | Status |
|---|---|
| Probationes unitariae, integrationis, adversariae et fuzz in punctis salvis syntheticis (Linux x86-64). Numeri cum omni commissione mutantur; `cargo test --workspace` curre ad numerum praesentem | Transeuntes in ultimo cursu pleno. Fasciculi hostiles et truncati errores reddunt. |
| Tokenizator contra fasciculos referentiae llama.cpp, 12 familiae | 46 ex 46 casibus aequales (fasciculi referentiae ex GitHub allati; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Solum tokenizator, non exemplaria tota. |
| Exemplar Hugging Face verum per `corbul` (quaelibet familia) | **Ab auctoribus non cucurrit.** Arena aedificationis huggingface.co attingere non potuit. Opus CI manuale GGUF llama minimum (`stories260K`) per CLI currit; nondum cucurrit |
| Permutatio ordinum Q/K stili llama.cpp, variantes metadatorum GGUF | Ex descriptionibus publicis implementata; in fasciculis veris non verificata |
| Quantizatores et dequantizatores | Blocos manu computati et circuitus ad originem; cum fasciculis ab aliis instrumentis scriptis non comparati |
| Exsecutio GPU | **Pro parte cucurrit.** Nuclei per `naga` et aemulationem Rust validantur; `corbul` ab auto-probatione in charta incipit et ad CPU redit pro matricibus sine nucleo. Commentarius unius probatoris (RTX 2080) 181 ex 329 matricibus in charta ostendit; celeritas, exactitudo ad CPU relata et ceteri fabricatores non verificantur |
| ARM / NEON, macOS, Windows | **Hic non cucurrerunt.** Sondae in textu exempli notato probantur. Fluxus operis CI matricem pro eis habet sed numquam cucurrit |
| Mamba, RWKV, Jamba/Bamba, MLA, visio, sonus | Solum probationes constantiae internae; nullum punctum salvum verum adhibitum est |
| Mesh | Solum loopback; authenticum, non cryptatum; nulla mensura celeritatis |
| Celeritas | **Nulli numeri fidi.** Machina aedificationis duo nuclea communia habebat. Celeritates Autopilot aestimationes sunt |
| Licentiae dependentiarum | Cum `cargo-deny` ad commissionem b496ba5 verificatae; mutationes posteriores nondum iterum verificatae |
| Translationes documentorum | Machina adiuvante; nondum recognitio a locutore nativo |

## Variabiles ambientis

| Variabilis | Effectus |
|---|---|
| `COLIBRI_THREADS` | Magnitudo piscinae filorum globalis (ex defectu: nuclea utilia). A bibliotheca primum lecta |
| `ENGINE_SIMD` | Varietatem nuclei nomine cogere (comparationes, relationes errorum) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` vel `on`: modus reproducibilis ab initio |
| `ENGINE_BACKEND` | `cpu`, `gpu` vel `auto` (non positum = auto). `corbul` quoque eam legit: `ENGINE_BACKEND=cpu` omnia in CPU tenet (utile ad celeritates comparandas vel ad chartam graphicam excludendam) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Electio adaptoris pro crate GPU: index, API graphica, licentia adaptoris programmatici. Ab relatione facultatum `corbul doctor` legitur; ipse motor adaptorem secundum regulas suas praefinitas eligit |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Indicium accessus pro repositoriis clausis (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Speculum hospitis Hugging Face |
| `CORBUL_TOKEN` | Indicium bearer commune `corbul serve` (idem quod `--token`) |
| `CORBUL_MESH_KEY` | Clavis mesh pro `worker` et `--workers`/`--discover` (idem quod `--key`) |
| `CORBUL_CONFIG_DIR` | Ubi Modelfiles per `POST /api/create` creati servantur (idem quod `--config-dir`; ex defectu `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Plica punctorum inspectionis quaestionum in disco servatorum (ut `--state-dir`; applicatio eam ad plicam `state` suorum datorum ponit; modus magnitudinis `--state-max`, ex more 2 GB). Solus Gemma 4 statum suum servat |
| `CORBUL_PREFILL_DEVICE` | `gpu` aut `cpu`: quis longum promptum legat (ex more: primae partes in utroque metiuntur et pars celerior manet; acta dicunt quae) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | In Windows a sonda apparatus leguntur; non tu eas ponis |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Moderamina seriei probationum: plica vocabulari, familias circumscribere, probationem omissam deficere cogere, deficere cogere si `curl`/`wget` desunt, hash aureos regenerare, magnitudo cursus adversarii |

## Declaratio clean-room

Nullus codex ex colibri, llama.cpp vel alia machina inferentiae lectus vel copiatus est dum haec machina scribebatur. Formae et algorithmi ex specificationibus publicis, commentationibus et dispositionibus fasciculorum veniunt. Exemplar quod codicem scripsit in textu publico exercitatum est qui tales proiecta includere potest; vide [CLEANROOM.md](CLEANROOM.la.md) pro processu et limitibus eius.

## Quomodo cum aliis machinis localibus comparetur

Nullam comparationem directam (head-to-head) exegimus, itaque hic nullae assertiones de celeritate vel qualitate sunt.

- Machinae stabilitae (llama.cpp, Ollama, mistral.rs, vLLM) in milibus punctorum salvorum verorum cucurrerunt, fines posteriores GPU operantes habent, plures architecturas et formas quantizationis comprehendunt (i-quants inclusis), et exemplaria visionis tractant. Haec machina nihil huius testimonii adhuc habet. Si aliquid quaeris quod hodie in exemplari magno certo operetur, una earum utere.
- Quid haec machina aliter facere conetur: instrumenta integritatis inclusa (citationes clausura citationis firmatae, modus reproducibilis cum apochis, analytica incertitudinis, consiliator qui dicit “hoc non curret” pro eo ut ruat), instrumenta linguae Romanianae in primo loco, exemplaria maiora quam RAM tua vel machina tua, basis codicis Rust parva cum duabus dependentiis bibliothecae, et licentiae permissivae solae.
- Ab alpha.26 machina longam quaestionem in partibus usque ad CCLVI tokena legit, producta gravia tabulae graphicae committere potest (utrumque latus metitur et celerius servat; tabula quae male respondet excluditur) et in disco puncta custodiae longarum quaestionum servat, ne quaestio repetita iterum legatur. Nihil horum cum llama.cpp, Ollama vel LM Studio comparatum est. Eorum lectio in tabula graphica (CUDA, Vulkan, ROCm) matura est et in eodem computatro celerior esse putanda est. `corbul bench model.gguf` age ut in tuo computatro metiaris.

## Tabula bibliothecae

Formae et onerandi: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Exemplaria: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Tempus cursus: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Facultates propriae: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Computatio tempore probationis, accommodatio, retrieval: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodalia: `vision`, `audio`. Quae ex his `corbul` attingat in INNOVATIONS.md recensentur; API bibliothecae adhuc mutari possunt.
