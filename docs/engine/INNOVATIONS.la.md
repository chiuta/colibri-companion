# Quid in hac machina differat

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Latina**

Notae verbis simplicibus de facultatibus quas aliae machinae locales plerumque non habent. Quaeque dicit quid faciat, ubi ad eam pervenias, et quid facere non possit. Omnes in exemplaribus syntheticis solis probatae sunt; nulla ab auctoribus in puncto salvo vero cucurrit. “In `corbul`” significat mandatum vel vexillum hodie exstare (`corbul help`); “solum bibliotheca” significat codicem Rust sine mandato. Vide [ENGINE.md](ENGINE.la.md) et [QUICKSTART.md](QUICKSTART.la.md).

## Integritas, apparatus et memoria

### Reticulum LAN (mesh)

Modulus `mesh`. In `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Exemplar nimis magnum pro una machina in ambitus stratarum dividitur, unum per computatrum. Solum status occultus inter ea migrat. Machinae probant se clavem communem habere (HMAC-SHA256 mutuum), omnis tabula MAC fert, magnitudines salutationis circumscribuntur, operarius mortuus remittitur et strata eius redistribuuntur. Logits f32 densi singulae machinae aequales sunt. Inventio UDP ex voluntate est: operarius sondis respondet solum cum `--discovery` vel `--discovery-port` incipitur (`--no-discovery` eam exstinguit), et `--discover` coordinatoris sondam diffundit et responsa operariorum qui idem exemplar tenent exspectat. *Non potest:* cryptare (utere reti fido vel VPN); in loopback solo probatum est; celeritas contra unam machinam non mensurata est.

### Fluxus stratarum

Modulus `stream_layers`. In `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (ad aestimationes). Exemplar densum RAM maius currit parvam fenestram stratarum in memoria tenendo et filo in tergo praecarpendo. Eventus exemplari in RAM aequales sunt. *Non potest:* omnis token omnia strata legit, itaque celeritas a celeritate disci circumscribitur; solum strata densa (exemplaria mixturae peritorum peritos directos per fluxum legunt, cum `--ram-budget`).

### Citationes clausura firmatae

Modulus `quotelock`. In `corbul`: `--sources FILE` (iterabile), `--no-lock`, `--citations FILE`; servitor `sources` accipit et `POST /v1/quotes/verify` praebet. Dum decodificatur, textus inter « et » debet esse locus verbatim fontis (tolerans maiusculae et minusculae, spatiorum, stilorum citationis et diacriticorum Romaniae); `[S3]«` citationem ad fontem 3 limitat. Verificator deinde quamque citationem classificat (verbatim, fons falsus, truncata, alterata, mixta, non fulta) et sententias extra citationes aestimat; relatio dicit cum limes operis attactus est (`limit_hit`). *Non potest:* textum circa citationes verum facere; responsa per fluxum nullum blocum citationum ferunt.

### Consiliator, gubernator et mensor energiae

Modulus `governor` (et `plan`, `hw`). In `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Ante onerationem dicit num exemplar capiatur, per fluxum currat, lente currat vel currere non possit, cum celeritate aestimata. Dum currit, gubernator temperaturam, memoriam et pilam (Linux) legit et fila et intermissiones suadet sine oscillatione. *Non potest:* celeritates aestimationes sunt (`--calibrate` machinam tuam per circiter unam secundam metitur); energia est suppositio nisi contator RAPL legi potest; intensitas carbonis (400 g/kWh) est signum locum tenens.

### Politicae KV-cache et imagines sessionis

Moduli `kvpolicy`, `snapshot`. In `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Colloquia longa intra budgetum memoriae tenent (attention sinks, heavy hitters, compressio suggesti) et colloquium servant vel resumunt ex fasciculo summa verificationis munito, prefixum servatum longissimum reutentes. Imagines clavem HMAC ferre possunt. *Non potest:* eiectio ex consilio damnum infert; `--kv-policy` et `--session` coniungi non possunt; colloquia longissima contextum exercitatum transire possunt.

### Modus reproducibilis et apochae

Moduli `simd` (commutator), `receipt`. In `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Apocha exemplar (vestigium Merkle ponderum), tokenizatorem, optiones samplatoris, suggestum et exitum cum catena hash notat, SHA-256 et clave HMAC optionali signata; `replay` eam iterum currit. Pondera laesa ad tensorem et frustum locantur. *Non potest:* alieno quicquam probare sine clave HMAC vel iterato cursu (nullae subscriptiones clavis publicae); exemplaria MoE et spatii status recusantur; ARM non probatum; modus reproducibilis celeritatem constat.

### Instrumenta linguae Romanianae in primo loco

Modulus `lang`. In `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (non in servitore). Normalizat ș/ț et ş/ţ, mojibake reficit, 27 linguas agnoscit, scripturas alienas in decodificatione vetat (Romanice: non ş ţ), numeros, pecuniam et dies Romanice format, diacritica deficientia restituit cum signo in omni verbo incerto. *Non potest:* restitutio lexico circiter 650 formarum utitur et in corpore non mensurata est; verba ambigua paucis regulis contextus resolvuntur; agnitio linguae circiter quinque verba requirit.

### Analytica incertitudinis

Modulus `confidence`. Solum bibliotheca (exemplum demonstrativum `confidence_demo`). Statistica per token, verbum, sententiam et responsum ad mappam caloris, heuristica perspicua periculi hallucinationis, notae consistentiae sui et instrumenta calibrationis. *Non potest:* nota periculi heuristica est, non detector veritatis.

## Computatio tempore probationis, accommodatio, inquisitio

### Quaestio et prospectus

Modulus `search`. In `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) et `--lookahead` in `generate` (`--ngram-min`, `--ngram-max`). Quaestio beam, best-of-N, suffragium consistentiae sui, arbor colloquii (bibliotheca), decodificatio speculativa per prompt lookup. *Non potest:* lookahead solum iuvat cum textus textum prius repetit; best-of-N bonum aestimatorem requirit.

### Decodificatio speculativa

Moduli `spec`, `selfspec`. In `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Idem responsum avidum et eadem distributio samplingis cum paucioribus transitibus plenis; exitus in fine apparet. Solum `--temperature`, `--top-k`, `--top-p`; non cum exitu structurato, apochis, sessionibus vel mesh. *Non potest:* celeritatem augeri promittere; self-speculation ad gradus simplices recidit pro anulis fenestrae labentis qui circumvolverentur, caches compactis et stratis exoneratis.

### Quantizatio mixta automatica et quantizator

Moduli `autoquant`, `quantize`. In `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) et `quantize IN OUT.gguf --type NAME | --recipe FILE`. Errorem ponderum per gregem tensorum in unaquaque forma metitur et formas sub budgeto magnitudinis eligit (problema sacci exactum vel avidum). *Non potest:* aestimat errorem ponderum, non qualitatem responsorum; ponit damna addi; i-quants non exstant.

### Vectores gubernationis et lens logitorum

Modulus `steer`. In `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Directionem ex duabus copiis suggestorum discit et ad fluxum residuum addit sine ponderibus mutandis; lens ostendit quid quaeque stratum praedicturum sit. *Non potest:* cum exemplaribus spatii status, exitu structurato, speculatione, apochis vel sessionibus operari; vector ex una accommodatione ab alia eiusdem formae accipitur.

### Inquisitio localis

Modulus `rag`. In `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Divisio in frusta lingua Romaniae conscia, index HNSW in Rust simplici, BM25 cum diacriticis complanatis, fusio ordinum, loci numerati `[S1]…` qui citationes clausura firmatas alunt, fasciculi summa verificationis muniti. *Non potest:* embedder ex defectu est embedder hashing (verba et partes verborum, non sensus); `--embed-model` status occultos exemplaris generativi adhibet (debilis); CLI in unaquaque vocatione iterum indicat et textum simplicem legit, non PDF vel fasciculos Office (bibliotheca adiumenta ingestionis habet).

### Mixtura exemplarium

Modulus `merge`. In `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linearis, SLERP, arithmetica munerum, TIES, DARE (seminatum) et sectiones stratarum, unum tensorem simul. Formae et ambitus ante scribendum verificantur; nexus symbolici non sequuntur. *Non potest:* qualitatem garantire; solum pondera safetensors scribit, numquam quantizata, et `config.json` et tokenizatorem ipse copias.

### Aqua-signum textus

Modulus `watermark`. In `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) et `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Inclinatio “indicis viridis” clave munita et detector z-score. *Non potest:* probationem dare; textus breves, codex et citationes parum signi ferunt; paraphrasis id removet; quisquis clavem habet id fingere potest; nullum signum non probat auctorem humanum esse.

## Multimodalia (solum bibliotheca)

### Visio

Moduli `vision`, `imageio`. Encoder stili CLIP/SigLIP, proiector, tegulatio, et uncus `Model::forward_segments` ad embeddings in suggestum immittenda; decoders pro PNG, JPEG (baseline et progressivo), BMP et PNM ex specificationibus scripti, cum limitibus magnitudinis. *Non potest:* a `corbul` adhiberi (solum textus); nullum punctum salvum verum cucurrit.

### Sonus

Modulus `audio`. Lectio et scriptio WAV, mutatio frequentiae exemplaris, FFT, notae log-mel, detectio vocis, cursor forma Whisper. *Non potest:* a `corbul` adhiberi; nullum punctum salvum Whisper verum cucurrit.

## Spatium status, hybrida et GPU (vide ENGINE.md)

Moduli `ssm`, `hybrid`, `mla`, et crate `companion-engine-gpu` cum limitibus suis in ENGINE.md describuntur.
