# Quid in hoc motore diversum sit

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · **Latina**

Notae sermone simplici de functionibus quas alii motores locales plerumque non habent. Quaeque dicit quid faciat, ubi ad eam perveniatur, et quid facere non possit. Omnes solum in exemplis syntheticis probatae sunt; nulla ab auctoribus in vero checkpoint cursa est. "In `corbul`" significat mandatum vel notam hodie exstare (`corbul help`); "library only" significat codicem Rust sine mandato. Vide [ENGINE.md](ENGINE.md) et [QUICKSTART.md](QUICKSTART.md).

## Integritas, ferramenta et memoria

### Mesh LAN

Modulus `mesh`. In `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Exemplum nimis magnum pro una machina in ambitus stratorum dividitur, unum per computatrum. Solus status occultus inter eas iter facit. Machinae probant se clavem communem habere (HMAC-SHA256 mutuum), omne quadrum MAC fert, magnitudines handshake limitantur, operarius mortuus omittitur et strata eius redistribuuntur. Logits f32 densi unam machinam aequant. Detectio UDP opt-in est: operarius sondis respondet solum cum cum `--discovery` vel `--discovery-port` incipitur (`--no-discovery` eam exstinguit), et `--discover` coordinatoris sondam diffundit et responsa operariorum idem exemplum tenentium exspectat. *Non potest:* encryptare (LAN fida vel VPN utere); in loopback tantum probatum; celeritas contra unam machinam non mensa est.

### Fluxus stratorum

Modulus `stream_layers`. In `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pro aestimationibus). Exemplum densum maius quam RAM currit parvam fenestram stratorum in memoria tenendo et in filo fundi praecarpendo. Eventus exemplum in RAM aequant. *Non potest:* omne tokenum omne stratum legit, itaque celeritas celeritate disci limitatur; solum strata densa (exempla mixture-of-experts peritos suos directos pro eo fluunt, cum `--ram-budget`).

### Citationes quote-locked

Modulus `quotelock`. In `corbul`: `--sources FILE` (iterabile), `--no-lock`, `--citations FILE`; servitor `sources` accipit et `POST /v1/quotes/verify` offert. In decodificatione, textus inter « et » locus verbatim fontis esse debet (tolerans casus, spatiorum, stilorum citationum et diacriticorum Romanicorum); `[S3]«` citationem ad fontem 3 limitat. Verificator deinde quamque citationem classificat (verbatim, fons falsus, truncata, alterata, confusa, non sustentata) et sententias extra citationes aestimat; relatio dicit cum limes operis attactus est (`limit_hit`). *Non potest:* textum circa citationes verum facere; responsa streaming blocum citationum non ferunt.

### Designator, gubernator et mensor energiae

Modulus `governor` (et `plan`, `hw`). In `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Ante onerationem dicit utrum exemplum capiatur, fluat, lente currat vel currere non possit, cum celeritate aestimata. Dum currit, gubernator temperaturam, memoriam et pilam (Linux) legit et fila et pausas suadet sine oscillatione. *Non potest:* celeritates aestimationes sunt (`--calibrate` machinam tuam circiter unam secundam metitur); energia suppositio est nisi numerator RAPL legibilis est; intensitas carbonis (400 g/kWh) est locum tenens.

### Consilia cache KV et instantanea sessionum

Moduli `kvpolicy`, `snapshot`. In `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Colloquia longa intra rationem memoriae servant (attention sinks, heavy hitters, compressio promptorum) et colloquium e fasciculo summa inspecto servant vel resumunt, longissimo praefixo servato iterum usi. Instantanea HMAC clavi ferre possunt. *Non potest:* eiectio ex consilio damnosa est; `--kv-policy` et `--session` coniungi non possunt; colloquia longissima contextum exercitatum transire possunt.

### Modus reproducibilis et apochae

Moduli `simd` (commutator), `receipt`. In `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Apocha exemplum (digitum Merkle ponderum), tokenizerem, optiones samplatoris, prompt et output cum catena hash notat, SHA-256 et clave HMAC optionali sigillata; `replay` eam iterum currit. Pondera laesa ad tensorem et frustum localizantur. *Non potest:* extraneo quidquam probare sine clave HMAC vel nova cursu (nullae signaturae clavis publicae); exempla MoE et state-space recusantur; ARM non probatum; modus reproducibilis celeritatem constat.

### Instrumenta linguae Romanicae primum

Modulus `lang`. In `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (non in servitore). Normalizat ș/ț et ş/ţ, mojibake reparat, 27 linguas agnoscit, scripta aliena in decodificatione vetat (Romanice: nulla ş ţ), numeros, pecuniam et dies Romanice format, diacritica deficientia restituit cum nota in omni verbo incerto. *Non potest:* restitutio lexico circiter 650 formarum utitur et in corpore non mensa est; verba ambigua paucis regulis contextus solvuntur; agnitio linguae circiter quinque verba requirit.

### Analytica incertitudinis

Modulus `confidence`. Solum bibliotheca (exemplum demonstrativum `confidence_demo`). Statistica per tokenum, verbum, sententiam et responsum pro charta caloris, heuristica perspicua periculi hallucinationis, notae self-consistency et instrumenta calibrationis. *Non potest:* nota periculi heuristica est, non detector veritatis.

## Computatio tempore probationis, accommodatio, repetitio

### Quaestio et lookahead

Modulus `search`. In `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) et `--lookahead` in `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, suffragium self-consistency, arbor colloquii (bibliotheca), decodificatio speculativa prompt-lookup. *Non potest:* lookahead solum iuvat cum textus textum prius repetit; best-of-N bonum aestimatorem requirit.

### Decodificatio speculativa

Moduli `spec`, `selfspec`. In `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Idem responsum avidum et eadem distributio samplationis cum paucioribus transitibus plenis; output in fine apparet. Solum `--temperature`, `--top-k`, `--top-p`; non cum output structurato, apochis, sessionibus vel mesh. *Non potest:* acceleratum promittere; self-speculation ad passus simplices recidit pro anulis fenestrae labentis qui circumvolverentur, cache compactis et stratis exoneratis.

### Quantisatio mixta automatica et quantisator

Moduli `autoquant`, `quantize`. In `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) et `quantize IN OUT.gguf --type NAME | --recipe FILE`. Errorem ponderum per gregem tensorum in quoque formato metitur et formas sub budget magnitudinis eligit (knapsack exactus vel avidus). *Non potest:* errorem ponderum aestimat, non qualitatem responsorum; supponit damna addi; i-quants non exstant.

### Vectores gubernationis et lens logitorum

Modulus `steer`. In `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Directionem ex duobus copiis promptorum discit et eam fluvio residuali addit sine ponderibus mutandis; lens ostendit quid quodque stratum praedicturum sit. *Non potest:* cum exemplis state-space, output structurato, speculatione, apochis vel sessionibus operari; vector ex uno fine-tune ab alio eiusdem formae accipitur.

### Repetitio localis

Modulus `rag`. In `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Segmentatio Romanice conscia, index HNSW in Rust simplici, BM25 cum plicatura diacriticorum, fusio graduum, loci numerati `[S1]…` citationes quote-locked alentes, fasciculi summa inspecti. *Non potest:* embedder praesumptus est embedder hashing (verba et partes verborum, non significatio); `--embed-model` status occultos exempli generativi adhibet (infirmus); CLI per vocationem reindexat et textum simplicem legit, non fasciculos PDF vel Office (bibliotheca adiutores ingestionis habet).

### Confusio exemplorum

Modulus `merge`. In `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linearis, SLERP, task arithmetic, TIES, DARE (cum semine) et sectiones stratorum, unum tensorem semel. Formae et ambitus ante scribendum inspiciuntur; symlinks non sequuntur. *Non potest:* qualitatem garantire; solum pondera safetensors scribit, numquam quantisata, et `config.json` et tokenizerem ipse copias.

### Watermark textus

Modulus `watermark`. In `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) et `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Inclinatio "green list" clave regita et detector z-score. *Non potest:* probationem dare; textus breves, codex et citationes parvum signum ferunt; paraphrasis id removet; quisquis clavem habet eum fingere potest; nulla nota non probat auctorem humanum.

## Multimodale (solum bibliotheca)

### Visio

Moduli `vision`, `imageio`. Encoder generis CLIP/SigLIP, projector, tegulatio, et uncus `Model::forward_segments` ad embeddings in prompt inserendos; decodificatores pro PNG, JPEG (baseline et progressivo), BMP et PNM ex specificationibus scripti, cum limitibus magnitudinis. *Non potest:* a `corbul` adhiberi (solum textus); nullum verum checkpoint cursum est.

### Sonus

Modulus `audio`. Lectio et scriptio WAV, resamplatio, FFT, notae log-mel, detectio activitatis vocis, cursor dispositionis Whisper. *Non potest:* a `corbul` adhiberi; nullum verum checkpoint Whisper cursum est.

## State-space, hybrida et GPU (vide ENGINE.md)

Moduli `ssm`, `hybrid`, `mla`, et crates `companion-engine-gpu` cum limitibus suis in ENGINE.md describuntur.
