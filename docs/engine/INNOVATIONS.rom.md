# So si aver ande kada motori

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Romani**

Sade notura pa e funkcije so e aver lokale motorja uso but ni si len. Sako phenel so kerel, kai ašavel pe lende, thaj so ni šaj te kerel. Sa sas probime numa pe sintetike modelja; khanči ni sas startisardo le autorenge pe jekh čačo checkpoint. “Ando `corbul`” phenel kaj si adjes jekh komanda vaj jekh flag (`corbul help`); “numa biblioteka” phenel Rust kodo bi komanda. Dikh [ENGINE.md](ENGINE.rom.md) thaj [QUICKSTART.md](QUICKSTART.rom.md).

## Integriteti, hardware thaj memorija

### LAN mesh

Modulo `mesh`. Ando `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Jekh modeli so si but baro vaš jekh mašina si ćhindo ande kotora le layerengere, jekh vaš sako kompjuteri. Maškar lende džal numa o hidden state. E mašine sikaven kaj si len jekh kluči (mutuali HMAC-SHA256), sako frame si les jekh MAC, e baripena le handshake si limitime, jekh worker so mulo si ćhindo avri thaj leske layerja si pale diline pe aver. E logits dense f32 si jekhe sar pe jekh mašina. UDP discovery si opt-in: jekh worker javapil le probe numa te startisardo le `--discovery` vaj le `--discovery-port` (`--no-discovery` zorali te skinel les), thaj o `--discover` le koordinatoresko bičhavel jekh probe pe sa e mašine thaj ažukerel e javapa le workerendar so si len o isto modeli. *Ni šaj te:* kriptil (hasnisar jekh patjardo LAN vaj jekh VPN); probimo numa pe loopback; o sigipen pale jekh mašina ni sas merdo.

### Layer streaming

Modulo `stream_layers`. Ando `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (vaš kalkulo). Startil jekh dense modeli maj baro sar i RAM, rakhindoj ande memorija jekh tikno prozori le layerendar thaj ladinindoj angluno ande jekh background thread. E rezultatura si jekhe sar le modelesa sasto ande RAM. *Ni šaj te:* sako token genel sako layer, aleske o sigipen si limitime le disko; numa dense layerja (e mixture-of-experts modelja ćirden andar o disko pe lengere e routed experts, le `--ram-budget`).

### Citacije phandle le quoteoske (quote-locked)

Modulo `quotelock`. Ando `corbul`: `--sources FILE` (šaj te ramos les but drom), `--no-lock`, `--citations FILE`; o server lel `sources` thaj del `POST /v1/quotes/verify`. Kana dekodil, o teksto maškar « thaj » trebul te ovel jekh passage verbatim andar jekh izvori (na dikhel te si bare vaj tikne lava, spaciurja, e stilurja le quoteurenge thaj e romane diakritike); `[S3]«` limitil jekh quote ko izvori 3. Pale jekh verifikatori klasifikil sako quote (verbatim, ghalato izvori, ćhindo, pharuvdo, jekhdino, na-suportisardo) thaj del score e propozicijenge avri andar e quoteurja; o raporti phenel kana jekh limiti le butjako sas ankhlo (`limit_hit`). *Ni šaj te:* kerel o teksto trujal e quoteurja te ovel čačo; e javapa le streaming ni lel khanči blok le citacijengo.

### Planner, governor thaj o merimos le energijako

Modulo `governor` (thaj `plan`, `hw`). Ando `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Angla te ladines, phenel te o modeli arakhel than, te ćirdel andar o disko, te kerel buči pomalo vaj te naj šaj te startil, le jekhe kalkulisardo sigipnaha. Kana startil, o governor genel o ćil, i memorija thaj i bateria (Linux) thaj del godji vaš e threadurja thaj e pauze bi te džal opre-tele. *Ni šaj te:* e sigipena si kalkulo (`--calibrate` merel ko tiro kompjuteri andar jekh sekunda); i energija si jekh gindipen te naj genlo jekh RAPL counter; o carbon intensity (400 g/kWh) si jekh than-ačhado.

### Politikes vaš o KV-cache thaj snapshoturja le sesijengere

Modulurja `kvpolicy`, `snapshot`. Ando `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Rakhen e lunge vakeripena ande jekh bugeti le memorijako (attention sinks, heavy hitters, compression le promptoskoro) thaj rakh vaj džal majdur le jekhe vakeripnaha andar jekh fišieri le checksumosa, hasnisarindoj o maj lungo prefiksi so sas rakhlo. E snapshoturja šaj te len jekh HMAC le klučesa. *Ni šaj te:* e eviction xalavel informacija, aver kerdi kadaleske; `--kv-policy` thaj `--session` ni šaj te hasnisaren pe jekhetane; e but lunge vakeripena šaj te nakhen o kontekst so sas sikado.

### Reproducible mod thaj receipturja

Modulurja `simd` (o prekidači), `receipt`. Ando `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Jekh receipt zapisinel o modeli (jekh Merkle fingerprint le ponderengo), o tokenizeri, e setingurja le samplereskere, o prompt thaj o avri-teksto le hash ćirdimasa, pecatisardo le SHA-256 thaj jekh HMAC kluči so naj mangle; `replay` startil les pale. E xalade ponderi si arakhle džal dži ko jekh tensori thaj jekh kotor. *Ni šaj te:* dokazil khanči jekhe strainoske bi o HMAC kluči vaj bi jekh pale-start (naj podpisurja le public klučesa); MoE thaj state-space modelja si mudarde; ARM ni probimo; o reproducible mod xarčil o sigipen.

### Romanian-first čhibakere instrumentura

Modulo `lang`. Ando `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (naj ando server). Normalizil ș/ț thaj ş/ţ, kerel pale o mojibake, pindžarel 27 čhiba, mudarel e strainenge ramipena kana dekodil (Romanian: bi ş ţ), formatil e romane numrura, love thaj datumura, irinel e diakritike so naj, markindoj sako lav so naj ujo. *Ni šaj te:* i irinipen hasnisarel jekh lexiko le dži 650 formendar thaj ni sas merdi pe jekh korpus; e lava so si but značenja si alosarde le nekobor regulenca le kontekstoske; i pindžaripen le čhibako mangel dži 5 lava.

### Uncertainty analitika

Modulo `confidence`. Numa biblioteka (demo example `confidence_demo`). Statistike pe token, lav, propozicija thaj javapi vaš jekh heat-map, jekh transparento heuristika le risko le halucinacijako, scorurja le self-consistency thaj instrumentura vaš kalibracija. *Ni šaj te:* o score le riskosko si jekh heuristika, na jekh detektori le čačipnaskoro.

## Test-time compute, tuning, rodipen

### Search thaj lookahead

Modulo `search`. Ando `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) thaj `--lookahead` pe `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, self-consistency voting, jekh kašt le vakeripnaskoro (biblioteka), prompt-lookup speculative decoding. *Ni šaj te:* o lookahead ažutil numa kana o teksto irinel jekh maj purano teksto; best-of-N mangel jekh lašo scoreri.

### Speculative decoding

Modulurja `spec`, `selfspec`. Ando `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. O isto greedy javapi thaj i isto sampling distribucija le maj thode sasti passes; o avri-teksto avel ando agor. Numa `--temperature`, `--top-k`, `--top-p`; naj le structured output, le receipturenca, le sesijenca vaj le mesh. *Ni šaj te:* te phenel kaj ovela maj sigo; i self-speculation irinel ko sade pasurja vaš e sliding-window ringurja so ka irin pale ko začetko, vaš e kompaktime cache-ija thaj vaš e layerja ćhivde avri.

### Automatiko mixed kvantizacija thaj o kvantizeri

Modulurja `autoquant`, `quantize`. Ando `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) thaj `quantize IN OUT.gguf --type NAME | --recipe FILE`. Merel o xalipen le ponderengo pe sako grupo tensorengo ande sako format thaj alosarel formaturja tela jekh bugeti le baripnaskoro (exact knapsack vaj greedy). *Ni šaj te:* kalkulil o xalipen le ponderengo, na i kvaliteti le javapengiri; gindil kaj e xalipena si adunime; e i-kvantizacije naj.

### Steering vektorja thaj logit lens

Modulo `steer`. Ando `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Sikol jekh direkcija andar duj seti le promptengiri thaj thol la ando residual stream bi te pharuvel e ponderi; o lens sikavel so predictisardas sako layer. *Ni šaj te:* kerel buči le state-space modelenca, le structured output, le speculacija, le receipturenca vaj le sesijenca; jekh vektori andar jekh fine-tune lel pe vi andar aver le isto formasa.

### Lokalo rodipen

Modulo `rag`. Ando `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Chunking so džanel e romana čhib, jekh HNSW index ande sado Rust, BM25 le diakritike skinde, rank fusion, passage-a numerisarde `[S1]…` so denas citacije quote-locked, fišierja le checksumosa. *Ni šaj te:* o implicito embedderi si jekh hashing embedderi (lava thaj kotora le lavengere, na značenje); `--embed-model` hasnisarel e hidden states jekhe generative modeleskere (slabo); o CLI kerel pale index pe sako drom thaj genel sado teksto, na PDF vaj Office fišierja (i biblioteka si les ažutipnaskere funkcije vaš ladinipen).

### Merge le modelengo

Modulo `merge`. Ando `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linear, SLERP, task arithmetic, TIES, DARE (seeded) thaj layer slices, jekh tensori sako drom. E forme thaj e raftura si verifikisarde angla o ramipen; e symlinkurja ni džan palal. *Ni šaj te:* del garancija vaš i kvaliteti; ramol numa safetensors ponderi, khonikor kvantizisarde, thaj tu korkoro kopirisares o `config.json` thaj o tokenizeri.

### Text watermark

Modulo `watermark`. Ando `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) thaj `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Jekh “green list” bias le klučesa thaj jekh z-score detektori. *Ni šaj te:* del dokaz; e tikne tekstura, o kodo thaj e quoteurja del tikno signali; paraphrase nakhavel les; kon si les o kluči šaj te kerel les falš; te naj marka ni dokazil kaj ramosas les jekh manuš.

## Multimodal (numa biblioteka)

### Vision

Modulurja `vision`, `imageio`. Jekh encoderi sar CLIP/SigLIP, projektori, tiling, thaj jekh `Model::forward_segments` hook vaš te ćhives embedding-urja ande jekh prompt; dekoderja vaš PNG, JPEG (baseline thaj progresivo), BMP thaj PNM ramome andar e specifikacije, le limiturjenca pe baripen. *Ni šaj te:* te hasnisares les andar `corbul` (numa teksto); khanči čačo checkpoint ni sas startisardo.

### Audio

Modulo `audio`. Genipen thaj ramipen le WAV, resampling, FFT, log-mel features, voice-activity detection, jekh runner le Whisper-layoutosa. *Ni šaj te:* te hasnisares les andar `corbul`; khanči čačo Whisper checkpoint ni sas startisardo.

## State-space, hybrid thaj GPU (dikh ENGINE.md)

Modulurja `ssm`, `hybrid`, `mla`, thaj o crate `companion-engine-gpu` si dikhle, lengere limiturjenca, ande ENGINE.md.
