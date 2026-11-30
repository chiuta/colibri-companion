# So si diferite ande kaja motorka

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · **Romani čhib** · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Sade notici pala e funkcie save e avera lokale motorki but vari na len. Sako phenel so kerel, kaj džaves ke lende, thaj so na šaj te kerel. Sa sas probime numa pe sintetike modelura; nijekh na sas ćelo pe jekh ćaćo checkpoint le autorenge. "Ande `corbul`" phenel ke si adadives jekh komanda vaj flag (`corbul help`); "numa biblioteka" phenel Rust kodo bi komanda. Dikh [ENGINE.md](ENGINE.md) thaj [QUICKSTART.md](QUICKSTART.md).

## Integritate, hardware thaj memorie

### LAN mesh

Modulo `mesh`. Ande `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Jekh model but baro pala jekh mašina si ćhindo ande layer intervali, jekh pala sako kompjutero. Numa o hidden state džal maškar lende. E mašini sikaven ke si len jekh key (mutual HMAC-SHA256), sako frame del jekh MAC, e handshake baripa si ćhide tavasa, jekh mulo worker si ćhido avri thaj lesko layer-a si dine pale. Dense f32 logits si jekh le jekhe mašinako. E UDP discovery si opt-in: jekh worker del rezposta e probe-urenge numa kana si startime le `--discovery` vaj `--discovery-port` (`--no-discovery` ćhivel les avri), thaj o `--discover` le coordinator-eskoro bičhalel jekh probe thaj užarel e rezposta katar workers save si le isto model. *Na šaj:* te kriptinel (folosin jekh pačivalo LAN vaj jekh VPN); sas probime numa pe loopback; e viteza pala jekh mašina na sas ćhindi.

### Layer streaming

Modulo `stream_layers`. Ande `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pala kalkulaciji). Ćelel jekh dense model maj baro sar e RAM le ačhavipasa ande memorie jekh tikno prozoro le layer-engoro thaj le anglal-lelipasa ando jekh fono thread. E rezultati si jekh le modelosa ande RAM. *Na šaj:* sako token genel sako layer, aleske e viteza si ćhindi katar e viteza le diskosiri; numa dense layer-a (e mixture-of-experts modelura streaminen peske routed experts, le `--ram-budget`).

### Quote-locked citacie

Modulo `quotelock`. Ande `corbul`: `--sources FILE` (šaj te ćhivel pes maj but vari), `--no-lock`, `--citations FILE`; o serveri lel `sources` thaj del `POST /v1/quotes/verify`. Kana kerel decoding, o lilvaro maškar « thaj » si te avel jekh kotor verbatim katar jekh sursa (lokho pala baro/tikno ćhib, rindura, cite stilura thaj Romane diakritice); `[S3]«` limitinel jekh citat ke sursa 3. Jekh verifier atunči klasifikinel sako citat (verbatim, nalašo sursa, ćhindo, paruvdo, čhidlo, na sikavdo) thaj del score e frazenge avrijal e citate; o raporto phenel kana jekh buti limita sas ćhindi (`limit_hit`). *Na šaj:* te kerel ćaćo o lilvaro pašal e citate; e streaming rezposte na len jekh citacia blok.

### Planner, governor thaj energia meter

Modulo `governor` (thaj `plan`, `hw`). Ande `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Angla te ladinel, phenel te o model ašavel, streaminel, ćelel užes vaj na šaj te ćelel, le jekh kalkulimi viteza. Kana ćelel, o governor genel e temperatura, e memorie thaj e battery (Linux) thaj del sfaturi pala threads thaj pauzi bi te miškel opral-tele. *Na šaj:* e viteza si kalkulime (`--calibrate` ćhinel tiri mašina jekh jarim sekunda); e energia si jekh gindo te na si jekh RAPL counter te genelpe; e carbon intensity (400 g/kWh) si jekh than-ćućo.

### KV-cache politiki thaj session snapshot-ura

Moduli `kvpolicy`, `snapshot`. Ande `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Ačhaven e lungo chat-ura ande jekh memorie budget (attention sinks, heavy hitters, prompt compression) thaj thoven vaj kontinuin jekh vorba katar jekh fișieri le checksum-esa, folosinde o maj lungo ačhado prefix. E snapshot-ura šaj te len jekh keyed HMAC. *Na šaj:* o eviction si le xasaripasa kerdo; `--kv-policy` thaj `--session` na šaj te si jekhetane; fórte lungo chat-ura šaj te nakhen o context sikado.

### Reproducible mode thaj receipt-ura

Moduli `simd` (switch), `receipt`. Ande `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Jekh receipt ramol o model (jekh Merkle fingerprint le zorengoro), tokenizer, sampler setingura, prompt thaj output le jekh hash lanci, phandlo le SHA-256 thaj jekh opcional HMAC key; `replay` ćelel les pale. E xasarde zora si arakhle pe jekh tensor thaj chunk. *Na šaj:* te sikavel khanči jekhe patrivalo bi HMAC key vaj bi jekh pale-ćelo (bi public-key signaturi); e MoE thaj state-space modelura si odhivde; ARM na probime; o reproducible mode ćhinel viteza.

### Čhibakere instrumentura le Romane anglal

Modulo `lang`. Ande `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (na ando serveri). Normalizil ș/ț thaj ş/ţ, ladžarel mojibake, arakhel 27 čhiba, odhivel avrijal skripturi ando decoding (Romanes: bi ş ţ), formatinel Romane numere, love thaj datuma, thovel pale e diakritice save na si le jekh flag pe sako lav na ćaćo. *Na šaj:* o thovipe pale folosinel jekh lexicon katar 650 formi thaj na sas ćhindo pe jekh korpus; e lava le duje ćhandenca si xalade le tikne rukhenca le contextoske; e čhibako arakhipe kamel katar panč lava.

### Analitika pala na-ćaćipe

Modulo `confidence`. Numa biblioteka (demo misal `confidence_demo`). Statistiki pala sako token, lav, fraza thaj rezposta pala jekh heat-map, jekh ćisto heuristika le hallucination-risk, self-consistency score-ura thaj calibration instrumentura. *Na šaj:* o risk score si jekh heuristika, na jekh ćaćipaskoro detektori.

## Test-time compute, tuning, retrieval

### Rodipe thaj lookahead

Modulo `search`. Ande `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) thaj `--lookahead` pe `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, self-consistency voting, jekh conversation tree (biblioteka), prompt-lookup speculative decoding. *Na šaj:* lookahead ažutil numa kana o lilvaro ćel pale maj anglal lilvaro; best-of-N kamel jekh lašo scorer.

### Speculative decoding

Moduli `spec`, `selfspec`. Ande `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Jekh greedy rezposta thaj jekh sampling distribucia le maj tikne sasto passes; o output avel ando agor. Numa `--temperature`, `--top-k`, `--top-p`; na le structured output, receipt-urenca, sesienca vaj le mesh. *Na šaj:* te phenel jekh maj užo ćelo; self-speculation džal pale ke sade stepi pala sliding-window ringuri save ka ćhinen o drom, compacted cache-ura thaj offloaded layer-a.

### Automatiko mixime kvantizacia thaj o kvantizeri

Moduli `autoquant`, `quantize`. Ande `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) thaj `quantize IN OUT.gguf --type NAME | --recipe FILE`. Ćhinel e greša le zorengiri pala sako tensor grupa ande sako formato thaj alosarel formati tele jekh baripa budget (ćaćo knapsack vaj greedy). *Na šaj:* kalkulil e greša le zorengiri, na e kvalitate le rezpozengiri; gindil ke e xasarde čedenpe; i-quants na si.

### Steering vectori thaj logit lens

Modulo `steer`. Ande `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Sikhlol jekh direkcia katar duj thaja le prompturenge thaj thovel la ando residual stream bi te paruvel e zora; e lens sikavel so ka phenel sako layer. *Na šaj:* te kerel buti le state-space modelurenca, structured output, speculation, receipt-urenca vaj sesienca; jekh vektori katar jekh fine-tune si lelo katar aver le isto forma.

### Lokalo retrieval

Modulo `rag`. Ande `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Chunking le Romane čhibako, jekh HNSW index ande sade Rust, BM25 le diakritice-folding, rank fusion, kotora ginavde `[S1]…` save den quote-locked citacie, fișierura le checksum-esa. *Na šaj:* o embedder kana na ginavel khanči si jekh hashing embedder (lava thaj kotora le lavengere, na o gindo); `--embed-model` folosinel hidden states le jekhe generative modelosko (zorales); o CLI index-inel pale sako akharipe thaj genel sade lilvaro, na PDF vaj Office fișierura (e biblioteka si le ingestion ažutitora).

### Model merging

Modulo `merge`. Ande `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linear, SLERP, task arithmetic, TIES, DARE (le seed) thaj layer kotora, jekh tensor jekhvar. E formi thaj intervali si dikhle angla o ramipe; e symlink-i na džan pala lende. *Na šaj:* te del garancia pala kvalitate; ramol numa safetensors zora, ni kana kvantizime, thaj tu korkoro kopiines `config.json` thaj o tokenizer.

### Text watermark

Modulo `watermark`. Ande `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) thaj `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Jekh keyed "green list" bias thaj jekh z-score detektori. *Na šaj:* te del dokazo; e cikne lilvara, kodo thaj citate len cikno signali; jekh paraphrase ćhivel les avri; ko si le key šaj te kerel les falš; te na si marka na dokazil ke ramosardo jekh manuš.

## Multimodal (numa biblioteka)

### Dikhibe

Moduli `vision`, `imageio`. Jekh CLIP/SigLIP-stilo encoder, projector, tiling, thaj jekh `Model::forward_segments` hook pala te del embeddings ando jekh prompt; dekoderi pala PNG, JPEG (baseline thaj progressive), BMP thaj PNM ramome katar e specifikacie, le baripaskere limitenca. *Na šaj:* te folosinelpe katar `corbul` (numa lilvaro); nijekh ćaćo checkpoint na sas ćelo.

### Audio

Modulo `audio`. WAV genibe thaj ramipe, resampling, FFT, log-mel features, voice-activity detection, jekh Whisper-layout runner. *Na šaj:* te folosinelpe katar `corbul`; nijekh ćaćo Whisper checkpoint na sas ćelo.

## State-space, hybrid thaj GPU (dikh ENGINE.md)

E moduli `ssm`, `hybrid`, `mla`, thaj o crate `companion-engine-gpu` si ramome, lengere limitenca, ande ENGINE.md.
