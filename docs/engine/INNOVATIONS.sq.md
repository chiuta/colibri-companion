# Çfarë është ndryshe te ky motor

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Shqip**

Shënime me gjuhë të thjeshtë për veçoritë që motorët e tjerë lokalë, në pjesën më të madhe, nuk i kanë. Secila thotë çfarë bën, ku e arrin dhe çfarë nuk mund të bëjë. Të gjitha u provuan vetëm në modele sintetike; asnjë nuk është ekzekutuar në një checkpoint real nga autorët. “Në `corbul`” do të thotë se sot ekziston një komandë ose flamur (`corbul help`); “vetëm bibliotekë” do të thotë kod Rust pa komandë. Shih [ENGINE.md](ENGINE.sq.md) dhe [QUICKSTART.md](QUICKSTART.sq.md).

## Integriteti, hardueri dhe memoria

### Rrjeti mesh LAN

Moduli `mesh`. Në `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Një model shumë i madh për një makinë të vetme pritet në intervale shtresash, një për çdo kompjuter. Mes tyre udhëton vetëm gjendja e fshehur. Makinat provojnë se kanë një çelës të përbashkët (HMAC-SHA256 i ndërsjellë), çdo kuadër mban një MAC, madhësitë e shtrëngimit të duarve kufizohen, një punëtor i vdekur hiqet dhe shtresat e tij rishpërndahen. Logitet f32 të dendura janë të barabarta me ato të një makine të vetme. Zbulimi UDP është opsional: një punëtor u përgjigjet sondave vetëm kur është nisur me `--discovery` ose `--discovery-port` (`--no-discovery` e çaktivizon me forcë), dhe `--discover` i koordinatorit transmeton një sondë dhe pret përgjigje nga punëtorë që mbajnë të njëjtin model. *Nuk mund:* të enkriptojë (përdor një LAN të besuar ose një VPN); u provua vetëm në loopback; shpejtësia në krahasim me një makinë të vetme nuk u mat.

### Transmetimi i shtresave

Moduli `stream_layers`. Në `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (për vlerësime). Ekzekuton një model të dendur më të madh se RAM-i duke mbajtur në memorie një dritare të vogël shtresash dhe duke i parangarkuar në një fije në sfond. Rezultatet janë të barabarta me modelin në RAM. *Nuk mund:* çdo token lexon çdo shtresë, ndaj shpejtësia kufizohet nga shpejtësia e diskut; vetëm shtresa të dendura (modelet me përzierje ekspertësh transmetojnë në vend të kësaj ekspertët e tyre të drejtuar, me `--ram-budget`).

### Citime të kyçura

Moduli `quotelock`. Në `corbul`: `--sources FILE` (i përsëritshëm), `--no-lock`, `--citations FILE`; serveri pranon `sources` dhe ofron `POST /v1/quotes/verify`. Gjatë dekodimit, teksti mes « dhe » duhet të jetë pasazh fjalë për fjalë i një burimi (toleron shkronjat e mëdha e të vogla, hapësirat, stilet e thonjëzave dhe diakritikët rumunë); `[S3]«` e kufizon një citim te burimi 3. Pastaj një verifikues e klasifikon çdo citim (fjalë për fjalë, burim i gabuar, i cunguar, i ndryshuar, i bashkuar, i pambështetur) dhe vlerëson fjalitë jashtë citimeve; raporti thotë kur u godit një kufi pune (`limit_hit`). *Nuk mund:* ta bëjë të vërtetë tekstin përreth citimeve; përgjigjet me rrjedhë nuk mbajnë bllok citimesh.

### Planifikuesi, guvernatori dhe matësi i energjisë

Moduli `governor` (dhe `plan`, `hw`). Në `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Para ngarkimit, thotë nëse modeli futet, transmetohet, ecën ngadalë ose nuk mund të ekzekutohet, me një shpejtësi të vlerësuar. Gjatë ekzekutimit, guvernatori lexon temperaturën, memorien dhe baterinë (Linux) dhe këshillon fijet dhe pushimet pa lëkundje. *Nuk mund:* shpejtësitë janë vlerësime (`--calibrate` e kohëson makinën tënde për rreth një sekondë); energjia është supozim përveçse kur lexohet një numërues RAPL; intensiteti i karbonit (400 g/kWh) është një vlerë zëvendësuese.

### Politika të KV cache dhe fotografi sesionesh

Modulet `kvpolicy`, `snapshot`. Në `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. I mbajnë bisedat e gjata brenda një buxheti memorieje (attention sinks, heavy hitters, ngjeshje e promptit) dhe ruajnë ose rifillojnë një bisedë nga një skedar me checksum, duke ripërdorur prefiksin më të gjatë të ruajtur. Fotografitë mund të mbajnë një HMAC me çelës. *Nuk mund:* nxjerrja nga cache është me humbje nga dizajni; `--kv-policy` dhe `--session` nuk mund të kombinohen; bisedat shumë të gjata mund ta kalojnë kontekstin e stërvitur.

### Mënyra e riprodhueshme dhe dëftesat

Modulet `simd` (çelësi), `receipt`. Në `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Një dëftesë regjistron modelin (një gjurmë Merkle e peshave), tokenizuesin, cilësimet e mostruesit, promptin dhe daljen me një zinxhir hash-esh, të vulosur me SHA-256 dhe një çelës HMAC opsional; `replay` e ekzekuton përsëri. Peshat e dëmtuara lokalizohen te një tensor dhe një copë. *Nuk mund:* të provojë asgjë para një të huaji pa çelësin HMAC ose pa një ekzekutim të ri (pa nënshkrime me çelës publik); modelet MoE dhe të hapësirës së gjendjeve refuzohen; ARM i paprovuar; mënyra e riprodhueshme kushton shpejtësi.

### Mjete gjuhësore me përparësi për rumanishten

Moduli `lang`. Në `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (jo në server). Normalizon ș/ț dhe ş/ţ, riparon mojibake, identifikon 27 gjuhë, ndalon shkrime të huaja gjatë dekodimit (rumanisht: pa ş ţ), formaton numrat, paratë dhe datat rumune, rikthen diakritikët që mungojnë me një shenjë për çdo fjalë të pasigurt. *Nuk mund:* rikthimi përdor një leksik prej rreth 650 formash dhe nuk u matë në një korpus; fjalët e paqarta zgjidhen nga disa rregulla konteksti; identifikimi i gjuhës kërkon rreth pesë fjalë.

### Analitikë pasigurie

Moduli `confidence`. Vetëm bibliotekë (shembulli demonstrues `confidence_demo`). Statistika për çdo token, fjalë, fjali dhe përgjigje për një hartë nxehtësie, një heuristikë e tejdukshme e rrezikut të halucinacionit, vlerësime vetë-konsistence dhe mjete kalibrimi. *Nuk mund:* vlerësimi i rrezikut është një heuristikë, jo një zbulues të vërtete.

## Llogaritje në kohën e testimit, akordim, gjetje

### Kërkim dhe parashikim përpara

Moduli `search`. Në `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) dhe `--lookahead` te `generate` (`--ngram-min`, `--ngram-max`). Kërkim beam, best-of-N, votim vetë-konsistence, një pemë bisede (bibliotekë), dekodim spekulativ me kërkim në prompt. *Nuk mund:* lookahead ndihmon vetëm kur teksti përsërit tekst të mëparshëm; best-of-N kërkon një vlerësues të mirë.

### Dekodim spekulativ

Modulet `spec`, `selfspec`. Në `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. E njëjta përgjigje greedy dhe e njëjta shpërndarje mostrimi me më pak kalime të plota; dalja shfaqet në fund. Vetëm `--temperature`, `--top-k`, `--top-p`; jo me dalje të strukturuar, dëftesa, sesione ose mesh. *Nuk mund:* të premtojë përshpejtim; vetë-spekulimi kthehet te hapat e thjeshtë për unaza dritaresh rrëshqitëse që do të mbështilleshin, cache të ngjeshura dhe shtresa të shkarkuara.

### Kuantizim i përzier automatik dhe kuantizuesi

Modulet `autoquant`, `quantize`. Në `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) dhe `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mat gabimin e peshave për çdo grup tensorësh në secilin format dhe zgjedh formate brenda një buxheti madhësie (knapsack i saktë ose lakmitar). *Nuk mund:* vlerëson gabimin e peshave, jo cilësinë e përgjigjeve; supozon se dëmet mblidhen; i-quant-et nuk ekzistojnë.

### Vektorë drejtimi dhe logit lens

Moduli `steer`. Në `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Mëson një drejtim nga dy bashkësi promptesh dhe e shton te rrjedha e mbetjeve pa ndryshuar peshat; lens tregon çfarë do të parashikonte çdo shtresë. *Nuk mund:* të punojë me modele të hapësirës së gjendjeve, dalje të strukturuar, spekulim, dëftesa ose sesione; një vektor nga një fine-tune pranohet nga një tjetër me të njëjtën formë.

### Gjetje lokale

Moduli `rag`. Në `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Copëtim që njeh rumanishten, një indeks HNSW në Rust të thjeshtë, BM25 me palosje diakritikësh, bashkim rangjesh, pasazhe të numëruara `[S1]…` që ushqejnë citime të kyçura, skedarë me checksum. *Nuk mund:* embedder-i parazgjedhës është një embedder me hash (fjalë dhe pjesë fjalësh, jo kuptim); `--embed-model` përdor gjendje të fshehura të një modeli gjenerues (i dobët); CLI-ja riindekson për çdo thirrje dhe lexon tekst të thjeshtë, jo skedarë PDF a Office (biblioteka ka ndihmës marrjeje).

### Bashkimi i modeleve

Moduli `merge`. Në `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linear, SLERP, aritmetikë detyrash, TIES, DARE (me farë) dhe feta shtresash, një tensor në herë. Format dhe intervalet kontrollohen para shkrimit; lidhjet simbolike nuk ndiqen. *Nuk mund:* të garantojë cilësinë; shkruan vetëm pesha safetensors, kurrë të kuantizuara, dhe `config.json` e tokenizuesin i kopjon vetë.

### Vulë uji e tekstit

Moduli `watermark`. Në `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) dhe `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Një anim “green list” me çelës dhe një zbulues me z-score. *Nuk mund:* të japë provë; tekstet e shkurtra, kodi dhe citimet mbartin pak sinjal; parafrazimi e heq; kushdo që ka çelësin mund ta falsifikojë; mungesa e shenjës nuk provon autorësi njerëzore.

## Multimodal (vetëm bibliotekë)

### Shikim

Modulet `vision`, `imageio`. Një kodues në stilin CLIP/SigLIP, projektor, ndarje në pllaka, dhe një grep `Model::forward_segments` për të futur embedding-e në një prompt; dekodues për PNG, JPEG (bazë dhe progresiv), BMP dhe PNM të shkruar nga specifikimet, me kufij madhësie. *Nuk mund:* të përdoret nga `corbul` (vetëm tekst); asnjë checkpoint real nuk u ekzekutua.

### Zë

Moduli `audio`. Lexim dhe shkrim WAV, rimostrim, FFT, veçori log-mel, zbulim aktiviteti zanor, një ekzekutues me strukturë Whisper. *Nuk mund:* të përdoret nga `corbul`; asnjë checkpoint real Whisper nuk u ekzekutua.

## Hapësirë gjendjesh, hibride dhe GPU (shih ENGINE.md)

Modulet `ssm`, `hybrid`, `mla` dhe paketa `companion-engine-gpu` përshkruhen, me kufijtë e tyre, te ENGINE.md.
