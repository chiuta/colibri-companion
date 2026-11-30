# Çfarë është ndryshe në këtë motor

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · **Shqip** · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Shënime në gjuhë të thjeshtë për veçoritë që motorët e tjerë lokalë në shumicën e rasteve nuk i kanë. Secila thotë çfarë bën, ku arrihet dhe çfarë nuk mund të bëjë. Të gjitha u testuan vetëm në modele sintetike; asnjë nuk është ekzekutuar në një checkpoint real nga autorët. "Në `corbul`" do të thotë se sot ekziston një komandë ose flamur (`corbul help`); "vetëm bibliotekë" do të thotë kod Rust pa komandë. Shih [ENGINE.md](ENGINE.md) dhe [QUICKSTART.md](QUICKSTART.md).

## Integriteti, harduerit dhe memoria

### Rrjeta LAN

Moduli `mesh`. Në `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Një model shumë i madh për një makinë pritet në intervale shtresash, një për kompjuter. Mes tyre udhëton vetëm gjendja e fshehur. Makinat provojnë se ndajnë një çelës (HMAC-SHA256 i ndërsjellë), çdo kuadër mban një MAC, madhësitë e handshake-ut kufizohen, një punëtor i vdekur hiqet dhe shtresat e tij rishpërndahen. Logit-et f32 të dendura barazohen me një makinë të vetme. Zbulimi UDP është me zgjedhje: një punëtor u përgjigjet sondave vetëm kur nisur me `--discovery` ose `--discovery-port` (`--no-discovery` e detyron të fikur), dhe `--discover` i koordinatorit transmeton një sondë dhe pret përgjigje nga punëtorë që mbajnë të njëjtin model. *Nuk mund:* të enkriptojë (përdorni një LAN të besuar ose VPN); u testua vetëm në loopback; shpejtësia kundrejt një makine nuk u mat.

### Transmetimi i shtresave

Moduli `stream_layers`. Në `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (për vlerësime). Ekzekuton një model të dendur më të madh se RAM-i duke mbajtur një dritare të vogël shtresash në memorie dhe duke parangarkuar në një fije në sfond. Rezultatet barazohen me modelin në RAM. *Nuk mund:* çdo token lexon çdo shtresë, kështu që shpejtësia kufizohet nga shpejtësia e diskut; vetëm shtresa të dendura (modelet me miks ekspertësh transmetojnë ekspertët e rrugëzuar në vend të kësaj, me `--ram-budget`).

### Citime të kyçura me citat

Moduli `quotelock`. Në `corbul`: `--sources FILE` (i përsëritshëm), `--no-lock`, `--citations FILE`; serveri pranon `sources` dhe ofron `POST /v1/quotes/verify`. Gjatë dekodimit, teksti mes « dhe » duhet të jetë pasazh fjalë për fjalë i një burimi (toleron shkronjat e mëdha/të vogla, hapësirat, stilet e thonjëzave dhe diakritikët rumunë); `[S3]«` e kufizon një citat te burimi 3. Një verifikues pastaj klasifikon çdo citat (fjalë për fjalë, burim i gabuar, i shkurtuar, i ndryshuar, i bashkuar, i pambështetur) dhe vlerëson fjalitë jashtë citateve; raporti thotë kur u godit një kufi pune (`limit_hit`). *Nuk mund:* ta bëjë të vërtetë tekstin rreth citateve; përgjigjet me transmetim nuk mbajnë bllok citimesh.

### Planifikuesi, guvernatori dhe matësi i energjisë

Moduli `governor` (dhe `plan`, `hw`). Në `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Para ngarkimit, thotë nëse modeli i hyn, transmetohet, ekzekutohet ngadalë ose nuk mund të ekzekutohet, me një shpejtësi të vlerësuar. Gjatë ekzekutimit, guvernatori lexon temperaturën, memorien dhe baterinë (Linux) dhe këshillon fije dhe pauza pa lëkundje. *Nuk mund:* shpejtësitë janë vlerësime (`--calibrate` e kohëson makinën tuaj për rreth një sekondë); energjia është supozim nëse nuk lexohet një numërues RAPL; intensiteti i karbonit (400 g/kWh) është vendmbajtës.

### Politikat e cache-it KV dhe fotografitë e seancave

Modulet `kvpolicy`, `snapshot`. Në `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. I mbajnë bisedat e gjata brenda një buxheti memorieje (sink-e vëmendjeje, heavy hitters, kompresim prompt-i) dhe ruajnë ose rifillojnë një bisedë nga një skedar me checksum, duke ripërdorur prefiksin më të gjatë të ruajtur. Fotografitë mund të mbajnë HMAC me çelës. *Nuk mund:* nxjerrja është me humbje nga projektimi; `--kv-policy` dhe `--session` nuk mund të kombinohen; bisedat shumë të gjata mund ta kalojnë kontekstin e stërvitur.

### Mënyra e riprodhueshme dhe faturat

Modulet `simd` (çelës), `receipt`. Në `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Një faturë regjistron modelin (një shenjë gishti Merkle e peshave), tokenizuesin, cilësimet e mostruesit, prompt-in dhe daljen me një zinxhir hash-esh, të vulosur me SHA-256 dhe një çelës HMAC opsional; `replay` e ekzekuton sërish. Peshat e dëmtuara lokalizohen deri te një tensor dhe pjesë. *Nuk mund:* të provojë asgjë para një të huaji pa çelësin HMAC ose një rikryerje (pa nënshkrime me çelës publik); modelet MoE dhe të hapësirës së gjendjeve refuzohen; ARM i patestuar; mënyra e riprodhueshme kushton shpejtësi.

### Mjete gjuhësore me përparësi rumanishten

Moduli `lang`. Në `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (jo në server). Normalizon ș/ț dhe ş/ţ, riparon mojibake, identifikon 27 gjuhë, ndalon shkrimet e huaja gjatë dekodimit (rumanisht: pa ş ţ), formaton numra, para dhe data rumune, rikthen diakritikët që mungojnë me një shenjë në çdo fjalë të pasigurt. *Nuk mund:* rikthimi përdor një leksik prej rreth 650 formash dhe nuk u mat në një korpus; fjalët e dykuptimta zgjidhen nga disa rregulla konteksti; identifikimi i gjuhës kërkon rreth pesë fjalë.

### Analitika e pasigurisë

Moduli `confidence`. Vetëm bibliotekë (shembulli demo `confidence_demo`). Statistika për çdo token, fjalë, fjali dhe përgjigje për një hartë nxehtësie, një heuristikë transparente e rrezikut të halucinacionit, pikë vetëpërputhshmërie dhe mjete kalibrimi. *Nuk mund:* pikët e rrezikut janë heuristikë, jo detektor të vërtetës.

## Llogaritje në kohën e testit, akordim, marrje

### Kërkimi dhe lookahead

Moduli `search`. Në `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) dhe `--lookahead` te `generate` (`--ngram-min`, `--ngram-max`). Kërkim beam, best-of-N, votim vetëpërputhshmërie, një pemë bisede (bibliotekë), dekodim spekulativ me kërkim në prompt. *Nuk mund:* lookahead ndihmon vetëm kur teksti përsërit tekstin e mëparshëm; best-of-N kërkon një vlerësues të mirë.

### Dekodimi spekulativ

Modulet `spec`, `selfspec`. Në `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. I njëjti përgjigje lakmitare dhe e njëjta shpërndarje mostrimi me më pak kalime të plota; dalja shfaqet në fund. Vetëm `--temperature`, `--top-k`, `--top-p`; jo me dalje të strukturuar, fatura, seanca apo rrjetin. *Nuk mund:* të premtojë shpejtim; vetë-spekulimi kthehet te hapa të thjeshtë për unaza me dritare rrëshqitëse që do të mbështilleshin, cache-e të ngjeshura dhe shtresa të shkarkuara.

### Kuantizimi i përzier automatik dhe kuantizuesi

Modulet `autoquant`, `quantize`. Në `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) dhe `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mat gabimin e peshave për çdo grup tensorësh në çdo format dhe zgjedh formate nën një buxhet madhësie (knapsack i saktë ose lakmitar). *Nuk mund:* vlerëson gabimin e peshave, jo cilësinë e përgjigjeve; supozon se dëmet mblidhen; i-quants nuk ekzistojnë.

### Vektorët drejtues dhe thjerrëza e logit-eve

Moduli `steer`. Në `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Mëson një drejtim nga dy bashkësi prompt-esh dhe e shton te rrjedha e mbetjeve pa ndryshuar peshat; thjerrëza tregon çfarë do të parashikonte çdo shtresë. *Nuk mund:* të punojë me modele hapësire gjendjesh, dalje të strukturuar, spekulim, fatura apo seanca; një vektor nga një fine-tune pranohet nga një tjetër me të njëjtën formë.

### Marrja lokale

Moduli `rag`. Në `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Ndarje me njohje të rumanishtes, një indeks HNSW në Rust të thjeshtë, BM25 me palosje diakritikësh, bashkim rangjesh, pasazhe të numëruara `[S1]…` që ushqejnë citime të kyçura me citat, skedarë me checksum. *Nuk mund:* embedder-i i parazgjedhur është një embedder me hash (fjalë dhe pjesë fjalësh, jo kuptim); `--embed-model` përdor gjendje të fshehura të një modeli gjenerues (i dobët); CLI riindekson për çdo thirrje dhe lexon tekst të thjeshtë, jo skedarë PDF apo Office (biblioteka ka ndihmës përvetësimi).

### Bashkimi i modeleve

Moduli `merge`. Në `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linear, SLERP, aritmetikë detyrash, TIES, DARE (me farë) dhe feta shtresash, një tensor në herë. Format dhe intervalet kontrollohen para shkrimit; lidhjet simbolike nuk ndiqen. *Nuk mund:* të garantojë cilësi; shkruan vetëm pesha safetensors, kurrë të kuantizuara, dhe `config.json` e tokenizuesin i kopjoni vetë.

### Watermark teksti

Moduli `watermark`. Në `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) dhe `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Një anim "green list" me çelës dhe një detektor z-score. *Nuk mund:* të japë provë; tekstet e shkurtra, kodi dhe citatet mbartin pak sinjal; parafrazimi e heq; kushdo që ka çelësin mund ta falsifikojë; mungesa e shenjës nuk provon autorësi njerëzore.

## Multimodal (vetëm bibliotekë)

### Shikimi

Modulet `vision`, `imageio`. Një enkoder i stilit CLIP/SigLIP, projektor, pllakëzim, dhe një grep `Model::forward_segments` për të ushqyer embedding-e në një prompt; dekoduesa për PNG, JPEG (bazë dhe progresiv), BMP dhe PNM të shkruar nga specifikimet, me kufij madhësie. *Nuk mund:* të përdoret nga `corbul` (vetëm tekst); asnjë checkpoint real nuk u ekzekutua.

### Audio

Moduli `audio`. Lexim dhe shkrim WAV, rimostrim, FFT, veçori log-mel, zbulim aktiviteti zanor, një ekzekutues me strukturë Whisper. *Nuk mund:* të përdoret nga `corbul`; asnjë checkpoint real Whisper nuk u ekzekutua.

## Hapësirë gjendjesh, hibrid dhe GPU (shih ENGINE.md)

Modulet `ssm`, `hybrid`, `mla`, dhe kutia `companion-engine-gpu` përshkruhen, me kufizimet e tyre, te ENGINE.md.
