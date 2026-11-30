# Kio estas malsama ĉe ĉi tiu motoro

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Esperanto](INNOVATIONS.eo.md)

Simplalingvaj notoj pri la funkcioj, kiujn aliaj lokaj motoroj plejparte ne havas. Ĉiu diras, kion ĝi faras, kie vi atingas ĝin, kaj kion ĝi ne povas. Ĉiuj estis testitaj nur per sintezaj modeloj; neniu estis rulita de la aŭtoroj per reala kontrolpunkto. «En `corbul`» signifas, ke komando aŭ flago ekzistas hodiaŭ (`corbul help`); «nur biblioteko» signifas Rust-kodon sen komando. Vidu [ENGINE.md](ENGINE.eo.md) kaj [QUICKSTART.md](QUICKSTART.eo.md).

## Integreco, aparataro kaj memoro

### LAN-maŝo

Modulo `mesh`. En `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Modelo tro granda por unu maŝino estas distranĉita en tavolajn intervalojn, unu por ĉiu komputilo. Inter ili vojaĝas nur la kaŝita stato. La maŝinoj pruvas, ke ili havas komunan ŝlosilon (reciproka HMAC-SHA256), ĉiu kadro portas MAC, la grandecoj de manpremoj estas limigitaj, malviva laboranto estas forigita kaj ĝiaj tavoloj redistribuitaj. Densaj f32-logitoj egalas tiujn de unu maŝino. UDP-malkovro estas laŭvola: laboranto respondas al sondoj nur kiam startigita per `--discovery` aŭ `--discovery-port` (`--no-discovery` malŝaltas ĝin), kaj `--discover` de la kunordiganto dissendas sondon kaj atendas respondojn de laborantoj, kiuj tenas la saman modelon. *Ne povas:* ĉifri (uzu fidindan LAN aŭ VPN); ĝi estis testita nur en loopback; la rapido kompare kun unu maŝino ne estis mezurita.

### Tavola fluado

Modulo `stream_layers`. En `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (por taksoj). Rulas densan modelon pli grandan ol la RAM, tenante malgrandan fenestron de tavoloj en la memoro kaj antaŭlegante en fona fadeno. La rezultoj egalas tiujn de la modelo en la RAM. *Ne povas:* ĉiu ĵetono legas ĉiun tavolon, do la rapido estas limigita de la diska rapido; nur densaj tavoloj (modeloj kun miksaĵo de spertuloj anstataŭe fluigas siajn vojigitajn spertulojn, per `--ram-budget`).

### Citaĵoj ŝlositaj al la fonto

Modulo `quotelock`. En `corbul`: `--sources FILE` (ripetebla), `--no-lock`, `--citations FILE`; la servilo akceptas `sources` kaj ofertas `POST /v1/quotes/verify`. Dum malkodado, teksto inter « kaj » devas esti laŭvorta trairejo de fonto (toleranta pri majuskloj, spacoj, citilaj stiloj kaj rumanaj diakritaĵoj); `[S3]«` limigas citaĵon al fonto 3. Poste kontrolilo klasifikas ĉiun citaĵon (laŭvorta, malĝusta fonto, tranĉita, ŝanĝita, kunfandita, nesubtenata) kaj poentas la frazojn ekster citaĵoj; la raporto diras, kiam laborlimo estis trafita (`limit_hit`). *Ne povas:* igi veraj la tekston ĉirkaŭ la citaĵoj; fluantaj respondoj portas neniun blokon de citaĵoj.

### Planilo, reguligilo kaj energia mezurilo

Modulo `governor` (kaj `plan`, `hw`). En `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Antaŭ la ŝargado, diras ĉu la modelo enpasas, fluas, rulas malrapide aŭ ne povas ruli, kun taksita rapido. Dum la rulado, la reguligilo legas temperaturon, memoron kaj baterion (Linukso) kaj konsilas pri fadenoj kaj paŭzoj sen oscilado. *Ne povas:* rapidoj estas taksoj (`--calibrate` mezuras vian maŝinon dum ĉirkaŭ unu sekundo); energio estas supozo, krom se RAPL-nombrilo estas legebla; la karbona intenseco (400 g/kWh) estas lokokupilo.

### KV-kaŝmemoraj politikoj kaj sesiaj momentaĵoj

Moduloj `kvpolicy`, `snapshot`. En `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Tenas longajn babilojn ene de memora buĝeto (atentaj sinkoj, pezaj trafantoj, prompta densigo) kaj konservas aŭ daŭrigas konversacion el dosiero kun kontrolsumo, reuzante la plej longan konservitan prefikson. Momentaĵoj povas porti ŝlosilan HMAC. *Ne povas:* la forigo estas laŭdezajne perdiga; `--kv-policy` kaj `--session` ne povas esti kombinitaj; tre longaj babiloj povas superi la trejnitan kuntekston.

### Reprodukta reĝimo kaj kvitancoj

Moduloj `simd` (ŝaltilo), `receipt`. En `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Kvitanco registras la modelon (Merkle-fingrospuro de la pezoj), la tokenigilon, la agordojn de la specimenilo, la prompton kaj la eligon per haketa ĉeno, sigelita per SHA-256 kaj laŭvola HMAC-ŝlosilo; `replay` rulas ĝin denove. Difektitaj pezoj estas lokigitaj ĝis tensoro kaj peco. *Ne povas:* pruvi ion al fremdulo sen la HMAC-ŝlosilo aŭ re-ruligo (neniuj publikŝlosilaj subskriboj); MoE- kaj ŝtat-spacaj modeloj estas rifuzataj; ARM netestita; reprodukta reĝimo kostas rapidon.

### Iloj por la rumana kiel unua lingvo

Modulo `lang`. En `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (ne en la servilo). Normaligas ș/ț kaj ş/ţ, riparas mojibake, identigas 27 lingvojn, malpermesas fremdajn skribsistemojn dum malkodado (rumane: neniu ş ţ), formatas rumanajn nombrojn, monon kaj datojn, restarigas mankantajn diakritaĵojn kun marko ĉe ĉiu necerta vorto. *Ne povas:* la restarigo uzas leksikonon de ĉirkaŭ 650 formoj kaj ne estis mezurita per korpuso; ambiguaj vortoj estas solvataj per kelkaj kuntekstaj reguloj; lingva identigo bezonas ĉirkaŭ kvin vortojn.

### Analizo de necerteco

Modulo `confidence`. Nur biblioteko (demonstra ekzemplo `confidence_demo`). Statistikoj po ĵetono, vorto, frazo kaj respondo por varmomapo, travidebla heŭristiko pri risko de halucino, mem-konsekvencaj poentoj kaj kalibradaj iloj. *Ne povas:* la risk-poentaro estas heŭristiko, ne detektilo de vero.

## Komputado dum testo, agordado, retrovado

### Serĉo kaj antaŭrigardo

Modulo `search`. En `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) kaj `--lookahead` ĉe `generate` (`--ngram-min`, `--ngram-max`). Radia serĉo (beam), plej bona el N, voĉdono pri mem-konsekvenco, konversacia arbo (biblioteko), spekulativa malkodado per prompta serĉo. *Ne povas:* antaŭrigardo helpas nur kiam teksto ripetas pli fruan tekston; plej bona el N bezonas bonan poentilon.

### Spekulativa malkodado

Moduloj `spec`, `selfspec`. En `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Sama avida respondo kaj sama distribuo de specimenado per malpli da plenaj trairoj; la eligo aperas ĉe la fino. Nur `--temperature`, `--top-k`, `--top-p`; ne kun strukturita eligo, kvitancoj, sesioj aŭ la maŝo. *Ne povas:* promesi plirapidiĝon; mem-spekulado reiras al simplaj paŝoj por glitfenestraj ringoj, kiuj ĉirkaŭiĝus, por kompaktigitaj kaŝmemoroj kaj por eksterigitaj tavoloj.

### Aŭtomata miksita kvantigo kaj la kvantigilo

Moduloj `autoquant`, `quantize`. En `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) kaj `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mezuras la pezan eraron por ĉiu tensora grupo en ĉiu formato kaj elektas formatojn sub grandeca buĝeto (preciza tornistra problemo aŭ avida). *Ne povas:* ĝi taksas pezan eraron, ne kvaliton de respondoj; ĝi supozas, ke damaĝoj aldoniĝas; i-kvantigoj ne ekzistas.

### Direktaj vektoroj kaj logit-lenso

Modulo `steer`. En `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Lernas direkton el du aroj de promptoj kaj aldonas ĝin al la resta fluo sen ŝanĝi pezojn; la lenso montras, kion ĉiu tavolo antaŭdirus. *Ne povas:* funkcii kun ŝtat-spacaj modeloj, strukturita eligo, spekulado, kvitancoj aŭ sesioj; vektoro el unu fajnagordo estas akceptata de alia kun la sama formo.

### Loka retrovado

Modulo `rag`. En `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dispartigo konscia pri la rumana, HNSW-indekso en simpla Rust, BM25 kun diakritaĵa kunfandado, rang-fuzio, trairejoj numeritaj `[S1]…`, kiuj nutras citaĵojn ŝlositajn al la fonto, dosieroj kun kontrolsumo. *Ne povas:* la implicita enkorpigilo estas haketa enkorpigilo (vortoj kaj vortpartoj, ne signifo); `--embed-model` uzas kaŝitajn statojn de generativa modelo (malforta); la CLI re-indeksas ĉe ĉiu voko kaj legas simplan tekston, ne PDF aŭ Office-dosierojn (la biblioteko havas helpilojn por enigo).

### Kunfandado de modeloj

Modulo `merge`. En `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineara, SLERP, taskaritmetiko, TIES, DARE (semita) kaj tavolaj tranĉoj, unu tensoron samtempe. Formoj kaj intervaloj estas kontrolataj antaŭ skribado; simbolaj ligiloj ne estas sekvataj. *Ne povas:* garantii kvaliton; skribas nur safetensors-pezojn, neniam kvantigitajn, kaj vi mem kopias `config.json` kaj la tokenigilon.

### Teksta akvomarko

Modulo `watermark`. En `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) kaj `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Ŝlosila biaso de «verda listo» kaj z-poenta detektilo. *Ne povas:* doni pruvon; mallongaj tekstoj, kodo kaj citaĵoj portas malmulte da signalo; parafrazo forigas ĝin; kiu havas la ŝlosilon, povas falsi ĝin; manko de marko ne pruvas homan aŭtorecon.

## Multmodala (nur biblioteko)

### Vido

Moduloj `vision`, `imageio`. Kodilo laŭ CLIP/SigLIP, projekciilo, kahelado, kaj hoko `Model::forward_segments` por enmeti enkorpigojn en prompton; malkodiloj por PNG, JPEG (bazlinia kaj progresiva), BMP kaj PNM verkitaj laŭ la specifoj, kun grandaj limoj. *Ne povas:* esti uzata el `corbul` (nur teksto); neniu reala kontrolpunkto estis rulita.

### Sono

Modulo `audio`. Legado kaj skribado de WAV, resamplado, FFT, log-mel-trajtoj, detekto de voĉa agado, rulilo laŭ la aranĝo de Whisper. *Ne povas:* esti uzata el `corbul`; neniu reala Whisper-kontrolpunkto estis rulita.

## Ŝtat-spaca, hibrida kaj GPU (vidu ENGINE.md)

La moduloj `ssm`, `hybrid`, `mla` kaj la skatolo `companion-engine-gpu` estas priskribitaj, kun iliaj limoj, en ENGINE.md.
