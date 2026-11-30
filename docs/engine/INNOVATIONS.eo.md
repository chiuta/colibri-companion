# Kio estas malsama pri ĉi tiu motoro

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · **Esperanto** · [Latina](INNOVATIONS.la.md)

Notoj en simpla lingvo pri la funkcioj, kiujn aliaj lokaj motoroj plejparte ne havas. Ĉiu diras, kion ĝi faras, kie vi ĝin atingas kaj kion ĝi ne povas. Ĉiuj estis provitaj nur sur sintezaj modeloj; neniu estis ruligita de la aŭtoroj sur reala kontrolpunkto. "En `corbul`" signifas, ke komando aŭ flago ekzistas hodiaŭ (`corbul help`); "nur biblioteko" signifas Rust-kodon sen komando. Vidu [ENGINE.md](ENGINE.md) kaj [QUICKSTART.md](QUICKSTART.md).

## Integreco, aparataro kaj memoro

### LAN-maŝo

Modulo `mesh`. En `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Modelo tro granda por unu maŝino estas dividita en tavolajn amplekojn, unu por komputilo. Nur la kaŝita stato vojaĝas inter ili. Maŝinoj pruvas, ke ili kunhavas ŝlosilon (reciproka HMAC-SHA256), ĉiu kadro portas MAC, grandoj de manpremo estas limigitaj, morta laboristo estas forigata kaj ĝiaj tavoloj redistribuataj. Densaj f32-logitoj egalas unuopan maŝinon. UDP-malkovro estas laŭvola: laboristo respondas al provoj nur kiam startigita per `--discovery` aŭ `--discovery-port` (`--no-discovery` malŝaltas ĝin), kaj `--discover` de la kunordigilo dissendas provon kaj atendas respondojn de laboristoj, kiuj tenas la saman modelon. *Ne povas:* ĉifri (uzu fidindan LAN aŭ VPN); ĝi estis provita nur sur loopback; rapideco kompare kun unu maŝino ne estis mezurita.

### Tavola fluigo

Modulo `stream_layers`. En `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (por taksoj). Ruligas densan modelon pli grandan ol RAM tenante malgrandan fenestron de tavoloj en memoro kaj antaŭlegante en fona fadeno. Rezultoj egalas la modelon en RAM. *Ne povas:* ĉiu ĵetono legas ĉiun tavolon, do rapideco estas limigita de diska rapideco; nur densaj tavoloj (modeloj de miksaĵo de fakuloj anstataŭe fluigas siajn direktitajn fakulojn, per `--ram-budget`).

### Citaĵoj ŝlositaj al citaĵo

Modulo `quotelock`. En `corbul`: `--sources FILE` (ripetebla), `--no-lock`, `--citations FILE`; la servilo akceptas `sources` kaj proponas `POST /v1/quotes/verify`. Dum malkodado, teksto inter « kaj » devas esti laŭvorta trairejo de fonto (tolerema pri majuskloj, spacoj, citilaj stiloj kaj rumanaj diakritaj signoj); `[S3]«` limigas citaĵon al fonto 3. Kontrolilo poste klasifikas ĉiun citaĵon (laŭvorta, malĝusta fonto, detranĉita, ŝanĝita, kunfandita, nesubtenata) kaj poentas la frazojn ekster citaĵoj; la raporto diras, kiam laborlimo estis trafita (`limit_hit`). *Ne povas:* vere igi la tekston ĉirkaŭ la citaĵoj; fluigataj respondoj portas neniun citaĵan blokon.

### Planilo, reganto kaj energia mezurilo

Modulo `governor` (kaj `plan`, `hw`). En `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Antaŭ ŝargo diras, ĉu la modelo enkapas, fluas, funkcias malrapide aŭ ne povas funkcii, kun taksita rapido. Dum funkciado la reganto legas temperaturon, memoron kaj baterion (Linukso) kaj konsilas fadenojn kaj paŭzojn sen osciladi. *Ne povas:* rapidoj estas taksoj (`--calibrate` mezuras vian maŝinon dum ĉirkaŭ unu sekundo); energio estas supozo, krom se RAPL-nombrilo estas legebla; la karbona intenseco (400 g/kWh) estas lokokupilo.

### KV-kaŝmemoraj politikoj kaj sesiaj momentkopioj

Moduloj `kvpolicy`, `snapshot`. En `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Teni longajn konversaciojn ene de memorbuĝeto (atentaj lavujoj, pezaj trafantoj, prompta densigo) kaj konservi aŭ daŭrigi konversacion el dosiero kun kontrolsumo, reuzante la plej longan konservitan prefikson. Momentkopioj povas porti ŝlositan HMAC. *Ne povas:* elpelo estas perdiga laŭ dezajno; `--kv-policy` kaj `--session` ne povas esti kombinitaj; tre longaj konversacioj povas superi la trejnitan kuntekston.

### Reproduktebla reĝimo kaj kvitancoj

Moduloj `simd` (ŝaltilo), `receipt`. En `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Kvitanco registras la modelon (Merkle-fingropremo de la pezoj), tokenizilon, agordojn de specimenilo, prompton kaj eligon kun haŝa ĉeno, sigelitan per SHA-256 kaj laŭvola HMAC-ŝlosilo; `replay` ruligas ĝin denove. Difektitaj pezoj estas lokalizitaj ĝis tensoro kaj peco. *Ne povas:* pruvi ion al fremdulo sen la HMAC-ŝlosilo aŭ re-ruligo (neniuj subskriboj per publika ŝlosilo); MoE kaj modeloj de stata spaco estas rifuzataj; ARM netestita; reproduktebla reĝimo kostas rapidon.

### Lingvaj iloj kun rumana prioritato

Modulo `lang`. En `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (ne en la servilo). Normaligas ș/ț kaj ş/ţ, riparas mojibake, identigas 27 lingvojn, malpermesas fremdajn skribsistemojn dum malkodado (rumana: neniu ş ţ), formatas rumanajn nombrojn, monon kaj datojn, restarigas mankantajn diakritajn signojn kun flago sur ĉiu necerta vorto. *Ne povas:* restarigo uzas leksikon de ĉirkaŭ 650 formoj kaj ne estis mezurita sur korpuso; ambiguaj vortoj estas solvataj per kelkaj kuntekstaj reguloj; lingva identigo bezonas ĉirkaŭ kvin vortojn.

### Analizo de necerteco

Modulo `confidence`. Nur biblioteko (demonstra ekzemplo `confidence_demo`). Statistikoj laŭ ĵetono, vorto, frazo kaj respondo por varmomapo, travidebla heŭristiko de halucina risko, mem-konsekvencaj poentoj kaj kalibraj iloj. *Ne povas:* la risko-poento estas heŭristiko, ne detektilo de vero.

## Komputado dum testo, agordado, reakiro

### Serĉo kaj antaŭrigardo

Modulo `search`. En `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) kaj `--lookahead` ĉe `generate` (`--ngram-min`, `--ngram-max`). Traboserĉo (beam), best-of-N, mem-konsekvenca voĉdono, konversacia arbo (biblioteko), speculativa malkodado per prompta serĉo. *Ne povas:* lookahead helpas nur kiam teksto ripetas pli fruan tekston; best-of-N bezonas bonan poentilon.

### Speculativa malkodado

Moduloj `spec`, `selfspec`. En `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Sama avida respondo kaj sama specimena distribuo kun malpli da plenaj trairoj; eligo aperas ĉe la fino. Nur `--temperature`, `--top-k`, `--top-p`; ne kun strukturita eligo, kvitancoj, sesioj aŭ la maŝo. *Ne povas:* promesi rapidigon; mem-speculado retropaŝas al simplaj paŝoj por glitfenestraj ringoj, kiuj envolviĝus, kompaktigitaj kaŝmemoroj kaj delegitaj tavoloj.

### Aŭtomata miksita kvantigo kaj la kvantigilo

Moduloj `autoquant`, `quantize`. En `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) kaj `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mezuras pezan eraron laŭ tensora grupo en ĉiu formato kaj elektas formatojn sub grandobuĝeto (ekzakta tornistro aŭ avida). *Ne povas:* ĝi taksas pezan eraron, ne respondan kvaliton; ĝi supozas, ke damaĝoj adicias; i-kvantigoj ne ekzistas.

### Stiraj vektoroj kaj logita lenso

Modulo `steer`. En `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Lernas direkton el du aroj de promptoj kaj aldonas ĝin al la restaĵa fluo sen ŝanĝi pezojn; la lenso montras, kion ĉiu tavolo antaŭdirus. *Ne povas:* funkcii kun modeloj de stata spaco, strukturita eligo, speculado, kvitancoj aŭ sesioj; vektoro el unu fajnagordo estas akceptata de alia kun sama formo.

### Loka reakiro

Modulo `rag`. En `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dispartigo konscia pri la rumana, HNSW-indekso en simpla Rust, BM25 kun diakritika faldado, ranga fuzio, trairejoj numeritaj `[S1]…` nutrantaj citaĵojn ŝlositajn al citaĵo, dosieroj kun kontrolsumo. *Ne povas:* la defaŭlta enkonstruilo estas haŝa enkonstruilo (vortoj kaj vortopartoj, ne signifo); `--embed-model` uzas kaŝitajn statojn de generativa modelo (malforta); la CLI reindeksas ĉe ĉiu voko kaj legas simplan tekston, ne PDF aŭ Office-dosierojn (la biblioteko havas helpilojn por enigo).

### Kunfando de modeloj

Modulo `merge`. En `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineara, SLERP, taskaritmetiko, TIES, DARE (kun semo) kaj tavolaj tranĉaĵoj, unu tensoro samtempe. Formoj kaj amplekoj estas kontrolataj antaŭ skribo; simbolaj ligiloj ne estas sekvataj. *Ne povas:* garantii kvaliton; skribas nur safetensors-pezojn, neniam kvantigitajn, kaj vi mem kopias `config.json` kaj la tokenizilon.

### Teksta akvomarko

Modulo `watermark`. En `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) kaj `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Ŝlosita biaso de "verda listo" kaj z-poenta detektilo. *Ne povas:* doni pruvon; mallongaj tekstoj, kodo kaj citaĵoj portas malmulte da signalo; parafrazo forigas ĝin; kiu havas la ŝlosilon, povas falsi ĝin; manko de marko ne pruvas homan aŭtorecon.

## Plurmodala (nur biblioteko)

### Vido

Moduloj `vision`, `imageio`. Kodilo de stilo CLIP/SigLIP, projekciilo, kahelado, kaj hoko `Model::forward_segments` por nutri enkonstruojn en prompton; malkodiloj por PNG, JPEG (baza kaj progresiva), BMP kaj PNM skribitaj laŭ la specifoj, kun grandaj limoj. *Ne povas:* esti uzata el `corbul` (nur teksto); neniu reala kontrolpunkto estis ruligita.

### Aŭdo

Modulo `audio`. Legado kaj skribo de WAV, reakirado de specimenoj, FFT, log-mel-trajtoj, detekto de voĉa aktiveco, ruligilo de dispozicio Whisper. *Ne povas:* esti uzata el `corbul`; neniu reala kontrolpunkto de Whisper estis ruligita.

## Stata spaco, hibrida kaj GPU (vidu ENGINE.md)

La moduloj `ssm`, `hybrid`, `mla`, kaj la kesto `companion-engine-gpu` estas priskribitaj, kun siaj limoj, en ENGINE.md.
