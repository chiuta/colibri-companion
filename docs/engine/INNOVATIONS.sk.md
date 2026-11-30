# Čím sa tento engine líši

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · **Slovenčina** · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Poznámky v jednoduchom jazyku o funkciách, ktoré ostatné lokálne enginy väčšinou nemajú. Každá uvádza, čo robí, kde sa k nej dostanete a čo nedokáže. Všetko bolo testované iba na syntetických modeloch; autori nespustili nič na skutočnom checkpointe. „V `corbul`“ znamená, že príkaz alebo prepínač dnes existuje (`corbul help`); „iba knižnica“ znamená kód v Ruste bez príkazu. Pozri [ENGINE.md](ENGINE.md) a [QUICKSTART.md](QUICKSTART.md).

## Integrita, hardvér a pamäť

### Mesh LAN

Modul `mesh`. V `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model príliš veľký pre jeden stroj sa rozreže na rozsahy vrstiev, jeden na počítač. Medzi nimi putuje iba skrytý stav. Stroje dokážu, že zdieľajú kľúč (vzájomný HMAC-SHA256), každý rámec nesie MAC, veľkosti handshake sú obmedzené, mŕtvy worker sa vyradí a jeho vrstvy sa prerozdelia. Husté logity f32 sa rovnajú logitom jedného stroja. Objavovanie cez UDP je voliteľné: worker odpovedá na sondy iba vtedy, keď bol spustený s `--discovery` alebo `--discovery-port` (`--no-discovery` ho vynútene vypne) a `--discover` koordinátora vysiela sondu a čaká na odpovede od workerov s rovnakým modelom. *Nedokáže:* šifrovať (použite dôveryhodnú LAN alebo VPN); testované bolo iba na loopbacku; rýchlosť oproti jednému stroju sa nemerala.

### Streamovanie vrstiev

Modul `stream_layers`. V `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pre odhady). Spúšťa hustý model väčší než RAM tak, že v pamäti drží malé okno vrstiev a predpripravuje na vlákne na pozadí. Výsledky sa rovnajú modelu v RAM. *Nedokáže:* každý token číta každú vrstvu, takže rýchlosť je obmedzená rýchlosťou disku; iba husté vrstvy (modely mixture-of-experts namiesto toho streamujú svojich smerovaných expertov cez `--ram-budget`).

### Citácie zamknuté na citát

Modul `quotelock`. V `corbul`: `--sources FILE` (opakovateľné), `--no-lock`, `--citations FILE`; server prijíma `sources` a ponúka `POST /v1/quotes/verify`. Pri dekódovaní musí byť text medzi « a » doslovnou pasážou zdroja (tolerantnou voči veľkosti písmen, medzerám, štýlom úvodzoviek a rumunským diakritickým znamienkam); `[S3]«` obmedzí citát na zdroj 3. Overovač potom klasifikuje každý citát (doslovný, zlý zdroj, skrátený, zmenený, zlúčený, nepodložený) a hodnotí vety mimo citátov; správa uvádza, keď sa dosiahol limit práce (`limit_hit`). *Nedokáže:* urobiť text okolo citátov pravdivým; streamované odpovede nenesú blok citácií.

### Plánovač, guvernér a merač energie

Modul `governor` (a `plan`, `hw`). V `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Pred načítaním povie, či sa model zmestí, streamuje, beží pomaly alebo nemôže bežať, s odhadovanou rýchlosťou. Za behu guvernér číta teplotu, pamäť a batériu (Linux) a radí vlákna a pauzy bez oscilovania. *Nedokáže:* rýchlosti sú odhady (`--calibrate` meria váš stroj približne sekundu); energia je predpoklad, pokiaľ nie je čitateľný počítadlo RAPL; uhlíková intenzita (400 g/kWh) je zástupná hodnota.

### Politiky cache KV a snímky relácií

Moduly `kvpolicy`, `snapshot`. V `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Udržiavajú dlhé chaty v rámci pamäťového rozpočtu (attention sinks, heavy hitters, kompresia promptu) a ukladajú alebo obnovujú konverzáciu zo súboru s kontrolným súčtom, pričom znovu používajú najdlhší uložený prefix. Snímky môžu niesť kľúčovaný HMAC. *Nedokážu:* vytláčanie je stratové z princípu; `--kv-policy` a `--session` sa nedajú kombinovať; veľmi dlhé chaty môžu prekročiť trénovaný kontext.

### Reprodukovateľný režim a potvrdenky

Moduly `simd` (prepínač), `receipt`. V `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potvrdenka zaznamenáva model (Merkleho odtlačok váh), tokenizér, nastavenia samplera, prompt a výstup s hašovacím reťazcom, zapečatená SHA-256 a voliteľným kľúčom HMAC; `replay` ju spustí znova. Poškodené váhy sa lokalizujú na tenzor a chunk. *Nedokáže:* nič dokázať cudziemu človeku bez kľúča HMAC alebo opakovaného behu (žiadne podpisy s verejným kľúčom); modely MoE a stavového priestoru sa odmietajú; ARM netestované; reprodukovateľný režim stojí rýchlosť.

### Jazykové nástroje s prioritou rumunčiny

Modul `lang`. V `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (nie na serveri). Normalizuje ș/ț a ş/ţ, opravuje mojibake, rozpoznáva 27 jazykov, pri dekódovaní zakazuje cudzie písma (rumunčina: žiadne ş ţ), formátuje rumunské čísla, peniaze a dátumy, obnovuje chýbajúce diakritické znamienka s označením pri každom neistom slove. *Nedokáže:* obnovenie používa lexikón asi 650 tvarov a nemerané na korpuse; nejednoznačné slová sa riešia niekoľkými kontextovými pravidlami; identifikácia jazyka potrebuje asi päť slov.

### Analytika neistoty

Modul `confidence`. Iba knižnica (ukážkový príklad `confidence_demo`). Štatistiky po tokenoch, slovách, vetách a odpovediach pre teplotnú mapu, transparentná heuristika rizika halucinácie, skóre sebakonzistencie a kalibračné nástroje. *Nedokáže:* skóre rizika je heuristika, nie detektor pravdy.

## Výpočet v čase testu, ladenie, získavanie

### Hľadanie a lookahead

Modul `search`. V `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) a `--lookahead` pri `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, hlasovanie sebakonzistencie, strom konverzácie (knižnica), špekulatívne dekódovanie prompt-lookup. *Nedokáže:* lookahead pomáha iba vtedy, keď sa text opakuje; best-of-N potrebuje dobrý hodnotiaci mechanizmus.

### Špekulatívne dekódovanie

Moduly `spec`, `selfspec`. V `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Rovnaká greedy odpoveď a rovnaké rozdelenie vzorkovania s menším počtom plných prechodov; výstup sa objaví na konci. Iba `--temperature`, `--top-k`, `--top-p`; nie so štruktúrovaným výstupom, potvrdenkami, reláciami ani mesh. *Nedokáže:* sľúbiť zrýchlenie; sebašpekulácia sa vracia k obyčajným krokom pre kruhy posuvného okna, ktoré by sa zalomili, kompaktované cache a odľahčené vrstvy.

### Automatická zmiešaná kvantizácia a kvantizér

Moduly `autoquant`, `quantize`. V `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) a `quantize IN OUT.gguf --type NAME | --recipe FILE`. Meria chybu váh pre každú skupinu tenzorov v každom formáte a vyberá formáty v rámci rozpočtu veľkosti (presný knapsack alebo greedy). *Nedokáže:* odhaduje chybu váh, nie kvalitu odpovedí; predpokladá, že poškodenia sa sčítavajú; i-kvanty neexistujú.

### Riadiace vektory a logit lens

Modul `steer`. V `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Naučí sa smer z dvoch sád promptov a pridá ho do rezíduálneho prúdu bez zmeny váh; lens ukazuje, čo by predpovedala každá vrstva. *Nedokáže:* fungovať so modelmi stavového priestoru, štruktúrovaným výstupom, špekuláciou, potvrdenkami ani reláciami; vektor z jedného doladenia prijme iné s rovnakým tvarom.

### Lokálne získavanie

Modul `rag`. V `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Delenie na kúsky s ohľadom na rumunčinu, index HNSW v čistom Ruste, BM25 so zjednotením diakritiky, fúzia poradí, pasáže číslované `[S1]…` napájajúce citácie zamknuté na citát, súbory s kontrolným súčtom. *Nedokáže:* predvolený embedder je hašovací embedder (slová a časti slov, nie význam); `--embed-model` používa skryté stavy generatívneho modelu (slabé); CLI indexuje pri každom volaní znova a číta obyčajný text, nie súbory PDF ani Office (knižnica má pomocníkov na príjem).

### Zlučovanie modelov

Modul `merge`. V `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineárne, SLERP, aritmetika úloh, TIES, DARE (so seedom) a rezy vrstiev, po jednom tenzore. Tvary a rozsahy sa kontrolujú pred zápisom; symbolické odkazy sa nesledujú. *Nedokáže:* zaručiť kvalitu; zapisuje iba váhy safetensors, nikdy kvantizované, a `config.json` a tokenizér si kopírujete sami.

### Textový vodoznak

Modul `watermark`. V `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) a `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Kľúčované skreslenie „zeleného zoznamu“ a detektor so z-skóre. *Nedokáže:* poskytnúť dôkaz; krátke texty, kód a citáty nesú málo signálu; parafráza ho odstráni; kto má kľúč, môže ho sfalšovať; chýbajúca značka nedokazuje ľudské autorstvo.

## Multimodálne (iba knižnica)

### Videnie

Moduly `vision`, `imageio`. Enkodér v štýle CLIP/SigLIP, projektor, dlaždicovanie a háčik `Model::forward_segments` na vkladanie embeddingov do promptu; dekodéry pre PNG, JPEG (baseline a progresívny), BMP a PNM napísané podľa špecifikácií, s limitmi veľkosti. *Nedokáže:* byť použité z `corbul` (iba text); nespustil sa žiadny skutočný checkpoint.

### Zvuk

Modul `audio`. Čítanie a zápis WAV, prevzorkovanie, FFT, log-mel príznaky, detekcia hlasovej aktivity, runner s rozložením Whisper. *Nedokáže:* byť použitý z `corbul`; nespustil sa žiadny skutočný checkpoint Whisper.

## Stavový priestor, hybridné modely a GPU (pozri ENGINE.md)

Moduly `ssm`, `hybrid`, `mla` a crate `companion-engine-gpu` sú opísané, aj s ich obmedzeniami, v ENGINE.md.
