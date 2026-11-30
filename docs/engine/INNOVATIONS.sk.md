# Čím sa tento motor líši

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Slovenčina**

Poznámky jednoduchým jazykom o funkciách, ktoré iné lokálne motory väčšinou nemajú. Každá uvádza, čo robí, kde sa k nej dostanete a čo nedokáže. Všetky boli testované len na syntetických modeloch; autori nespustili žiadnu z nich na skutočnom checkpointe. „V `corbul`“ znamená, že príkaz alebo voľba dnes existuje (`corbul help`); „len knižnica“ znamená kód v Ruste bez príkazu. Pozri [ENGINE.md](ENGINE.sk.md) a [QUICKSTART.md](QUICKSTART.sk.md).

## Integrita, hardvér a pamäť

### Mesh v lokálnej sieti

Modul `mesh`. V `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model, ktorý je príliš veľký pre jeden stroj, sa rozreže na rozsahy vrstiev, po jednom na každý počítač. Medzi nimi putuje len skrytý stav. Stroje preukazujú, že zdieľajú kľúč (obojstranný HMAC-SHA256), každý rámec nesie MAC, veľkosti podania ruky sú obmedzené, mŕtvy pracovný uzol sa vyradí a jeho vrstvy sa rozdelia znova. Logity hustého f32 sa rovnajú logitom jedného stroja. Objavovanie cez UDP je voliteľné: pracovný uzol odpovedá na sondy, len keď bol spustený s `--discovery` alebo `--discovery-port` (`--no-discovery` ho natvrdo vypne) a `--discover` koordinátora rozosiela sondu a čaká na odpovede od pracovných uzlov, ktoré držia ten istý model. *Nedokáže:* šifrovať (použite dôveryhodnú lokálnu sieť alebo VPN); testované bolo len na loopbacku; rýchlosť oproti jedinému stroju sa nemerala.

### Streamovanie vrstiev

Modul `stream_layers`. V `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pre odhady). Spúšťa hustý model väčší než RAM tak, že v pamäti drží malé okno vrstiev a načítava dopredu na vlákne na pozadí. Výsledky sa rovnajú modelu v RAM. *Nedokáže:* každý token číta každú vrstvu, takže rýchlosť je obmedzená rýchlosťou disku; len husté vrstvy (modely so zmesou expertov streamujú namiesto toho svojich smerovaných expertov, s `--ram-budget`).

### Citácie zamknuté na citát

Modul `quotelock`. V `corbul`: `--sources FILE` (opakovateľné), `--no-lock`, `--citations FILE`; server prijíma `sources` a ponúka `POST /v1/quotes/verify`. Pri dekódovaní musí byť text medzi « a » doslovným úryvkom zo zdroja (tolerantným voči veľkosti písmen, medzerám, štýlom úvodzoviek a rumunským diakritickým znamienkam); `[S3]«` obmedzí citát na zdroj 3. Overovač potom každý citát zaradí (doslovný, zlý zdroj, skrátený, pozmenený, zlúčený, nepodložený) a ohodnotí vety mimo citátov; správa uvedie, keď sa dosiahol pracovný limit (`limit_hit`). *Nedokáže:* zaručiť, že text okolo citátov je pravdivý; streamované odpovede neobsahujú blok s citáciami.

### Plánovač, guvernér a merač energie

Modul `governor` (a `plan`, `hw`). V `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Pred načítaním povie, či sa model zmestí, streamuje sa, beží pomaly alebo nemôže bežať, s odhadovanou rýchlosťou. Počas behu guvernér číta teplotu, pamäť a batériu (Linux) a radí počet vlákien a prestávky bez kolísania. *Nedokáže:* rýchlosti sú odhady (`--calibrate` zmeria váš stroj približne sekundu); energia je predpoklad, kým nie je čitateľné počítadlo RAPL; uhlíková intenzita (400 g/kWh) je zástupná hodnota.

### Politiky cache KV a snímky relácií

Moduly `kvpolicy`, `snapshot`. V `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Udržia dlhé chaty v pamäťovom rozpočte (attention sinks, heavy hitters, kompresia promptu) a uložia alebo obnovia konverzáciu zo súboru s kontrolným súčtom, pričom znovu použijú najdlhší uložený prefix. Snímky môžu niesť kľúčovaný HMAC. *Nedokáže:* vyradenie je zo svojej podstaty stratové; `--kv-policy` a `--session` sa nedajú kombinovať; veľmi dlhé chaty môžu prekročiť trénovaný kontext.

### Reprodukovateľný režim a potvrdenky

Moduly `simd` (prepínač), `receipt`. V `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potvrdenka zaznamená model (Merkleho odtlačok váh), tokenizátor, nastavenia samplera, prompt a výstup s reťazcom hashov, zapečatená SHA-256 a voliteľným kľúčom HMAC; `replay` ju spustí znova. Poškodené váhy sa lokalizujú až na tenzor a časť (chunk). *Nedokáže:* nič dokázať cudziemu človeku bez kľúča HMAC alebo opätovného spustenia (žiadne podpisy verejným kľúčom); modely MoE a so stavovým priestorom sa odmietajú; ARM netestované; reprodukovateľný režim stojí rýchlosť.

### Jazykové nástroje s prioritou rumunčiny

Modul `lang`. V `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (nie v serveri). Normalizuje ș/ț a ş/ţ, opravuje mojibake, rozpoznáva 27 jazykov, počas dekódovania zakazuje cudzie písma (rumunčina: žiadne ş ţ), formátuje rumunské čísla, peniaze a dátumy, dopĺňa chýbajúce diakritické znamienka s označením pri každom neistom slove. *Nedokáže:* dopĺňanie používa lexikón asi 650 tvarov a nemeralo sa na korpuse; nejednoznačné slová sa riešia niekoľkými kontextovými pravidlami; rozpoznanie jazyka potrebuje asi päť slov.

### Analytika neistoty

Modul `confidence`. Len knižnica (ukážkový príklad `confidence_demo`). Štatistiky po tokenoch, slovách, vetách a odpovediach pre teplotnú mapu, transparentná heuristika rizika halucinácie, skóre sebakonzistencie a nástroje na kalibráciu. *Nedokáže:* skóre rizika je heuristika, nie detektor pravdy.

## Výpočet v čase testovania, ladenie, vyhľadávanie

### Vyhľadávanie a lookahead

Modul `search`. V `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) a `--lookahead` pri `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, hlasovanie sebakonzistencie, strom konverzácie (knižnica), špekulatívne dekódovanie vyhľadávaním v prompte. *Nedokáže:* lookahead pomáha, len keď text opakuje skorší text; best-of-N potrebuje dobrého hodnotiteľa.

### Špekulatívne dekódovanie

Moduly `spec`, `selfspec`. V `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Rovnaká greedy odpoveď a rovnaké rozdelenie vzorkovania s menším počtom úplných prechodov; výstup sa zobrazí na konci. Len `--temperature`, `--top-k`, `--top-p`; nie so štruktúrovaným výstupom, potvrdenkami, reláciami ani mesh. *Nedokáže:* sľúbiť zrýchlenie; samošpekulácia sa vracia k obyčajným krokom pri kruhoch posuvného okna, ktoré by sa zalomili, pri zhustených cache a pri odložených vrstvách.

### Automatická zmiešaná kvantizácia a kvantizér

Moduly `autoquant`, `quantize`. V `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) a `quantize IN OUT.gguf --type NAME | --recipe FILE`. Meria chybu váh pre každú skupinu tenzorov v každom formáte a vyberá formáty v rámci rozpočtu veľkosti (presný knapsack alebo greedy). *Nedokáže:* odhaduje chybu váh, nie kvalitu odpovedí; predpokladá, že škody sa sčítavajú; i-kvanty neexistujú.

### Riadiace vektory a logit lens

Modul `steer`. V `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Naučí sa smer z dvoch množín promptov a pridá ho do rezíduálneho prúdu bez zmeny váh; lens ukazuje, čo by predpovedala každá vrstva. *Nedokáže:* fungovať s modelmi so stavovým priestorom, so štruktúrovaným výstupom, špekuláciou, potvrdenkami ani reláciami; vektor z jedného fine-tunu prijme iný s rovnakým tvarom.

### Lokálne vyhľadávanie

Modul `rag`. V `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Rozdeľovanie na úseky s ohľadom na rumunčinu, index HNSW v čistom Ruste, BM25 so zjednotením diakritiky, fúzia poradí, pasáže číslované `[S1]…`, ktoré napájajú citácie zamknuté na citát, súbory s kontrolným súčtom. *Nedokáže:* predvolený embedder je hashovací (slová a časti slov, nie význam); `--embed-model` používa skryté stavy generatívneho modelu (slabé); CLI indexuje znova pri každom volaní a číta obyčajný text, nie súbory PDF ani Office (knižnica má pomocné funkcie na načítanie).

### Zlučovanie modelov

Modul `merge`. V `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineárne, SLERP, aritmetika úloh, TIES, DARE (so seedom) a rezy vrstiev, po jednom tenzore. Tvary a rozsahy sa kontrolujú pred zápisom; symbolické odkazy sa nenasledujú. *Nedokáže:* zaručiť kvalitu; zapisuje len váhy safetensors, nikdy kvantizované, a `config.json` a tokenizátor si skopírujete sami.

### Textový vodoznak

Modul `watermark`. V `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) a `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Kľúčované skreslenie „zeleného zoznamu“ a detektor so z-skóre. *Nedokáže:* poskytnúť dôkaz; krátke texty, kód a citáty nesú málo signálu; parafráza ho odstráni; kto má kľúč, môže ho sfalšovať; chýbajúca značka nedokazuje ľudské autorstvo.

## Multimodálne (len knižnica)

### Obraz

Moduly `vision`, `imageio`. Enkodér v štýle CLIP/SigLIP, projektor, dlaždicovanie a háčik `Model::forward_segments` na vkladanie embeddingov do promptu; dekodéry pre PNG, JPEG (baseline aj progresívny), BMP a PNM napísané zo špecifikácií, s limitmi veľkosti. *Nedokáže:* byť použitý z `corbul` (len text); nebol spustený žiadny skutočný checkpoint.

### Zvuk

Modul `audio`. Čítanie a zápis WAV, prevzorkovanie, FFT, log-mel príznaky, detekcia hlasovej aktivity, spúšťač s rozložením Whisper. *Nedokáže:* byť použitý z `corbul`; nebol spustený žiadny skutočný checkpoint Whisper.

## Stavový priestor, hybridné modely a GPU (pozri ENGINE.md)

Moduly `ssm`, `hybrid`, `mla` a crate `companion-engine-gpu` sú so svojimi obmedzeniami opísané v ENGINE.md.
