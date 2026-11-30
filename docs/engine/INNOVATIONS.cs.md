# Čím se tento engine liší

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · **Čeština** · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Poznámky prostým jazykem k funkcím, které jiné místní enginy většinou nemají. Každá uvádí, co dělá, kde se k ní dostanete a co nedokáže. Vše bylo testováno jen na syntetických modelech; autoři nespustili nic na skutečném checkpointu. „V `corbul`“ znamená, že příkaz nebo přepínač dnes existuje (`corbul help`); „jen knihovna“ znamená kód v Rustu bez příkazu. Viz [ENGINE.md](ENGINE.md) a [QUICKSTART.md](QUICKSTART.md).

## Integrita, hardware a paměť

### Mesh v LAN

Modul `mesh`. V `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model příliš velký pro jeden stroj se rozdělí na rozsahy vrstev, jeden pro každý počítač. Mezi nimi putuje jen skrytý stav. Stroje prokazují, že sdílejí klíč (vzájemný HMAC-SHA256), každý rámec nese MAC, velikosti handshaku jsou omezeny, mrtvý worker se vyřadí a jeho vrstvy se přerozdělí. Husté logity f32 se shodují s jedním strojem. Objevování přes UDP je opt-in: worker odpovídá na sondy, jen když byl spuštěn s `--discovery` nebo `--discovery-port` (`--no-discovery` ho vynutí vypnout), a `--discover` koordinátora vyšle sondu a čeká na odpovědi od workerů se stejným modelem. *Nedokáže:* šifrovat (použijte důvěryhodnou LAN nebo VPN); testováno jen na loopbacku; rychlost oproti jednomu stroji nebyla změřena.

### Streamování vrstev

Modul `stream_layers`. V `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pro odhady). Spouští hustý model větší než RAM tím, že drží v paměti malé okno vrstev a předem načítá na vlákně na pozadí. Výsledky se shodují s modelem v RAM. *Nedokáže:* každý token čte každou vrstvu, takže rychlost je omezena rychlostí disku; jen husté vrstvy (modely mixture-of-experts místo toho streamují své směrované experty pomocí `--ram-budget`).

### Citace zamčené na doslovné znění

Modul `quotelock`. V `corbul`: `--sources FILE` (opakovatelné), `--no-lock`, `--citations FILE`; server přijímá `sources` a nabízí `POST /v1/quotes/verify`. Při dekódování musí text mezi « a » být doslovnou pasáží zdroje (tolerantní k velikosti písmen, mezerám, stylům uvozovek a rumunským diakritickým znaménkům); `[S3]«` omezí citaci na zdroj 3. Ověřovač pak každou citaci zařadí (doslovná, špatný zdroj, zkrácená, pozměněná, sloučená, nepodložená) a ohodnotí věty mimo citace; zpráva uvede, když byl dosažen pracovní limit (`limit_hit`). *Nedokáže:* učinit text kolem citací pravdivým; streamované odpovědi nenesou blok citací.

### Plánovač, regulátor a měřič energie

Modul `governor` (a `plan`, `hw`). V `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Před načtením řekne, zda se model vejde, streamuje, běží pomalu nebo nemůže běžet, s odhadnutou rychlostí. Za běhu regulátor čte teplotu, paměť a baterii (Linux) a radí vlákna a pauzy bez kmitání. *Nedokáže:* rychlosti jsou odhady (`--calibrate` měří váš stroj asi sekundu); energie je předpoklad, pokud není čitelný čítač RAPL; uhlíková intenzita (400 g/kWh) je zástupná hodnota.

### Politiky cache KV a snímky relací

Moduly `kvpolicy`, `snapshot`. V `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Udrží dlouhé chaty v rámci paměťového rozpočtu (attention sinks, heavy hitters, komprese promptu) a uloží nebo obnoví konverzaci ze souboru s kontrolním součtem, přičemž znovu využije nejdelší uložený prefix. Snímky mohou nést klíčovaný HMAC. *Nedokáže:* vyřazování je ztrátové z principu; `--kv-policy` a `--session` nelze kombinovat; velmi dlouhé chaty mohou překročit natrénovaný kontext.

### Reprodukovatelný režim a potvrzení

Moduly `simd` (přepínač), `receipt`. V `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potvrzení zaznamená model (Merkleův otisk vah), tokenizér, nastavení samplerů, prompt a výstup s řetězcem hashů, zapečetěné pomocí SHA-256 a volitelného klíče HMAC; `replay` ho znovu spustí. Poškozené váhy se lokalizují až na tenzor a blok. *Nedokáže:* nic dokázat cizímu člověku bez klíče HMAC nebo opětovného spuštění (žádné podpisy s veřejným klíčem); modely MoE a stavové modely se odmítají; ARM netestováno; reprodukovatelný režim stojí rychlost.

### Jazykové nástroje s přednostní podporou rumunštiny

Modul `lang`. V `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (ne v serveru). Normalizuje ș/ț a ş/ţ, opravuje mojibake, rozpozná 27 jazyků, zakazuje při dekódování cizí písma (rumunština: bez ş ţ), formátuje rumunská čísla, peníze a data, obnovuje chybějící diakritiku s označením u každého nejistého slova. *Nedokáže:* obnova používá lexikon asi 650 tvarů a nebyla změřena na korpusu; nejednoznačná slova řeší několik kontextových pravidel; rozpoznání jazyka potřebuje asi pět slov.

### Analytika nejistoty

Modul `confidence`. Jen knihovna (ukázkový příklad `confidence_demo`). Statistiky po tokenech, slovech, větách a odpovědích pro teplotní mapu, průhledná heuristika rizika halucinace, skóre vlastní konzistence a nástroje kalibrace. *Nedokáže:* skóre rizika je heuristika, ne detektor pravdy.

## Výpočet v době testu, ladění, vyhledávání

### Hledání a lookahead

Modul `search`. V `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) a `--lookahead` u `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, hlasování podle vlastní konzistence, strom konverzace (knihovna), spekulativní dekódování s vyhledáváním v promptu. *Nedokáže:* lookahead pomáhá jen tehdy, když se text opakuje dřívější text; best-of-N potřebuje dobrý hodnotič.

### Spekulativní dekódování

Moduly `spec`, `selfspec`. V `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Stejná greedy odpověď a stejné rozdělení vzorkování s menším počtem plných průchodů; výstup se objeví na konci. Jen `--temperature`, `--top-k`, `--top-p`; ne se strukturovaným výstupem, potvrzeními, relacemi ani meshem. *Nedokáže:* slíbit zrychlení; vlastní spekulace se vrací k prostým krokům u kruhů posuvného okna, které by se přetočily, u zhuštěných cache a u přesunutých vrstev.

### Automatická smíšená kvantizace a kvantizér

Moduly `autoquant`, `quantize`. V `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) a `quantize IN OUT.gguf --type NAME | --recipe FILE`. Měří chybu vah po skupinách tenzorů v každém formátu a vybírá formáty v rámci rozpočtu velikosti (přesný knapsack nebo greedy). *Nedokáže:* odhaduje chybu vah, ne kvalitu odpovědí; předpokládá, že se škody sčítají; i-quanty neexistují.

### Řídicí vektory a logit lens

Modul `steer`. V `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Naučí se směr ze dvou sad promptů a přičte ho k reziduálnímu proudu bez změny vah; lens ukazuje, co by každá vrstva předpověděla. *Nedokáže:* fungovat se stavovými modely, strukturovaným výstupem, spekulací, potvrzeními ani relacemi; vektor z jednoho dolaďování přijme jiné se stejným tvarem.

### Místní vyhledávání

Modul `rag`. V `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dělení na úseky s ohledem na rumunštinu, index HNSW v prostém Rustu, BM25 se sloučením diakritiky, fúze pořadí, pasáže číslované `[S1]…` napájející citace zamčené na doslovné znění, soubory s kontrolním součtem. *Nedokáže:* výchozí embedder je hashovací (slova a části slov, ne význam); `--embed-model` používá skryté stavy generativního modelu (slabé); CLI indexuje znovu při každém volání a čte prostý text, ne PDF ani soubory Office (knihovna má pomocné funkce pro příjem).

### Slučování modelů

Modul `merge`. V `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineární, SLERP, aritmetika úloh, TIES, DARE (se seedem) a řezy vrstev, po jednom tenzoru. Tvary a rozsahy se před zápisem kontrolují; symbolické odkazy se nenásledují. *Nedokáže:* zaručit kvalitu; zapisuje jen váhy safetensors, nikdy kvantizované, a `config.json` a tokenizér si zkopírujete sami.

### Textový vodoznak

Modul `watermark`. V `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) a `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Klíčované zkreslení „green list“ a detektor se z-skóre. *Nedokáže:* poskytnout důkaz; krátké texty, kód a citace nesou málo signálu; parafráze ho odstraní; kdo má klíč, může ho padělat; chybějící značka neprokazuje lidské autorství.

## Multimodální (jen knihovna)

### Vidění

Moduly `vision`, `imageio`. Enkodér ve stylu CLIP/SigLIP, projektor, dlaždicování a háček `Model::forward_segments` pro vkládání embeddingů do promptu; dekodéry PNG, JPEG (baseline i progresivní), BMP a PNM napsané podle specifikací, s limity velikosti. *Nedokáže:* být použito z `corbul` (jen text); nebyl spuštěn žádný skutečný checkpoint.

### Zvuk

Modul `audio`. Čtení a zápis WAV, převzorkování, FFT, log-mel příznaky, detekce hlasové aktivity, runner s rozvržením Whisper. *Nedokáže:* být použito z `corbul`; nebyl spuštěn žádný skutečný checkpoint Whisper.

## Stavové, hybridní a GPU (viz ENGINE.md)

Moduly `ssm`, `hybrid`, `mla` a crate `companion-engine-gpu` jsou i s omezeními popsány v ENGINE.md.
