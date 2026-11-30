# Čím se tento engine liší

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Čeština**

Poznámky srozumitelnou řečí k funkcím, které jiné lokální enginy většinou nemají. Každá říká, co dělá, kde se k ní dostanete a co neumí. Všechno bylo vyzkoušeno jen na syntetických modelech; autoři nespustili nic na skutečném checkpointu. „V `corbul`“ znamená, že příkaz nebo přepínač dnes existuje (`corbul help`); „jen knihovna“ znamená kód v Rustu bez příkazu. Viz [ENGINE.md](ENGINE.cs.md) a [QUICKSTART.md](QUICKSTART.cs.md).

## Integrita, hardware a paměť

### Mesh v LAN

Modul `mesh`. V `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model příliš velký pro jeden počítač se rozřeže na rozsahy vrstev, jeden na počítač. Mezi počítači putuje jen skrytý stav. Počítače prokazují, že sdílejí klíč (vzájemné HMAC-SHA256), každý rámec nese MAC, velikosti navázání spojení jsou omezené, mrtvý worker se vyřadí a jeho vrstvy se přerozdělí. Husté logity f32 se rovnají jednomu počítači. Objevování přes UDP je dobrovolné: worker odpovídá na dotazy, jen když byl spuštěn s `--discovery` nebo `--discovery-port` (`--no-discovery` ho natvrdo vypne), a `--discover` koordinátora vyšle dotaz a čeká na odpovědi od workerů, kteří mají stejný model. *Neumí:* šifrovat (použijte důvěryhodnou LAN nebo VPN); bylo vyzkoušeno jen na loopbacku; rychlost oproti jednomu počítači se neměřila.

### Streamování vrstev

Modul `stream_layers`. V `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (pro odhady). Spustí hustý model větší než RAM tak, že v paměti drží malé okno vrstev a na vedlejším vlákně načítá dopředu. Výsledky se rovnají modelu v RAM. *Neumí:* každý token čte každou vrstvu, takže rychlost je omezena rychlostí disku; jen husté vrstvy (modely směsi expertů místo toho streamují své směrované experty, pomocí `--ram-budget`).

### Citace zamčené na doslovné znění

Modul `quotelock`. V `corbul`: `--sources FILE` (lze opakovat), `--no-lock`, `--citations FILE`; server přijímá `sources` a nabízí `POST /v1/quotes/verify`. Při dekódování musí být text mezi « a » doslovnou pasáží některého zdroje (toleruje velikost písmen, mezery, styly uvozovek a rumunská diakritická znaménka); `[S3]«` omezí citát na zdroj 3. Ověřovač pak každý citát zařadí (doslovný, špatný zdroj, zkrácený, pozměněný, sloučený, nepodložený) a ohodnotí věty mimo citáty; zpráva uvede, když byla dosažena mez práce (`limit_hit`). *Neumí:* zařídit, aby text kolem citátů byl pravdivý; streamované odpovědi nenesou blok citací.

### Plánovač, regulátor a měřič energie

Modul `governor` (a `plan`, `hw`). V `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Před načtením řekne, zda se model vejde, streamuje, běží pomalu, nebo nemůže běžet, s odhadem rychlosti. Za běhu regulátor čte teplotu, paměť a baterii (Linux) a radí počet vláken a pauzy, aniž by kolísal. *Neumí:* rychlosti jsou odhady (`--calibrate` zhruba na vteřinu změří čas na vašem počítači); energie je předpoklad, pokud nelze číst čítač RAPL; uhlíková intenzita (400 g/kWh) je zástupná hodnota.

### Zásady cache KV a snímky relací

Moduly `kvpolicy`, `snapshot`. V `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Udržují dlouhé chaty v rámci paměťového rozpočtu (attention sinks, heavy hitters, komprese promptu) a ukládají nebo obnovují konverzaci ze souboru s kontrolním součtem, přičemž znovu použijí nejdelší uložený začátek. Snímky mohou nést klíčovaný HMAC. *Neumí:* vyřazování je ze své podstaty ztrátové; `--kv-policy` a `--session` nelze kombinovat; velmi dlouhé chaty mohou překročit natrénovaný kontext.

### Reprodukovatelný režim a stvrzenky

Moduly `simd` (přepínač), `receipt`. V `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Stvrzenka zaznamenává model (otisk vah ve stylu Merkleova stromu), tokenizér, nastavení vzorkovače, prompt a výstup s řetězcem hashů, zpečetěná SHA-256 a volitelným klíčem HMAC; `replay` ji znovu spustí. Poškozené váhy se lokalizují až na tenzor a blok. *Neumí:* nic dokázat cizímu člověku bez klíče HMAC nebo opakovaného spuštění (žádné podpisy veřejným klíčem); modely MoE a state-space se odmítají; ARM nevyzkoušeno; reprodukovatelný režim stojí rychlost.

### Jazykové nástroje s důrazem na rumunštinu

Modul `lang`. V `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (není v serveru). Normalizuje ș/ț a ş/ţ, opravuje mojibake, rozpoznává 27 jazyků, při dekódování zakazuje cizí písma (rumunština: žádné ş ţ), formátuje rumunská čísla, peníze a data, obnovuje chybějící diakritiku s příznakem u každého nejistého slova. *Neumí:* obnovování používá slovník asi 650 tvarů a neměřilo se na korpusu; nejednoznačná slova řeší několik kontextových pravidel; rozpoznání jazyka potřebuje asi pět slov.

### Analytika nejistoty

Modul `confidence`. Jen knihovna (ukázkový příklad `confidence_demo`). Statistiky po tokenech, slovech, větách a odpovědích pro teplotní mapu, průhledná heuristika rizika halucinace, skóre sebekonzistence a nástroje kalibrace. *Neumí:* skóre rizika je heuristika, ne detektor pravdy.

## Výpočet při testování, ladění, vyhledávání

### Hledání a předhledávání

Modul `search`. V `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) a `--lookahead` u `generate` (`--ngram-min`, `--ngram-max`). Paprskové hledání (beam search), best-of-N, hlasování o sebekonzistenci, strom konverzace (knihovna), spekulativní dekódování s vyhledáváním v promptu. *Neumí:* předhledávání pomáhá, jen když text opakuje dřívější text; best-of-N potřebuje dobrý hodnotitel.

### Spekulativní dekódování

Moduly `spec`, `selfspec`. V `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Stejná greedy odpověď a stejné rozdělení vzorkování s menším počtem plných průchodů; výstup se objeví na konci. Jen `--temperature`, `--top-k`, `--top-p`; ne se strukturovaným výstupem, stvrzenkami, relacemi ani meshem. *Neumí:* slíbit zrychlení; sebespekulace se vrací k obyčejným krokům u kruhových bufferů posuvného okna, které by se přetočily, u zhuštěných cache a u přesunutých vrstev.

### Automatická smíšená kvantizace a kvantizér

Moduly `autoquant`, `quantize`. V `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) a `quantize IN OUT.gguf --type NAME | --recipe FILE`. Změří chybu vah u každé skupiny tenzorů v každém formátu a vybere formáty v rámci velikostního rozpočtu (přesný problém batohu nebo hladový algoritmus). *Neumí:* odhaduje chybu vah, ne kvalitu odpovědí; předpokládá, že se škody sčítají; i-kvanty neexistují.

### Řídicí vektory a logit lens

Modul `steer`. V `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Z dvou sad promptů se naučí směr a přičte ho k reziduálnímu proudu, aniž by měnil váhy; lens ukazuje, co by předpověděla každá vrstva. *Neumí:* fungovat s modely state-space, strukturovaným výstupem, spekulací, stvrzenkami ani relacemi; vektor z jednoho dotrénování přijme jiné se stejným tvarem.

### Lokální vyhledávání

Modul `rag`. V `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dělení textu s ohledem na rumunštinu, index HNSW v čistém Rustu, BM25 se sjednocením diakritiky, fúze pořadí, pasáže číslované `[S1]…`, které napájejí citace zamčené na doslovné znění, soubory s kontrolním součtem. *Neumí:* výchozí embedder je hashovací (slova a části slov, ne význam); `--embed-model` používá skryté stavy generativního modelu (slabé); příkazový řádek indexuje znovu při každém volání a čte prostý text, ne soubory PDF ani Office (knihovna má pomocné funkce pro načítání).

### Slučování modelů

Modul `merge`. V `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineární, SLERP, aritmetika úloh, TIES, DARE (se seedem) a řezy vrstev, po jednom tenzoru. Tvary a rozsahy se kontrolují před zápisem; symbolické odkazy se nenásledují. *Neumí:* zaručit kvalitu; zapisuje jen váhy safetensors, nikdy kvantizované, a `config.json` a tokenizér si zkopírujete sami.

### Textový vodoznak

Modul `watermark`. V `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) a `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Klíčované zvýhodnění „zeleného seznamu“ a detektor se z-skóre. *Neumí:* poskytnout důkaz; krátké texty, kód a citáty nesou málo signálu; parafráze ho odstraní; kdo má klíč, může ho padělat; chybějící značka neprokazuje lidské autorství.

## Multimodální (jen knihovna)

### Obraz

Moduly `vision`, `imageio`. Kodér ve stylu CLIP/SigLIP, projektor, dlaždicování a háček `Model::forward_segments` pro vkládání embeddingů do promptu; dekodéry PNG, JPEG (baseline i progresivní), BMP a PNM napsané podle specifikací, s limity velikosti. *Neumí:* být použit z `corbul` (jen text); nebyl spuštěn žádný skutečný checkpoint.

### Zvuk

Modul `audio`. Čtení a zápis WAV, převzorkování, FFT, log-mel příznaky, detekce hlasové aktivity, běhové prostředí s rozvržením Whisper. *Neumí:* být použit z `corbul`; nebyl spuštěn žádný skutečný checkpoint Whisper.

## State-space, hybridní a GPU (viz ENGINE.md)

Moduly `ssm`, `hybrid`, `mla` a crate `companion-engine-gpu` jsou i s omezeními popsány v ENGINE.md.
