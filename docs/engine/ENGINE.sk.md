# Motor clean-room (`companion-engine` a `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Slovenčina**

Ďalšie dokumenty: [INNOVATIONS.md](INNOVATIONS.sk.md) · [QUICKSTART.md](QUICKSTART.sk.md) · [CLEANROOM.md](CLEANROOM.sk.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.sk.md)

**Stav: alfa.** Všetko nižšie bolo testované na malých syntetických checkpointoch, na referenčných súboroch tokenizátora a na zaznamenanom ukážkovom texte. **Jeho autori cez tento motor nespustili žiadny skutočný model stiahnutý z Hugging Face**, grafická karta ho spustila len v zázname jedného testera (RTX 2080: časť matíc modelu Gemma 4; presnosť voči procesoru a rýchlosť sa nemerali) a cesty kódu pre ARM, macOS a Windows sa tu nespúšťali. Skôr než nejakému tvrdeniu uveríte, prečítajte si „Overené a neoverené“. `corbul capabilities` vypíše tie isté obmedzenia priamo z binárneho súboru.

## Čo to je

Lokálny inferenčný motor pre jazykové modely, napísaný od nuly v Ruste z verejných opisov formátov súborov a zverejnených odborných článkov.

| Crate | Čo to je |
|---|---|
| `crates/engine` (`companion-engine`) | Knižnica: formáty súborov, tokenizátor, kvantizácia, forward passy, vzorkovanie a ďalšie nástroje z INNOVATIONS.md. Závislosti za behu: len `serde_json` a `memmap2`. |
| `crates/engine-cli` (`corbul`) | Príkazový riadok a lokálny server kompatibilný s OpenAI / Ollama / Anthropic so vstavaným webovým rozhraním. Závisí od knižnice a `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Jadrá WGSL a ich emulácia na CPU. Spúšťač pre zariadenie (`wgpu`, `pollster`) je za cargo funkciou `wgpu`, ktorá je predvolene vypnutá. **Vydané zostavy `corbul` používajú `--features wgpu`: husté modely a Gemma 4 dávajú svoje veľké matice na kartu v rámci pamäťového rozpočtu (90 % karty, vždy ostáva voľných 1,5 GB) a zvyšok nechávajú na CPU; bez tejto funkcie `corbul doctor` iba vypíše správu o schopnostiach.** |

Je oddelený od desktopovej aplikácie Colibri Companion a nenahrádza ju; tá stále ovláda colibri od JustVugg. Použitie tohto motora ako alternatívneho back-endu aplikácie je plánované, nie hotové.

## Čo podporuje

**Súbory.** GGUF v2 a v3 (hlavička a tabuľka tenzorov sa čítajú bez dotyku váh); streamovací zapisovač GGUF pre výstupy väčšie než RAM; safetensors, jednodielne alebo rozdelené s indexom; `config.json`, `tokenizer.json` a šablóny chatu z Hugging Face; sťahovač modelov (modul `hub`, cez `curl`, s `wget` ako anonymnou zálohou; obnovenie sťahovania, kontroly SHA-256, sťahovanie pripnuté na commit, stropy veľkosti, odmietnutie presmerovaní na obyčajné http).

**Kvantizácia.** Dekódované: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typov). Kodéry existujú pre tie isté typy, s váhovaním podľa matice dôležitosti a receptami pre jednotlivé tenzory. Váhy zostávajú v pamäti kvantizované; súčin matice a vektora nikdy nerozbalí celú maticu. **Nepodporované:** ostatné i-kvanty (IQ1, IQ2, IQ3), ktorých vyhľadávacie mriežky tu nie sú reprodukované, a každý typ, ktorý nie je v zozname. IQ4_NL a IQ4_XS boli napísané z opisu formátu a overené ručne zostavenými blokmi; nebol prečítaný žiadny súbor vytvorený iným nástrojom.

**Architektúry.**

| Rodina | Stav v `corbul` |
|---|---|
| Husté dekodéry: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 a podobné (normalizácia RMS alebo vrstvová, GQA/MQA, RoPE s lineárnym, Llama-3, YaRN a LongRoPE škálovaním a čiastočnou rotáciou, QK-norm, biasy, soft-capping, posuvné okná, hradlovaný alebo obyčajný MLP) | Načítané a spustené (šablóna chatu, serve, všetky voľby) |
| Zmes expertov: Mixtral, Qwen-MoE, naskladaní experti GGUF, zdieľaní experti, smerovaní experti streamovaní z disku s cache LRU | Načítané a spustené |
| Stavový priestor: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Spúšťané cez `generate` a `chat` ako **pokračovanie obyčajného textu**: bez šablóny chatu, bez štruktúrovaného výstupu, bez `serve`. RWKV vo forme GGUF nie je podporované (len safetensors) |
| Hybridné: Jamba a Bamba (modul `hybrid`) | Rovnako ako riadok o stavovom priestore. Zamba a Zamba2 nie sú podporované |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Len knižnica.** Blok existuje a je testovaný na vnútornú konzistenciu, ale `corbul` takýto model nezostavuje (`corbul capabilities` hovorí, že nie) |
| Vizuálny enkodér (ViT, CLIP, SigLIP; modul `vision`, dekodéry v `imageio`) a rečový front-end plus spúšťač s rozložením Whisper (modul `audio`) | **Len knižnica.** `corbul` prijíma iba text |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modely enkodér–dekodér (T5…), RoBERTa/XLM-R a iné enkodéry mimo BERT | Nepodporované; `corbul` to povie namiesto toho, aby hádal |
| Enkodéry rodiny BERT (BERT, MiniLM, bge, e5, krížové enkodéry ms-marco; moduly `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Len priečinky Hugging Face. Overené voči obyčajnej referencii v f64 a tokenizátor WordPiece voči referencii BERT z llama.cpp (46 z 46 prípadov); nebol spustený žiadny skutočný checkpoint |
| Koncové body pre embeddingy (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Fungujú: združené (pooled) posledné skryté stavy (mean, last alebo first), predvolene jednotkovej dĺžky |
| Koncové body pre reranking | Odpovedajú 501 (neimplementované) |

**Tokenizátor.** Modely BPE na úrovni bajtov a v štýle SentencePiece, pravidlá pre-tokenizátora pre 12 rodín, pridané tokeny, záloha po bajtoch, šablóny z `tokenizer_config.json` a z metadát GGUF. WordPiece (rodina BERT) má vlastný tokenizátor v module `wordpiece`: `tokenizer.json` z Hugging Face a slovníky GGUF `bert`, 46 z 46 prípadov zhodných s referenciou BERT z llama.cpp.

**Vzorkovanie.** Teplota, top-k, top-p, min-p, typical-p, penalizácie opakovania / prítomnosti / frekvencie, Mirostat 1 a 2, DRY, XTC, špecifikácia JSON samplera, náhoda so seedom; obmedzené dekódovanie podľa JSON, JSON Schema, regulárneho výrazu alebo gramatiky GBNF (s pracovnými rozpočtami, aby nepriateľská gramatika nemohla zaseknúť proces); logit bias a zastavovacie reťazce cez server. Špekulatívne dekódovanie: draftový model, vyhľadávanie v prompte, samošpekulácia (pozri INNOVATIONS.md).

**Server.** `corbul serve` ponúka `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` a `/v1/messages/count_tokens` (v štýle Anthropic), koncové body Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, správu modelov `/models`, `/models/load`, `/models/unload`, ďalej `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` a webové rozhranie na `/` a `/ui` (osem jazykov). Volanie nástrojov je podporované cez šablóny chatu. Cesty pre embeddingy (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vracajú jeden vektor na každý vstup z posledných skrytých stavov poslednej vrstvy po normalizácii; telo požiadavky prijíma `input` (reťazec, ID tokenov alebo zoznam jedného či druhého; najviac 64 vstupov a 65 536 tokenov), `pooling` (`mean` predvolene, `last`, `first`), `normalize` (predvolene true), `dimensions`, `truncate` a `encoding_format` (`float` alebo `base64`). Sú určené pre dekodérové modely, ktorých vektory sú použiteľné, ale nie sú trénované na vyhľadávanie. S `--encoder FOLDER` (priečinok rodiny BERT) tie isté cesty odpovedajú z tohto enkodéra, keď je `model` názov jeho priečinka alebo keď nie je načítaný žiadny dekodér, pričom používajú pooling, s ktorým bol trénovaný (`pooling` môže byť `cls` alebo `mean`); `/v1/rerank` a `/rerank` potom hodnotia `documents` voči `query` pomocou krížového enkodéra (`top_n`, `return_documents`). Bez `--encoder` odpovedajú rerank cesty 501; enkodér bez klasifikačnej hlavy odpovie 400. Streamované odpovede neobsahujú blok s citáciami.

**Hardvér.** Jadrá CPU sa vyberajú za behu: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon a neon+dotprod (aarch64); `ENGINE_SIMD` vynúti jedno z nich. Trvalý pool vlákien, detekcia hardvéru a NUMA a plánovač (`corbul plan`, `corbul doctor`) rozhodujú, čo zostane v RAM. Jadrá GPU sa na GPU nikdy nespustili (pozri nižšie).

## Presnosť

- **Husté váhy f32:** dávkové a jednotokenové cesty, mesh, streamovanie vrstiev a cache dávajú bitovo identické logity.
- **Kvantizované váhy:** bitová zhoda medzi dávkovým a jednotokenovým vyhodnotením platí, len keď je zapnuté `exact_batch`. Overovanie, overovacie kolá samošpekulácie a dávkový vykonávateľ ho zapínajú. Bežný prefill používa rýchlejšiu cestu dekvantizácia-potom-dlaždice a od jednotokenového vyhodnotenia sa líši len zaokrúhľovacím šumom.
- **Reprodukovateľný režim** (`--reproducible` alebo `ENGINE_REPRODUCIBLE=1`): rovnaké výsledky naprieč variantmi jadier x86 a počtami vlákien, ktoré sme mohli otestovať. ARM sa netestoval. Stojí to rýchlosť.
- Mirostat 1 používa vo svojom odhade počet zostávajúcich kandidátov, nie veľkosť slovníka (zdokumentovaná odchýlka).

## Overené a neoverené

| Oblasť | Stav |
|---|---|
| Jednotkové, integračné, adversariálne a fuzz testy na syntetických checkpointoch (Linux x86-64). Počty sa menia s každým commitom; aktuálne číslo zistíte cez `cargo test --workspace` | Prešli pri poslednom úplnom behu. Nepriateľské a skrátené súbory vracajú chyby. |
| Tokenizátor voči referenčným súborom llama.cpp, 12 rodín | 46 z 46 prípadov zhodných (referenčné súbory stiahnuté z GitHubu; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Len tokenizátor, nie celé modely. |
| Skutočný model z Hugging Face cez `corbul` (ľubovoľná rodina) | **Autori nespustili.** Zostavovacie sandboxové prostredie sa nedostalo na huggingface.co. Manuálna úloha CI spúšťa cez CLI drobný GGUF llama (`stories260K`); zatiaľ sa nespustila |
| Permutácia riadkov Q/K v štýle llama.cpp, varianty metadát GGUF | Implementované z verejných opisov; neoverené na skutočných súboroch |
| Kvantizéry a dekvantizéry | Ručne vypočítané bloky a cykly tam a späť; neporovnávané so súbormi zapísanými inými nástrojmi |
| Vykonávanie na GPU | **Spustené čiastočne.** Jadrá overuje `naga` a emulácia v Ruste; `corbul` začína autotestom na karte a pre matice bez jadra sa vracia na CPU. Záznam jedného testera (RTX 2080) ukazuje 181 z 329 matíc na karte; rýchlosť, presnosť voči CPU a iní výrobcovia nie sú overení |
| ARM / NEON, macOS, Windows | **Tu nespustené.** Sondy sú testované na zaznamenanom ukážkovom texte. Pracovný postup CI má pre ne maticu, ale nikdy sa nespustil |
| Mamba, RWKV, Jamba/Bamba, MLA, obraz, zvuk | Len testy vnútornej konzistencie; nepoužil sa žiadny skutočný checkpoint |
| Mesh | Len loopback; overený, nie šifrovaný; bez merania rýchlosti |
| Rýchlosť | **Žiadne spoľahlivé čísla.** Zostavovací stroj mal dve zdieľané jadrá. Rýchlosti autopilota sú odhady |
| Licencie závislostí | Skontrolované pomocou `cargo-deny` pri commite b496ba5; neskoršie zmeny sa znovu nekontrolovali |
| Preklady dokumentov | Strojovo asistované; zatiaľ bez kontroly rodeným hovorcom |

## Premenné prostredia

| Premenná | Účinok |
|---|---|
| `COLIBRI_THREADS` | Veľkosť globálneho poolu vlákien (predvolene: použiteľné jadrá). Číta ju ako prvá knižnica |
| `ENGINE_SIMD` | Vynúti variant jadra podľa názvu (benchmarky, hlásenia chýb) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` alebo `on`: reprodukovateľný režim od začiatku |
| `ENGINE_BACKEND` | `cpu`, `gpu` alebo `auto` (nenastavené = auto). Číta ho aj `corbul`: `ENGINE_BACKEND=cpu` drží všetko na CPU (užitočné na porovnanie rýchlostí alebo na vylúčenie grafickej karty) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Výber adaptéra pre crate GPU: index, grafické API, povolenie softvérového adaptéra. Číta ho správa o schopnostiach v `corbul doctor`; samotný motor vyberá adaptér podľa predvolených pravidiel |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Prístupový token pre chránené (gated) repozitáre (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrkadlo hostiteľa Hugging Face |
| `CORBUL_TOKEN` | Zdieľaný bearer token pre `corbul serve` (to isté ako `--token`) |
| `CORBUL_MESH_KEY` | Kľúč mesh pre `worker` a `--workers`/`--discover` (to isté ako `--key`) |
| `CORBUL_CONFIG_DIR` | Kde sa ukladajú Modelfiles vytvorené cez `POST /api/create` (to isté ako `--config-dir`; predvolene `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Priečinok s kontrolnými bodmi otázok uloženými na disku (rovnako ako `--state-dir`; aplikácia ho nastaví na priečinok `state` vo svojich dátach; limit veľkosti `--state-max`, predvolene 2 GB). Svoj stav ukladá len Gemma 4 |
| `CORBUL_PREFILL_DEVICE` | `gpu` alebo `cpu`: kto číta dlhý prompt (predvolene: prvé časti sa zmerajú na oboch a zostane rýchlejšia strana; protokol povie, ktorá) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Vo Windows ich číta hardvérová sonda; nenastavujete ich |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Ovládanie testovacej sady: priečinok so slovníkmi, obmedzenie na rodiny, zlyhanie preskočeného testu, zlyhanie pri chýbajúcom `curl`/`wget`, opätovné vygenerovanie zlatých hashov, veľkosť adversariálneho behu |

## Vyhlásenie clean-room

Pri písaní tohto motora sa neprečítal ani neskopíroval žiadny kód z colibri, llama.cpp ani z iného inferenčného motora. Formáty a algoritmy pochádzajú z verejných špecifikácií, odborných článkov a rozložení súborov. Model, ktorý napísal kód, bol trénovaný na verejnom texte, ktorý môže také projekty obsahovať; proces a jeho hranice nájdete v [CLEANROOM.md](CLEANROOM.sk.md).

## Ako sa porovnáva s inými lokálnymi motormi

Nespravili sme žiadny priamy benchmark, preto tu nie sú žiadne tvrdenia o rýchlosti ani kvalite.

- Etablované motory (llama.cpp, Ollama, mistral.rs, vLLM) boli spustené na tisíckach skutočných checkpointov, majú fungujúce back-endy GPU, pokrývajú viac architektúr a formátov kvantizácie vrátane i-kvantov a zvládajú vizuálne modely. Tento motor zatiaľ nič z toho nedokladá. Ak potrebujete niečo, čo dnes funguje na konkrétnom veľkom modeli, použite niektorý z nich.
- V čom sa tento motor snaží byť iný: vstavané nástroje integrity (citácie zamknuté na citát, reprodukovateľný režim s potvrdenkami, analytika neistoty, plánovač, ktorý povie „toto nepobeží“ namiesto pádu), jazykové nástroje s prioritou rumunčiny, modely väčšie než vaša RAM alebo váš stroj, malá kódová základňa v Ruste s dvoma závislosťami knižnice a len liberálne licencie.
- Od alpha.26 číta motor dlhú otázku po kusoch najviac 256 tokenov, ťažké súčiny môže zveriť grafickej karte (meria obe strany a ponechá rýchlejšiu; karta, ktorá odpovedá chybne, sa vypne) a na disku uchováva kontrolné body dlhých otázok, aby sa opakovaná otázka nečítala znova. Nič z toho nebolo zmerané oproti llama.cpp, Ollama ani LM Studiu. Ich čítanie na grafickej karte (CUDA, Vulkan, ROCm) je vyspelé a na rovnakom počítači treba predpokladať, že je rýchlejšie. Príkazom `corbul bench model.gguf` zmeriate svoj počítač.

## Mapa knižnice

Formáty a načítanie: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modely: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Beh: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Výrazné funkcie: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Výpočet v čase testovania, ladenie, vyhľadávanie: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodálne: `vision`, `audio`. Ktoré z nich `corbul` sprístupňuje, uvádza INNOVATIONS.md; API knižnice sa ešte môžu zmeniť.
