# Engine clean-room (`companion-engine` a `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · **Slovenčina** · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Ďalšie dokumenty: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Stav: alpha.** Všetko nižšie bolo testované na malých syntetických checkpointoch, na referenčných súboroch tokenizéra a na zaznamenanom ukážkovom texte. **Autori cez tento engine nespustili žiadny skutočný model stiahnutý z Hugging Face**, nič z toho nevykonalo žiadne GPU a cesty kódu pre ARM, macOS a Windows sa tu nespúšťali. Pred dôverou akémukoľvek tvrdeniu si prečítajte „Verified and unverified“. `corbul capabilities` vypíše rovnaké obmedzenia priamo zo samotného binárneho súboru.

## Čo to je

Lokálny inferenčný engine pre jazykové modely, napísaný od základov v Ruste z verejných popisov formátov súborov a zverejnených prác.

| Crate | Čo to je |
|---|---|
| `crates/engine` (`companion-engine`) | Knižnica: formáty súborov, tokenizér, kvantizácia, forward passy, vzorkovanie a ďalšie nástroje z INNOVATIONS.md. Závislosti za behu: iba `serde_json` a `memmap2`. |
| `crates/engine-cli` (`corbul`) | Príkazový riadok a lokálny server kompatibilný s OpenAI / Ollama / Anthropic s vstavaným webovým rozhraním. Závisí od knižnice a `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Jadrá WGSL a ich emulácia na CPU. Runner pre zariadenie (`wgpu`, `pollster`) je za cargo funkciou `wgpu`, ktorá je predvolene vypnutá. **`corbul` na ňom nebeží; zostavený s `--features gpu` `corbul doctor` iba vypíše správu o schopnostiach.** |

Je oddelený od desktopovej aplikácie Colibri Companion a nenahrádza ju; tá stále riadi colibri od JustVugg. Použitie tohto enginu ako alternatívneho back endu aplikácie je naplánované, nie hotové.

## Čo podporuje

**Súbory.** GGUF v2 a v3 (hlavička a tabuľka tenzorov sa čítajú bez dotyku váh); streamovací zapisovač GGUF pre výstupy väčšie než RAM; safetensors, jednoduchý alebo rozdelený s indexom; Hugging Face `config.json`, `tokenizer.json` a šablóny chatu; sťahovač modelov (modul `hub`, cez `curl`, s `wget` ako anonymnou zálohou; obnovenie, kontroly SHA-256, sťahovania pripnuté na commit, stropy veľkosti, odmietnutie presmerovaní na obyčajné http).

**Kvantizácia.** Dekódované: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typov). Enkodéry existujú pre rovnaké typy, s váhovaním maticou dôležitosti a receptami po tenzoroch. Váhy zostávajú v pamäti kvantizované; súčin matica–vektor nikdy nerozbalí celú maticu. **Nepodporované:** ostatné i-kvanty (IQ1, IQ2, IQ3), ktorých vyhľadávacie mriežky sa tu nereprodukujú, a každý typ, ktorý nie je v zozname. IQ4_NL a IQ4_XS boli napísané z popisu formátu a skontrolované ručne vytvorenými blokmi; nečítal sa žiadny súbor vytvorený iným nástrojom.

**Architektúry.**

| Rodina | Stav v `corbul` |
|---|---|
| Husté dekodéry: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 a podobné (RMS alebo layer norm, GQA/MQA, RoPE s lineárnym, Llama-3, YaRN a LongRoPE škálovaním a čiastočnou rotáciou, QK-norm, biasy, soft-capping, posuvné okná, hradlový alebo obyčajný MLP) | Načítané a spúšťané (šablóna chatu, serve, všetky voľby) |
| Mixture of experts: Mixtral, Qwen-MoE, naskladaní experti GGUF, zdieľaní experti, smerovaní experti streamovaní z disku s cache LRU | Načítané a spúšťané |
| Stavový priestor: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Spúšťané cez `generate` a `chat` ako **pokračovanie obyčajného textu**: bez šablóny chatu, bez štruktúrovaného výstupu, bez `serve`. RWKV vo forme GGUF nie je podporované (iba safetensors) |
| Hybridné: Jamba a Bamba (modul `hybrid`) | Rovnako ako riadok stavového priestoru. Zamba a Zamba2 nie sú podporované |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Iba knižnica.** Blok existuje a je testovaný na vnútornú konzistenciu, ale `corbul` takýto model nezostavuje (`corbul capabilities` hovorí nie) |
| Enkodér videnia (ViT, CLIP, SigLIP; modul `vision`, dekodéry v `imageio`) a reč front-end plus runner s rozložením Whisper (modul `audio`) | **Iba knižnica.** `corbul` prijíma iba text |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modely enkodér-dekodér (T5…), RoBERTa/XLM-R a ďalšie enkodéry, ktoré nie sú BERT | Nepodporované; `corbul` to povie namiesto hádania |
| Enkodéry rodiny BERT (BERT, MiniLM, bge, e5, krížové enkodéry ms-marco; moduly `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Iba priečinky Hugging Face. Skontrolované proti obyčajnej referencii f64 a tokenizér WordPiece proti referencii BERT z llama.cpp (46 zo 46 prípadov); nespustil sa žiadny skutočný checkpoint |
| Koncové body embeddingov (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Fungujú: združené záverečné skryté stavy (priemer, posledný alebo prvý), predvolene jednotkovej dĺžky |
| Koncové body rerankingu | Odpovedajú 501 (neimplementované) |

**Tokenizér.** Modely byte-level BPE a v štýle SentencePiece, pravidlá pre-tokenizéra pre 12 rodín, pridané tokeny, bajtový fallback, šablóny z `tokenizer_config.json` a metadát GGUF. WordPiece (rodina BERT) má vlastný tokenizér v module `wordpiece`: Hugging Face `tokenizer.json` a slovníky GGUF `bert`, 46 zo 46 prípadov rovnakých ako referencia BERT z llama.cpp.

**Vzorkovanie.** Temperature, top-k, top-p, min-p, typical-p, penalizácie opakovania / prítomnosti / frekvencie, Mirostat 1 a 2, DRY, XTC, špecifikácia samplera v JSON, náhoda so seedom; obmedzené dekódovanie podľa JSON, schémy JSON, regulárneho výrazu alebo gramatiky GBNF (s rozpočtami práce, aby nepriateľská gramatika nemohla zavesiť proces); logit bias a stop reťazce cez server. Špekulatívne dekódovanie: draft model, prompt lookup, sebašpekulácia (pozri INNOVATIONS.md).

**Server.** `corbul serve` ponúka `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` a `/v1/messages/count_tokens` (štýl Anthropic), koncové body Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, správu modelov `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` a webové rozhranie na `/` a `/ui` (osem jazykov). Volanie nástrojov je podporované cez šablóny chatu. Trasy embeddingov (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vracajú jeden vektor na vstup zo skrytých stavov poslednej vrstvy po záverečnej norme; telo prijíma `input` (reťazec, id tokenov alebo zoznam ktoréhokoľvek z nich; najviac 64 vstupov a 65 536 tokenov), `pooling` (`mean` predvolené, `last`, `first`), `normalize` (predvolene true), `dimensions`, `truncate` a `encoding_format` (`float` alebo `base64`). Sú určené pre dekódovacie modely, ktorých vektory sú použiteľné, ale nie sú trénované na získavanie. S `--encoder FOLDER` (priečinok rodiny BERT) odpovedajú tie isté trasy z tohto enkodéra, keď `model` je názov jeho priečinka alebo nie je načítaný žiadny dekodér, s použitím poolingu, na ktorý bol trénovaný (`pooling` môže byť `cls` alebo `mean`); `/v1/rerank` a `/rerank` potom hodnotia `documents` voči `query` krížovým enkodérom (`top_n`, `return_documents`). Bez `--encoder` trasy rerank odpovedajú 501; enkodér bez klasifikačnej hlavy odpovedá 400. Streamované odpovede nenesú blok citácií.

**Hardvér.** Jadrá CPU sa vyberajú za behu: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon a neon+dotprod (aarch64); `ENGINE_SIMD` vynúti jedno. Trvalý pool vlákien, detekcia hardvéru a NUMA a plánovač (`corbul plan`, `corbul doctor`) rozhodujú, čo zostane v RAM. Jadrá GPU nikdy nebežali na GPU (pozri nižšie).

## Presnosť

- **Husté váhy f32:** dávkové a jednotokenové cesty, mesh, streamovanie vrstiev a cache dávajú bitovo zhodné logity.
- **Kvantizované váhy:** bitová zhoda medzi dávkovým a jednotokenovým vyhodnotením platí iba vtedy, keď je zapnuté `exact_batch`. Overovanie, kolá overovania sebašpekulácie a dávkový vykonávač ho zapínajú. Obyčajný prefill používa rýchlejšiu cestu dekvantizácia-potom-dlaždice a od jednotokenového vyhodnotenia sa líši iba šumom zaokrúhľovania.
- **Reprodukovateľný režim** (`--reproducible` alebo `ENGINE_REPRODUCIBLE=1`): identické výsledky naprieč variantmi jadier x86 a počtami vlákien, ktoré sme mohli testovať. ARM sa netestovalo. Stojí rýchlosť.
- Mirostat 1 používa vo svojom odhade počet zostávajúcich kandidátov, nie veľkosť slovníka (zdokumentovaná odchýlka).

## Overené a neoverené

| Oblasť | Stav |
|---|---|
| Jednotkové, integračné, adverzné a fuzz testy na syntetických checkpointoch (Linux x86-64). Počty sa menia s každým commitom; aktuálne číslo získate spustením `cargo test --workspace` | Prechádzajú pri poslednom úplnom behu. Nepriateľské a skrátené súbory vracajú chyby. |
| Tokenizér voči referenčným súborom llama.cpp, 12 rodín | 46 zo 46 prípadov rovnakých (referenčné súbory stiahnuté z GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Iba tokenizér, nie celé modely. |
| Skutočný model Hugging Face cez `corbul` (akákoľvek rodina) | **Autori nespustili.** Zostavovací sandbox sa nedostal na huggingface.co. Manuálna úloha CI spúšťa malý llama GGUF (`stories260K`) cez CLI; zatiaľ nebežala |
| Permutácia riadkov Q/K v štýle llama.cpp, varianty metadát GGUF | Implementované z verejných popisov; neskontrolované na skutočných súboroch |
| Kvantizéry a dekvantizéry | Ručne vypočítané bloky a spiatočné cesty; neporovnané so súbormi zapísanými inými nástrojmi |
| Vykonávanie na GPU | **Nespustené.** Jadrá sú overené iba pomocou `naga` a emulácie v Ruste; `corbul` ich nepoužíva |
| ARM / NEON, macOS, Windows | **Tu nespustené.** Sondy sú testované na zaznamenanom ukážkovom texte. Workflow CI má pre ne maticu, ale nikdy nebežalo |
| Mamba, RWKV, Jamba/Bamba, MLA, videnie, zvuk | Iba testy vnútornej konzistencie; nepoužil sa žiadny skutočný checkpoint |
| Mesh | Iba loopback; autentifikovaný, nie šifrovaný; bez merania rýchlosti |
| Rýchlosť | **Žiadne spoľahlivé čísla.** Zostavovací stroj mal dve zdieľané jadrá. Rýchlosti autopilota sú odhady |
| Licencie závislostí | Skontrolované pomocou `cargo-deny` pri commite b496ba5; neskoršie zmeny sa znova nekontrolovali |
| Preklady dokumentov | Strojovo asistované; zatiaľ bez recenzie rodenými hovorcami |

## Premenné prostredia

| Premenná | Účinok |
|---|---|
| `COLIBRI_THREADS` | Veľkosť globálneho poolu vlákien (predvolene: použiteľné jadrá). Číta ju ako prvá knižnica |
| `ENGINE_SIMD` | Vynúti variant jadra podľa názvu (benchmarky, hlásenia chýb) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` alebo `on`: reprodukovateľný režim od začiatku |
| `ENGINE_BACKEND` | `cpu`, `gpu` alebo `auto` (nenastavené = auto). `corbul` beží v oboch prípadoch na CPU |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Výber adaptéra pre crate GPU: index, grafické API, povolenie softvérového adaptéra. `corbul` ich nepoužíva |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Prístupový token pre chránené repozitáre (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrkadlo hostiteľa Hugging Face |
| `CORBUL_TOKEN` | Zdieľaný bearer token pre `corbul serve` (rovnaké ako `--token`) |
| `CORBUL_MESH_KEY` | Kľúč mesh pre `worker` a `--workers`/`--discover` (rovnaké ako `--key`) |
| `CORBUL_CONFIG_DIR` | Kde sa uchovávajú Modelfile vytvorené cez `POST /api/create` (rovnaké ako `--config-dir`; predvolene `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Číta ich vo Windows sonda hardvéru; nenastavujete ich |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Ovládanie testovej sady: priečinok slovníkov, obmedzenie rodín, zlyhanie preskočeného testu, zlyhanie pri chýbajúcom `curl`/`wget`, regenerácia zlatých hašov, veľkosť adverzného behu |

## Vyhlásenie clean-room

Pri písaní tohto enginu sa nečítal ani nekopíroval žiadny kód z colibri, llama.cpp ani iného inferenčného enginu. Formáty a algoritmy pochádzajú z verejných špecifikácií, prác a rozložení súborov. Model, ktorý napísal kód, bol trénovaný na verejnom texte, ktorý môže také projekty zahŕňať; proces a jeho obmedzenia pozri v [CLEANROOM.md](CLEANROOM.md).

## Ako sa porovnáva s inými lokálnymi enginmi

Nespravili sme žiadny priamy benchmark, takže tu nie sú žiadne tvrdenia o rýchlosti ani kvalite.

- Zavedené enginy (llama.cpp, Ollama, mistral.rs, vLLM) boli spustené na tisíckach skutočných checkpointov, majú funkčné back endy GPU, pokrývajú viac architektúr a formátov kvantizácie vrátane i-kvantov a zvládajú modely videnia. Tento engine zatiaľ nič z toho nedokladá. Ak potrebujete niečo, čo funguje dnes na konkrétnom veľkom modeli, použite jeden z nich.
- V čom sa tento engine snaží robiť veci inak: vstavané nástroje integrity (citácie zamknuté na citát, reprodukovateľný režim s potvrdenkami, analytika neistoty, plánovač, ktorý povie „toto nepobeží“ namiesto pádu), jazykové nástroje s prioritou rumunčiny, modely väčšie než váš RAM alebo váš stroj, malá kódová základňa v Ruste s dvoma závislosťami knižnice a iba permisívne licencie.

## Mapa knižnice

Formáty a načítanie: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modely: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Beh: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Charakteristické funkcie: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Výpočet v čase testu, ladenie, získavanie: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodálne: `vision`, `audio`. Ktoré z nich `corbul` sprístupňuje, je uvedené v INNOVATIONS.md; API knižnice sa môžu ešte zmeniť.
