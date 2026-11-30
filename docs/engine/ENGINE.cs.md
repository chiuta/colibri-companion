# Clean-room engine (`companion-engine` a `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · **Čeština** · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Další dokumenty: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Stav: alpha.** Vše níže bylo testováno na malých syntetických checkpointech, na referenčních souborech tokenizéru a na zaznamenaném vzorovém textu. **Autoři tímto enginem nespustili žádný skutečný model stažený z Hugging Face**, nic z toho neprovedla žádná GPU a cesty kódu pro ARM, macOS a Windows tu nebyly spuštěny. Než nějakému tvrzení uvěříte, přečtěte si „Verified and unverified“. `corbul capabilities` vypíše stejná omezení přímo z binárního souboru.

## Co to je

Místní inferenční engine pro jazykové modely, napsaný od nuly v Rustu z veřejných popisů formátů souborů a publikovaných článků.

| Crate | Co to je |
|---|---|
| `crates/engine` (`companion-engine`) | Knihovna: formáty souborů, tokenizér, kvantizace, dopředné průchody, vzorkování a další nástroje z INNOVATIONS.md. Závislosti za běhu: jen `serde_json` a `memmap2`. |
| `crates/engine-cli` (`corbul`) | Příkazová řádka a místní server kompatibilní s OpenAI / Ollama / Anthropic s vestavěným webovým rozhraním. Závisí na knihovně a `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Jádra WGSL a jejich emulace na CPU. Zařízení (`wgpu`, `pollster`) je za cargo funkcí `wgpu`, která je ve výchozím stavu vypnutá. **`corbul` na ní neběží; při sestavení s `--features gpu` `corbul doctor` jen vypíše zprávu o jejích schopnostech.** |

Je oddělený od desktopové aplikace Colibri Companion a nenahrazuje ji; ta stále ovládá colibri od JustVugga. Použití tohoto enginu jako alternativního backendu aplikace je plánováno, ne hotovo.

## Co podporuje

**Soubory.** GGUF v2 a v3 (hlavička a tabulka tenzorů se čtou, aniž by se sáhlo na váhy); streamující zapisovač GGUF pro výstupy větší než RAM; safetensors, jednotlivé nebo rozdělené s indexem; Hugging Face `config.json`, `tokenizer.json` a šablony chatu; stahovač modelů (modul `hub`, přes `curl`, se záložním anonymním `wget`; navázání, kontroly SHA-256, stahování připnuté na commit, stropy velikosti, odmítnutí přesměrování na prosté http).

**Kvantizace.** Dekódováno: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typů). Enkodéry existují pro stejné typy, s vážením maticí důležitosti a recepty po tenzorech. Váhy zůstávají v paměti kvantizované; součin matice a vektoru nikdy nerozbalí celou matici. **Nepodporováno:** ostatní i-quanty (IQ1, IQ2, IQ3), jejichž vyhledávací mřížky zde nejsou reprodukovány, a jakýkoli typ, který není v seznamu. IQ4_NL a IQ4_XS byly napsány podle popisu formátu a ověřeny ručně sestavenými bloky; žádný soubor vytvořený jiným nástrojem nebyl přečten.

**Architektury.**

| Rodina | Stav v `corbul` |
|---|---|
| Husté dekodéry: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 a podobné (RMS nebo layer norm, GQA/MQA, RoPE s lineárním, Llama-3, YaRN a LongRoPE škálováním a částečnou rotací, QK-norm, biasy, soft-capping, posuvná okna, hradlované nebo prosté MLP) | Načteno a spuštěno (šablona chatu, serve, všechny volby) |
| Mixture of experts: Mixtral, Qwen-MoE, naskládaní experti GGUF, sdílení experti, směrovaní experti streamovaní z disku s cache LRU | Načteno a spuštěno |
| Stavové: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Spouští `generate` a `chat` jako **prosté pokračování textu**: bez šablony chatu, bez strukturovaného výstupu, bez `serve`. RWKV ve formě GGUF není podporováno (jen safetensors) |
| Hybridní: Jamba a Bamba (modul `hybrid`) | Stejně jako řádek stavových modelů. Zamba a Zamba2 nejsou podporovány |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Jen knihovna.** Blok existuje a je testován na vnitřní konzistenci, ale `corbul` takový model nesestaví (`corbul capabilities` říká ne) |
| Zrakový enkodér (ViT, CLIP, SigLIP; modul `vision`, dekodéry v `imageio`) a řečový front-end plus runner s rozvržením Whisper (modul `audio`) | **Jen knihovna.** `corbul` přijímá jen text |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modely enkodér-dekodér (T5…), RoBERTa/XLM-R a další enkodéry mimo BERT | Nepodporováno; `corbul` to řekne místo hádání |
| Enkodéry rodiny BERT (BERT, MiniLM, bge, e5, křížové enkodéry ms-marco; moduly `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Jen složky Hugging Face. Ověřeno proti prosté referenci f64 a tokenizér WordPiece proti referenci BERT z llama.cpp (46 z 46 případů); žádný skutečný checkpoint nebyl spuštěn |
| Koncové body embeddingů (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Fungují: sdružené finální skryté stavy (průměr, poslední nebo první), ve výchozím stavu jednotkové délky |
| Koncové body rerankingu | Odpovídají 501 (neimplementováno) |

**Tokenizér.** Modely BPE na úrovni bajtů a ve stylu SentencePiece, pravidla předtokenizace pro 12 rodin, přidané tokeny, záloha po bajtech, šablony z `tokenizer_config.json` a metadat GGUF. WordPiece (rodina BERT) má vlastní tokenizér v modulu `wordpiece`: `tokenizer.json` z Hugging Face a slovní zásoby GGUF `bert`, 46 z 46 případů shodných s referencí BERT z llama.cpp.

**Vzorkování.** Teplota, top-k, top-p, min-p, typical-p, penalizace opakování / přítomnosti / frekvence, Mirostat 1 a 2, DRY, XTC, specifikace samplerů v JSON, náhoda se seedem; omezené dekódování pomocí JSON, schématu JSON, regulárního výrazu nebo gramatiky GBNF (s rozpočty práce, aby nepřátelská gramatika nemohla proces zablokovat); logit bias a stop řetězce přes server. Spekulativní dekódování: návrhový model, vyhledávání v promptu, vlastní spekulace (viz INNOVATIONS.md).

**Server.** `corbul serve` nabízí `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` a `/v1/messages/count_tokens` (ve stylu Anthropic), koncové body Ollamy `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, správu modelů `/models`, `/models/load`, `/models/unload`, dále `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` a webové rozhraní na `/` a `/ui` (osm jazyků). Volání nástrojů je podporováno přes šablony chatu. Routy pro embeddingy (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vracejí jeden vektor na vstup z finálně normalizovaných skrytých stavů poslední vrstvy; tělo přijímá `input` (řetězec, id tokenů nebo seznam jednoho z nich; nejvýše 64 vstupů a 65 536 tokenů), `pooling` (`mean` výchozí, `last`, `first`), `normalize` (výchozí true), `dimensions`, `truncate` a `encoding_format` (`float` nebo `base64`). Jsou určeny pro modely dekodéry, jejichž vektory jsou použitelné, ale nejsou trénované pro vyhledávání. S `--encoder FOLDER` (složka rodiny BERT) stejné routy odpovídají z tohoto enkodéru, když je `model` název jeho složky nebo není načten žádný dekodér, s použitím poolingu, na který byl natrénován (`pooling` může být `cls` nebo `mean`); `/v1/rerank` a `/rerank` pak ohodnotí `documents` proti `query` křížovým enkodérem (`top_n`, `return_documents`). Bez `--encoder` routy rerank odpovídají 501; enkodér bez klasifikační hlavy odpovídá 400. Streamované odpovědi nenesou blok citací.

**Hardware.** Jádra CPU se vybírají za běhu: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon a neon+dotprod (aarch64); `ENGINE_SIMD` vynutí jedno. Trvalý fond vláken, detekce hardwaru a NUMA a plánovač (`corbul plan`, `corbul doctor`) rozhodují, co zůstane v RAM. Jádra GPU nikdy na GPU neběžela (viz níže).

## Přesnost

- **Husté váhy f32:** dávkové a jednotokenové cesty, mesh, streamování vrstev a cache dávají bitově shodné logity.
- **Kvantizované váhy:** bitová shoda mezi dávkovým a jednotokenovým vyhodnocením platí jen při zapnutém `exact_batch`. Ověřování, ověřovací kola vlastní spekulace a dávkový exekutor ho zapínají. Běžný prefill používá rychlejší cestu dekvantizace a dlaždicování a od jednotokenového vyhodnocení se liší jen zaokrouhlovacím šumem.
- **Reprodukovatelný režim** (`--reproducible` nebo `ENGINE_REPRODUCIBLE=1`): shodné výsledky napříč variantami jader x86 a počty vláken, které jsme mohli testovat. ARM nebylo testováno. Stojí rychlost.
- Mirostat 1 používá ve svém odhadu počet zbývajících kandidátů, ne velikost slovní zásoby (zdokumentovaná odchylka).

## Ověřeno a neověřeno

| Oblast | Stav |
|---|---|
| Jednotkové, integrační, útočné a fuzz testy na syntetických checkpointech (Linux x86-64). Počty se mění s každým commitem; aktuální číslo získáte spuštěním `cargo test --workspace` | Při posledním úplném běhu procházejí. Nepřátelské a useknuté soubory vracejí chyby. |
| Tokenizér proti referenčním souborům llama.cpp, 12 rodin | 46 z 46 případů shodných (referenční soubory staženy z GitHubu; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Jen tokenizér, ne celé modely. |
| Skutečný model Hugging Face přes `corbul` (jakákoli rodina) | **Autoři nespustili.** Sestavovací sandbox se nemohl dostat na huggingface.co. Ruční úloha CI spouští drobný GGUF llama (`stories260K`) přes CLI; zatím neběžela |
| Permutace řádků Q/K ve stylu llama.cpp, varianty metadat GGUF | Implementováno z veřejných popisů; neověřeno na skutečných souborech |
| Kvantizéry a dekvantizéry | Ručně spočítané bloky a zpáteční konverze; nesrovnáno se soubory zapsanými jinými nástroji |
| Provádění na GPU | **Nespuštěno.** Jádra jsou validována pomocí `naga` a emulací v Rustu; `corbul` je nepoužívá |
| ARM / NEON, macOS, Windows | **Zde nespuštěno.** Sondy se testují na zaznamenaném vzorovém textu. Workflow CI má pro ně matici, ale nikdy neběželo |
| Mamba, RWKV, Jamba/Bamba, MLA, vidění, zvuk | Jen testy vnitřní konzistence; nebyl použit žádný skutečný checkpoint |
| Mesh | Jen loopback; ověřený, nešifrovaný; bez měření rychlosti |
| Rychlost | **Žádná spolehlivá čísla.** Sestavovací stroj měl dvě sdílená jádra. Rychlosti autopilota jsou odhady |
| Licence závislostí | Zkontrolováno pomocí `cargo-deny` u commitu b496ba5; pozdější změny nebyly znovu zkontrolovány |
| Překlady dokumentů | Strojově podporované; zatím bez revize rodilým mluvčím |

## Proměnné prostředí

| Proměnná | Účinek |
|---|---|
| `COLIBRI_THREADS` | Velikost globálního fondu vláken (výchozí: použitelná jádra). Čte ji jako první knihovna |
| `ENGINE_SIMD` | Vynutí variantu jádra jménem (benchmarky, hlášení chyb) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` nebo `on`: reprodukovatelný režim od začátku |
| `ENGINE_BACKEND` | `cpu`, `gpu` nebo `auto` (nenastaveno = auto). `corbul` běží na CPU tak či onak |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Výběr adaptéru pro crate GPU: index, grafické API, povolení softwarového adaptéru. `corbul` je nepoužívá |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Přístupový token pro uzamčené repozitáře (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrcadlo hostitele Hugging Face |
| `CORBUL_TOKEN` | Sdílený bearer token `corbul serve` (totéž co `--token`) |
| `CORBUL_MESH_KEY` | Klíč meshe pro `worker` a `--workers`/`--discover` (totéž co `--key`) |
| `CORBUL_CONFIG_DIR` | Kde se uchovávají Modelfiles vytvořené přes `POST /api/create` (totéž co `--config-dir`; výchozí `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Čte je ve Windows sonda hardwaru; nenastavujete je |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Ovládání testovací sady: složka slovní zásoby, omezení rodin, selhání přeskočeného testu, selhání při chybějícím `curl`/`wget`, regenerace zlatých hashů, velikost útočného běhu |

## Prohlášení clean-room

Při psaní tohoto enginu nebyl přečten ani zkopírován žádný kód z colibri, llama.cpp ani jiného inferenčního enginu. Formáty a algoritmy pocházejí z veřejných specifikací, článků a rozvržení souborů. Model, který kód napsal, byl trénován na veřejném textu, který může takové projekty zahrnovat; proces a jeho omezení viz [CLEANROOM.md](CLEANROOM.md).

## Srovnání s jinými místními enginy

Neprovedli jsme žádný přímý benchmark, takže zde nejsou žádná tvrzení o rychlosti ani kvalitě.

- Zavedené enginy (llama.cpp, Ollama, mistral.rs, vLLM) běžely na tisících skutečných checkpointů, mají funkční backendy GPU, pokrývají více architektur a formátů kvantizace včetně i-quantů a zvládají modely pro obraz. Tento engine zatím nic z těchto důkazů nemá. Pokud potřebujete něco, co dnes funguje na konkrétním velkém modelu, použijte některý z nich.
- V čem se tento engine snaží být jiný: vestavěné nástroje integrity (citace zamčené na doslovné znění, reprodukovatelný režim s potvrzeními, analytika nejistoty, plánovač, který řekne „tohle poběží“ místo pádu), jazykové nástroje s přednostní podporou rumunštiny, modely větší než vaše RAM nebo váš stroj, malá kódová základna v Rustu se dvěma knihovními závislostmi a jen liberální licence.

## Mapa knihovny

Formáty a načítání: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modely: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Běh: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Charakteristické funkce: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Výpočet v době testu, ladění, vyhledávání: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodální: `vision`, `audio`. Které z nich `corbul` zpřístupňuje, uvádí INNOVATIONS.md; API knihovny se ještě mohou měnit.
