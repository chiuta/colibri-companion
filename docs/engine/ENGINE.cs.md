# Clean-room engine (`companion-engine` a `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Čeština**

Další dokumenty: [INNOVATIONS.md](INNOVATIONS.cs.md) · [QUICKSTART.md](QUICKSTART.cs.md) · [CLEANROOM.md](CLEANROOM.cs.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.cs.md)

**Stav: alpha.** Vše níže bylo vyzkoušeno na malých syntetických checkpointech, na referenčních souborech tokenizéru a na zaznamenaném ukázkovém textu. **Autoři nespustili tímto enginem žádný skutečný model stažený z Hugging Face**, grafická karta ho spustila jen v záznamu jednoho testera (RTX 2080: část matic modelu Gemma 4; přesnost vůči procesoru a rychlost se neměřily) a cesty kódu pro ARM, macOS a Windows se tu nespouštěly. Než některému tvrzení uvěříte, přečtěte si „Ověřeno a neověřeno“. `corbul capabilities` vypíše stejná omezení přímo z binárního souboru.

## Co to je

Lokální inferenční engine pro jazykové modely, napsaný od základů v Rustu podle veřejných popisů formátů souborů a publikovaných článků.

| Crate | Co to je |
|---|---|
| `crates/engine` (`companion-engine`) | Knihovna: formáty souborů, tokenizér, kvantizace, dopředné průchody, vzorkování a doplňkové nástroje z INNOVATIONS.md. Závislosti za běhu: jen `serde_json` a `memmap2`. |
| `crates/engine-cli` (`corbul`) | Příkazový řádek a lokální server kompatibilní s OpenAI / Ollama / Anthropic s vestavěným webovým rozhraním. Závisí na knihovně a na `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Jádra WGSL a jejich emulace na procesoru. Běhové prostředí pro zařízení (`wgpu`, `pollster`) je za funkcí cargo `wgpu`, která je ve výchozím stavu vypnutá. **Vydané sestavy `corbul` používají `--features wgpu`: husté modely a Gemma 4 dávají své velké matice na kartu v rámci paměťového rozpočtu (90 % karty, vždy zůstane volných 1,5 GB) a zbytek nechávají na procesoru; bez této funkce `corbul doctor` jen vypíše zprávu o schopnostech.** |

Je oddělený od desktopové aplikace Colibri Companion, která stále ovládá colibri od JustVugg, a nenahrazuje ji. Použití tohoto enginu jako alternativního back endu aplikace je plánováno, ne hotovo.

## Co podporuje

**Soubory.** GGUF v2 a v3 (hlavička a tabulka tenzorů se čtou, aniž by se sahalo na váhy); streamující zapisovač GGUF pro výstupy větší než RAM; safetensors, jednotlivé nebo dělené s indexem; `config.json`, `tokenizer.json` a šablony chatu z Hugging Face; stahovač modelů (modul `hub`, přes `curl`, s anonymním `wget` jako záložním řešením; navázání přerušeného stahování, kontroly SHA-256, stahování připnuté na commit, stropy velikosti, odmítnutí přesměrování na prosté http).

**Kvantizace.** Dekódují se: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typů). Kodéry existují pro stejné typy, s váhováním pomocí matice důležitosti a recepty pro jednotlivé tenzory. Váhy zůstávají v paměti kvantizované; součin matice a vektoru nikdy nerozbalí celou matici. **Nepodporováno:** ostatní i-kvanty (IQ1, IQ2, IQ3), jejichž vyhledávací mřížky tu nejsou reprodukovány, a jakýkoli typ, který není v seznamu. IQ4_NL a IQ4_XS byly napsány podle popisu formátu a ověřeny ručně sestavenými bloky; nebyl přečten žádný soubor vytvořený jiným nástrojem.

**Architektury.**

| Rodina | Stav v `corbul` |
|---|---|
| Husté dekodéry: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 a podobné (normalizace RMS nebo vrstvová, GQA/MQA, RoPE s lineárním, Llama-3, YaRN a LongRoPE škálováním a částečnou rotací, QK-norm, biasy, soft-capping, posuvná okna, hradlovaný nebo prostý MLP) | Načteno a spuštěno (šablona chatu, serve, všechny volby) |
| Směs expertů: Mixtral, Qwen-MoE, skládaní experti GGUF, sdílení experti, směrovaní experti streamovaní z disku s cache LRU | Načteno a spuštěno |
| State-space: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Spouští `generate` a `chat` jako **pokračování prostého textu**: bez šablony chatu, bez strukturovaného výstupu, bez `serve`. RWKV ve formě GGUF není podporováno (jen safetensors) |
| Hybridní: Jamba a Bamba (modul `hybrid`) | Totéž co řádek state-space. Zamba a Zamba2 nejsou podporovány |
| Multi-head latent attention (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Jen knihovna.** Blok existuje a je otestován na vnitřní soulad, ale `corbul` takový model nesestavuje (`corbul capabilities` říká ne) |
| Kodér obrazu (ViT, CLIP, SigLIP; modul `vision`, dekodéry v `imageio`) a řečové předzpracování plus běhové prostředí s rozvržením Whisper (modul `audio`) | **Jen knihovna.** `corbul` přijímá jen text |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modely kodér–dekodér (T5…), RoBERTa/XLM-R a další kodéry mimo rodinu BERT | Nepodporováno; `corbul` to řekne, místo aby hádal |
| Kodéry rodiny BERT (BERT, MiniLM, bge, e5, křížové kodéry ms-marco; moduly `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Jen složky z Hugging Face. Ověřeno proti prosté referenci f64 a tokenizér WordPiece proti referenci BERT z llama.cpp (46 z 46 případů); nebyl spuštěn žádný skutečný checkpoint |
| Koncové body pro embeddingy (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Fungují: sdružené konečné skryté stavy (průměr, poslední nebo první), ve výchozím stavu jednotkové délky |
| Koncové body pro reranking | Odpovídají 501 (neimplementováno) |

**Tokenizér.** Modely BPE na úrovni bajtů a ve stylu SentencePiece, pravidla předtokenizace pro 12 rodin, přidané tokeny, bajtová záloha, šablony z `tokenizer_config.json` a metadat GGUF. WordPiece (rodina BERT) má vlastní tokenizér v modulu `wordpiece`: `tokenizer.json` z Hugging Face a slovníky GGUF `bert`, 46 z 46 případů shodných s referencí BERT z llama.cpp.

**Vzorkování.** Teplota, top-k, top-p, min-p, typical-p, penalizace opakování / přítomnosti / frekvence, Mirostat 1 a 2, DRY, XTC, specifikace vzorkovače v JSON, náhodnost se seedem; omezené dekódování podle JSON, schématu JSON, regulárního výrazu nebo gramatiky GBNF (s rozpočty práce, aby nepřátelská gramatika nemohla proces zablokovat); logit bias a zastavovací řetězce přes server. Spekulativní dekódování: pomocný model, vyhledávání v promptu, sebespekulace (viz INNOVATIONS.md).

**Server.** `corbul serve` nabízí `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` a `/v1/messages/count_tokens` (ve stylu Anthropic), koncové body Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, správu modelů `/models`, `/models/load`, `/models/unload`, dále `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` a webové rozhraní na `/` a `/ui` (osm jazyků). Volání nástrojů je podporováno přes šablony chatu. Cesty pro embeddingy (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vracejí jeden vektor na vstup z konečně normalizovaných skrytých stavů poslední vrstvy; tělo požadavku přijímá `input` (řetězec, id tokenů nebo seznam obojího; nejvýše 64 vstupů a 65 536 tokenů), `pooling` (`mean` výchozí, `last`, `first`), `normalize` (výchozí true), `dimensions`, `truncate` a `encoding_format` (`float` nebo `base64`). Jsou určeny pro dekodérové modely, jejichž vektory jsou použitelné, ale nejsou trénovány pro vyhledávání. S `--encoder FOLDER` (složka rodiny BERT) odpovídají stejné cesty z tohoto kodéru, když `model` je název jeho složky nebo když není načten žádný dekodér, a používají sdružování, na které byl natrénován (`pooling` smí být `cls` nebo `mean`); `/v1/rerank` a `/rerank` pak hodnotí `documents` vůči `query` pomocí křížového kodéru (`top_n`, `return_documents`). Bez `--encoder` odpovídají cesty rerank 501; kodér bez klasifikační hlavy odpovídá 400. Streamované odpovědi nenesou blok citátových citací.

**Hardware.** Jádra procesoru se vybírají za běhu: skalární, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon a neon+dotprod (aarch64); `ENGINE_SIMD` vynutí jedno z nich. Trvalý fond vláken, detekce hardwaru a NUMA a plánovač (`corbul plan`, `corbul doctor`) rozhodují, co zůstane v RAM. Jádra pro GPU nikdy na GPU neběžela (viz níže).

## Přesnost

- **Husté váhy f32:** dávkové cesty a cesty po jednotlivých tokenech, mesh, streamování vrstev a cache dávají logity shodné bit po bitu.
- **Kvantizované váhy:** shoda bit po bitu mezi dávkovým a jednotlivým vyhodnocením platí, jen když je zapnuto `exact_batch`. Zapínají ho ověřování, ověřovací kola sebespekulace a dávkový vykonavatel. Obyčejný prefill používá rychlejší cestu rozbalení a dlaždicování a od vyhodnocení po jednotlivých tokenech se liší jen zaokrouhlovacím šumem.
- **Reprodukovatelný režim** (`--reproducible` nebo `ENGINE_REPRODUCIBLE=1`): shodné výsledky napříč variantami jader x86 a počty vláken, které jsme mohli vyzkoušet. ARM nebylo testováno. Stojí to rychlost.
- Mirostat 1 používá ve svém odhadu počet zbývajících kandidátů, ne velikost slovníku (zdokumentovaná odchylka).

## Ověřeno a neověřeno

| Oblast | Stav |
|---|---|
| Jednotkové, integrační, nepřátelské a fuzzingové testy na syntetických checkpointech (Linux x86-64). Počty se mění s každým commitem; aktuální číslo zjistíte příkazem `cargo test --workspace` | Prošlo při posledním úplném běhu. Nepřátelské a useknuté soubory vracejí chyby. |
| Tokenizér proti referenčním souborům llama.cpp, 12 rodin | 46 z 46 případů shodných (referenční soubory stažené z GitHubu; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Jen tokenizér, ne celé modely. |
| Skutečný model z Hugging Face přes `corbul` (jakákoli rodina) | **Autoři nespustili.** Sestavovací sandbox se nemohl připojit k huggingface.co. Ruční úloha CI spouští přes CLI drobný llama GGUF (`stories260K`); zatím neběžela |
| Permutace řádků Q/K ve stylu llama.cpp, varianty metadat GGUF | Implementováno podle veřejných popisů; na skutečných souborech neověřeno |
| Kvantizéry a dekvantizéry | Ručně spočítané bloky a zpětné převody; nesrovnáno se soubory zapsanými jinými nástroji |
| Provádění na GPU | **Spuštěno částečně.** Jádra ověřuje `naga` a emulace v Rustu; `corbul` začíná autotestem na kartě a pro matice bez jádra se vrací na procesor. Záznam jednoho testera (RTX 2080) ukazuje 181 z 329 matic na kartě; rychlost, přesnost vůči procesoru a jiní výrobci nejsou ověřeny |
| ARM / NEON, macOS, Windows | **Zde nespuštěno.** Sondy jsou testovány na zaznamenaném ukázkovém textu. Workflow CI pro ně má matici, ale nikdy neběželo |
| Mamba, RWKV, Jamba/Bamba, MLA, obraz, zvuk | Jen testy vnitřního souladu; nebyl použit žádný skutečný checkpoint |
| Mesh | Jen loopback; ověřený, ne šifrovaný; bez měření rychlosti |
| Rychlost | **Žádná spolehlivá čísla.** Sestavovací počítač měl dvě sdílená jádra. Rychlosti autopilota jsou odhady |
| Licence závislostí | Zkontrolováno pomocí `cargo-deny` u commitu b496ba5; pozdější změny se znovu nekontrolovaly |
| Překlady dokumentů | Strojově podporované; zatím bez revize rodilým mluvčím |

## Proměnné prostředí

| Proměnná | Účinek |
|---|---|
| `COLIBRI_THREADS` | Velikost globálního fondu vláken (výchozí: použitelná jádra). Čte ji jako první knihovna |
| `ENGINE_SIMD` | Vynutí variantu jádra podle názvu (srovnávací testy, hlášení chyb) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` nebo `on`: reprodukovatelný režim od začátku |
| `ENGINE_BACKEND` | `cpu`, `gpu` nebo `auto` (nenastaveno = auto). Čte ho i `corbul`: `ENGINE_BACKEND=cpu` drží vše na procesoru (užitečné pro srovnání rychlostí nebo k vyloučení grafické karty) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Výběr adaptéru pro crate GPU: index, grafické API, povolení softwarového adaptéru. Čte ho zpráva o schopnostech v `corbul doctor`; samotný engine vybírá adaptér podle výchozích pravidel |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Přístupový token pro chráněné repozitáře (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrcadlo hostitele Hugging Face |
| `CORBUL_TOKEN` | Sdílený bearer token pro `corbul serve` (totéž co `--token`) |
| `CORBUL_MESH_KEY` | Klíč meshe pro `worker` a `--workers`/`--discover` (totéž co `--key`) |
| `CORBUL_CONFIG_DIR` | Kde se uchovávají Modelfiles vytvořené přes `POST /api/create` (totéž co `--config-dir`; výchozí `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Složka s kontrolními body otázek uloženými na disku (stejné jako `--state-dir`; aplikace ji nastaví na složku `state` ve svých datech; limit velikosti `--state-max`, výchozí 2 GB). Svůj stav ukládá jen Gemma 4 |
| `CORBUL_PREFILL_DEVICE` | `gpu` nebo `cpu`: kdo čte dlouhý prompt (výchozí: první části se změří na obou a zůstane rychlejší strana; protokol řekne, která) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Čte je na Windows sonda hardwaru; nenastavujete je |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Ovládání testovací sady: složka slovníků, omezení na rodiny, selhání přeskočeného testu, selhání při chybějícím `curl`/`wget`, znovuvytvoření zlatých hashů, velikost nepřátelského běhu |

## Prohlášení o clean-room

Při psaní tohoto enginu se nečetl ani nekopíroval žádný kód z colibri, llama.cpp ani z jiného inferenčního enginu. Formáty a algoritmy pocházejí z veřejných specifikací, článků a rozvržení souborů. Model, který kód napsal, byl trénován na veřejném textu, který může takové projekty zahrnovat; postup a jeho meze viz [CLEANROOM.md](CLEANROOM.cs.md).

## Srovnání s jinými lokálními enginy

Neprovedli jsme žádný přímý srovnávací test, takže zde nejsou žádná tvrzení o rychlosti ani kvalitě.

- Zavedené enginy (llama.cpp, Ollama, mistral.rs, vLLM) byly spuštěny na tisících skutečných checkpointů, mají fungující back endy pro GPU, pokrývají více architektur a formátů kvantizace včetně i-kvantů a zvládají modely pro obraz. Tento engine zatím nemá žádný takový důkaz. Pokud potřebujete něco, co dnes funguje na konkrétním velkém modelu, použijte některý z nich.
- V čem se tento engine snaží být jiný: vestavěné nástroje integrity (citace zamčené na doslovné znění, reprodukovatelný režim se stvrzenkami, analytika nejistoty, plánovač, který řekne „tohle nepoběží“, místo aby spadl), jazykové nástroje s důrazem na rumunštinu, modely větší než vaše RAM nebo váš počítač, malá kódová základna v Rustu se dvěma závislostmi knihovny a jen volné licence.
- Od alpha.26 čte motor dlouhou otázku po kusech nejvýše 256 tokenů, těžké součiny může svěřit grafické kartě (měří obě strany a ponechá rychlejší; karta, která odpovídá chybně, se vypne) a na disku uchovává kontrolní body dlouhých otázek, aby se opakovaná otázka nečetla znovu. Nic z toho nebylo změřeno proti llama.cpp, Ollama ani LM Studiu. Jejich čtení na grafické kartě (CUDA, Vulkan, ROCm) je vyspělé a na stejném počítači je třeba předpokládat, že je rychlejší. Příkazem `corbul bench model.gguf` změříte vlastní počítač.

## Mapa knihovny

Formáty a načítání: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modely: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Běh: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Charakteristické funkce: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Výpočet při testování, ladění, vyhledávání: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodální: `vision`, `audio`. Které z nich `corbul` zpřístupňuje, uvádí INNOVATIONS.md; API knihovny se může ještě měnit.
