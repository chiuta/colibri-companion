# La clean-room-motoro (`companion-engine` kaj `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Esperanto](ENGINE.eo.md)

Aliaj dokumentoj: [INNOVATIONS.md](INNOVATIONS.eo.md) · [QUICKSTART.md](QUICKSTART.eo.md) · [CLEANROOM.md](CLEANROOM.eo.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.eo.md)

**Stato: alfa.** Ĉio sube estis testita per malgrandaj sintezaj kontrolpunktoj, per tokenigilaj referencaj dosieroj kaj per registrita specimena teksto. **Neniu reala modelo elŝutita de Hugging Face estis rulita tra ĉi tiu motoro de ĝiaj aŭtoroj**, grafika karto rulis ĝin nur en la protokolo de unu testanto (RTX 2080: parto de la matricoj de Gemma 4-modelo; precizeco kompare kun la CPU kaj rapideco ne estis mezuritaj), kaj la kodvojoj por ARM, macOS kaj Windows ne estis rulitaj ĉi tie. Legu «Kontrolita kaj nekontrolita» antaŭ ol fidi aserton. `corbul capabilities` printas la samajn limojn el la binaro mem.

## Kio ĝi estas

Loka inferenca motoro por lingvomodeloj, verkita de nulo en Rust laŭ publikaj priskriboj de dosierformatoj kaj publikigitaj artikoloj.

| Skatolo | Kio ĝi estas |
|---|---|
| `crates/engine` (`companion-engine`) | La biblioteko: dosierformatoj, tokenigilo, kvantigo, antaŭaj trairoj, specimenado kaj la aldonaj iloj en INNOVATIONS.md. Rulaj dependoj: nur `serde_json` kaj `memmap2`. |
| `crates/engine-cli` (`corbul`) | La komandlinio kaj loka servilo kongrua kun OpenAI / Ollama / Anthropic, kun enkonstruita reta interfaco. Dependas de la biblioteko kaj `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL-kernoj kaj CPU-imito de ili. La aparata rulilo (`wgpu`, `pollster`) troviĝas malantaŭ la cargo-funkcio `wgpu`, kiu estas implicite malŝaltita. **Eldonaj konstruoj de `corbul` uzas `--features wgpu`: densaj modeloj kaj Gemma 4 metas siajn grandajn matricojn sur la karton ene de memorbuĝeto (90 % de la karto, ĉiam lasante 1,5 GB libera) kaj tenas la reston sur la CPU; sen la funkcio, `corbul doctor` nur presas sian kapablo-raporton.** |

Ĝi estas aparta de la labortabla aplikaĵo Colibri Companion kaj ne anstataŭas ĝin; la aplikaĵo ankoraŭ funkciigas la colibri de JustVugg. Uzi ĉi tiun motoron kiel alternativan malantaŭan parton de la aplikaĵo estas planita, ne farita.

## Kion ĝi subtenas

**Dosieroj.** GGUF v2 kaj v3 (la kapo kaj la tensora tabelo estas legataj sen tuŝi la pezojn); fluanta GGUF-skribilo por eligoj pli grandaj ol la RAM; safetensors, unuopaj aŭ dividitaj kun indekso; Hugging Face `config.json`, `tokenizer.json` kaj babilaj ŝablonoj; modelelŝutilo (modulo `hub`, per `curl`, kun `wget` kiel anonima rezervo; daŭrigo, SHA-256-kontroloj, elŝutoj fiksitaj al commit, grandaj plafonoj, rifuzo de alidirektoj al simpla http).

**Kvantigo.** Malkodataj: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 specoj). Kodiloj ekzistas por la samaj specoj, kun pezado per graveca matrico kaj receptoj po tensoro. Pezoj restas kvantigitaj en la memoro; la produto de matrico kaj vektoro neniam vastigas la tutan matricon. **Ne subtenataj:** la aliaj i-kvantigoj (IQ1, IQ2, IQ3), kies serĉtabelaj kradoj ne estas reproduktitaj ĉi tie, kaj ĉiu speco, kiu ne estas en la listo. IQ4_NL kaj IQ4_XS estis verkitaj laŭ la formatpriskribo kaj kontrolitaj per mane faritaj blokoj; neniu dosiero farita de alia ilo estis legita.

**Arkitekturoj.**

| Familio | Stato en `corbul` |
|---|---|
| Densaj malkodiloj: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 kaj similaj (RMS aŭ tavola normo, GQA/MQA, RoPE kun lineara, Llama-3, YaRN kaj LongRoPE-skalado kaj parta rotacio, QK-norm, biasoj, mola limigo, glitfenestroj, pordita aŭ simpla MLP) | Ŝargitaj kaj rulitaj (babila ŝablono, serve, ĉiuj opcioj) |
| Miksaĵo de spertuloj: Mixtral, Qwen-MoE, GGUF-stakigitaj spertuloj, komunaj spertuloj, vojigitaj spertuloj fluigitaj de disko kun LRU-kaŝmemoro | Ŝargitaj kaj rulitaj |
| Ŝtat-spacaj: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulo `ssm`) | Rulitaj de `generate` kaj `chat` kiel **simpla teksta daŭrigo**: neniu babila ŝablono, neniu strukturita eligo, neniu `serve`. RWKV en GGUF-formo ne estas subtenata (nur safetensors) |
| Hibridaj: Jamba kaj Bamba (modulo `hybrid`) | Same kiel la ŝtat-spaca vico. Zamba kaj Zamba2 ne estas subtenataj |
| Plurkapa latenta atento (DeepSeek-V2/V3, Kimi-K2; modulo `mla`) | **Nur biblioteko.** La bloko ekzistas kaj estas testita pri interna konsekvenco, sed `corbul` ne kunmetas tian modelon (`corbul capabilities` diras ne) |
| Vida kodilo (ViT, CLIP, SigLIP; modulo `vision`, malkodiloj en `imageio`) kaj parola antaŭa parto plus rulilo laŭ la aranĝo de Whisper (modulo `audio`) | **Nur biblioteko.** `corbul` akceptas nur tekston |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, kodil-malkodilaj modeloj (T5…), RoBERTa/XLM-R kaj aliaj ne-BERT-kodiloj | Ne subtenataj; `corbul` diras tion anstataŭ diveni |
| Kodiloj de la BERT-familio (BERT, MiniLM, bge, e5, ms-marco-krucaj kodiloj; moduloj `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Nur dosierujoj de Hugging Face. Kontrolitaj kontraŭ simpla f64-referenco, kaj la WordPiece-tokenigilo kontraŭ la BERT-referenco de llama.cpp (46 el 46 kazoj); neniu reala kontrolpunkto estis rulita |
| Finpunktoj por enkorpigoj (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Funkcias: kunigitaj finaj kaŝitaj statoj (meznombro, lasta aŭ unua), implicite unuobla longo |
| Finpunktoj por reordigo | Respondas 501 (ne realigita) |

**Tokenigilo.** Bajt-nivelaj BPE- kaj SentencePiece-stilaj modeloj, antaŭ-tokenigaj reguloj por 12 familioj, aldonitaj ĵetonoj, bajta rezervo, ŝablonoj el `tokenizer_config.json` kaj GGUF-metadatenoj. WordPiece (BERT-familio) havas propran tokenigilon en la modulo `wordpiece`: Hugging Face `tokenizer.json` kaj GGUF-`bert`-vortaroj, 46 el 46 kazoj egalaj al la BERT-referenco de llama.cpp.

**Specimenado.** Temperaturo, top-k, top-p, min-p, typical-p, punoj por ripeto / ĉeesto / ofteco, Mirostat 1 kaj 2, DRY, XTC, JSON-specifo de specimenilo, semita hazardo; limigita malkodado per JSON, JSON-skemo, regula esprimo aŭ GBNF-gramatiko (kun laborbuĝetoj, por ke malamika gramatiko ne povu blokigi la procezon); logit-biaso kaj haltaj ĉenoj per la servilo. Spekulativa malkodado: skiza modelo, prompta serĉo, mem-spekulado (vidu INNOVATIONS.md).

**Servilo.** `corbul serve` ofertas `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` kaj `/v1/messages/count_tokens` (Anthropic-stile), la Ollama-finpunktojn `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, modelan administradon `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` kaj la retan interfacon ĉe `/` kaj `/ui` (ok lingvoj). Ilvokado estas subtenata per la babilaj ŝablonoj. Enkorpigaj vojoj (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) donas unu vektoron por ĉiu enigo el la finaj normigitaj kaŝitaj statoj de la lasta tavolo; la korpo prenas `input` (ĉeno, ĵetonaj identigiloj, aŭ listo de unu el ambaŭ; maksimume 64 enigoj kaj 65 536 ĵetonoj), `pooling` (`mean` implicite, `last`, `first`), `normalize` (implicite true), `dimensions`, `truncate` kaj `encoding_format` (`float` aŭ `base64`). Ili estas destinitaj por malkodilaj modeloj, kies vektoroj estas uzeblaj sed ne trejnitaj por retrovado. Kun `--encoder FOLDER` (dosierujo de la BERT-familio) la samaj vojoj respondas el tiu kodilo, kiam `model` estas ĝia dosierujnomo aŭ neniu malkodilo estas ŝargita, uzante la kunigon, per kiu ĝi estis trejnita (`pooling` povas esti `cls` aŭ `mean`); `/v1/rerank` kaj `/rerank` tiam poentas `documents` kontraŭ `query` per kruca kodilo (`top_n`, `return_documents`). Sen `--encoder` la reordigaj vojoj respondas 501; kodilo sen klasiga kapo respondas 400. Fluantaj respondoj portas neniun blokon de citaĵoj.

**Aparataro.** CPU-kernoj estas elektataj dum rulado: skalara, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon kaj neon+dotprod (aarch64); `ENGINE_SIMD` devigas unu. Daŭra fadenaro, detekto de aparataro kaj NUMA, kaj planilo (`corbul plan`, `corbul doctor`) decidas, kio restas en la RAM. La GPU-kernoj neniam rulis sur GPU (vidu sube).

## Ĝusteco

- **Densaj f32-pezoj:** la grupaj kaj unu-ĵetonaj vojoj, la maŝo, la tavola fluado kaj la kaŝmemoroj donas bite identajn logitojn.
- **Kvantigitaj pezoj:** bita identeco inter grupa kaj unu-ĵetona taksado validas nur kiam `exact_batch` estas ŝaltita. Kontrolado, mem-spekulativaj kontrolaj rondoj kaj la grupiga plenumilo ŝaltas ĝin. Ordinara antaŭplenigo uzas pli rapidan vojon malkvantigi-kaj-kahelari kaj diferencas de unu-ĵetona taksado nur per rondiga bruo.
- **Reprodukta reĝimo** (`--reproducible` aŭ `ENGINE_REPRODUCIBLE=1`): identaj rezultoj tra la x86-kernaj variantoj kaj fadenaj nombroj, kiujn ni povis testi. ARM ne estis testita. Ĝi kostas rapidon.
- Mirostat 1 uzas en sia takso la nombron de restantaj kandidatoj, ne la vortarlongon (dokumentita deflankiĝo).

## Kontrolita kaj nekontrolita

| Areo | Stato |
|---|---|
| Unuaj, integraj, kontraŭulaj kaj fuzz-testoj per sintezaj kontrolpunktoj (Linux x86-64). La nombroj ŝanĝiĝas kun ĉiu commit; rulu `cargo test --workspace` por la nuna nombro | Trapasas ĉe la lasta plena ruligo. Malamikaj kaj tranĉitaj dosieroj donas erarojn. |
| Tokenigilo kontraŭ referencaj dosieroj de llama.cpp, 12 familioj | 46 el 46 kazoj egalaj (referencaj dosieroj elŝutitaj de GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Nur la tokenigilo, ne tutaj modeloj. |
| Reala Hugging Face-modelo tra `corbul` (ajna familio) | **Ne rulita de la aŭtoroj.** La konstrua sablokesto ne povis atingi huggingface.co. Mana CI-tasko rulas etan llama-GGUF (`stories260K`) tra la CLI; ĝi ankoraŭ ne rulis |
| Permuto de vicoj Q/K laŭ la stilo de llama.cpp, variantoj de GGUF-metadatenoj | Realigitaj laŭ publikaj priskriboj; ne kontrolitaj per realaj dosieroj |
| Kvantigiloj kaj malkvantigiloj | Mane kalkulitaj blokoj kaj tur-returnaj provoj; ne komparitaj kun dosieroj skribitaj de aliaj iloj |
| GPU-ekzekuto | **Parte rulita.** Kernoj estas validigitaj de `naga` kaj per Rust-imito; `corbul` komencas per memkontrolo sur la karto kaj revenas al la CPU por matricoj sen kerno. La protokolo de unu testanto (RTX 2080) montras 181 el 329 matricoj sur la karto; rapideco, precizeco kompare kun la CPU kaj aliaj fabrikistoj ne estas kontrolitaj |
| ARM / NEON, macOS, Windows | **Ne rulitaj ĉi tie.** Sondoj estas testitaj per registrita specimena teksto. La CI-laborfluo havas matricon por ili, sed neniam rulis |
| Mamba, RWKV, Jamba/Bamba, MLA, vido, sono | Nur testoj pri interna konsekvenco; neniu reala kontrolpunkto estis uzita |
| Maŝo | Nur loopback; aŭtentigita, ne ĉifrita; neniu rapidmezuro |
| Rapido | **Neniuj fidindaj nombroj.** La konstrua maŝino havis du komunajn kernojn. Rapidoj de Autopilot estas taksoj |
| Licencoj de dependoj | Kontrolitaj per `cargo-deny` ĉe commit b496ba5; pli postaj ŝanĝoj ne estis re-kontrolitaj |
| Tradukoj de la dokumentoj | Maŝine helpitaj; ankoraŭ neniu recenzo de denaskaj parolantoj |

## Medivariabloj

| Variablo | Efiko |
|---|---|
| `COLIBRI_THREADS` | Grandeco de la tutmonda fadenaro (implicite: uzeblaj kernoj). Unue legata de la biblioteko |
| `ENGINE_SIMD` | Devigi kernan varianton laŭ nomo (komparaj testoj, cimraportoj) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` aŭ `on`: reprodukta reĝimo de la komenco |
| `ENGINE_BACKEND` | `cpu`, `gpu` aŭ `auto` (neagordita = auto). Ankaŭ `corbul` legas ĝin: `ENGINE_BACKEND=cpu` tenas ĉion sur la CPU (utile por kompari rapidojn aŭ por ekskludi la grafikan karton) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Elekto de adaptilo por la GPU-skatolo: indekso, grafika API, permeso de programara adaptilo. Legita de la kapablo-raporto de `corbul doctor`; la motoro mem elektas la adaptilon laŭ siaj implicitaj reguloj |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Alira ĵetono por ŝlositaj deponejoj (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Spegulo de la Hugging Face-gastiganto |
| `CORBUL_TOKEN` | Komuna portanta ĵetono de `corbul serve` (same kiel `--token`) |
| `CORBUL_MESH_KEY` | Maŝa ŝlosilo por `worker` kaj `--workers`/`--discover` (same kiel `--key`) |
| `CORBUL_CONFIG_DIR` | Kie estas konservataj Modelfile-oj kreitaj de `POST /api/create` (same kiel `--config-dir`; implicite `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Dosierujo de la kontrolpunktoj de demandoj konservitaj sur disko (kiel `--state-dir`; la aplikaĵo agordas ĝin al la dosierujo `state` de siaj datumoj; grandeca limo `--state-max`, defaŭlte 2 GB). Nur Gemma 4 konservas sian staton |
| `CORBUL_PREFILL_DEVICE` | `gpu` aŭ `cpu`: kiu legas longan prompton (defaŭlte: la unuaj pecoj estas mezuritaj sur ambaŭ kaj la pli rapida flanko restas; la protokolo diras kiu) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Legataj en Windows de la aparataro-sondo; vi ne agordas ilin |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Regiloj de la testaro: vortardosierujo, limigi familiojn, igi preterlasitan teston malsukcesi, igi mankantan `curl`/`wget` malsukcesi, regeneri referencajn haketojn, grandeco de la kontraŭula ruligo |

## Clean-room-deklaro

Neniu kodo de colibri, llama.cpp aŭ alia inferenca motoro estis legita aŭ kopiita dum la verkado de ĉi tiu motoro. La formatoj kaj algoritmoj venas el publikaj specifoj, artikoloj kaj dosierstrukturoj. La modelo, kiu verkis la kodon, estis trejnita per publika teksto, kiu eble inkluzivas tiajn projektojn; vidu [CLEANROOM.md](CLEANROOM.eo.md) por la procezo kaj ĝiaj limoj.

## Kiel ĝi kompariĝas kun aliaj lokaj motoroj

Ni faris neniun rektan komparan teston, do ĉi tie estas neniuj asertoj pri rapido aŭ kvalito.

- Establitaj motoroj (llama.cpp, Ollama, mistral.rs, vLLM) estis rulitaj per miloj da realaj kontrolpunktoj, havas funkciantajn GPU-malantaŭajn partojn, kovras pli da arkitekturoj kaj kvantigaj formatoj inkluzive de i-kvantigoj, kaj pritraktas vidajn modelojn. Ĉi tiu motoro ankoraŭ havas nenion el tiu pruvo. Se vi bezonas ion, kio funkcias hodiaŭ per specifa granda modelo, uzu unu el ili.
- Kion ĉi tiu motoro provas fari alie: enkonstruitaj integrecaj iloj (citaĵoj ŝlositaj al la fonto, reprodukta reĝimo kun kvitancoj, analizo de necerteco, planilo, kiu diras «ĉi tio ne rulos» anstataŭ kraŝi), lingvaj iloj kun prioritato por la rumana, modeloj pli grandaj ol via RAM aŭ via maŝino, malgranda Rust-kodbazo kun du bibliotekaj dependoj, kaj nur permesemaj licencoj.
- Ekde alpha.26 la motoro legas longan demandon en pecoj ĝis 256 ĵetonoj, povas fidi la pezajn produtojn al la grafika karto (ĝi mezuras ambaŭ flankojn kaj konservas la pli rapidan; karto kiu respondas malĝuste estas malŝaltita) kaj konservas sur disko kontrolpunktojn de longaj demandoj, por ke ripetita demando ne estu relegata. Nenio el tio estis mezurita kompare kun llama.cpp, Ollama aŭ LM Studio. Ilia legado sur grafika karto (CUDA, Vulkan, ROCm) estas matura kaj oni supozu ĝin pli rapida sur la sama komputilo. Rulu `corbul bench model.gguf` por mezuri sur via komputilo.

## Biblioteka mapo

Formatoj kaj ŝargado: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeloj: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Rultempo: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Apartaj funkcioj: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Komputado dum testo, agordado, retrovado: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multmodala: `vision`, `audio`. Kiujn el tiuj `corbul` atingas, estas listigita en INNOVATIONS.md; bibliotekaj API-oj ankoraŭ povas ŝanĝiĝi.
