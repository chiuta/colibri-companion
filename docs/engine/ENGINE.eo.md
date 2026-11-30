# La sendependa motoro (`companion-engine` kaj `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · **Esperanto** · [Latina](ENGINE.la.md)

Aliaj dokumentoj: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Stato: alfao.** Ĉio sube estis provita sur etaj sintezaj kontrolpunktoj, sur referencaj dosieroj de tokenizilo kaj sur registrita specimena teksto. **Neniu reala modelo elŝutita de Hugging Face estis ruligita tra ĉi tiu motoro de siaj aŭtoroj**, neniu GPU ekzekutis ion el ĝi, kaj la kodvojoj por ARM, macOS kaj Windows ne estis ruligitaj ĉi tie. Legu "Verified and unverified" antaŭ ol vi fidos aserton. `corbul capabilities` presas la samajn limojn el la binaro mem.

## Kio ĝi estas

Loka inferenca motoro por lingvaj modeloj, skribita de nulo en Rust el publikaj priskriboj de dosierformatoj kaj publikigitaj artikoloj.

| Kesto | Kio ĝi estas |
|---|---|
| `crates/engine` (`companion-engine`) | La biblioteko: dosierformatoj, tokenizilo, kvantigo, antaŭaj trairoj, specimenado kaj la kromaj iloj en INNOVATIONS.md. Rultempaj dependaĵoj: nur `serde_json` kaj `memmap2`. |
| `crates/engine-cli` (`corbul`) | La komandlinio kaj loka servilo kongrua kun OpenAI / Ollama / Anthropic kun enkonstruita retinterfaco. Dependas de la biblioteko kaj `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL-kernoj kaj CPU-emulado de ili. La aparata ruligilo (`wgpu`, `pollster`) troviĝas malantaŭ la cargo-funkcio `wgpu`, kiu estas defaŭlte malŝaltita. **`corbul` ne funkcias sur ĝi; konstruita per `--features gpu`, `corbul doctor` nur presas ĝian raporton pri kapabloj.** |

Ĝi estas aparta de la labortabla aplikaĵo Colibri Companion kaj ne anstataŭas ĝin; tiu ankoraŭ stiras la colibri de JustVugg. Uzi ĉi tiun motoron kiel alternativan fonaĵon de la aplikaĵo estas planata, ne farita.

## Kion ĝi subtenas

**Dosieroj.** GGUF v2 kaj v3 (la kapo kaj la tensora tabelo estas legataj sen tuŝi la pezojn); fluiga GGUF-skribilo por eligoj pli grandaj ol RAM; safetensors, unuopa aŭ dispartigita kun indekso; Hugging Face `config.json`, `tokenizer.json` kaj babilaj ŝablonoj; modela elŝutilo (modulo `hub`, per `curl`, kun `wget` kiel anonima rezerva solvo; reigo, kontroloj de SHA-256, elŝutoj alpinglitaj al enmeto, grandaj plafonoj, rifuzo de alidirektoj al simpla http).

**Kvantigo.** Malkodataj: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 specoj). Kodiloj ekzistas por la samaj specoj, kun pezado per graveca matrico kaj receptoj laŭ tensoro. Pezoj restas kvantigitaj en memoro; la matrica-vektora produto neniam malfaldas la tutan matricon. **Ne subtenataj:** la aliaj i-kvantigoj (IQ1, IQ2, IQ3), kies serĉaj kradoj ne estas reproduktitaj ĉi tie, kaj ĉiu speco ne en la listo. IQ4_NL kaj IQ4_XS estis skribitaj el la formatpriskribo kaj kontrolitaj per mane faritaj blokoj; neniu dosiero farita de alia ilo estis legita.

**Arkitekturoj.**

| Familio | Stato en `corbul` |
|---|---|
| Densaj malkodiloj: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 kaj similaj (RMS aŭ tavola normo, GQA/MQA, RoPE kun lineara, Llama-3, YaRN kaj LongRoPE skalado kaj parta rotacio, QK-norm, biasoj, mola limigo, glitfenestroj, pordita aŭ simpla MLP) | Ŝargitaj kaj ruligataj (babila ŝablono, serve, ĉiuj opcioj) |
| Miksaĵo de fakuloj: Mixtral, Qwen-MoE, GGUF-stakigitaj fakuloj, komunaj fakuloj, direktitaj fakuloj fluigataj de disko kun LRU-kaŝmemoro | Ŝargitaj kaj ruligataj |
| Stata spaco: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modulo `ssm`) | Ruligataj de `generate` kaj `chat` kiel **simpla teksta daŭrigo**: neniu babila ŝablono, neniu strukturita eligo, neniu `serve`. RWKV en GGUF-formo ne estas subtenata (nur safetensors) |
| Hibrida: Jamba kaj Bamba (modulo `hybrid`) | Same kiel la vico de stata spaco. Zamba kaj Zamba2 ne estas subtenataj |
| Plurkapa latenta atento (DeepSeek-V2/V3, Kimi-K2; modulo `mla`) | **Nur biblioteko.** La bloko ekzistas kaj estas testita pri interna konsekvenco, sed `corbul` ne kunmetas tian modelon (`corbul capabilities` diras ne) |
| Vida kodilo (ViT, CLIP, SigLIP; modulo `vision`, malkodiloj en `imageio`) kaj parola antaŭparto plus ruligilo de dispozicio Whisper (modulo `audio`) | **Nur biblioteko.** `corbul` akceptas nur tekston |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, kodil-malkodilaj modeloj (T5…), RoBERTa/XLM-R kaj aliaj ne-BERT-kodiloj | Ne subtenataj; `corbul` tion diras anstataŭ diveni |
| Kodiloj de BERT-familio (BERT, MiniLM, bge, e5, kruc-kodiloj ms-marco; moduloj `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Nur dosierujoj de Hugging Face. Kontrolitaj kontraŭ simpla f64-referenco, kaj la tokenizilo WordPiece kontraŭ la BERT-referenco de llama.cpp (46 el 46 kazoj); neniu reala kontrolpunkto estis ruligita |
| Enkonstruaj finpunktoj (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Funkcias: kunigitaj finaj kaŝitaj statoj (meznombro, lasta aŭ unua), unuobla longo defaŭlte |
| Rangaj finpunktoj (reranking) | Respondas 501 (ne realigita) |

**Tokenizilo.** Bajt-nivelaj BPE kaj modeloj de stilo SentencePiece, antaŭ-tokenizilaj reguloj por 12 familioj, aldonitaj ĵetonoj, bajta retropaŝo, ŝablonoj el `tokenizer_config.json` kaj GGUF-metadatumoj. WordPiece (BERT-familio) havas propran tokenizilon en modulo `wordpiece`: Hugging Face `tokenizer.json` kaj GGUF-vortaroj `bert`, 46 el 46 kazoj egalaj al la BERT-referenco de llama.cpp.

**Specimenado.** Temperaturo, top-k, top-p, min-p, typical-p, punoj de ripeto / ĉeesto / ofteco, Mirostat 1 kaj 2, DRY, XTC, JSON-specifo de specimenilo, semita hazardo; limigita malkodado per JSON, JSON-Skemo, regula esprimo aŭ GBNF-gramatiko (kun laborbuĝetoj, por ke malamika gramatiko ne povu pendigi la procezon); logita biaso kaj haltaj ĉenoj per la servilo. Speculativa malkodado: malneta modelo, prompta serĉo, mem-speculado (vidu INNOVATIONS.md).

**Servilo.** `corbul serve` proponas `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` kaj `/v1/messages/count_tokens` (stilo Anthropic), la finpunktojn de Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, modelan administradon `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` kaj la retinterfacon ĉe `/` kaj `/ui` (ok lingvoj). Voko de iloj estas subtenata per la babilaj ŝablonoj. Enkonstruaj vojoj (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) redonas unu vektoron por enigo el la finnormigitaj kaŝitaj statoj de la lasta tavolo; la korpo prenas `input` (ĉeno, ĵetonaj identigiloj, aŭ listo de iu el ambaŭ; maksimume 64 enigoj kaj 65,536 ĵetonoj), `pooling` (`mean` defaŭlte, `last`, `first`), `normalize` (defaŭlte vera), `dimensions`, `truncate` kaj `encoding_format` (`float` aŭ `base64`). Ili celas malkodilajn modelojn, kies vektoroj estas uzeblaj sed ne trejnitaj por reakiro. Kun `--encoder FOLDER` (dosierujo de BERT-familio) la samaj vojoj respondas el tiu kodilo, kiam `model` estas ĝia dosierujnomo aŭ neniu malkodilo estas ŝargita, uzante la kunigon, per kiu ĝi estis trejnita (`pooling` povas esti `cls` aŭ `mean`); `/v1/rerank` kaj `/rerank` tiam poentas `documents` kontraŭ `query` per kruc-kodilo (`top_n`, `return_documents`). Sen `--encoder` la rangaj vojoj respondas 501; kodilo sen klasiga kapo respondas 400. Fluigataj respondoj portas neniun bloko de citaĵoj.

**Aparataro.** CPU-kernoj estas elektataj dum ruligo: skalara, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon kaj neon+dotprod (aarch64); `ENGINE_SIMD` trudas unu. Daŭra fadena naĝejo, detekto de aparataro kaj NUMA, kaj planilo (`corbul plan`, `corbul doctor`) decidas, kio restas en RAM. La GPU-kernoj neniam ruliĝis sur GPU (vidu sube).

## Ekzakteco

- **Densaj f32-pezoj:** aroj kaj unuĵetonaj vojoj, la maŝo, tavola fluigo kaj la kaŝmemoroj donas bite identajn logitojn.
- **Kvantigitaj pezoj:** bita identeco inter aro kaj unuĵetona taksado validas nur kiam `exact_batch` estas ŝaltita. Kontrolo, mem-speculaj kontrolrondoj kaj la aro-ekzekutilo ŝaltas ĝin. Ordinara antaŭplenigo uzas pli rapidan vojon malkvantigi-kaj-kahelizi kaj diferencas de unuĵetona taksado nur per rondiga bruo.
- **Reproduktebla reĝimo** (`--reproducible` aŭ `ENGINE_REPRODUCIBLE=1`): identaj rezultoj tra la x86-kernaj variaĵoj kaj fadenaj nombroj, kiujn ni povis testi. ARM ne estis testita. Ĝi kostas rapidon.
- Mirostat 1 uzas la nombron de restantaj kandidatoj, ne la grandon de la vortaro, en sia takso (dokumentita devio).

## Kontrolita kaj nekontrolita

| Areo | Stato |
|---|---|
| Unuaj, integraj, malamikaj kaj fuzz-testoj sur sintezaj kontrolpunktoj (Linukso x86-64). La nombroj ŝanĝiĝas kun ĉiu enmeto; ruligu `cargo test --workspace` por la nuna nombro | Trapasas ĉe la lasta plena ruligo. Malamikaj kaj detranĉitaj dosieroj redonas erarojn. |
| Tokenizilo kontraŭ referencaj dosieroj de llama.cpp, 12 familioj | 46 el 46 kazoj egalaj (referencaj dosieroj akiritaj el GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Nur la tokenizilo, ne tutaj modeloj. |
| Reala modelo de Hugging Face tra `corbul` (ajna familio) | **Ne ruligita de la aŭtoroj.** La konstrua sablokesto ne povis atingi huggingface.co. Permana CI-tasko ruligas etan llama-GGUF (`stories260K`) tra la CLI; ĝi ankoraŭ ne ruliĝis |
| Permuto de vicoj Q/K stilo llama.cpp, variaĵoj de GGUF-metadatumoj | Realigitaj el publikaj priskriboj; ne kontrolitaj sur realaj dosieroj |
| Kvantigiloj kaj malkvantigiloj | Mane kalkulitaj blokoj kaj iroj-kaj-reiroj; ne komparitaj kun dosieroj skribitaj de aliaj iloj |
| GPU-ekzekuto | **Ne ruligita.** Kernoj estas validigitaj nur per `naga` kaj per Rust-emulado; `corbul` ne uzas ilin |
| ARM / NEON, macOS, Windows | **Ne ruligitaj ĉi tie.** Provoj estas testitaj sur registrita specimena teksto. La CI-laborfluo havas matricon por ili sed neniam ruliĝis |
| Mamba, RWKV, Jamba/Bamba, MLA, vido, aŭdo | Nur internaj testoj de konsekvenco; neniu reala kontrolpunkto estis uzata |
| Maŝo | Nur loopback; aŭtentigita, ne ĉifrita; neniu mezuro de rapido |
| Rapido | **Neniuj fidindaj nombroj.** La konstrua maŝino havis du komunajn kernojn. Rapidoj de Autopilot estas taksoj |
| Licencoj de dependaĵoj | Kontrolitaj per `cargo-deny` ĉe la enmeto b496ba5; pli postaj ŝanĝoj ne estis rekontrolitaj |
| Tradukoj de la dokumentoj | Maŝine asistitaj; ankoraŭ neniu denaska revizio |

## Medivariabloj

| Variablo | Efiko |
|---|---|
| `COLIBRI_THREADS` | Grando de la tutmonda fadena naĝejo (defaŭlte: uzeblaj kernoj). Legata unue de la biblioteko |
| `ENGINE_SIMD` | Trudi kernan variaĵon laŭ nomo (komparnormoj, cimraportoj) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` aŭ `on`: reproduktebla reĝimo ekde la komenco |
| `ENGINE_BACKEND` | `cpu`, `gpu` aŭ `auto` (neagordita = auto). `corbul` funkcias sur la CPU ambaŭokaze |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Elekto de adaptilo por la GPU-kesto: indekso, grafika API, permesi programaran adaptilon. Ne uzataj de `corbul` |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Alira ĵetono por pordizitaj deponejoj (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Spegulo de la Hugging Face-gastiganto |
| `CORBUL_TOKEN` | Komuna portanta ĵetono de `corbul serve` (same kiel `--token`) |
| `CORBUL_MESH_KEY` | Maŝa ŝlosilo por `worker` kaj `--workers`/`--discover` (same kiel `--key`) |
| `CORBUL_CONFIG_DIR` | Kie Modelfiles kreitaj per `POST /api/create` estas konservataj (same kiel `--config-dir`; defaŭlte `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Legataj en Windows de la aparatara provo; vi ne agordas ilin |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Regiloj de la testaro: vortara dosierujo, limigi familiojn, malsukcesigi preterlasitan teston, malsukcesigi pro manko de `curl`/`wget`, regeneri orajn haŝojn, grando de la malamika ruligo |

## Deklaro pri sendependa procezo

Neniu kodo el colibri, llama.cpp aŭ alia inferenca motoro estis legita aŭ kopiita dum la skribado de ĉi tiu motoro. La formatoj kaj algoritmoj venas el publikaj specifoj, artikoloj kaj dosieraj dispozicioj. La modelo, kiu skribis la kodon, estis trejnita per publika teksto, kiu povas inkluzivi tiajn projektojn; vidu [CLEANROOM.md](CLEANROOM.md) por la procezo kaj ĝiaj limoj.

## Kiel ĝi komparas kun aliaj lokaj motoroj

Ni faris neniun rektan komparnormon, do ĉi tie ne ekzistas asertoj pri rapido aŭ kvalito.

- Establitaj motoroj (llama.cpp, Ollama, mistral.rs, vLLM) estis ruligitaj sur miloj da realaj kontrolpunktoj, havas funkciantajn GPU-fonaĵojn, kovras pli da arkitekturoj kaj kvantigaj formatoj inkluzive de i-kvantigoj, kaj pritraktas vidajn modelojn. Ĉi tiu motoro ankoraŭ havas nenion el tiu evidentaĵo. Se vi bezonas ion, kio funkcias hodiaŭ sur certa granda modelo, uzu unu el ili.
- Kion ĉi tiu motoro klopodas fari alie: enkonstruitaj iloj de integreco (citaĵoj ŝlositaj al citaĵo, reproduktebla reĝimo kun kvitancoj, analizo de necerteco, planilo, kiu diras "ĉi tio ne funkcios" anstataŭ kolapsi), lingvaj iloj kun rumana prioritato, modeloj pli grandaj ol via RAM aŭ via maŝino, malgranda Rust-kodbazo kun du bibliotekaj dependaĵoj, kaj nur permesemaj licencoj.

## Mapo de la biblioteko

Formatoj kaj ŝargado: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeloj: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Rultempo: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Apartaj funkcioj: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Komputado dum testo, agordado, reakiro: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Plurmodala: `vision`, `audio`. Kiujn el tiuj `corbul` atingas, listigas INNOVATIONS.md; bibliotekaj API-oj ankoraŭ povas ŝanĝiĝi.
