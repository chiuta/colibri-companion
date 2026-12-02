# Motori clean-room (`companion-engine` dhe `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Shqip**

Dokumente të tjera: [INNOVATIONS.md](INNOVATIONS.sq.md) · [QUICKSTART.md](QUICKSTART.sq.md) · [CLEANROOM.md](CLEANROOM.sq.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.sq.md)

**Statusi: alfa.** Gjithçka më poshtë u provua në checkpoint-e të vegjël sintetikë, në skedarë referencë të tokenizuesit dhe në tekst shembull të regjistruar. **Asnjë model real i shkarkuar nga Hugging Face nuk është ekzekutuar me këtë motor nga autorët e tij**, një kartë grafike e ka ekzekutuar vetëm në regjistrin e një testuesi (RTX 2080: një pjesë e matricave të një modeli Gemma 4; saktësia ndaj CPU-së dhe shpejtësia nuk u matën), dhe shtigjet e kodit për ARM, macOS dhe Windows nuk janë ekzekutuar këtu. Lexo “Verified and unverified” para se t’i besosh një pohimi. `corbul capabilities` printon të njëjtat kufizime nga vetë binari.

## Çfarë është

Një motor lokal inference për modele gjuhësore, i shkruar nga e para në Rust nga përshkrime publike të formateve të skedarëve dhe nga artikuj të publikuar.

| Crate | Çfarë është |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formatet e skedarëve, tokenizuesi, kuantizimi, kalimet përpara, mostrimi dhe mjetet shtesë në INNOVATIONS.md. Varësi gjatë ekzekutimit: vetëm `serde_json` dhe `memmap2`. |
| `crates/engine-cli` (`corbul`) | Linja e komandave dhe një server lokal i përputhshëm me OpenAI / Ollama / Anthropic me ndërfaqe uebi të integruar. Varet nga biblioteka dhe `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Kernelë WGSL dhe një emulim i tyre në CPU. Ekzekutuesi i pajisjes (`wgpu`, `pollster`) qëndron pas veçorisë cargo `wgpu`, që është e çaktivizuar si parazgjedhje. **Versionet e publikuara të `corbul` përdorin `--features wgpu`: modelet e dendura dhe Gemma 4 i vendosin matricat e mëdha në kartë brenda një buxheti memorieje (90 % e kartës, duke lënë gjithmonë 1,5 GB të lirë) dhe e mbajnë pjesën tjetër në CPU; pa këtë veçori `corbul doctor` vetëm printon raportin e aftësive.** |

Është i ndarë nga aplikacioni desktop Colibri Companion dhe nuk e zëvendëson, aplikacion që ende drejton colibri e JustVugg. Përdorimi i këtij motori si pjesë e prapme alternative e aplikacionit është planifikuar, jo i kryer.

## Çfarë mbështet

**Skedarët.** GGUF v2 dhe v3 (titulli dhe tabela e tensorëve lexohen pa prekur peshat); një shkrues GGUF me rrjedhë për dalje më të mëdha se RAM-i; safetensors, një i vetëm ose i ndarë me indeks; `config.json`, `tokenizer.json` dhe shabllonet e bisedës të Hugging Face; një shkarkues modelesh (moduli `hub`, përmes `curl`, me `wget` si rezervë anonime; vazhdim, kontrolle SHA-256, shkarkime të fiksuara me commit, tavane madhësie, refuzim i ridrejtimeve drejt http të thjeshtë).

**Kuantizimi.** Dekodohen: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 lloje). Ekzistojnë koduesa për të njëjtat lloje, me peshim me matricë rëndësie dhe receta për çdo tensor. Peshat qëndrojnë të kuantizuara në memorie; prodhimi matricë–vektor nuk e zgjeron kurrë gjithë matricën. **Nuk mbështeten:** i-quant-et e tjera (IQ1, IQ2, IQ3), rrjetat e kërkimit të të cilave nuk riprodhohen këtu, dhe çdo lloj që nuk është në listë. IQ4_NL dhe IQ4_XS u shkruan nga përshkrimi i formatit dhe u kontrolluan me blloqe të ndërtuara me dorë; nuk është lexuar asnjë skedar i bërë nga një mjet tjetër.

**Arkitekturat.**

| Familja | Gjendja në `corbul` |
|---|---|
| Dekoduesit e dendur: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 dhe të ngjashëm (normë RMS ose layer, GQA/MQA, RoPE me shkallëzim linear, Llama-3, YaRN dhe LongRoPE dhe rrotullim i pjesshëm, QK-norm, bias-e, soft-capping, dritare rrëshqitëse, MLP me porta ose i thjeshtë) | Ngarkohet dhe ekzekutohet (shabllon bisede, serve, të gjitha opsionet) |
| Përzierje ekspertësh: Mixtral, Qwen-MoE, ekspertë të grumbulluar GGUF, ekspertë të përbashkët, ekspertë të drejtuar të transmetuar nga disku me një LRU cache | Ngarkohet dhe ekzekutohet |
| Hapësirë gjendjesh: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (moduli `ssm`) | Ekzekutohet nga `generate` dhe `chat` si **vazhdim teksti i thjeshtë**: pa shabllon bisede, pa dalje të strukturuar, pa `serve`. RWKV në formë GGUF nuk mbështetet (vetëm safetensors) |
| Hibride: Jamba dhe Bamba (moduli `hybrid`) | Si rreshti i hapësirës së gjendjeve. Zamba dhe Zamba2 nuk mbështeten |
| Vëmendje latente me shumë koka (DeepSeek-V2/V3, Kimi-K2; moduli `mla`) | **Vetëm bibliotekë.** Blloku ekziston dhe është provuar për qëndrueshmëri të brendshme, por `corbul` nuk e ndërton një model të tillë (`corbul capabilities` thotë jo) |
| Koduesi i shikimit (ViT, CLIP, SigLIP; moduli `vision`, dekoduesit në `imageio`) dhe pjesa e përparme e zërit plus një ekzekutues me strukturë Whisper (moduli `audio`) | **Vetëm bibliotekë.** `corbul` pranon vetëm tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modele koduesi-dekodues (T5…), RoBERTa/XLM-R dhe koduesa të tjerë jo-BERT | Nuk mbështeten; `corbul` e thotë në vend që të hamendësojë |
| Koduesit e familjes BERT (BERT, MiniLM, bge, e5, ms-marco cross-encoders; modulet `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Vetëm dosje Hugging Face. Kontrolluar kundër një referencë të thjeshtë f64, dhe tokenizuesi WordPiece kundër referencës BERT të llama.cpp (46 nga 46 raste); asnjë checkpoint real nuk është ekzekutuar |
| Pikat e embedding-eve (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Funksionojnë: gjendjet e fshehura përfundimtare të grumbulluara (mesatare, e fundit ose e para), me gjatësi njësi si parazgjedhje |
| Pikat e rirenditjes (reranking) | Përgjigjen 501 (e pazbatuar) |

**Tokenizuesi.** BPE në nivel bajtesh dhe modele në stilin SentencePiece, rregulla para-tokenizimi për 12 familje, tokena të shtuar, rezervë me bajte, shabllone nga `tokenizer_config.json` dhe nga metadatat e GGUF. WordPiece (familja BERT) ka tokenizuesin e vet në modulin `wordpiece`: `tokenizer.json` i Hugging Face dhe fjalorë GGUF `bert`, 46 nga 46 raste të barabarta me referencën BERT të llama.cpp.

**Mostrimi.** Temperaturë, top-k, top-p, min-p, typical-p, ndëshkime përsëritjeje / pranie / shpeshtësie, Mirostat 1 dhe 2, DRY, XTC, një specifikim JSON i mostruesit, rastësi me farë; dekodim i kufizuar me JSON, JSON Schema, shprehje të rregullta ose gramatikë GBNF (me buxhete pune që një gramatikë armiqësore të mos e bllokojë procesin); logit bias dhe vargje ndalimi përmes serverit. Dekodim spekulativ: model skicë, kërkim në prompt, vetë-spekulim (shih INNOVATIONS.md).

**Serveri.** `corbul serve` ofron `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` dhe `/v1/messages/count_tokens` (në stilin Anthropic), pikat Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, menaxhimin e modeleve `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` dhe ndërfaqen e uebit te `/` dhe `/ui` (tetë gjuhë). Thirrja e mjeteve mbështetet përmes shablloneve të bisedës. Rrugët e embedding-eve (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) kthejnë një vektor për çdo hyrje nga gjendjet e fshehura të normuara përfundimtare të shtresës së fundit; trupi pranon `input` (varg, id tokenesh, ose listë e njërës a tjetrës; deri në 64 hyrje dhe 65,536 tokena), `pooling` (`mean` parazgjedhje, `last`, `first`), `normalize` (parazgjedhje true), `dimensions`, `truncate` dhe `encoding_format` (`float` ose `base64`). Janë menduar për modele dekoduese, vektorët e të cilëve janë të përdorshëm por nuk janë stërvitur për gjetje informacioni. Me `--encoder FOLDER` (një dosje e familjes BERT) të njëjtat rrugë përgjigjen nga ai kodues kur `model` është emri i dosjes së tij ose nuk është ngarkuar asnjë dekodues, duke përdorur grumbullimin me të cilin u stërvit (`pooling` mund të jetë `cls` ose `mean`); `/v1/rerank` dhe `/rerank` pastaj vlerësojnë `documents` kundrejt `query` me një cross-encoder (`top_n`, `return_documents`). Pa `--encoder` rrugët e rirenditjes përgjigjen 501; një kodues pa kokë klasifikimi përgjigjet 400. Përgjigjet me rrjedhë nuk mbajnë bllok citimesh të kyçura.

**Hardueri.** Kernelët e CPU zgjidhen gjatë ekzekutimit: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon dhe neon+dotprod (aarch64); `ENGINE_SIMD` e detyron njërin. Një grup fijesh i qëndrueshëm, zbulim hardueri dhe NUMA, dhe një planifikues (`corbul plan`, `corbul doctor`) vendosin çfarë qëndron në RAM. Kernelët GPU nuk kanë ekzekutuar kurrë në një GPU (shih më poshtë).

## Saktësia

- **Pesha f32 të dendura:** shtigjet me grupe dhe me një token, mesh-i, transmetimi i shtresave dhe cache-et japin logite identike bit për bit.
- **Pesha të kuantizuara:** identiteti bit për bit midis vlerësimit me grupe dhe atij me një token vlen vetëm kur `exact_batch` është i aktivizuar. Verifikimi, raundet e verifikimit vetë-spekulativ dhe ekzekutuesi i grupimit e aktivizojnë. Prefill-i i zakonshëm përdor një shteg më të shpejtë dekuantizim-pastaj-pllakë dhe ndryshon nga vlerësimi me një token vetëm nga zhurma e rrumbullakimit.
- **Mënyra e riprodhueshme** (`--reproducible` ose `ENGINE_REPRODUCIBLE=1`): rezultate identike nëpër variantet e kernelëve x86 dhe numrat e fijeve që mundëm t’i provonim. ARM nuk u provua. Kushton shpejtësi.
- Mirostat 1 përdor numrin e kandidatëve të mbetur, jo madhësinë e fjalorit, në vlerësimin e vet (shmangie e dokumentuar).

## Të verifikuara dhe të paverifikuara

| Fusha | Gjendja |
|---|---|
| Teste njësie, integrimi, kundërshtare dhe fuzz në checkpoint-e sintetikë (Linux x86-64). Numrat ndryshojnë me çdo commit; ekzekuto `cargo test --workspace` për numrin e tanishëm | Kalojnë në ekzekutimin e plotë të fundit. Skedarët armiqësorë dhe të cunguar kthejnë gabime. |
| Tokenizuesi kundër skedarëve referencë të llama.cpp, 12 familje | 46 nga 46 raste të barabarta (skedarë referencë të marrë nga GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Vetëm tokenizuesi, jo modele të plota. |
| Model real i Hugging Face përmes `corbul` (çfarëdo familjeje) | **Nuk është ekzekutuar nga autorët.** Sandbox-i i ndërtimit nuk arriti dot huggingface.co. Një punë CI manuale ekzekuton një GGUF të vogël llama (`stories260K`) përmes CLI-së; ende nuk ka ekzekutuar |
| Permutimi i rreshtave Q/K në stilin llama.cpp, variantet e metadatave GGUF | Zbatuar nga përshkrime publike; nuk është kontrolluar në skedarë realë |
| Kuantizuesit dhe dekuantizuesit | Blloqe të llogaritura me dorë dhe udhëtime vajtje-ardhje; nuk janë krahasuar me skedarë të shkruar nga mjete të tjera |
| Ekzekutimi në GPU | **Ekzekutuar pjesërisht.** Kernelët validohen nga `naga` dhe nga një emulim në Rust; `corbul` nis me një vetëkontroll në kartë dhe kthehet te CPU për matricat pa kernel. Regjistri i një testuesi (RTX 2080) tregon 181 nga 329 matrica në kartë; shpejtësia, saktësia ndaj CPU-së dhe prodhues të tjerë nuk janë verifikuar |
| ARM / NEON, macOS, Windows | **Nuk janë ekzekutuar këtu.** Sondat provohen në tekst shembull të regjistruar. Rrjedha e punës e CI ka një matricë për to por nuk ka ekzekutuar kurrë |
| Mamba, RWKV, Jamba/Bamba, MLA, shikim, zë | Vetëm teste qëndrueshmërie të brendshme; nuk u përdor asnjë checkpoint real |
| Mesh | Vetëm loopback; i autentikuar, jo i enkriptuar; pa matje shpejtësie |
| Shpejtësia | **Pa numra të besueshëm.** Makina e ndërtimit kishte dy bërthama të ndara. Shpejtësitë e Autopilot janë vlerësime |
| Licencat e varësive | Kontrolluar me `cargo-deny` te commit-i b496ba5; ndryshimet e mëvonshme nuk janë rikontrolluar |
| Përkthimet e dokumenteve | Me ndihmë makine; ende pa rishikim nga folës nativë |

## Ndryshoret e mjedisit

| Ndryshorja | Efekti |
|---|---|
| `COLIBRI_THREADS` | Madhësia e grupit global të fijeve (parazgjedhja: bërthamat e përdorshme). Lexohet e para nga biblioteka |
| `ENGINE_SIMD` | Detyron një variant kerneli sipas emrit (benchmark-e, raporte gabimesh) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` ose `on`: mënyra e riprodhueshme që nga fillimi |
| `ENGINE_BACKEND` | `cpu`, `gpu` ose `auto` (e pacaktuar = auto). E lexon edhe `corbul`: `ENGINE_BACKEND=cpu` i mban të gjitha në CPU (e dobishme për të krahasuar shpejtësitë ose për të përjashtuar kartën grafike) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Zgjedhja e përshtatësit për paketën GPU: indeksi, API grafike, lejimi i një përshtatësi softuerik. Lexohet nga raporti i aftësive i `corbul doctor`; vetë motori e zgjedh përshtatësin sipas rregullave të veta të parazgjedhura |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Token qasjeje për depo të kyçura (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Pasqyrë e hostit të Hugging Face |
| `CORBUL_TOKEN` | Tokeni i përbashkët bearer i `corbul serve` (njësoj si `--token`) |
| `CORBUL_MESH_KEY` | Çelësi mesh për `worker` dhe `--workers`/`--discover` (njësoj si `--key`) |
| `CORBUL_CONFIG_DIR` | Ku mbahen Modelfile-t e krijuar nga `POST /api/create` (njësoj si `--config-dir`; parazgjedhja `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Dosja e pikave të kontrollit të pyetjeve të ruajtura në disk (njësoj si `--state-dir`; aplikacioni e vendos te dosja `state` e të dhënave të tij; kufi madhësie `--state-max`, parazgjedhur 2 GB). Vetëm Gemma 4 e ruan gjendjen e vet |
| `CORBUL_PREFILL_DEVICE` | `gpu` ose `cpu`: kush e lexon një prompt të gjatë (parazgjedhur: pjesët e para maten në të dyja dhe mbetet ana më e shpejtë; regjistri thotë cila) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Lexohen në Windows nga sonda e harduerit; nuk i cakton ti |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Kontrolle të suitës së testeve: dosja e fjalorit, kufizo familjet, bëj që një test i anashkaluar të dështojë, bëj që mungesa e `curl`/`wget` të dështojë, rigjenero hash-et golden, madhësia e ekzekutimit kundërshtar |

## Deklarata clean-room

Asnjë kod nga colibri, llama.cpp ose ndonjë motor tjetër inference nuk u lexua e nuk u kopjua gjatë shkrimit të këtij motori. Formatet dhe algoritmet vijnë nga specifikime publike, artikuj dhe struktura skedarësh. Modeli që shkroi kodin u stërvit me tekst publik që mund t’i përfshijë projekte të tilla; shih [CLEANROOM.md](CLEANROOM.sq.md) për procesin dhe kufijtë e tij.

## Si krahasohet me motorët e tjerë lokalë

Nuk kemi kryer asnjë benchmark ballë për ballë, ndaj këtu nuk ka pohime për shpejtësinë a cilësinë.

- Motorët e vendosur (llama.cpp, Ollama, mistral.rs, vLLM) janë ekzekutuar në mijëra checkpoint-e realë, kanë pjesë të prapme GPU që funksionojnë, mbulojnë më shumë arkitektura dhe formate kuantizimi përfshirë i-quant-et, dhe trajtojnë modele shikimi. Ky motor nuk ka ende asnjë nga ato prova. Nëse të duhet diçka që funksionon sot në një model të madh të caktuar, përdor një prej tyre.
- Çfarë përpiqet të bëjë ndryshe ky motor: mjete integriteti të integruara (citime të kyçura, mënyra e riprodhueshme me dëftesa, analitikë pasigurie, një planifikues që thotë “kjo nuk do të ekzekutohet” në vend që të rrëzohet), mjete gjuhësore me përparësi për rumanishten, modele më të mëdha se RAM-i ose makina jote, një bazë kodi e vogël në Rust me dy varësi bibliotekë, dhe vetëm licenca lejuese.
- Që nga alpha.26 motori e lexon një pyetje të gjatë në copa deri në 256 tokenë, mund t'i ngarkojë produktet e rënda te karta grafike (mat të dyja anët dhe mban më të shpejtën; një kartë që përgjigjet gabim fiket) dhe ruan në disk pika kontrolli të pyetjeve të gjata, që një pyetje e përsëritur të mos lexohet sërish. Asgjë nga kjo nuk është matur kundrejt llama.cpp, Ollama ose LM Studio. Leximi i tyre në kartën grafike (CUDA, Vulkan, ROCm) është i pjekur dhe duhet pritur që të jetë më i shpejtë në të njëjtin kompjuter. Ekzekutoni `corbul bench model.gguf` për të matur në kompjuterin tuaj.

## Harta e bibliotekës

Formatet dhe ngarkimi: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modelet: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Koha e ekzekutimit: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Veçori dalluese: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Llogaritje në kohën e testimit, akordim, gjetje: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Cilat prej këtyre i arrin `corbul` renditet në INNOVATIONS.md; API-të e bibliotekës mund të ndryshojnë ende.
