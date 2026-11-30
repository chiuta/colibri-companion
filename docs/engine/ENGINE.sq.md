# Motori clean-room (`companion-engine` dhe `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · **Shqip** · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Dokumente të tjera: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Gjendja: alpha.** Gjithçka më poshtë u testua në checkpoint-e të vegjël sintetikë, në skedarë referencë të tokenizuesit dhe në tekst shembull të regjistruar. **Asnjë model real i shkarkuar nga Hugging Face nuk është ekzekutuar nga autorët me këtë motor**, asnjë GPU nuk e ka ekzekutuar asgjë prej tij, dhe shtigjet e kodit për ARM, macOS dhe Windows nuk janë ekzekutuar këtu. Lexoni "Verified and unverified" para se t'i besoni një pohimi. `corbul capabilities` shtyp të njëjtat kufizime nga vetë binari.

## Çfarë është

Një motor inference lokal për modele gjuhësore, i shkruar nga e para në Rust nga përshkrime publike formatesh skedarësh dhe artikuj të publikuar.

| Kutia | Çfarë është |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formatet e skedarëve, tokenizuesi, kuantizimi, kalimet përpara, mostrimi dhe veglat shtesë te INNOVATIONS.md. Varësi gjatë ekzekutimit: vetëm `serde_json` dhe `memmap2`. |
| `crates/engine-cli` (`corbul`) | Rreshti i komandës dhe një server lokal i pajtueshëm me OpenAI / Ollama / Anthropic me ndërfaqe web të brendshme. Varet nga biblioteka dhe `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Kernela WGSL dhe një emulim i tyre në CPU. Ekzekutuesi i pajisjes (`wgpu`, `pollster`) qëndron pas veçorisë cargo `wgpu`, e fikur si parazgjedhje. **`corbul` nuk ekzekutohet mbi të; i ndërtuar me `--features gpu`, `corbul doctor` vetëm shtyp raportin e aftësive të tij.** |

Është i ndarë nga aplikacioni desktop Colibri Companion dhe nuk e zëvendëson, i cili ende drejton colibri të JustVugg. Përdorimi i këtij motori si back end alternativ i aplikacionit është planifikuar, jo i bërë.

## Çfarë mbështet

**Skedarët.** GGUF v2 dhe v3 (koka dhe tabela e tensorëve lexohen pa prekur peshat); një shkrues GGUF me transmetim për dalje më të mëdha se RAM-i; safetensors, të vetëm ose të ndarë me një indeks; `config.json`, `tokenizer.json` dhe shabllone bisede të Hugging Face; një shkarkues modelesh (moduli `hub`, përmes `curl`, me `wget` si rezervë anonime; vazhdim, kontrolle SHA-256, shkarkime të fiksuara me commit, tavane madhësie, refuzim i ridrejtimeve në http të thjeshtë).

**Kuantizimi.** Dekodohen: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 lloje). Ekzistojnë enkoderë për të njëjtat lloje, me peshim me matricë rëndësie dhe receta për çdo tensor. Peshat mbeten të kuantizuara në memorie; prodhimi matricë–vektor nuk e zgjeron kurrë gjithë matricën. **Të pambështetura:** i-quants e tjera (IQ1, IQ2, IQ3), rrjetat e kërkimit të të cilave nuk riprodhohen këtu, dhe çdo lloj që nuk është në listë. IQ4_NL dhe IQ4_XS u shkruan nga përshkrimi i formatit dhe u kontrolluan me blloqe të ndërtuara me dorë; asnjë skedar i bërë nga mjet tjetër nuk është lexuar.

**Arkitekturat.**

| Familja | Gjendja në `corbul` |
|---|---|
| Dekoderë të dendur: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 dhe të ngjashëm (norm RMS ose shtrese, GQA/MQA, RoPE me shkallëzim linear, Llama-3, YaRN dhe LongRoPE dhe rotacion i pjesshëm, QK-norm, anime, soft-capping, dritare rrëshqitëse, MLP me portë ose të thjeshtë) | I ngarkuar dhe i ekzekutuar (shabllon bisede, serve, të gjitha opsionet) |
| Miks ekspertësh: Mixtral, Qwen-MoE, ekspertë të grumbulluar GGUF, ekspertë të përbashkët, ekspertë të rrugëzuar të transmetuar nga disku me cache LRU | I ngarkuar dhe i ekzekutuar |
| Hapësirë gjendjesh: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (moduli `ssm`) | Ekzekutohet nga `generate` dhe `chat` si **vazhdim teksti i thjeshtë**: pa shabllon bisede, pa dalje të strukturuar, pa `serve`. RWKV në formë GGUF nuk mbështetet (vetëm safetensors) |
| Hibride: Jamba dhe Bamba (moduli `hybrid`) | Njësoj si rreshti i hapësirës së gjendjeve. Zamba dhe Zamba2 nuk mbështeten |
| Vëmendje latente shumëkokëshe (DeepSeek-V2/V3, Kimi-K2; moduli `mla`) | **Vetëm bibliotekë.** Blloku ekziston dhe testohet për qëndrueshmëri të brendshme, por `corbul` nuk e mbledh një model të tillë (`corbul capabilities` thotë jo) |
| Enkoder vizioni (ViT, CLIP, SigLIP; moduli `vision`, dekoduesit te `imageio`) dhe front-end fjalimi plus një ekzekutues me strukturë Whisper (moduli `audio`) | **Vetëm bibliotekë.** `corbul` pranon vetëm tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modele enkoder-dekoder (T5…), RoBERTa/XLM-R dhe enkoderë të tjerë jo-BERT | Të pambështetura; `corbul` e thotë në vend që të hamendësojë |
| Enkoderë të familjes BERT (BERT, MiniLM, bge, e5, ms-marco cross-encoders; modulet `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Vetëm dosje Hugging Face. Kontrolluar kundrejt një referencë f64 të thjeshtë, dhe tokenizuesi WordPiece kundrejt referencës BERT të llama.cpp (46 nga 46 raste); asnjë checkpoint real nuk është ekzekutuar |
| Pikat fundore të embedding-eve (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Punojnë: gjendje të fshehura përfundimtare të bashkuara (mesatare, e fundit ose e para), gjatësi njësi si parazgjedhje |
| Pikat fundore të rerank-ut | Përgjigjen 501 (të paimplementuara) |

**Tokenizuesi.** Modele BPE në nivel bajti dhe stili SentencePiece, rregulla pre-tokenizuesi për 12 familje, tokenë të shtuar, rezervë bajti, shabllone nga `tokenizer_config.json` dhe metadatat GGUF. WordPiece (familja BERT) ka tokenizuesin e vet te moduli `wordpiece`: `tokenizer.json` i Hugging Face dhe fjalorë GGUF `bert`, 46 nga 46 raste të barabarta me referencën BERT të llama.cpp.

**Mostrimi.** Temperaturë, top-k, top-p, min-p, typical-p, ndëshkime përsëritjeje / pranie / frekuence, Mirostat 1 dhe 2, DRY, XTC, një specifikim JSON mostruesi, rastësi me farë; dekodim i kufizuar nga JSON, skema JSON, shprehje e rregullt ose gramatikë GBNF (me buxhete pune që një gramatikë armiqësore të mos e bllokojë procesin); anim logit dhe vargje ndalimi përmes serverit. Dekodim spekulativ: model draft, kërkim në prompt, vetë-spekulim (shih INNOVATIONS.md).

**Serveri.** `corbul serve` ofron `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` dhe `/v1/messages/count_tokens` (stili Anthropic), pikat fundore të Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, administrimin e modeleve `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` dhe ndërfaqen web te `/` dhe `/ui` (tetë gjuhë). Thirrja e veglave mbështetet përmes shablloneve të bisedës. Rrugët e embedding-eve (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) kthejnë një vektor për çdo hyrje nga gjendjet e fshehura të normuara përfundimtare të shtresës së fundit; trupi pranon `input` (varg, identifikues tokenësh, ose listë e secilës; më së shumti 64 hyrje dhe 65,536 tokenë), `pooling` (`mean` parazgjedhje, `last`, `first`), `normalize` (parazgjedhje true), `dimensions`, `truncate` dhe `encoding_format` (`float` ose `base64`). Janë menduar për modele dekoderë, vektorët e të cilëve janë të përdorshëm por nuk janë stërvitur për marrje. Me `--encoder FOLDER` (një dosje e familjes BERT) të njëjtat rrugë përgjigjen nga ai enkoder kur `model` është emri i dosjes së tij ose nuk është ngarkuar dekoder, duke përdorur bashkimin me të cilin u stërvit (`pooling` mund të jetë `cls` ose `mean`); `/v1/rerank` dhe `/rerank` pastaj vlerësojnë `documents` kundrejt `query` me një cross-encoder (`top_n`, `return_documents`). Pa `--encoder` rrugët rerank përgjigjen 501; një enkoder pa kokë klasifikimi përgjigjet 400. Përgjigjet me transmetim nuk mbartin bllok citimesh.

**Harduerit.** Kernelat e CPU zgjidhen gjatë ekzekutimit: skalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon dhe neon+dotprod (aarch64); `ENGINE_SIMD` e detyron një. Një grup fijesh i përhershëm, zbulim hardueri dhe NUMA, dhe një planifikues (`corbul plan`, `corbul doctor`) vendosin çfarë mbetet në RAM. Kernelat GPU nuk kanë ekzekutuar kurrë në një GPU (shih më poshtë).

## Saktësia

- **Pesha f32 të dendura:** shtigjet me batch dhe me një token, rrjeta, transmetimi i shtresave dhe cache-et japin logit identikë bit për bit.
- **Pesha të kuantizuara:** identiteti bit për bit mes vlerësimit me batch dhe me një token vlen vetëm kur `exact_batch` është i ndezur. Verifikimi, raundet e verifikimit vetë-spekulativ dhe ekzekutuesi i batch-eve e ndezin. Prefill-i i zakonshëm përdor një shteg më të shpejtë dekuantizo-pastaj-pllakëzo dhe ndryshon nga vlerësimi me një token vetëm me zhurmë rrumbullakimi.
- **Mënyra e riprodhueshme** (`--reproducible` ose `ENGINE_REPRODUCIBLE=1`): rezultate identike nëpër variantet e kernelit x86 dhe numrat e fijeve që mundëm t'i testonim. ARM nuk u testua. Kushton shpejtësi.
- Mirostat 1 përdor numrin e kandidatëve të mbetur, jo madhësinë e fjalorit, në vlerësimin e tij (devijim i dokumentuar).

## Të verifikuara dhe të paverifikuara

| Fusha | Gjendja |
|---|---|
| Teste njësie, integrimi, kundërshtare dhe fuzz në checkpoint-e sintetikë (Linux x86-64). Numrat ndryshojnë me çdo commit; ekzekutoni `cargo test --workspace` për numrin aktual | Kalojnë në ekzekutimin e fundit të plotë. Skedarët armiqësorë dhe të prerë kthejnë gabime. |
| Tokenizuesi kundrejt skedarëve referencë të llama.cpp, 12 familje | 46 nga 46 raste të barabarta (skedarë referencë të marrë nga GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Vetëm tokenizuesi, jo modele të plota. |
| Model real Hugging Face përmes `corbul` (çdo familje) | **Nuk u ekzekutua nga autorët.** Sandbox-i i ndërtimit nuk arrinte huggingface.co. Një punë CI manuale ekzekuton një GGUF të vogël llama (`stories260K`) përmes CLI; nuk ka ekzekutuar ende |
| Permutimi i rreshtave Q/K në stilin llama.cpp, variantet e metadatave GGUF | Implementuar nga përshkrime publike; nuk u kontrollua në skedarë real |
| Kuantizuesit dhe dekuantizuesit | Blloqe të llogaritura me dorë dhe udhëtime vajtje-ardhje; nuk u krahasuan me skedarë të shkruar nga mjete të tjera |
| Ekzekutimi në GPU | **Nuk u ekzekutua.** Kernelat vlerësohen vetëm nga `naga` dhe nga një emulim Rust; `corbul` nuk i përdor |
| ARM / NEON, macOS, Windows | **Nuk u ekzekutuan këtu.** Sondat testohen në tekst shembull të regjistruar. Workflow-ja CI ka një matricë për to por nuk ka ekzekutuar kurrë |
| Mamba, RWKV, Jamba/Bamba, MLA, vizion, audio | Vetëm teste qëndrueshmërie të brendshme; nuk u përdor asnjë checkpoint real |
| Rrjeta (mesh) | Vetëm loopback; e vërtetuar, jo e enkriptuar; pa matje shpejtësie |
| Shpejtësia | **Pa numra të besueshëm.** Makina e ndërtimit kishte dy bërthama të përbashkëta. Shpejtësitë e autopilotit janë vlerësime |
| Licencat e varësive | Kontrolluar me `cargo-deny` te commit b496ba5; ndryshimet e mëvonshme nuk janë rikontrolluar |
| Përkthimet e dokumenteve | Me ndihmë makine; ende pa rishikim nga folës amtar |

## Ndryshoret e mjedisit

| Ndryshorja | Efekti |
|---|---|
| `COLIBRI_THREADS` | Madhësia e grupit global të fijeve (parazgjedhja: bërthamat e përdorshme). Lexohet e para nga biblioteka |
| `ENGINE_SIMD` | Detyron një variant kerneli sipas emrit (benchmark-e, raporte gabimesh) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` ose `on`: mënyra e riprodhueshme që nga fillimi |
| `ENGINE_BACKEND` | `cpu`, `gpu` ose `auto` (e pacaktuar = auto). `corbul` ekzekutohet në CPU në të dyja rastet |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Zgjedhja e adaptorit për kutinë GPU: indeksi, API grafike, lejo një adaptor softuerik. Nuk përdoren nga `corbul` |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Token qasjeje për depo të kyçura (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Pasqyrë e hostit të Hugging Face |
| `CORBUL_TOKEN` | Tokeni bearer i përbashkët i `corbul serve` (njësoj si `--token`) |
| `CORBUL_MESH_KEY` | Çelësi i rrjetës për `worker` dhe `--workers`/`--discover` (njësoj si `--key`) |
| `CORBUL_CONFIG_DIR` | Ku ruhen Modelfile-t e krijuara nga `POST /api/create` (njësoj si `--config-dir`; parazgjedhja `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Lexohen në Windows nga sonda e harduerit; nuk i vendosni ju |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Kontrolle të suitës së testeve: dosja e fjalorit, kufizo familjet, bëj një test të anashkaluar të dështojë, bëj që mungesa e `curl`/`wget` të dështojë, rigjenero hash-e golden, madhësia e ekzekutimit kundërshtar |

## Deklarata clean-room

Asnjë kod nga colibri, llama.cpp apo çdo motor tjetër inferencë nuk u lexua dhe nuk u kopjua gjatë shkrimit të këtij motori. Formatet dhe algoritmet vijnë nga specifikime publike, artikuj dhe struktura skedarësh. Modeli që shkroi kodin u stërvit me tekst publik që mund të përfshijë projekte të tilla; shih [CLEANROOM.md](CLEANROOM.md) për procesin dhe kufizimet e tij.

## Si krahasohet me motorët e tjerë lokalë

Nuk bëmë asnjë benchmark ballë për ballë, prandaj këtu nuk ka pohime shpejtësie apo cilësie.

- Motorët e vendosur (llama.cpp, Ollama, mistral.rs, vLLM) janë ekzekutuar në mijëra checkpoint-e real, kanë back end-e GPU që punojnë, mbulojnë më shumë arkitektura dhe formate kuantizimi përfshirë i-quants, dhe trajtojnë modele vizioni. Ky motor nuk ka ende asnjë nga këto prova. Nëse ju duhet diçka që punon sot në një model të madh të caktuar, përdorni një prej tyre.
- Çfarë përpiqet të bëjë ndryshe ky motor: mjete integriteti të brendshme (citime të kyçura me citat, mënyrë e riprodhueshme me fatura, analitikë pasigurie, një planifikues që thotë "kjo nuk do të ekzekutohet" në vend që të rrëzohet), mjete gjuhësore me përparësi rumanishten, modele më të mëdha se RAM-i ose makina juaj, një bazë kodi e vogël Rust me dy varësi bibliotekë, dhe vetëm licenca lejuese.

## Harta e bibliotekës

Formatet dhe ngarkimi: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modelet: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Gjatë ekzekutimit: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Veçori dalluese: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Llogaritje në kohën e testit, akordim, marrje: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Cilat prej tyre arrihen nga `corbul` listohet te INNOVATIONS.md; API-t e bibliotekës mund të ndryshojnë ende.
