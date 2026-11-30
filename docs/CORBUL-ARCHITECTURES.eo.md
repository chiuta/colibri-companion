# Modeloj, kiujn corbul ruligas kaj colibri ne

Companion startigas **corbul**, sian propran motoron, por ĉiu GGUF, kiun colibri ne povas importi. Ekde alpha.18 ĝi iras tien **rekte** por la subaj familioj, sen antaŭa malsukcesa importo.

## Kion corbul ruligas
- **Gemma 4** (E2B, E4B, 26B-A4B miksaĵo de fakuloj, 31B), el `.gguf`: miksita glitfenestra kaj tutmonda atento, kapaj grandoj laŭ tavolo, ŝlosiloj uzataj kiel valoroj en tutmondaj tavoloj, proporcia RoPE, komuna K/V en la lastaj tavoloj, enkonstruoj laŭ tavolo, la densa MLP apud la direktitaj fakuloj, fina mola limigo de logitoj.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, el `.gguf`: LayerNorm, kunfandita aŭ aparta QKV, lernitaj / rotaciaj / ALiBi pozicioj, paralela restaĵo. Provitaj nur sur etaj sintezaj modeloj. OPT ne havas GGUF-konverton.
- **DeepSeek-V2/V3 kaj Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (densa kaj MoE)**, el `.gguf`, ĉiu kun propra modelo kaj la GPU por atento, densaj tavoloj kaj fakuloj. Skribitaj laŭ la publikigitaj arkitekturoj; nomoj de tensoroj kaj ŝlosiloj sekvas mian legadon de la kutimaj konvertiloj kaj **ne estas kontrolitaj kontraŭ realaj dosieroj**.
- **`corbul scan [FOLDER…]`** trovas la modelojn `.gguf` sur disko aŭ dosierujo kaj presas, por ĉiu dosiero, kion diras la kapo (arkitekturo, grando, kvantigo, kunteksto, fakuloj, babila ŝablono, voko de iloj), ĉu corbul ĝin ruligas, ĉu ĝi enkapas en la memoron kaj grafikan karton de ĉi tiu komputilo, kaj **taksitan** malkodan rapidon en ĵetonoj/s sur la CPU kaj sur la GPU. Faktoj pri dosiero estas ekzaktaj; rapidoj venas el modelo de memorbendolarĝo (la bendolarĝo de la CPU estas mezurata surloke, tiu de karto el tabelo laŭ nomo) kaj ne estas mezuradoj. La samaj informoj aperas sub ĉiu dosiero en la fenestro Models.
- **DBRX, Phi-3.5-MoE**, el `.gguf` (propra modelo, direktitaj fakuloj legataj po ĵetono). Phi-3.5-MoE uzas nur la mallongajn rope-faktorojn, do kuntekstoj preter 4096 ankoraŭ ne estas skalataj. Nur sintezaj testoj.
- **gpt-oss (20B, 120B)**, el `.gguf` (inkluzive de MXFP4-fakuloj): atentaj lavujoj, glitfenestro, YaRN, limigita aktivigo de fakuloj. Provitaj nur sur etaj sintezaj modeloj. **GraniteMoE, GLM-4.5/4.6 MoE**: ankaŭ el `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama kaj Mistral, Qwen kaj la aliaj familioj de miksaĵo de fakuloj, kiujn la motoro jam havis.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentaj kaj hibridaj).

`corbul serve MODEL` respondas `/health`, `/v1/models`, `/v1/chat/completions` kaj `/v1/completions` (ankaŭ fluigante) per la propra babila ŝablono de la modelo, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` kaj `seed`. Konversacio, kiu daŭrigas la antaŭan, ne relegas sian historion.

## Kion ĝi ne faras por tiuj modeloj
Vokoj de iloj, strukturita eligo, pluraj respondoj por peto, enkonstruoj, kuntekstaj pakoj (Companion tiam uzas la ordinaran babilon), bilda enigo, pluraj modeloj samtempe. Gemma 4 estas legata nur el `.gguf`, ne el dosierujoj de safetensors. GGUF sen propra vortaro povas uzi `tokenizer.json` metitan apud ĝi.

## Kio ne estas kontrolita
Ĉio estas provita sur **etaj sintezaj modeloj** (iliaj propraj invariantoj: kaŝmemoro egalas rekalkulon, glitfenestroj, komuna K/V, direktado, kvantigitaj fakuloj, la HTTP-respondoj). **Nenio estis komparita kun reala dosiero de Gemma 4.** Se la respondoj de reala dosiero aspektas malĝustaj, ruligu `corbul serve FILE.gguf` mem kaj sendu ĝian eligon; la unua afero kontrolenda estas la glita/tutmonda ŝablono kaj la tabeloj de RoPE.

## Ankoraŭ nesubtenata
Ankoraŭ ne: atento, softmax kaj direktiloj de la propra-modelaj familioj sur la GPU (ili restas sur la CPU; nur la grandaj matricoj estas delegataj), rapideco sur reala aparataro, kaj HQQ kun kvantigitaj skaloj/nuloj. Ĉiu alia ĉi tie listigita arkitekturo funkcias kiel propra modelo el GGUF aŭ el dosierujo de safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), kun GPU-delegado kaj CPU-retropaŝo; nur sintezaj testoj.
