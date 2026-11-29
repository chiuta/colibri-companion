# Modeloj, kiujn corbul rulas kaj colibri ne

Companion startigas **corbul**, sian propran motoron, por ĉiu GGUF, kiun colibri ne povas importi. Ekde alpha.18 ĝi iras tien **rekte** por la sube listigitaj familioj, sen antaŭa malsukcesa importo.

## Kion corbul rulas
- **Gemma 4** (E2B, E4B, 26B-A4B miksaĵo de fakuloj, 31B), el `.gguf`: miksita glitfenestra kaj tutmonda atento, grandecoj de kapoj po tavolo, ŝlosiloj uzataj kiel valoroj en tutmondaj tavoloj, proporcia RoPE, komunaj K/V en la lastaj tavoloj, enkonstruoj po tavolo, la densa MLP apud la vojigitaj fakuloj, fina molkrampado de logitoj.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, el `.gguf`: LayerNorm, kunfandita aŭ aparta QKV, lernitaj / rotaciaj / ALiBi pozicioj, paralela resta ligo. Provitaj nur sur malgrandaj sintezaj modeloj. OPT ne havas konverton al GGUF.
- **DeepSeek-V2/V3 kaj Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (densa kaj MoE)**, el `.gguf`, ĉiu kun propra modelo kaj la GPU por atento, densaj tavoloj kaj fakuloj. Verkitaj laŭ la publikigitaj arkitekturoj; nomoj de tensoroj kaj ŝlosiloj sekvas mian legadon de la kutimaj konvertiloj kaj **ne estas kontrolitaj kontraŭ realaj dosieroj**.
- **`corbul scan [FOLDER…]`** trovas la modelojn `.gguf` sur disko aŭ dosierujo kaj presas, por ĉiu dosiero, kion diras la kapo (arkitekturo, grandeco, kvantigo, kunteksto, fakuloj, babila ŝablono, voko de iloj), ĉu corbul rulas ĝin, ĉu ĝi enpasas en la memoron kaj grafikan karton de ĉi tiu komputilo, kaj **taksitan** malkodan rapidon en tokens/s en la CPU kaj en la GPU. Faktoj pri la dosiero estas precizaj; rapidoj venas de modelo de memorbendolarĝo (la bendolarĝo de la CPU estas mezurata surloke, tiu de karto el tabelo laŭ nomo) kaj ne estas mezuroj. La samaj informoj aperas sub ĉiu dosiero en la fenestro Modeloj.
- **DBRX, Phi-3.5-MoE**, el `.gguf` (propra modelo, vojigitaj fakuloj legataj po token). Phi-3.5-MoE uzas nur la mallongajn rope-faktorojn, do kuntekstoj preter 4096 ankoraŭ ne estas skalataj. Nur sintezaj testoj.
- **gpt-oss (20B, 120B)**, el `.gguf` (inkluzive de fakuloj MXFP4): atentaj sinkoj, glitfenestro, YaRN, krampita aktivigo de fakuloj. Provita nur sur malgrandaj sintezaj modeloj. **GraniteMoE, GLM-4.5/4.6 MoE**: ankaŭ el `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama kaj Mistral, Qwen kaj la aliaj familioj de miksaĵo de fakuloj, kiujn la motoro jam havis.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (ripetiĝaj kaj hibridaj).

`corbul serve MODEL` respondas al `/health`, `/v1/models`, `/v1/chat/completions` kaj `/v1/completions` (ankaŭ fluante) per la propra babila ŝablono de la modelo, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` kaj `seed`. Konversacio, kiu daŭrigas la antaŭan, ne relegas ĝian historion.

## Kion ĝi ne faras por ĉi tiuj modeloj
Vokoj de iloj, strukturita eligo, pluraj respondoj por peto, enkonstruoj, kuntekstaj pakoj (Companion tiam uzas la ordinaran babilon), bilda enigo, pluraj modeloj samtempe. Gemma 4 estas legata nur el `.gguf`, ne el dosierujoj safetensors. GGUF sen propra vortprovizo povas uzi `tokenizer.json` metitan apud ĝi.

## Kio ne estas kontrolita
Ĉio estas provita sur **malgrandaj sintezaj modeloj** (iliaj propraj invariantoj: kaŝmemoro egalas rekalkulon, glitfenestroj, komunaj K/V, vojigo, kvantigitaj fakuloj, la HTTP-respondoj). **Nenio estis komparita kun reala dosiero de Gemma 4.** Se la respondoj de reala dosiero aspektas malĝustaj, rulu mem `corbul serve FILE.gguf` kaj sendu ĝian eligon; la unua afero kontrolenda estas la ŝablono de glita/tutmonda atento kaj la tabloj de RoPE.

## Ankoraŭ ne subtenate
Ankoraŭ ne: atento, softmax kaj vojigiloj de la familioj de propra modelo en la GPU (ili restas en la CPU; nur la grandaj matricoj estas elŝargitaj), rapido en reala aparataro, kaj HQQ kun kvantigitaj skaloj/nuloj. Ĉiu alia arkitekturo listigita ĉi tie rulas kiel propra modelo el GGUF aŭ el dosierujo safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), kun elŝargo al GPU kaj reiro al CPU; nur sintezaj testoj.
