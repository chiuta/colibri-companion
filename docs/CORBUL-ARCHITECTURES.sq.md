# Modelet që corbul i ekzekuton dhe colibri jo

Companion nis **corbul**, motorin e vet, për çdo GGUF që colibri nuk mund ta importojë. Që nga alpha.18 shkon atje **drejtpërdrejt** për familjet më poshtë, pa një import të dështuar më parë.

## Çfarë ekzekuton corbul
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), nga një `.gguf`: vëmendje e përzier me dritare rrëshqitëse dhe globale, madhësi koke për çdo shtresë, çelësa të përdorur si vlera në shtresat globale, RoPE proporcional, K/V të përbashkët në shtresat e fundit, embeddings për çdo shtresë, MLP e dendur pranë ekspertëve të drejtuar, kufizim i butë i logiteve përfundimtare.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, nga një `.gguf`: LayerNorm, QKV i bashkuar ose i ndarë, pozicione të mësuara / rotative / ALiBi, mbetje paralele. Provuar vetëm me modele të vogla sintetike. OPT nuk ka konvertim GGUF.
- **DeepSeek-V2/V3 dhe Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (të dendur dhe MoE)**, nga një `.gguf`, secili me modelin e vet dhe GPU për vëmendjen, shtresat e dendura dhe ekspertët. Shkruar sipas arkitekturave të publikuara; emrat e tensorëve dhe të çelësave ndjekin leximin tim të konvertuesve të zakonshëm dhe **nuk janë kontrolluar me skedarë realë**.
- **`corbul scan [FOLDER…]`** gjen modelet `.gguf` në një disk ose dosje dhe printon, për çdo skedar, çfarë thotë koka (arkitektura, madhësia, kuantizimi, konteksti, ekspertët, shablloni i bisedës, thirrjet e mjeteve), nëse corbul e ekzekuton, nëse hyn në memorien dhe kartën grafike të këtij kompjuteri, dhe një shpejtësi dekodimi **të vlerësuar** në tokenë/s në CPU dhe në GPU. Faktet e skedarit janë të sakta; shpejtësitë dalin nga një model i brezit të memories (brezi i CPU-së matet në vend, ai i një karte merret nga një tabelë sipas emrit) dhe nuk janë matje. Të njëjtat të dhëna shfaqen nën çdo skedar në dritaren Models.
- **DBRX, Phi-3.5-MoE**, nga një `.gguf` (model i vet, ekspertë të drejtuar të lexuar për çdo token). Phi-3.5-MoE përdor vetëm faktorët e shkurtër rope, ndaj kontekstet përtej 4096 nuk shkallëzohen ende. Vetëm teste sintetike.
- **gpt-oss (20B, 120B)**, nga një `.gguf` (përfshirë ekspertët MXFP4): attention sinks, dritare rrëshqitëse, YaRN, aktivizim i kufizuar i ekspertëve. Provuar vetëm me modele të vogla sintetike. **GraniteMoE, GLM-4.5/4.6 MoE**: gjithashtu nga `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama dhe Mistral, Qwen dhe familjet e tjera mixture-of-experts që motori i kishte tashmë.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurrente dhe hibride).

`corbul serve MODEL` përgjigjet te `/health`, `/v1/models`, `/v1/chat/completions` dhe `/v1/completions` (edhe me rrjedhë të drejtpërdrejtë) me shabllonin e bisedës të vetë modelit, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` dhe `seed`. Një bisedë që vazhdon të mëparshmen nuk e lexon përsëri historikun e saj.

## Çfarë nuk bën për këto modele
Thirrje mjetesh, dalje të strukturuar, disa përgjigje për kërkesë, embeddings, paketa konteksti (Companion atëherë përdor bisedën e zakonshme), hyrje imazhi, disa modele njëkohësisht. Gemma 4 lexohet vetëm nga `.gguf`, jo nga dosje safetensors. Një GGUF pa fjalor të vet mund të përdorë një `tokenizer.json` të vendosur pranë tij.

## Çfarë nuk është kontrolluar
E gjitha është provuar me **modele të vogla sintetike** (invariantët e tyre: caching është i barabartë me rillogaritjen, dritaret rrëshqitëse, K/V i përbashkët, drejtimi, ekspertët e kuantizuar, përgjigjet HTTP). **Asgjë nuk u krahasua me një skedar real Gemma 4.** Nëse përgjigjet e një skedari real duken të gabuara, ekzekuto vetë `corbul serve FILE.gguf` dhe dërgo daljen e tij; gjëja e parë për t’u kontrolluar është modeli dritare rrëshqitëse/globale dhe tabelat RoPE.

## Ende të pambështetura
Jo ende: vëmendja, softmax dhe ruterat e familjeve me model të vet në GPU (mbeten në CPU; shkarkohen vetëm matricat e mëdha), shpejtësia në harduer real, dhe HQQ me shkallë/zero të kuantizuara. Çdo arkitekturë tjetër e listuar këtu ekzekutohet si model i vet nga GGUF ose nga një dosje safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), me shkarkim në GPU dhe kthim te CPU; vetëm teste sintetike.
