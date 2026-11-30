# Modelet që corbul i ekzekuton dhe colibri jo

Companion nis **corbul**, motorin e vet, për çdo GGUF që colibri nuk e importon dot. Që nga alpha.18 shkon **drejtpërdrejt** aty për familjet më poshtë, pa një import të dështuar së pari.

## Çfarë ekzekuton corbul
- **Gemma 4** (E2B, E4B, 26B-A4B mikse ekspertësh, 31B), nga një `.gguf`: vëmendje e përzier me dritare rrëshqitëse dhe globale, madhësi koke për çdo shtresë, çelësa të përdorur si vlera në shtresat globale, RoPE proporcional, K/V i përbashkët në shtresat e fundit, embedding-e për çdo shtresë, MLP-ja e dendur pranë ekspertëve të rrugëzuar, soft-capping përfundimtar i logit-eve.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, nga një `.gguf`: LayerNorm, QKV i bashkuar ose i ndarë, pozicione të mësuara / rotative / ALiBi, mbetje paralele. Testuar vetëm në modele të vogla sintetike. OPT nuk ka konvertim GGUF.
- **DeepSeek-V2/V3 dhe Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (të dendur dhe MoE)**, nga një `.gguf`, secili me modelin e vet dhe GPU-në për vëmendjen, shtresat e dendura dhe ekspertët. Shkruar nga arkitekturat e publikuara; emrat e tensorëve dhe çelësave ndjekin leximin tim të konvertuesve të zakonshëm dhe **nuk janë kontrolluar kundrejt skedarëve real**.
- **`corbul scan [FOLDER…]`** gjen modelet `.gguf` në një disk ose dosje dhe shtyp, për çdo skedar, çfarë thotë koka (arkitekturë, madhësi, kuantizim, kontekst, ekspertë, shabllon bisede, thirrje veglash), nëse corbul e ekzekuton, nëse i hyn memories dhe kartës grafike të këtij kompjuteri, dhe një shpejtësi dekodimi **e vlerësuar** në tokenë/s në CPU dhe në GPU. Faktet e skedarit janë të sakta; shpejtësitë vijnë nga një model i brezit të memories (brezi i CPU matet aty për aty, ai i një karte merret nga një tabelë sipas emrit) dhe nuk janë matje. E njëjta informacion shfaqet nën çdo skedar në dritaren Modelet.
- **DBRX, Phi-3.5-MoE**, nga një `.gguf` (model i vetë, ekspertë të rrugëzuar të lexuar për çdo token). Phi-3.5-MoE përdor vetëm faktorët e shkurtër rope, kështu që kontekstet përtej 4096 nuk shkallëzohen ende. Vetëm teste sintetike.
- **gpt-oss (20B, 120B)**, nga një `.gguf` (përfshirë ekspertët MXFP4): sink-e vëmendjeje, dritare rrëshqitëse, YaRN, aktivizim i kufizuar i ekspertëve. Testuar vetëm në modele të vogla sintetike. **GraniteMoE, GLM-4.5/4.6 MoE**: gjithashtu nga `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama dhe Mistral, Qwen dhe familjet e tjera të miksit të ekspertëve që motori i kishte tashmë.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurrentë dhe hibridë).

`corbul serve MODEL` përgjigjet në `/health`, `/v1/models`, `/v1/chat/completions` dhe `/v1/completions` (edhe me transmetim) me shabllonin e vetë të bisedës së modelit, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` dhe `seed`. Një bisedë që vazhdon të mëparshmen nuk e rilexon historinë e saj.

## Çfarë nuk bën për këto modele
Thirrje veglash, dalje të strukturuar, disa përgjigje për kërkesë, embedding-e, paketa konteksti (atëherë Companion përdor bisedën e zakonshme), hyrje imazhi, disa modele njëkohësisht. Gemma 4 lexohet vetëm nga `.gguf`, jo nga dosje safetensors. Një GGUF pa fjalor të vetin mund të përdorë një `tokenizer.json` të vendosur pranë tij.

## Çfarë nuk është kontrolluar
E gjithë kjo është testuar në **modele të vogla sintetike** (invariantët e tyre: cache-i barazohet me rillogaritjen, dritaret rrëshqitëse, K/V i përbashkët, rrugëzimi, ekspertët e kuantizuar, përgjigjet HTTP). **Asgjë nuk u krahasua me një skedar real Gemma 4.** Nëse përgjigjet e një skedari real duken gabim, ekzekutoni vetë `corbul serve FILE.gguf` dhe dërgoni daljen e tij; gjëja e parë për t'u kontrolluar është modeli rrëshqitës/global dhe tabelat RoPE.

## Ende të pambështetura
Jo ende: vëmendja, softmax dhe router-at e familjeve të modeleve të veta në GPU (mbeten në CPU; shkarkohen vetëm matricat e mëdha), shpejtësia në harduer real dhe HQQ me shkallë/zero të kuantizuara. Çdo arkitekturë tjetër e listuar këtu ekzekutohet si model i vetë nga GGUF ose nga një dosje safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), me shkarkim në GPU dhe rezervë në CPU; vetëm teste sintetike.
