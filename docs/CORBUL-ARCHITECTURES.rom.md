# Modelja so corbul startil thaj colibri na

Companion startil **corbul**, lesko korkoro motori, vaš sako GGUF so colibri ni šaj te importil. Katar alpha.18 džal **direkto** kote vaš e familije tele, bi jekh importipen so phagel angluno.

## So startil corbul
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), andar jekh `.gguf`: attention mixto sliding thaj global, baripena le koposkere pe layer, čabi hasnisarde sar valori pe e global layerurja, RoPE proporcionalo, K/V jekhe ande e paluni layerurja, embeddings pe layer, o dense MLP paš e routed experts, soft-capping le paluno logit.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, andar jekh `.gguf`: LayerNorm, QKV phandlo vaj avrijal, pozicije learned / rotary / ALiBi, residual paralelo. Probime numa pe tikne sintetike modelja. OPT naj les GGUF konvertisaripen.
- **DeepSeek-V2/V3 thaj Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (dense thaj MoE)**, andar jekh `.gguf`, sako peskere modelesa thaj i GPU vaš attention, dense layerurja thaj experts. Ramome andar e publikisarde arhitekture; e nava le tensorengere thaj le čabengere džan pale mi genipen le konvertoreskoro so si jekhe, thaj **ni si dikhle pe čače fišierja**.
- **`corbul scan [FOLDER…]`** arakhel e `.gguf` modelja pe jekh disko vaj foldero thaj ramol, vaš sako fišieri, so phenel o header (arhitektura, mer, kvantizacija, kontekst, experts, chat template, tool calls), te corbul startil les, te ačhel ande i memorija thaj i grafikani karta kale kompjuterosko, thaj jekh **kalkulisardo** sigipen le dekodiripnaskoro ande tokens/s pe procesori thaj pe GPU. E fakturja le fišierosko si exakte; e sigipena avena andar jekh modeli le memorijakere banda (i banda le procesoroskiri si merisardi pe than, kodi jekha karta andar jekh tabela pe nav) thaj naj merire. I isto informacija avel tela sako fišieri ando prozori Modelja.
- **DBRX, Phi-3.5-MoE**, andar jekh `.gguf` (peskoro modeli, routed experts genle pe sako token). Phi-3.5-MoE hasnisarel numa e kurze rope factors, vaš kodo e konteksturja pale 4096 si dži akana na scalisarde. Numa sintetike testura.
- **gpt-oss (20B, 120B)**, andar jekh `.gguf` (vi MXFP4 experts): attention sinks, sliding window, YaRN, clamped expert activation. Probime numa pe tikne sintetike modelja. **GraniteMoE, GLM-4.5/4.6 MoE**: vi andar `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama thaj Mistral, Qwen thaj e aver mixture-of-experts familije so o motori sas les dži akana.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurrent thaj hibride).

`corbul serve MODEL` javapil pe `/health`, `/v1/models`, `/v1/chat/completions` thaj `/v1/completions` (vi streaming) le chat template le modeleskoro korkoro, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` thaj `seed`. Jekh vakeripen so džal majdur le anglunesa ni genel pale lesko istorija.

## So ni kerel vaš kala modelja
Tool calls, structured output, but javapa pe jekh manglipen, embeddings, pachetura le kontekstosko (Companion pale hasnisarel o normalo chat), input le slikengo, but modelja jekhe vaktesa. Gemma 4 genel pe numa andar `.gguf`, na andar folderurja safetensors. Jekh GGUF bi peskoro vokabulari šaj te hasnisarel jekh `tokenizer.json` thodo paš leste.

## So ni si dikhlo
Sa kada si probime pe **tikne sintetike modelja** (peskere invariantura: o caching si jekh le pale kalkulisaripnaha, e sliding windows, o K/V jekhe, o routing, e experts kvantizisarde, e HTTP javapa). **Khanči ni sas paraleli le jekhe čače Gemma 4 fišierosa.** Te e javapa jekhe čače fišierosko dikhen pe bišukar, startin korkoro `corbul serve FILE.gguf` thaj bičh lesko output; o jekhto so te dikhes si o pattern sliding/global thaj e tabele le RoPE.

## Dži akana ni suportisardo
Dži akana na: attention, softmax thaj e routerurja le familijengere le peskere modelengere pe GPU (ačhen pe procesori; numa e bare matrici si bičhade avri), o sigipen pe čačo hardware, thaj HQQ le skalenca/zero-nenca kvantizisarde. Sako aver arhitektura so si pe kala lista startil pe sar peskoro modeli andar GGUF vaj andar jekh foldero safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), le GPU offload thaj CPU fall-back; numa sintetike testura.
