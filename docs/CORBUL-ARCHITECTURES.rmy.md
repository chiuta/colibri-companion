# Modelura save ćelel corbul thaj colibri na

Companion startinel **corbul**, peskri motorka, pala sako GGUF save colibri na šaj te importinel. Dži katar alpha.18 džal odoj **direkt** pala e familie tele, bi jekh importo save našalol anglal.

## So ćelel corbul
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), katar jekh `.gguf`: mixime sliding thaj global attention, head baripa pala sako layer, keys folosime sar values pe global layer-a, proportional RoPE, shared K/V ande e palutne layer-a, embeddings pala sako layer, o dense MLP paše uti e routed experts, e agoresko logit soft-capping.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, katar jekh `.gguf`: LayerNorm, fused vaj separate QKV, sikhlo / rotary / ALiBi pozicie, parallel residual. Probime numa pe tikne sintetike modelura. OPT na si le GGUF konversia.
- **DeepSeek-V2/V3 thaj Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (dense thaj MoE)**, katar jekh `.gguf`, sakone peskro model thaj e GPU pala attention, dense layer-a thaj experts. Ramome katar e publikime arhitekturi; e anava le tensorengere thaj le key-urenge džan pala mro genibe le normale konvertorenge thaj **na si dikhle pe ćaće fișierura**.
- **`corbul scan [FOLDER…]`** arakhel e `.gguf` modelura pe jekh drive vaj dosar thaj ćhinel, pala sako fișieri, so phenel o header (arhitektura, baripa, kvantizacia, context, experts, chat template, tool calls), te corbul ćelel les, te ašavel ando memorie thaj ando graphics card le kompjuteroskoro, thaj jekh **kalkulimi** viteza le decoding-esko ando tokens/s pe CPU thaj pe GPU. E faktura le fișierosko si ćaće; e vitezi avenpe katar jekh memory-bandwidth model (e CPU bandwidth si ćhindi pe than, e le cardosko katar jekh tabela pala anav) thaj na si ćhindi ćaćes. E isti informacie ikjalen tele sako fișieri ande o prozoro Models.
- **DBRX, Phi-3.5-MoE**, katar jekh `.gguf` (peskro model, routed experts genle pala sako token). Phi-3.5-MoE folosinel numa e ćikne rope faktura, aleske e contexturi pašal 4096 na si skalime dži akana. Numa sintetike testi.
- **gpt-oss (20B, 120B)**, katar jekh `.gguf` (le MXFP4 experts): attention sinks, sliding window, YaRN, clamped expert activation. Probime numa pe tikne sintetike modelura. **GraniteMoE, GLM-4.5/4.6 MoE**: ni lenca katar `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama thaj Mistral, Qwen thaj e avere mixture-of-experts familie save e motorka sas dži akana.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurrent thaj hybrid).

`corbul serve MODEL` del rezposta pe `/health`, `/v1/models`, `/v1/chat/completions` thaj `/v1/completions` (ni streaming) le modelosko peskro chat template, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` thaj `seed`. Jekh vorba save kontinuinel e anglali na genel pale peski istoria.

## So na kerel pala kala modelura
Tool calls, structured output, but rezposta pala jekh mangipe, embeddings, context packs (Companion atunči folosinel o normalo chat), fotografia sar input, but modelura ande jekh vaxt. Gemma 4 si genlo numa katar `.gguf`, na katar safetensors dosarura. Jekh GGUF bi peskro vocabulary šaj te folosinel jekh `tokenizer.json` ćhido paše uti lesko.

## So na si dikhlo
Sa kodo si probime pe **tikne sintetike modelura** (lengere peskre invarianti: cache-ingo si jekh le kalkulimaske pale, sliding windows, shared K/V, routing, kvantizime experts, e HTTP rezpoze). **Khanči na sas paćalo le jekhe ćaće Gemma 4 fișierosa.** Te e rezpoze jekhe ćaće fișierosko dikhen nalašes, ćel korkoro `corbul serve FILE.gguf` thaj bičhal lesko output; o angluno so si te dikhes si o sliding/global rendo thaj e RoPE tabeli.

## Ni akana na si kerdo
Na si kerdo dži akana: attention, softmax thaj routers le peskre modelengere familienge pe GPU (ačhen pe CPU; numa e bară matrici si bičhade), viteza pe ćaći hardware, thaj HQQ le kvantizime scales/zeros. Sako aver arhitektura ande kaja lista ćelel sar peskro model katar GGUF vaj katar jekh safetensors dosar (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), le GPU offload thaj CPU fall-back; numa sintetike testi.
