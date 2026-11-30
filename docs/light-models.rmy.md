# Ušore lokale modelura (dikhle 2026-11-17)

"Ušoro" phenel numa so o telejaribe ačhel lašes ando 4/8/16/32 GB RAM. Na phenel khanči pala e kvalitate; nijekh rendo adaj na si benchmark. O ćaćo than: `crates/core/src/light_models.rs`. Sa e butja kerenbuti prin sako OpenAI-compatible server (Ollama, llama.cpp, LM Studio) čhuvdo ando `server_url`; nijekh na si ando colibri-ko katalogo.

RAM tieri: minimum = baripa + 2 GB, ašado = 1.5 x baripa + 2 GB, ćhido opre dži ke 4/8/16/32.

| id | baripa GB (tikno-baro ćhindo) | context | licenca | min / ašado RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**non-standard**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**non-standard**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

E Ollama-ko phurde ćhinen jekh intervalo le barimaske pala sako tag thaj ni kana na phenen e kvantizacia save si ćerto, azbaš e tieri len o baro agor. Numa LFM2.5 (Q4_K_M), gpt-oss (MXFP4) thaj OLMoE (README) si le jekh baripa phandli le jekhe anavesko formatosa. E 7.5 GB le Gemma 4 E2B-eski si jekh le avera `e2b-mlx` tag-esa; e phurd na phenel save variant si savo.
Nemotron 3.5 Bolt E4B si numa GPU-vLLM thaj `for_ram` ni kana na del les.

## Na si verifikuime (na si ande lista)
- Qwen3.5 2B: baripa katar Ollama genli, HF licenca na šaj te genelpe (0.8B, 4B, 9B si Apache-2.0).
- Granite 4.2 3B/8B/30B: IBM-ske dokumenti phenen Apache 2.0, 128K, tool calling; e data 25 Aug 2026 numa katar dujto-rendo phurde; bi GB baripa.
- MiMo-V2.6-Distill-Qwen-9B: e ćaći HF kartica na šaj te genelpe; numa mirror.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, ali bi GGUF baripa vaj berš; nijekh phurd na phenel "Mellum2.1".
- Nemotron 3.5 Bolt E4B: numa GPU-vLLM, avri ćhido.
- Qwen3.8: Qwen na publikinel nijekh model tele 27B; empero-ai Qwen3.8-4B si jekh distill le trito rigako.
- Flint 40B-A2.5B thaj LFM3-VL-2B (colibri README rindura 252-253), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; e Gemma 4 QAT tag-ura na dikhenpe pe e Ollama-ki phurd.
- Jekh rodiben pala e relizi katar Sept-Nov 2026 anda numa phurde le rankingenge katar o trito rig, nijekh na genlo sar primaro.
- Na si ušoro: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Sursi
Ollama: e library phurde gemma4, qwen3.5, gpt-oss:20b. Google Gemma 4 model card
(ai.google.dev) thaj huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Na arakhlo pe nijekh phurd: e čhon
le Gemma 4 relizakiri, e context-ko baripa le gpt-oss-esko, llama.cpp komandi (nijekh na si dime).

## Agentura (tool calling, agentic coding, lungo context)

So kamel o Companion katar jekh model (genlo ande `chat.rs`, `mcp.rs`): e MCP instrumentura si
dine sar sasto lilvaro, jekh fenced `tool` blok so o model šaj te ramol thaj so
`mcp::parse_tool_request` genavel, **ke nijekh model na kamel o OpenAI `tools` than**.
O model si te džal pala kodo formato, te del o stream prin SSE le `include_usage`-sa, šaj te del
`reasoning_content` vaj `<think>` lilvaro (xalavdo katar `chat.rs`), thaj kamel context dži ke
5 ture le instrumentongere rezultatenge. E `image_url` kotora si ćerto numa pala o dikhibe le fotografijenge. Jekh
"tools" badge si adaleske jekh ažutipe, na jekh nevoja.

`for_agents(ram_gb)` anel numa e modelura save si tool calling dokumentuime pe jekh primaro
phurd, le kodole ašade rukenca sar `for_ram`. Dokumentuime sursi:

| model | tool calling (sursa) | agentic coding | structured output |
|---|---|---|---|
| gpt-oss-20b | Ollama `tools` badge; "designed for agentic tasks" | unverified | unverified |
| gemma4 e2b / e4b / 12b / 26b-a4b | Ollama `tools` badge, "native function-calling support" | unverified | unverified |
| qwen3.5 0.8b / 4b | Ollama `tools` badge (family) | unverified | unverified |
| lfm3-1.7b | HF card: "designed for local agents, tool calling" (XML calls) | unverified | HF card: "structured outputs" (unverified as a test) |
| qwen3.5 9b | Ollama `tools` badge | unverified | unverified |
| lfm2.5-2.6b, olmoe-1b-7b | unverified | unverified | unverified |

Na si ande lista le agenturenge (bi baripa vaj licenca pe primaro phurd, vaj na si lokalo):
- Devstral Small 2 24B: e Mistral-ske dokumenti phenen Apache 2.0, 256k, function-calling,
  structured outputs, 2025-12-09, ali e API status si Deprecated (ćhido avri
  2026-03-31) thaj nijekh lokalo baripa na si ćhindo.
- Qwen3-Coder-30B-A3B: e Qwen kartica phenel tool calling thaj agentic coding, 262,144
  context, ali na ćhinel licenca vaj baripa; o colibri README rindo 209 phenel les.
- Granite 4.2: IBM-ske dokumenti dokumentuin tool calling thaj 128K context, bi baripa.
- MiMo distill, Mellum2 (agentic coding phendo numa pe phurde na genle),
  Nemotron 3.5 Bolt (numa vLLM).

Limiti: e tikne modelura akharen e instrumentura bi pačiv, thaj jekh badge phenel ke o chat template
džanel instrumentura, na ke o model alosarel lašes. Khanči adaj na si ćelo pe e flowura le Companion-ske.

## Re-check 2026-11-17 (sasto katalogo)
Genlo palpale adadives: Ollama gemma4 (sa e baripa/contexturi si jekh), qwen3.5 (baripa, badge; e phurd na phenel licenca), gpt-oss:20b (14 GB, tools, Apache 2.0, bi context); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; IBM Granite 4.2 dokumenti.
Ladži: LFM2.5 context (131,072, sas "na phendo"); LFM3 tool calling akana si dokumentuime; Qwen3.5 9B si thodo.
Na genle palpale: OLMoE (README ginavipa), Gemma 4 E2B/E4B/26B licenca (e familiake kartica genli maj anglal; e 12B kartica genli adadives), LFM3 GGUF baripa, LFM2.5 Q4_K_M baripa (e HF phurd dolpe numa linkura), relizengere čhona (nijekh primaro phurd na ćhinel len; e 27 Oct le LFM3-ske avel katar jekh roundup).
E Ollama phurde gemma4, qwen3.5 thaj gpt-oss na ćhinen licenca; e licenci avenpe katar e HF/Google kartici.
