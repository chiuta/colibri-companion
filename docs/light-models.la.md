# Exemplaria localia levia (verificata 2026-11-17)

“Levia” solum significat depositionem in 4/8/16/32 GB RAM commode capi. De qualitate nihil dicit; nullus ordo hic est mensura comparationis. Fons veritatis: `crates/core/src/light_models.rs`. Omnes ingressus per quemvis servitorem OpenAI-compatibilem (Ollama, llama.cpp, LM Studio) in `server_url` positum currunt; nullus in catalogo colibri est.

Gradus RAM: minimum = magnitudo + 2 GB, commodum = 1.5 x magnitudo + 2 GB, sursum ad 4/8/16/32 rotundata.

| id | magnitudo GB (infima-summa impressa) | contextus | licentia | RAM min. / commoda |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**non norma**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**non norma**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Paginae Ollama spatium magnitudinis per tag imprimunt et quantisationem ex defectu numquam nominant, itaque gradus summo fine utuntur. Solum LFM2.5 (Q4_K_M), gpt-oss (MXFP4) et OLMoE (README) magnitudinem ad unum formatum nominatum ligatam habent. 7.5 GB Gemma 4 E2B aequat tag separatum `e2b-mlx`; pagina non dicit quae varians sit quae.
Nemotron 3.5 Bolt E4B solum GPU-vLLM est et numquam a `for_ram` offertur.

## Non verificata (non in indice)
- Qwen3.5 2B: magnitudo Ollama lecta, licentia HF non legibilis (0.8B, 4B, 9B sunt Apache-2.0).
- Granite 4.2 3B/8B/30B: documenta IBM dicunt Apache 2.0, 128K, vocationem instrumentorum; dies 25 Aug 2026 solum ex paginis secundariis; nulla magnitudo GB.
- MiMo-V2.6-Distill-Qwen-9B: charta HF originalis non legibilis; solum speculum.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, sed nulla magnitudo GGUF nec annus; nulla pagina “Mellum2.1” nominat.
- Nemotron 3.5 Bolt E4B: solum GPU-vLLM, exclusum.
- Qwen3.8: Qwen nullum exemplar sub 27B publicat; empero-ai Qwen3.8-4B est distillatio tertiae partis.
- Flint 40B-A2.5B et LFM3-VL-2B (lineae 252-253 README colibri), PLaMo 3 Translate, Phi-4-mini, Granite 4.1, Bonsai 2; tags QAT Gemma 4 in pagina Ollama non apparent.
- Quaestio emissionum Sept-Nov 2026 solum paginas ordinationis tertiae partis reddidit, nullam ut primariam lectam.
- Non levia: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Fontes
Ollama: paginae bibliothecae gemma4, qwen3.5, gpt-oss:20b. Charta exemplaris Google Gemma 4 (ai.google.dev) et huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B. huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). In nulla pagina inventa: mensis emissionis Gemma 4, longitudo contextus gpt-oss, mandata llama.cpp (nulla emissa).

## Agentia (vocatio instrumentorum, codificatio agentica, contextus longus)

Quid Companion ab exemplari requirat (in `chat.rs`, `mcp.rs` lectum): instrumenta MCP ut textus simplex offeruntur, frustum septum `tool` quod exemplar scribere potest et `mcp::parse_tool_request` parsit, itaque **nullum exemplar agro OpenAI `tools` eget**. Exemplar illam formam sequi debet, per SSE cum `include_usage` fluere, `reasoning_content` vel textum `<think>` emittere potest (a `chat.rs` divisum), et contextu eget pro usque ad 5 circuitus exitus instrumentorum. Partes `image_url` solum pro usu visionis pertinent. Insigne “tools” igitur est signum utile, non requisitum.

`for_agents(ram_gb)` solum exemplaria reddit cum vocatione instrumentorum in pagina primaria documentata, eadem regula capiendi qua `for_ram`. Fontes documentati:

| exemplar | vocatio instrumentorum (fons) | codificatio agentica | exitus structuratus |
|---|---|---|---|
| gpt-oss-20b | insigne Ollama `tools`; “designed for agentic tasks” | non verificatum | non verificatum |
| gemma4 e2b / e4b / 12b / 26b-a4b | insigne Ollama `tools`, “native function-calling support” | non verificatum | non verificatum |
| qwen3.5 0.8b / 4b | insigne Ollama `tools` (familia) | non verificatum | non verificatum |
| lfm3-1.7b | charta HF: “designed for local agents, tool calling” (vocationes XML) | non verificatum | charta HF: “structured outputs” (non verificatum ut probatio) |
| qwen3.5 9b | insigne Ollama `tools` | non verificatum | non verificatum |
| lfm2.5-2.6b, olmoe-1b-7b | non verificatum | non verificatum | non verificatum |

Non in indice agentium (nulla magnitudo vel licentia in pagina primaria, vel non locale):
- Devstral Small 2 24B: documenta Mistral dicunt Apache 2.0, 256k, function-calling, structured outputs, 2025-12-09, sed status API est Deprecated (retired 2026-03-31) et nulla magnitudo localis imprimitur.
- Qwen3-Coder-30B-A3B: charta Qwen dicit vocationem instrumentorum et codificationem agenticam, 262,144 contextus, sed nullam licentiam vel magnitudinem imprimit; README colibri linea 209 id recensat.
- Granite 4.2: documenta IBM vocationem instrumentorum et contextum 128K documentant, nulla magnitudo.
- MiMo distill, Mellum2 (codificatio agentica solum in paginis non lectis asserta), Nemotron 3.5 Bolt (solum vLLM).

Limites: exemplaria parva instrumenta incerte vocant, et insigne dicit exemplar colloquii instrumenta sustinere, non quod exemplar bene eligat. Nihil hic in fluxibus Companion probatum est.

## Iterata verificatio 2026-11-17 (catalogus plenus)
Hodie iterum lecta: Ollama gemma4 (omnes magnitudines/contextus congruunt), qwen3.5 (magnitudines, insignia; pagina nullam licentiam nominat), gpt-oss:20b (14 GB, tools, Apache 2.0, nullus contextus); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; documenta IBM Granite 4.2.
Correcta: contextus LFM2.5 (131,072, erat “not stated”); vocatio instrumentorum LFM3 nunc documentata; Qwen3.5 9B additum.
Non iterum lecta: OLMoE (numeri README), licentia Gemma 4 E2B/E4B/26B (charta familiae prius lecta; charta 12B hodie lecta), magnitudo GGUF LFM3, magnitudo LFM2.5 Q4_K_M (pagina HF solum nectit), menses emissionis (nulla pagina primaria eos imprimit; 27 Oct LFM3 ex collectione venit).
Paginae Ollama gemma4, qwen3.5 et gpt-oss nullam licentiam imprimunt; licentiae ex chartis HF/Google veniunt.
