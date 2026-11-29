# Ušore lokale modelja (dikhle 2026-11-17)

„Ušoro” phenel numa kaj o ladinipen ačhel lokhes ande 4/8/16/32 GB RAM. Ni phenel khanči vaš i kvaliteta; khonikor o ordine kate naj benchmark. O izvori le čačipnasko: `crates/core/src/light_models.rs`. Sa e thana keren buči prekal sako OpenAI-kompatibilo server (Ollama, llama.cpp, LM Studio) so si thodo ande `server_url`; khonikor naj ando katalogo le colibri.

Nivelura RAM: minimum = mer + 2 GB, lokhes = 1.5 x mer + 2 GB, zaokruženo opral pe 4/8/16/32.

| id | mer GB (tikno-baro ramome) | kontekst | licenca | min / lokhes RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**naj standardno**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**naj standardno**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, phuro 2024) | 7 (int8 konvertisardo) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

(n/s = naj phendo.) E pagine Ollama ramon jekh rajon le merengo vaš sako tag thaj khonikor ni phenen i implicito kvantizacija, vaš kodo e nivelura hasnisaren o baro agor. Numa LFM2.5 (Q4_K_M), gpt-oss (MXFP4) thaj OLMoE (README) si le jekh mer phandlo le jekhe phendo formatosa. E 7.5 GB le Gemma 4 E2B si jekh le separato tag `e2b-mlx`; i pagina ni phenel save varianta si save.
Nemotron 3.5 Bolt E4B si numa GPU-vLLM thaj khonikor ni si dino le `for_ram`.

## Ni verifikisardo (naj ande lista)
- Qwen3.5 2B: o mer le Ollama genlo, i licenca HF ni sas lašes te genel pe (0.8B, 4B, 9B si Apache-2.0).
- Granite 4.2 3B/8B/30B: e dokumentura IBM phenen Apache 2.0, 128K, tool calling; i data 25 Aug 2026 numa andar sekundare pagine; naj mer ande GB.
- MiMo-V2.6-Distill-Qwen-9B: i originali karta HF ni sas lašes te genel pe; numa jekh mirror.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, ali naj mer GGUF vaj bršno; khonik pagina ni phenel „Mellum2.1”.
- Nemotron 3.5 Bolt E4B: numa GPU-vLLM, čhido avri.
- Qwen3.8: Qwen ni publikil khonikor modeli tela 27B; empero-ai Qwen3.8-4B si jekh distill le trito rigako.
- Flint 40B-A2.5B thaj LFM3-VL-2B (riga 252-253 andar README le colibri), PLaMo 3 Translate, Phi-4-mini, Granite 4.1, Bonsai 2; e tagurja Gemma 4 QAT na avena pe i pagina Ollama.
- Jekh rodipen vaš e lansaripena Sept-Nov 2026 del numa pagine le trito rigako le klasifikacijengere, khonik genlo sar jekhto izvori.
- Naj ušore: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Izvora
Ollama: e pagine le bibliotekako gemma4, qwen3.5, gpt-oss:20b. I karta le modeleski Google Gemma 4 (ai.google.dev) thaj huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B. huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Ni arakhlo pe khonik pagina: o kurko le lansaripnaskoro le Gemma 4, o lungipen le kontekstosko le gpt-oss, komande le llama.cpp (khonikor ni sas ramome).

## Agentura (tool calling, agentic coding, lungo kontekst)

So trebul le Companion katar jekh modeli (genlo ande `chat.rs`, `mcp.rs`): e MCP instrumentura si dine sar uje teksto, jekh phandlo bloko `tool` so o modeli šaj te ramol thaj `mcp::parse_tool_request` parsil les, vaš kodo **khonikor modeli ni trebul o thano `tools` le OpenAI**. O modeli mešarel te džal pale kova format, te del streaming prekal SSE le `include_usage`, šaj te del `reasoning_content` vaj teksto `<think>` (tavlo le `chat.rs`), thaj trebul kontekstosko vaš dži ko 5 runde le tool output. E kotora `image_url` si važna numa vaš o dikhipen. Jekh badge „tools” si vaš kodo jekh lašo semno, na jekh nevoja.

`for_agents(ram_gb)` irinel numa e modelja le tool callingosa dokumentisardo pe jekh primarno pagina, le isto regula le sigurančako sar `for_ram`. Dokumentisarde izvora:

| modeli | tool calling (izvori) | agentic coding | structured output |
|---|---|---|---|
| gpt-oss-20b | badge Ollama `tools`; „designed for agentic tasks” | ni verifikisardo | ni verifikisardo |
| gemma4 e2b / e4b / 12b / 26b-a4b | badge Ollama `tools`, „native function-calling support” | ni verifikisardo | ni verifikisardo |
| qwen3.5 0.8b / 4b | badge Ollama `tools` (familija) | ni verifikisardo | ni verifikisardo |
| lfm3-1.7b | karta HF: „designed for local agents, tool calling” (XML calls) | ni verifikisardo | karta HF: „structured outputs” (ni verifikisardo sar test) |
| qwen3.5 9b | badge Ollama `tools` | ni verifikisardo | ni verifikisardo |
| lfm2.5-2.6b, olmoe-1b-7b | ni verifikisardo | ni verifikisardo | ni verifikisardo |

Naj ande lista le agenturengiri (naj mer vaj licenca pe jekh primarno pagina, vaj naj lokalo):
- Devstral Small 2 24B: e dokumentura Mistral phenen Apache 2.0, 256k, function-calling, structured outputs, 2025-12-09, ali o status le API si Deprecated (čhido avri 2026-03-31) thaj naj lokalo mer ramome.
- Qwen3-Coder-30B-A3B: i karta Qwen phenel tool calling thaj agentic coding, 262,144 kontekst, ali ni ramol licenca vaj mer; o README le colibri (riga 209) kataloginel les.
- Granite 4.2: e dokumentura IBM dokumentin tool calling thaj 128K kontekst, naj mer.
- MiMo distill, Mellum2 (agentic coding phendo numa pe pagine so ni sas genle), Nemotron 3.5 Bolt (numa vLLM).

Limiturja: e tikne modelja kikaren e instrumentura bi pačipen, thaj jekh badge phenel kaj o chat template suportil e instrumentura, na kaj o modeli alosarel lašes. Khanči katar kada ni sas startisardo pe e flowurja le Companion.

## Pale-dikhipen 2026-11-17 (o sasto katalogo)
Pale genle avdive: Ollama gemma4 (sa e merura/konteksturja si jekh), qwen3.5 (merura, badgeurja; i pagina ni phenel licenca), gpt-oss:20b (14 GB, tools, Apache 2.0, bi kontekst); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; e dokumentura IBM Granite 4.2.
Pharuvde: o kontekst le LFM2.5 (131,072, sas „naj phendo”); tool calling le LFM3 akana dokumentisardo; Qwen3.5 9B thodo.
Ni sas pale genle: OLMoE (cifre andar README), licenca Gemma 4 E2B/E4B/26B (i karta le familijako genli maj anglal; i karta 12B genli avdive), mer GGUF le LFM3, mer Q4_K_M le LFM2.5 (i pagina HF dei numa linkurja), e kurke le lansaripnaskere (khonik primarno pagina ni ramol len; o 27 Oct le LFM3 avel andar jekh roundup).
E pagine Ollama gemma4, qwen3.5 thaj gpt-oss ni ramon licenca; e licence avena andar e kartele HF/Google.
