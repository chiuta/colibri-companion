# Malpezaj lokaj modeloj (kontrolitaj 2026-11-17)

«Malpeza» signifas nur, ke la elŝuto komforte enpasas en 4/8/16/32 GB da RAM. Ĝi diras
nenion pri kvalito; neniu ordo ĉi tie estas komparmezuro. Fonto de vero:
`crates/core/src/light_models.rs`. Ĉiuj enskriboj funkcias per ajna OpenAI-kongrua
servilo (Ollama, llama.cpp, LM Studio) starigita en `server_url`; neniu estas en la
katalogo de colibri.

RAM-niveloj: minimumo = grandeco + 2 GB, komforta = 1,5 x grandeco + 2 GB, ĉirkaŭrondigite supren al
4/8/16/32.

| id | grandeco GB (malalta-alta presita) | kunteksto | licenco | minimuma / komforta RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**nenorma**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**nenorma**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Paĝoj de Ollama presas grandecan intervalon por ĉiu etikedo kaj neniam nomas la implicitan kvantigon,
do la niveloj uzas la altan limon. Nur LFM2.5 (Q4_K_M), gpt-oss (MXFP4) kaj OLMoE (README)
havas grandecon ligitan al unu nomita formato. La 7,5 GB de Gemma 4 E2B egalas la apartan
etikedon `e2b-mlx`; la paĝo ne diras, kiu variaĵo estas kiu.
Nemotron 3.5 Bolt E4B estas nur GPU-vLLM kaj neniam proponata de `for_ram`.

## Ne kontrolitaj (ne en la listo)
- Qwen3.5 2B: grandeco el Ollama legita, licenco de HF ne legebla (0.8B, 4B, 9B estas Apache-2.0).
- Granite 4.2 3B/8B/30B: la dokumentoj de IBM diras Apache 2.0, 128K, vokado de iloj; dato 25 Aug 2026 nur el duarangaj paĝoj; neniu grandeco en GB.
- MiMo-V2.6-Distill-Qwen-9B: originala karto de HF ne legebla; nur spegulo.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, sed neniu grandeco de GGUF nek jaro; neniu paĝo mencias «Mellum2.1».
- Nemotron 3.5 Bolt E4B: nur GPU-vLLM, ekskludita.
- Qwen3.8: Qwen publikigas neniun modelon sub 27B; empero-ai Qwen3.8-4B estas triaranga distilaĵo.
- Flint 40B-A2.5B kaj LFM3-VL-2B (linioj 252-253 de la README de colibri), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; etikedoj Gemma 4 QAT ne aperas en la paĝo de Ollama.
- Serĉo de eldonoj de sept-nov 2026 donis nur triarangajn rangajn paĝojn, neniu legita kiel primara.
- Ne malpezaj: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Fontoj
Ollama: bibliotekaj paĝoj de gemma4, qwen3.5, gpt-oss:20b. Modelkarto de Google Gemma 4
(ai.google.dev) kaj huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Ne trovitaj en iu ajn paĝo: monato de eldono de Gemma 4,
kunteksta longeco de gpt-oss, komandoj de llama.cpp (neniu elsendita).

## Agentoj (vokado de iloj, agenta kodado, longa kunteksto)

Kion Companion bezonas de modelo (legite en `chat.rs`, `mcp.rs`): MCP-iloj estas
proponataj kiel simpla teksto, fermita bloko `tool`, kiun la modelo povas skribi kaj
`mcp::parse_tool_request` analizas, do **neniu modelo bezonas la kampon `tools` de OpenAI**.
La modelo devas sekvi tiun formaton, flui per SSE kun `include_usage`, povas elsendi
`reasoning_content` aŭ tekston `<think>` (disigitan de `chat.rs`), kaj bezonas kuntekston por ĝis
5 rondoj de ila eligo. Partoj `image_url` gravas nur por vida uzo. Insigno
«tools» estas do helpa signo, ne postulo.

`for_agents(ram_gb)` redonas nur modelojn kun vokado de iloj dokumentita en primara
paĝo, uzante la saman regulon de enpaso kiel `for_ram`. Dokumentitaj fontoj:

| modelo | vokado de iloj (fonto) | agenta kodado | strukturita eligo |
|---|---|---|---|
| gpt-oss-20b | insigno `tools` de Ollama; «designed for agentic tasks» | nekontrolita | nekontrolita |
| gemma4 e2b / e4b / 12b / 26b-a4b | insigno `tools` de Ollama, «native function-calling support» | nekontrolita | nekontrolita |
| qwen3.5 0.8b / 4b | insigno `tools` de Ollama (familio) | nekontrolita | nekontrolita |
| lfm3-1.7b | karto de HF: «designed for local agents, tool calling» (XML-vokoj) | nekontrolita | karto de HF: «structured outputs» (nekontrolita kiel testo) |
| qwen3.5 9b | insigno `tools` de Ollama | nekontrolita | nekontrolita |
| lfm2.5-2.6b, olmoe-1b-7b | nekontrolita | nekontrolita | nekontrolita |

Ne en la agenta listo (neniu grandeco aŭ licenco en primara paĝo, aŭ ne lokaj):
- Devstral Small 2 24B: la dokumentoj de Mistral diras Apache 2.0, 256k, function-calling,
  structured outputs, 2025-12-09, sed la stato de la API estas Deprecated (retired
  2026-03-31) kaj neniu loka grandeco estas presita.
- Qwen3-Coder-30B-A3B: la karto de Qwen diras vokado de iloj kaj agenta kodado, 262,144
  kunteksto, sed presas nek licencon nek grandecon; la README de colibri en linio 209 listigas ĝin.
- Granite 4.2: la dokumentoj de IBM dokumentas vokadon de iloj kaj 128K kuntekston, neniu grandeco.
- MiMo-distilaĵo, Mellum2 (agenta kodado asertita nur en nelegitaj paĝoj),
  Nemotron 3.5 Bolt (nur vLLM).

Limoj: malgrandaj modeloj vokas ilojn malfidinde, kaj insigno diras, ke la babila ŝablono
subtenas ilojn, ne ke la modelo elektas bone. Nenio ĉi tie estis rulita kontraŭ la
fluoj de Companion.

## Rekontrolo 2026-11-17 (plena katalogo)
Relegite hodiaŭ: Ollama gemma4 (ĉiuj grandecoj/kuntekstoj kongruas), qwen3.5 (grandecoj, insignoj; la paĝo nomas neniun licencon), gpt-oss:20b (14 GB, tools, Apache 2.0, neniu kunteksto); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentoj de IBM Granite 4.2.
Korektite: kunteksto de LFM2.5 (131,072, estis «ne deklarita»); vokado de iloj de LFM3 nun dokumentita; Qwen3.5 9B aldonita.
Ne relegite: OLMoE (ciferoj el README), licenco de Gemma 4 E2B/E4B/26B (familia karto legita pli frue; karto de 12B legita hodiaŭ), grandeco de GGUF de LFM3, grandeco Q4_K_M de LFM2.5 (paĝo de HF nur ligas), monatoj de eldono (neniu primara paĝo presas ilin; la 27 Oct de LFM3 venas el resumo).
La paĝoj de Ollama gemma4, qwen3.5 kaj gpt-oss presas neniun licencon; licencoj venas el la kartoj de HF/Google.
