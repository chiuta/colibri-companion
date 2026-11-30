# Malpezaj lokaj modeloj (kontrolite 2026-11-17)

"Malpeza" signifas nur, ke la elŝuto komforte enkapas en 4/8/16/32 GB da RAM. Ĝi diras
nenion pri kvalito; neniu ordo ĉi tie estas komparnormo. Fonto de vero:
`crates/core/src/light_models.rs`. Ĉiuj eroj funkcias per iu ajn OpenAI-kongrua
servilo (Ollama, llama.cpp, LM Studio) agordita en `server_url`; neniu estas en la
katalogo de colibri.

RAM-niveloj: minimumo = grando + 2 GB, komforta = 1.5 x grando + 2 GB, rondigite supren al
4/8/16/32.

| id | grando GB (malalta-alta presita) | kunteksto | licenco | min / komforta RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**nenorma**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**nenorma**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, heredaĵo 2024) | 7 (int8 konvertita) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Paĝoj de Ollama presas grandan amplekson por ĉiu etikedo kaj neniam nomas la defaŭltan
kvantigon, tial la niveloj uzas la altan finon. Nur LFM2.5 (Q4_K_M), gpt-oss (MXFP4) kaj OLMoE (README)
havas grandon ligitan al unu nomita formato. La 7.5 GB de Gemma 4 E2B egalas al la aparta
etikedo `e2b-mlx`; la paĝo ne diras, kiu variaĵo estas kiu.
Nemotron 3.5 Bolt E4B funkcias nur per GPU-vLLM kaj neniam estas proponata de `for_ram`.

## Ne kontrolitaj (ne en la listo)
- Qwen3.5 2B: grando de Ollama legita, licenco de HF ne legebla (0.8B, 4B, 9B estas Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentoj de IBM diras Apache 2.0, 128K, voko de iloj; dato 25 Aug 2026 nur el duarangaj paĝoj; neniu grando en GB.
- MiMo-V2.6-Distill-Qwen-9B: originala karto de HF ne legebla; nur spegulo.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, sed neniu grando de GGUF nek jaro; neniu paĝo mencias "Mellum2.1".
- Nemotron 3.5 Bolt E4B: nur GPU-vLLM, ekskludita.
- Qwen3.8: Qwen publikigas neniun modelon sub 27B; Qwen3.8-4B de empero-ai estas triaparta distilaĵo.
- Flint 40B-A2.5B kaj LFM3-VL-2B (linioj 252-253 de la README de colibri), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; etikedoj Gemma 4 QAT ne aperas sur la paĝo de Ollama.
- Serĉo pri eldonoj de Sept-Nov 2026 donis nur triapartajn rangajn paĝojn, neniun legitan kiel primaran.
- Ne malpezaj: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Fontoj
Ollama: bibliotekaj paĝoj gemma4, qwen3.5, gpt-oss:20b. Modelkarto de Google Gemma 4
(ai.google.dev) kaj huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Ne trovite sur iu paĝo: eldona monato
de Gemma 4, kunteksta longo de gpt-oss, komandoj de llama.cpp (neniu eligita).

## Agentoj (voko de iloj, agenta kodado, longa kunteksto)

Kion Companion bezonas de modelo (legite en `chat.rs`, `mcp.rs`): MCP-iloj estas
proponataj kiel simpla teksto, enmarkita bloko `tool`, kiun la modelo povas skribi kaj
kiun `mcp::parse_tool_request` analizas, do **neniu modelo bezonas la kampon `tools` de OpenAI**.
La modelo devas sekvi tiun formaton, fluigi per SSE kun `include_usage`, povas eligi
`reasoning_content` aŭ tekston `<think>` (disigatan de `chat.rs`), kaj bezonas kuntekston por ĝis
5 rondoj de ilaj eligoj. Partoj `image_url` gravas nur por vida uzo. Insigno
"tools" estas do helpa signo, ne postulo.

`for_agents(ram_gb)` redonas nur modelojn kun voko de iloj dokumentita en primara
paĝo, uzante la saman taŭgo-regulon kiel `for_ram`. Dokumentitaj fontoj:

| modelo | voko de iloj (fonto) | agenta kodado | strukturita eligo |
|---|---|---|---|
| gpt-oss-20b | insigno `tools` de Ollama; "designed for agentic tasks" | nekontrolita | nekontrolita |
| gemma4 e2b / e4b / 12b / 26b-a4b | insigno `tools` de Ollama, "native function-calling support" | nekontrolita | nekontrolita |
| qwen3.5 0.8b / 4b | insigno `tools` de Ollama (familio) | nekontrolita | nekontrolita |
| lfm3-1.7b | karto de HF: "designed for local agents, tool calling" (XML-vokoj) | nekontrolita | karto de HF: "structured outputs" (nekontrolita kiel testo) |
| qwen3.5 9b | insigno `tools` de Ollama | nekontrolita | nekontrolita |
| lfm2.5-2.6b, olmoe-1b-7b | nekontrolita | nekontrolita | nekontrolita |

Ne en la agenta listo (neniu grando aŭ licenco sur primara paĝo, aŭ ne lokaj):
- Devstral Small 2 24B: dokumentoj de Mistral diras Apache 2.0, 256k, voko de funkcioj,
  strukturitaj eligoj, 2025-12-09, sed la stato de la API estas Deprecated (retirita
  2026-03-31) kaj neniu loka grando estas presita.
- Qwen3-Coder-30B-A3B: la karto de Qwen diras voko de iloj kaj agenta kodado, 262,144
  kunteksto, sed presas nek licencon nek grandon; la README de colibri, linio 209, ĝin listigas.
- Granite 4.2: dokumentoj de IBM dokumentas vokon de iloj kaj kuntekston 128K, neniu grando.
- MiMo-distilaĵo, Mellum2 (agenta kodado asertita nur sur nelegitaj paĝoj),
  Nemotron 3.5 Bolt (nur vLLM).

Limoj: etaj modeloj vokas ilojn malfidinde, kaj insigno diras, ke la babila ŝablono
subtenas ilojn, ne ke la modelo elektas bone. Nenio ĉi tie estis provita kontraŭ la
fluoj de Companion.

## Rekontrolo 2026-11-17 (plena katalogo)
Relegite hodiaŭ: Ollama gemma4 (ĉiuj grandoj/kuntekstoj kongruas), qwen3.5 (grandoj, insignoj; la paĝo nomas neniun licencon), gpt-oss:20b (14 GB, tools, Apache 2.0, neniu kunteksto); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentoj de IBM Granite 4.2.
Korektite: kunteksto de LFM2.5 (131,072, estis "ne deklarita"); voko de iloj de LFM3 nun dokumentita; Qwen3.5 9B aldonita.
Ne relegite: OLMoE (cifereroj de README), licenco de Gemma 4 E2B/E4B/26B (familia karto legita pli frue; karto 12B legita hodiaŭ), grando de GGUF de LFM3, grando Q4_K_M de LFM2.5 (HF-paĝo nur ligas), eldonaj monatoj (neniu primara paĝo presas ilin; la 27 Oct de LFM3 venas el resumo).
La paĝoj de Ollama gemma4, qwen3.5 kaj gpt-oss presas neniun licencon; licencoj venas el la kartoj de HF/Google.
