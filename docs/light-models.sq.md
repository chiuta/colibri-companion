# Modele lokale të lehta (kontrolluar 2026-11-17)

"E lehtë" do të thotë vetëm se shkarkimi i hyn rehat në 4/8/16/32 GB RAM. Nuk thotë asgjë për cilësinë; asnjë renditje këtu nuk është benchmark. Burimi i së vërtetës: `crates/core/src/light_models.rs`. Të gjitha hyrjet punojnë përmes çdo serveri të pajtueshëm me OpenAI (Ollama, llama.cpp, LM Studio) të caktuar te `server_url`; asnjë nuk është në katalogun e colibri.

Nivelet e RAM-it: minimumi = madhësia + 2 GB, rehati = 1.5 x madhësia + 2 GB, rrumbullakuar lart në 4/8/16/32.

| id | madhësia GB (e ulët-e lartë e printuar) | konteksti | licenca | RAM min / rehati |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**jo standarde**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**jo standarde**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, trashëgimi 2024) | 7 (int8 i konvertuar) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Faqet e Ollama printojnë një interval madhësish për çdo etiketë dhe nuk e emërtojnë kurrë kuantizimin e parazgjedhur, prandaj nivelet përdorin skajin e sipërm. Vetëm LFM2.5 (Q4_K_M), gpt-oss (MXFP4) dhe OLMoE (README) kanë një madhësi të lidhur me një format të emërtuar. 7.5 GB e Gemma 4 E2B barazohet me etiketën e veçantë `e2b-mlx`; faqja nuk thotë cila variant është cili. Nemotron 3.5 Bolt E4B është vetëm GPU-vLLM dhe nuk ofrohet kurrë nga `for_ram`.

## Të paverifikuara (nuk janë në listë)
- Qwen3.5 2B: madhësia e Ollama u lexua, licenca e HF nuk lexohet (0.8B, 4B, 9B janë Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentet e IBM thonë Apache 2.0, 128K, thirrje veglash; data 25 gusht 2026 vetëm nga faqe dytësore; pa madhësi në GB.
- MiMo-V2.6-Distill-Qwen-9B: karta origjinale e HF nuk lexohet; vetëm pasqyra.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, por pa madhësi GGUF apo vit; asnjë faqe nuk përmend "Mellum2.1".
- Nemotron 3.5 Bolt E4B: vetëm GPU-vLLM, i përjashtuar.
- Qwen3.8: Qwen nuk publikon asnjë model nën 27B; empero-ai Qwen3.8-4B është një distilim i palës së tretë.
- Flint 40B-A2.5B dhe LFM3-VL-2B (rreshtat 252-253 të README të colibri), PLaMo 3 Translate, Phi-4-mini, Granite 4.1, Bonsai 2; etiketat Gemma 4 QAT nuk shfaqen në faqen e Ollama.
- Një kërkim për botime të shtatorit-nëntorit 2026 dha vetëm faqe renditjesh të palëve të treta, asnjë e lexuar si burim parësor.
- Jo të lehta: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Burimet
Ollama: faqet e bibliotekës gemma4, qwen3.5, gpt-oss:20b. Karta e modelit Google Gemma 4 (ai.google.dev) dhe huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B. huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nuk u gjetën në asnjë faqe: muaji i botimit të Gemma 4, gjatësia e kontekstit të gpt-oss, komandat e llama.cpp (asnjë nuk jepet).

## Agjentët (thirrje veglash, kodim agjentik, kontekst i gjatë)

Çfarë i duhet Companion-it nga një model (lexuar te `chat.rs`, `mcp.rs`): veglat MCP ofrohen si tekst i thjeshtë, një bllok `tool` i rrethuar që modeli mund ta shkruajë dhe që `mcp::parse_tool_request` e analizon, kështu që **asnjë model nuk ka nevojë për fushën `tools` të OpenAI**. Modeli duhet ta ndjekë atë format, të transmetojë me SSE me `include_usage`, mund të nxjerrë tekst `reasoning_content` ose `<think>` (ndahet nga `chat.rs`), dhe i duhet kontekst për deri në 5 raunde dalje veglash. Pjesët `image_url` kanë rëndësi vetëm për përdorim me pamje. Prandaj një distinktiv "tools" është shenjë ndihmëse, jo kërkesë.

`for_agents(ram_gb)` kthen vetëm modelet me thirrje veglash të dokumentuar në një faqe parësore, me të njëjtën rregull përshtatjeje si `for_ram`. Burimet e dokumentuara:

| modeli | thirrja e veglave (burimi) | kodim agjentik | dalje e strukturuar |
|---|---|---|---|
| gpt-oss-20b | distinktivi `tools` i Ollama; "designed for agentic tasks" | e paverifikuar | e paverifikuar |
| gemma4 e2b / e4b / 12b / 26b-a4b | distinktivi `tools` i Ollama, "native function-calling support" | e paverifikuar | e paverifikuar |
| qwen3.5 0.8b / 4b | distinktivi `tools` i Ollama (familja) | e paverifikuar | e paverifikuar |
| lfm3-1.7b | karta HF: "designed for local agents, tool calling" (thirrje XML) | e paverifikuar | karta HF: "structured outputs" (e paverifikuar si test) |
| qwen3.5 9b | distinktivi `tools` i Ollama | e paverifikuar | e paverifikuar |
| lfm2.5-2.6b, olmoe-1b-7b | e paverifikuar | e paverifikuar | e paverifikuar |

Jo në listën e agjentëve (pa madhësi apo licencë në një faqe parësore, ose jo lokalë):
- Devstral Small 2 24B: dokumentet e Mistral thonë Apache 2.0, 256k, function-calling, structured outputs, 2025-12-09, por statusi i API është Deprecated (tërhequr 2026-03-31) dhe nuk printohet asnjë madhësi lokale.
- Qwen3-Coder-30B-A3B: karta e Qwen thotë thirrje veglash dhe kodim agjentik, kontekst 262,144, por nuk printon licencë apo madhësi; README i colibri e liston në rreshtin 209.
- Granite 4.2: dokumentet e IBM dokumentojnë thirrje veglash dhe kontekst 128K, pa madhësi.
- Distilimi MiMo, Mellum2 (kodimi agjentik pretendohet vetëm në faqe të palexuara), Nemotron 3.5 Bolt (vetëm vLLM).

Kufizime: modelet e vogla i thërrasin veglat jo të besueshëm, dhe një distinktiv thotë se shablloni i bisedës mbështet veglat, jo se modeli zgjedh mirë. Asgjë këtu nuk u ekzekutua kundrejt rrjedhave të Companion-it.

## Rikontroll 2026-11-17 (katalogu i plotë)
Rilexuar sot: Ollama gemma4 (të gjitha madhësitë/kontekstet përputhen), qwen3.5 (madhësitë, distinktivët; faqja nuk emërton licencë), gpt-oss:20b (14 GB, tools, Apache 2.0, pa kontekst); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentet IBM Granite 4.2.
Korrigjuar: konteksti i LFM2.5 (131,072, ishte "nuk thuhet"); thirrja e veglave e LFM3 tani dokumentohet; shtuar Qwen3.5 9B.
Të palexuara sërish: OLMoE (shifrat e README), licenca e Gemma 4 E2B/E4B/26B (karta e familjes u lexua më parë; karta e 12B u lexua sot), madhësia GGUF e LFM3, madhësia Q4_K_M e LFM2.5 (faqja HF vetëm me lidhje), muajt e botimit (asnjë faqe parësore nuk i printon; 27 tetori i LFM3 vjen nga një përmbledhje).
Faqet e Ollama për gemma4, qwen3.5 dhe gpt-oss nuk printojnë licencë; licencat vijnë nga kartat HF/Google.
