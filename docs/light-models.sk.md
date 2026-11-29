# Ľahké lokálne modely (skontrolované 2026-11-17)

„Ľahký“ znamená len to, že sťahovanie sa pohodlne zmestí do 4/8/16/32 GB pamäte RAM. Nehovorí
nič o kvalite; žiadne poradie tu nie je benchmark. Zdroj pravdy:
`crates/core/src/light_models.rs`. Všetky položky bežia cez ľubovoľný server kompatibilný s OpenAI
(Ollama, llama.cpp, LM Studio) nastavený v `server_url`; žiadna nie je v katalógu
colibri.

Úrovne RAM: minimum = veľkosť + 2 GB, pohodlne = 1,5 x veľkosť + 2 GB, zaokrúhlené nahor na
4/8/16/32.

| id | veľkosť GB (uvedený nízky-vysoký údaj) | kontext | licencia | min. / pohodlná RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**neštandardná**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**neštandardná**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Stránky Ollama uvádzajú rozsah veľkosti pre každý tag a nikdy nepomenúvajú predvolenú kvantizáciu,
takže úrovne používajú horný koniec. Len LFM2.5 (Q4_K_M), gpt-oss (MXFP4) a OLMoE (README)
majú veľkosť viazanú na jeden pomenovaný formát. 7,5 GB pre Gemma 4 E2B sa rovná samostatnému
tagu `e2b-mlx`; stránka nehovorí, ktorý variant je ktorý.
Nemotron 3.5 Bolt E4B je len GPU-vLLM a `for_ram` ho nikdy neponúka.

## Neoverené (nie je v zozname)
- Qwen3.5 2B: veľkosť z Ollama prečítaná, licencia z HF nečitateľná (0.8B, 4B, 9B sú Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentácia IBM uvádza Apache 2.0, 128K, volanie nástrojov; dátum 25. aug. 2026 len zo sekundárnych stránok; bez veľkosti v GB.
- MiMo-V2.6-Distill-Qwen-9B: pôvodná karta HF nečitateľná; len zrkadlo.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, ale bez veľkosti GGUF a roka; žiadna stránka nespomína „Mellum2.1“.
- Nemotron 3.5 Bolt E4B: len GPU-vLLM, vylúčený.
- Qwen3.8: Qwen nezverejňuje žiadny model pod 27B; Qwen3.8-4B od empero-ai je destilát tretej strany.
- Flint 40B-A2.5B a LFM3-VL-2B (riadky 252-253 README colibri), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; tagy Gemma 4 QAT sa na stránke Ollama nevyskytujú.
- Hľadanie vydaní zo septembra až novembra 2026 vrátilo len stránky s rebríčkami tretích strán, žiadnu nečítanú ako primárnu.
- Nie sú ľahké: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Zdroje
Ollama: knižničné stránky gemma4, qwen3.5, gpt-oss:20b. Karta modelu Google Gemma 4
(ai.google.dev) a huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nenájdené na žiadnej stránke: mesiac vydania
Gemma 4, dĺžka kontextu gpt-oss, príkazy llama.cpp (žiadne sa nevydávajú).

## Agenti (volanie nástrojov, agentné programovanie, dlhý kontext)

Čo Companion od modelu potrebuje (prečítané v `chat.rs`, `mcp.rs`): nástroje MCP sa
ponúkajú ako obyčajný text, ohraničený blok `tool`, ktorý model môže napísať a ktorý
`mcp::parse_tool_request` spracuje, takže **žiadny model nepotrebuje pole `tools` z OpenAI**.
Model musí dodržiavať tento formát, streamovať cez SSE s `include_usage`, môže vysielať
`reasoning_content` alebo text `<think>` (rozdelí ho `chat.rs`) a potrebuje kontext až pre
5 kôl výstupu nástrojov. Časti `image_url` sú dôležité len pri použití videnia. Odznak
„tools“ je teda užitočným znamením, nie požiadavkou.

`for_agents(ram_gb)` vracia len modely s volaním nástrojov zdokumentovaným na primárnej
stránke, podľa rovnakého pravidla zmestenia ako `for_ram`. Zdokumentované zdroje:

| model | volanie nástrojov (zdroj) | agentné programovanie | štruktúrovaný výstup |
|---|---|---|---|
| gpt-oss-20b | odznak `tools` na Ollama; „designed for agentic tasks“ | neoverené | neoverené |
| gemma4 e2b / e4b / 12b / 26b-a4b | odznak `tools` na Ollama, „native function-calling support“ | neoverené | neoverené |
| qwen3.5 0.8b / 4b | odznak `tools` na Ollama (rodina) | neoverené | neoverené |
| lfm3-1.7b | karta HF: „designed for local agents, tool calling“ (volania XML) | neoverené | karta HF: „structured outputs“ (neoverené testom) |
| qwen3.5 9b | odznak `tools` na Ollama | neoverené | neoverené |
| lfm2.5-2.6b, olmoe-1b-7b | neoverené | neoverené | neoverené |

Nie sú v zozname agentov (bez veľkosti alebo licencie na primárnej stránke, alebo nie sú lokálne):
- Devstral Small 2 24B: dokumentácia Mistral uvádza Apache 2.0, 256k, volanie funkcií,
  štruktúrované výstupy, 2025-12-09, ale stav API je Deprecated (vyradené
  2026-03-31) a nie je uvedená žiadna lokálna veľkosť.
- Qwen3-Coder-30B-A3B: karta Qwen uvádza volanie nástrojov a agentné programovanie, 262,144
  kontext, ale neuvádza licenciu ani veľkosť; README colibri ho uvádza na riadku 209.
- Granite 4.2: dokumentácia IBM dokumentuje volanie nástrojov a kontext 128K, bez veľkosti.
- Destilát MiMo, Mellum2 (agentné programovanie tvrdené len na nečítaných stránkach),
  Nemotron 3.5 Bolt (len vLLM).

Obmedzenia: malé modely volajú nástroje nespoľahlivo a odznak hovorí, že šablóna chatu
nástroje podporuje, nie že ich model vyberá dobre. Nič z toho nebolo spustené proti
postupom Companionu.

## Opätovná kontrola 2026-11-17 (celý katalóg)
Dnes znova prečítané: Ollama gemma4 (všetky veľkosti/kontexty sedia), qwen3.5 (veľkosti, odznaky; stránka neuvádza licenciu), gpt-oss:20b (14 GB, tools, Apache 2.0, bez kontextu); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentácia IBM Granite 4.2.
Opravené: kontext LFM2.5 (131,072, predtým „neuvedené“); volanie nástrojov LFM3 je teraz zdokumentované; pridaný Qwen3.5 9B.
Neprečítané znova: OLMoE (údaje z README), licencia Gemma 4 E2B/E4B/26B (karta rodiny prečítaná skôr; karta 12B prečítaná dnes), veľkosť GGUF LFM3, veľkosť LFM2.5 Q4_K_M (stránka HF len odkazuje), mesiace vydania (žiadna primárna stránka ich neuvádza; 27. okt. pre LFM3 pochádza z prehľadu).
Stránky Ollama gemma4, qwen3.5 a gpt-oss neuvádzajú licenciu; licencie pochádzajú z kariet HF/Google.
