# Lehké místní modely (ověřeno 2026-11-17)

„Lehký“ znamená jen to, že se stahovaná velikost pohodlně vejde do 4/8/16/32 GB RAM. Nevypovídá nic o kvalitě; žádné zde uvedené pořadí není benchmark. Zdroj pravdy: `crates/core/src/light_models.rs`. Všechny položky běží přes libovolný server kompatibilní s OpenAI (Ollama, llama.cpp, LM Studio) nastavený v `server_url`; žádná není v katalogu colibri.

Úrovně RAM: minimum = velikost + 2 GB, pohodlně = 1,5 x velikost + 2 GB, zaokrouhleno nahoru na 4/8/16/32.

| id | velikost GB (uvedeno nízká-vysoká) | kontext | licence | min. / pohodlná RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**nestandardní**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**nestandardní**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Stránky Ollamy uvádějí u každého tagu rozsah velikosti a nikdy neuvádějí výchozí kvantizaci, proto úrovně používají horní hranici. Jen LFM2.5 (Q4_K_M), gpt-oss (MXFP4) a OLMoE (README) mají velikost vázanou na jeden pojmenovaný formát. Hodnota 7,5 GB u Gemma 4 E2B se rovná samostatnému tagu `e2b-mlx`; stránka neříká, která varianta je která.
Nemotron 3.5 Bolt E4B je jen pro GPU-vLLM a `for_ram` ho nikdy nenabízí.

## Neověřeno (není v seznamu)
- Qwen3.5 2B: velikost z Ollamy přečtena, licence na HF nečitelná (0.8B, 4B, 9B jsou Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentace IBM uvádí Apache 2.0, 128K, volání nástrojů; datum 25. 8. 2026 jen ze sekundárních stránek; bez velikosti v GB.
- MiMo-V2.6-Distill-Qwen-9B: původní karta na HF nečitelná; jen zrcadlo.
- Mellum2 12B-A2.5B: Apache 2.0, kontext 131,072, ale bez velikosti GGUF a roku; žádná stránka nezmiňuje „Mellum2.1“.
- Nemotron 3.5 Bolt E4B: jen GPU-vLLM, vyloučen.
- Qwen3.8: Qwen nepublikuje žádný model pod 27B; Qwen3.8-4B od empero-ai je destilát třetí strany.
- Flint 40B-A2.5B a LFM3-VL-2B (řádky 252-253 README colibri), PLaMo 3 Translate, Phi-4-mini, Granite 4.1, Bonsai 2; tagy Gemma 4 QAT se na stránce Ollamy neobjevují.
- Hledání vydání ze září až listopadu 2026 vrátilo jen stránky s žebříčky třetích stran, žádná nebyla přečtena jako primární.
- Nejsou lehké: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Zdroje
Ollama: knihovní stránky gemma4, qwen3.5, gpt-oss:20b. Karta modelu Google Gemma 4 (ai.google.dev) a huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B. huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nenalezeno na žádné stránce: měsíc vydání Gemma 4, délka kontextu gpt-oss, příkazy llama.cpp (žádné se nevydávají).

## Agenti (volání nástrojů, agentní programování, dlouhý kontext)

Co Companion od modelu potřebuje (přečteno v `chat.rs`, `mcp.rs`): nástroje MCP se nabízejí jako prostý text, ohraničený blok `tool`, který model smí napsat a který zpracuje `mcp::parse_tool_request`, takže **žádný model nepotřebuje pole `tools` z OpenAI**. Model musí tento formát dodržet, streamovat přes SSE s `include_usage`, smí vypisovat `reasoning_content` nebo text `<think>` (rozděluje `chat.rs`) a potřebuje kontext až pro 5 kol výstupu nástrojů. Části `image_url` mají význam jen pro práci s obrazem. Odznak „tools“ je proto užitečné znamení, ne požadavek.

`for_agents(ram_gb)` vrací jen modely s volání nástrojů zdokumentovaným na primární stránce, podle stejného pravidla vhodnosti jako `for_ram`. Zdokumentované zdroje:

| model | volání nástrojů (zdroj) | agentní programování | strukturovaný výstup |
|---|---|---|---|
| gpt-oss-20b | odznak `tools` na Ollamě; „designed for agentic tasks“ | neověřeno | neověřeno |
| gemma4 e2b / e4b / 12b / 26b-a4b | odznak `tools` na Ollamě, „native function-calling support“ | neověřeno | neověřeno |
| qwen3.5 0.8b / 4b | odznak `tools` na Ollamě (rodina) | neověřeno | neověřeno |
| lfm3-1.7b | karta HF: „designed for local agents, tool calling“ (volání v XML) | neověřeno | karta HF: „structured outputs“ (jako test neověřeno) |
| qwen3.5 9b | odznak `tools` na Ollamě | neověřeno | neověřeno |
| lfm2.5-2.6b, olmoe-1b-7b | neověřeno | neověřeno | neověřeno |

Není v seznamu agentů (žádná velikost ani licence na primární stránce, nebo ne místní):
- Devstral Small 2 24B: dokumentace Mistralu uvádí Apache 2.0, 256k, volání funkcí, strukturované výstupy, 2025-12-09, ale stav API je Deprecated (vyřazeno 2026-03-31) a žádná místní velikost není uvedena.
- Qwen3-Coder-30B-A3B: karta Qwen uvádí volání nástrojů a agentní programování, kontext 262,144, ale neuvádí licenci ani velikost; README colibri ho uvádí na řádku 209.
- Granite 4.2: dokumentace IBM dokumentuje volání nástrojů a kontext 128K, bez velikosti.
- Destilát MiMo, Mellum2 (agentní programování uváděno jen na nepřečtených stránkách), Nemotron 3.5 Bolt (jen vLLM).

Omezení: malé modely volají nástroje nespolehlivě a odznak říká, že šablona chatu nástroje podporuje, ne že je model dobře volí. Nic z toho nebylo spuštěno proti postupům Companionu.

## Opětovná kontrola 2026-11-17 (úplný katalog)
Dnes znovu přečteno: Ollama gemma4 (všechny velikosti/kontexty sedí), qwen3.5 (velikosti, odznaky; stránka neuvádí licenci), gpt-oss:20b (14 GB, tools, Apache 2.0, bez kontextu); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentace IBM Granite 4.2.
Opraveno: kontext LFM2.5 (131,072, dříve „neuvedeno“); volání nástrojů u LFM3 je nyní zdokumentováno; přidán Qwen3.5 9B.
Znovu nepřečteno: OLMoE (údaje z README), licence Gemma 4 E2B/E4B/26B (karta rodiny přečtena dříve; karta 12B přečtena dnes), velikost GGUF LFM3, velikost LFM2.5 Q4_K_M (stránka HF jen odkazuje), měsíce vydání (žádná primární stránka je neuvádí; 27. října u LFM3 pochází z přehledu).
Stránky Ollamy gemma4, qwen3.5 a gpt-oss licenci neuvádějí; licence pocházejí z karet HF/Google.
