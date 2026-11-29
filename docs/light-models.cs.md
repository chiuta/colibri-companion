# Lehké lokální modely (ověřeno 2026-11-17)

„Lehký“ znamená jen to, že se stažený model pohodlně vejde do 4/8/16/32 GB RAM. Neříká
nic o kvalitě; žádné zdejší řazení není srovnávací test. Zdroj pravdy:
`crates/core/src/light_models.rs`. Všechny položky běží přes jakýkoli server kompatibilní s OpenAI
(Ollama, llama.cpp, LM Studio) nastavený v `server_url`; žádná není v katalogu
colibri.

Úrovně RAM: minimum = velikost + 2 GB, pohodlně = 1,5 x velikost + 2 GB, zaokrouhleno nahoru na
4/8/16/32.

| id | velikost GB (uvedeno nízká-vysoká) | kontext | licence | min / pohodlně RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**nestandardní**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**nestandardní**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, starší 2024) | 7 (int8 převedeno) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Stránky Ollama uvádějí rozsah velikostí pro každý tag a nikdy nejmenují výchozí kvantizaci,
proto úrovně používají horní konec. Jen LFM2.5 (Q4_K_M), gpt-oss (MXFP4) a OLMoE (README)
mají velikost vázanou na jeden pojmenovaný formát. 7,5 GB u Gemma 4 E2B se rovná samostatnému
tagu `e2b-mlx`; stránka neříká, která varianta je která.
Nemotron 3.5 Bolt E4B je jen GPU-vLLM a `for_ram` ho nikdy nenabízí.

## Neověřeno (není v seznamu)
- Qwen3.5 2B: velikost z Ollama přečtena, licence na HF nečitelná (0.8B, 4B, 9B jsou Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentace IBM uvádí Apache 2.0, 128K, volání nástrojů; datum 25. 8. 2026 jen ze sekundárních stránek; bez velikosti v GB.
- MiMo-V2.6-Distill-Qwen-9B: původní karta na HF nečitelná; pouze zrcadlo.
- Mellum2 12B-A2.5B: Apache 2.0, kontext 131,072, ale bez velikosti GGUF a bez roku; žádná stránka nezmiňuje „Mellum2.1“.
- Nemotron 3.5 Bolt E4B: jen GPU-vLLM, vyloučeno.
- Qwen3.8: Qwen nezveřejňuje žádný model pod 27B; Qwen3.8-4B od empero-ai je destilát třetí strany.
- Flint 40B-A2.5B a LFM3-VL-2B (řádky 252-253 README colibri), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; tagy Gemma 4 QAT se na stránce Ollama neobjevují.
- Hledání vydání ze září až listopadu 2026 vrátilo jen stránky třetích stran s žebříčky, žádná nebyla přečtena jako primární.
- Není lehké: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Zdroje
Ollama: stránky knihovny gemma4, qwen3.5, gpt-oss:20b. Karta modelu Google Gemma 4
(ai.google.dev) a huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nenalezeno na žádné stránce: měsíc vydání
Gemma 4, délka kontextu gpt-oss, příkazy llama.cpp (žádné nejsou uvedeny).

## Agenti (volání nástrojů, agentní programování, dlouhý kontext)

Co Companion od modelu potřebuje (přečteno v `chat.rs`, `mcp.rs`): nástroje MCP se
nabízejí jako prostý text, ohraničený blok `tool`, který model může napsat a který
`mcp::parse_tool_request` zpracuje, takže **žádný model nepotřebuje pole `tools` OpenAI**.
Model musí dodržovat tento formát, streamovat přes SSE s `include_usage`, může vydávat
`reasoning_content` nebo text `<think>` (rozdělí `chat.rs`) a potřebuje kontext až pro
5 kol výstupu nástrojů. Části `image_url` jsou důležité jen pro použití vidění. Odznak
„tools“ je tedy užitečné znamení, ne požadavek.

`for_agents(ram_gb)` vrací jen modely s voláním nástrojů zdokumentovaným na primární
stránce, podle stejného pravidla vejití se jako `for_ram`. Zdokumentované zdroje:

| model | volání nástrojů (zdroj) | agentní programování | strukturovaný výstup |
|---|---|---|---|
| gpt-oss-20b | odznak `tools` na Ollama; „designed for agentic tasks“ | neověřeno | neověřeno |
| gemma4 e2b / e4b / 12b / 26b-a4b | odznak `tools` na Ollama, „native function-calling support“ | neověřeno | neověřeno |
| qwen3.5 0.8b / 4b | odznak `tools` na Ollama (rodina) | neověřeno | neověřeno |
| lfm3-1.7b | karta HF: „designed for local agents, tool calling“ (volání XML) | neověřeno | karta HF: „structured outputs“ (neověřeno jako test) |
| qwen3.5 9b | odznak `tools` na Ollama | neověřeno | neověřeno |
| lfm2.5-2.6b, olmoe-1b-7b | neověřeno | neověřeno | neověřeno |

Není v seznamu agentů (bez velikosti nebo licence na primární stránce, nebo ne lokální):
- Devstral Small 2 24B: dokumentace Mistral uvádí Apache 2.0, 256k, volání funkcí,
  strukturované výstupy, 2025-12-09, ale stav API je Deprecated (vyřazeno
  2026-03-31) a lokální velikost není uvedena.
- Qwen3-Coder-30B-A3B: karta Qwen uvádí volání nástrojů a agentní programování, kontext 262,144,
  ale neuvádí licenci ani velikost; README colibri na řádku 209 ho uvádí.
- Granite 4.2: dokumentace IBM dokumentuje volání nástrojů a kontext 128K, bez velikosti.
- MiMo distill, Mellum2 (agentní programování tvrzeno jen na nepřečtených stránkách),
  Nemotron 3.5 Bolt (pouze vLLM).

Omezení: malé modely volají nástroje nespolehlivě a odznak říká, že šablona chatu
nástroje podporuje, ne že je model vybírá dobře. Nic z toho nebylo spuštěno s postupy
Companion.

## Opětovná kontrola 2026-11-17 (celý katalog)
Dnes znovu přečteno: Ollama gemma4 (všechny velikosti/kontexty sedí), qwen3.5 (velikosti, odznaky; stránka neuvádí licenci), gpt-oss:20b (14 GB, tools, Apache 2.0, bez kontextu); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentace IBM Granite 4.2.
Opraveno: kontext LFM2.5 (131,072, dříve „neuvedeno“); volání nástrojů u LFM3 je nyní zdokumentováno; přidán Qwen3.5 9B.
Znovu nepřečteno: OLMoE (údaje z README), licence Gemma 4 E2B/E4B/26B (karta rodiny přečtena dříve; karta 12B přečtena dnes), velikost GGUF u LFM3, velikost Q4_K_M u LFM2.5 (stránka HF jen odkazuje), měsíce vydání (žádná primární stránka je neuvádí; 27. říjen u LFM3 pochází z přehledu).
Stránky Ollama gemma4, qwen3.5 a gpt-oss neuvádějí licenci; licence pocházejí z karet HF/Google.
