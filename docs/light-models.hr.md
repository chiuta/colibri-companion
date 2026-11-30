# Lagani lokalni modeli (provjereno 17. 11. 2026.)

„Lagan” znači samo da se preuzimanje udobno uklapa u 4/8/16/32 GB RAM-a. Ne govori
ništa o kvaliteti; nijedan ovdje naveden redoslijed nije mjerilo učinka. Izvor istine:
`crates/core/src/light_models.rs`. Svi unosi rade preko bilo kojeg poslužitelja
kompatibilnog s OpenAI-jem (Ollama, llama.cpp, LM Studio) postavljenog u `server_url`; nijedan nije u katalogu
colibrija.

Razine RAM-a: minimum = veličina + 2 GB, udobno = 1,5 x veličina + 2 GB, zaokruženo naviše na
4/8/16/32.

| id | veličina GB (ispisani raspon) | kontekst | licenca | min. / udobni RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**nestandardna**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**nestandardna**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Stranice Ollame ispisuju raspon veličina po oznaci i nikada ne imenuju zadanu kvantizaciju,
pa razine koriste gornju granicu. Samo LFM2.5 (Q4_K_M), gpt-oss (MXFP4) i OLMoE (README)
imaju veličinu vezanu uz jedan imenovani format. Veličina od 7,5 GB za Gemma 4 E2B jednaka je zasebnoj
oznaci `e2b-mlx`; stranica ne kaže koja je varijanta koja.
Nemotron 3.5 Bolt E4B radi samo na GPU-vLLM-u i `for_ram` ga nikada ne nudi.

## Nije provjereno (nije na popisu)
- Qwen3.5 2B: veličina s Ollame pročitana, HF licenca nečitljiva (0.8B, 4B, 9B su Apache-2.0).
- Granite 4.2 3B/8B/30B: IBM-ova dokumentacija navodi Apache 2.0, 128K, pozivanje alata; datum 25. kolovoza 2026. samo sa sekundarnih stranica; nema veličine u GB.
- MiMo-V2.6-Distill-Qwen-9B: izvorna HF kartica nečitljiva; samo zrcalo.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, ali nema veličine GGUF-a ni godine; nijedna stranica ne spominje „Mellum2.1”.
- Nemotron 3.5 Bolt E4B: samo GPU-vLLM, isključen.
- Qwen3.8: Qwen ne objavljuje nijedan model manji od 27B; empero-ai Qwen3.8-4B je destilat treće strane.
- Flint 40B-A2.5B i LFM3-VL-2B (retci 252-253 colibrijeva README-a), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; oznake Gemma 4 QAT ne pojavljuju se na stranici Ollame.
- Pretraga izdanja iz rujna-studenoga 2026. vratila je samo stranice s rang-listama trećih strana, nijednu nisam čitao kao primarnu.
- Nisu lagani: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Izvori
Ollama: knjižnične stranice gemma4, qwen3.5, gpt-oss:20b. Google Gemma 4 model card
(ai.google.dev) i huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nije pronađeno ni na jednoj stranici: mjesec
izdanja Gemme 4, duljina konteksta gpt-oss-a, naredbe llama.cpp-a (nijedna nije izdana).

## Agenti (pozivanje alata, agentsko programiranje, dugi kontekst)

Što Companion treba od modela (pročitano u `chat.rs`, `mcp.rs`): MCP alati
nude se kao običan tekst, ograđeni blok `tool` koji model može napisati i
koji `mcp::parse_tool_request` parsira, pa **nijedan model ne treba polje `tools` iz OpenAI-ja**.
Model mora slijediti taj format, strujati preko SSE-a s `include_usage`, smije emitirati
`reasoning_content` ili tekst `<think>` (razdvaja ga `chat.rs`) i treba kontekst za do
5 krugova izlaza alata. Dijelovi `image_url` bitni su samo za korištenje vida. Oznaka
„tools” stoga je koristan znak, a ne uvjet.

`for_agents(ram_gb)` vraća samo modele s pozivanjem alata dokumentiranim na primarnoj
stranici, uz isto pravilo uklapanja kao `for_ram`. Dokumentirani izvori:

| model | pozivanje alata (izvor) | agentsko programiranje | strukturirani izlaz |
|---|---|---|---|
| gpt-oss-20b | oznaka `tools` na Ollami; „designed for agentic tasks” | neprovjereno | neprovjereno |
| gemma4 e2b / e4b / 12b / 26b-a4b | oznaka `tools` na Ollami, „native function-calling support” | neprovjereno | neprovjereno |
| qwen3.5 0.8b / 4b | oznaka `tools` na Ollami (obitelj) | neprovjereno | neprovjereno |
| lfm3-1.7b | HF kartica: „designed for local agents, tool calling” (XML pozivi) | neprovjereno | HF kartica: „structured outputs” (neprovjereno kao test) |
| qwen3.5 9b | oznaka `tools` na Ollami | neprovjereno | neprovjereno |
| lfm2.5-2.6b, olmoe-1b-7b | neprovjereno | neprovjereno | neprovjereno |

Nisu na popisu agenata (nema veličine ni licence na primarnoj stranici, ili nisu lokalni):
- Devstral Small 2 24B: Mistralova dokumentacija navodi Apache 2.0, 256k, pozivanje funkcija,
  strukturirane izlaze, 9. 12. 2025., ali status API-ja je Deprecated (povučen
  31. 3. 2026.) i lokalna veličina nije ispisana.
- Qwen3-Coder-30B-A3B: Qwenova kartica navodi pozivanje alata i agentsko programiranje, 262,144
  konteksta, ali ne ispisuje licencu ni veličinu; colibrijev README, redak 209, navodi ga.
- Granite 4.2: IBM-ova dokumentacija dokumentira pozivanje alata i kontekst od 128K, bez veličine.
- MiMo distill, Mellum2 (agentsko programiranje tvrdi se samo na stranicama koje nisu pročitane),
  Nemotron 3.5 Bolt (samo vLLM).

Ograničenja: mali modeli nepouzdano pozivaju alate, a oznaka kaže da predložak razgovora
podržava alate, a ne da model dobro bira. Ništa od ovoga nije pokrenuto
na Companionovim tokovima rada.

## Ponovna provjera 17. 11. 2026. (cijeli katalog)
Danas ponovno pročitano: Ollama gemma4 (sve veličine/konteksti se podudaraju), qwen3.5 (veličine, oznake; stranica ne navodi licencu), gpt-oss:20b (14 GB, tools, Apache 2.0, bez konteksta); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; IBM Granite 4.2 docs.
Ispravljeno: kontekst LFM2.5 (131,072, bilo „nije navedeno”); pozivanje alata za LFM3 sada je dokumentirano; dodan Qwen3.5 9B.
Nije ponovno pročitano: OLMoE (podaci iz README-a), licenca Gemma 4 E2B/E4B/26B (kartica obitelji pročitana ranije; kartica 12B pročitana danas), veličina GGUF-a za LFM3, veličina LFM2.5 Q4_K_M (HF stranica samo upućuje), mjeseci izdanja (nijedna primarna stranica ih ne ispisuje; LFM3-ov 27. listopada potječe iz pregleda).
Stranice Ollame gemma4, qwen3.5 i gpt-oss ne ispisuju licencu; licence dolaze s kartica HF-a/Googlea.
