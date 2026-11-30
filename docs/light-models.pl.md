# Lekkie modele lokalne (sprawdzono 2026-11-17)

„Lekki" oznacza tylko, że pobrany model mieści się wygodnie w 4/8/16/32 GB RAM. Nie mówi
nic o jakości; żadna kolejność tutaj nie jest testem porównawczym. Źródło prawdy:
`crates/core/src/light_models.rs`. Wszystkie pozycje działają przez dowolny serwer
zgodny z OpenAI (Ollama, llama.cpp, LM Studio) ustawiony w `server_url`; żadna nie należy do katalogu
colibri.

Progi RAM: minimum = rozmiar + 2 GB, komfortowo = 1,5 x rozmiar + 2 GB, zaokrąglone w górę do
4/8/16/32.

| id | rozmiar GB (podany niski-wysoki) | kontekst | licencja | min / komfortowy RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**niestandardowa**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**niestandardowa**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Strony Ollama podają zakres rozmiarów dla każdego tagu i nigdy nie nazywają domyślnej kwantyzacji,
dlatego progi opierają się na górnej granicy. Tylko LFM2.5 (Q4_K_M), gpt-oss (MXFP4) i OLMoE (README)
mają rozmiar powiązany z jednym nazwanym formatem. 7,5 GB dla Gemma 4 E2B równa się osobnemu
tagowi `e2b-mlx`; strona nie mówi, który wariant jest którym.
Nemotron 3.5 Bolt E4B działa tylko na GPU z vLLM i nigdy nie jest oferowany przez `for_ram`.

## Niezweryfikowane (nie ma ich na liście)
- Qwen3.5 2B: odczytano rozmiar z Ollama, licencji z HF nie da się odczytać (0.8B, 4B, 9B są Apache-2.0).
- Granite 4.2 3B/8B/30B: dokumentacja IBM podaje Apache 2.0, 128K, wywoływanie narzędzi; data 25 sierpnia 2026 tylko ze stron wtórnych; brak rozmiaru w GB.
- MiMo-V2.6-Distill-Qwen-9B: oryginalna karta HF nie do odczytania; tylko lustro.
- Mellum2 12B-A2.5B: Apache 2.0, kontekst 131,072, ale brak rozmiaru GGUF i roku; żadna strona nie wspomina o „Mellum2.1".
- Nemotron 3.5 Bolt E4B: tylko GPU z vLLM, wykluczony.
- Qwen3.8: Qwen nie publikuje modelu poniżej 27B; Qwen3.8-4B od empero-ai to destylat osoby trzeciej.
- Flint 40B-A2.5B i LFM3-VL-2B (wiersze 252-253 README colibri), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; tagi Gemma 4 QAT nie występują na stronie Ollama.
- Wyszukiwanie wydań z września-listopada 2026 zwróciło tylko strony rankingowe osób trzecich, żadnej nie uznano za źródło podstawowe.
- Nielekkie: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Źródła
Ollama: strony biblioteki gemma4, qwen3.5, gpt-oss:20b. Karta modelu Google Gemma 4
(ai.google.dev) oraz huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Nie znaleziono na żadnej stronie: miesiąca
wydania Gemma 4, długości kontekstu gpt-oss, poleceń llama.cpp (żadne nie są generowane).

## Agenci (wywoływanie narzędzi, programowanie agentowe, długi kontekst)

Czego Companion potrzebuje od modelu (odczytane w `chat.rs`, `mcp.rs`): narzędzia MCP są
oferowane jako zwykły tekst, ogrodzony blok `tool`, który model może napisać i który
parsuje `mcp::parse_tool_request`, więc **żaden model nie potrzebuje pola `tools` OpenAI**.
Model musi trzymać się tego formatu, strumieniować przez SSE z `include_usage`, może emitować
`reasoning_content` lub tekst `<think>` (dzielony przez `chat.rs`) i potrzebuje kontekstu na do
5 rund wyników narzędzi. Części `image_url` mają znaczenie tylko przy użyciu wizji. Odznaka
„tools" jest więc pomocną wskazówką, a nie wymogiem.

`for_agents(ram_gb)` zwraca tylko modele z wywoływaniem narzędzi udokumentowanym na stronie
podstawowej, według tej samej reguły dopasowania co `for_ram`. Udokumentowane źródła:

| model | wywoływanie narzędzi (źródło) | programowanie agentowe | dane strukturalne |
|---|---|---|---|
| gpt-oss-20b | odznaka `tools` w Ollama; „designed for agentic tasks" | niezweryfikowane | niezweryfikowane |
| gemma4 e2b / e4b / 12b / 26b-a4b | odznaka `tools` w Ollama, „native function-calling support" | niezweryfikowane | niezweryfikowane |
| qwen3.5 0.8b / 4b | odznaka `tools` w Ollama (rodzina) | niezweryfikowane | niezweryfikowane |
| lfm3-1.7b | karta HF: „designed for local agents, tool calling" (wywołania XML) | niezweryfikowane | karta HF: „structured outputs" (niezweryfikowane jako test) |
| qwen3.5 9b | odznaka `tools` w Ollama | niezweryfikowane | niezweryfikowane |
| lfm2.5-2.6b, olmoe-1b-7b | niezweryfikowane | niezweryfikowane | niezweryfikowane |

Nie ma na liście agentów (brak rozmiaru lub licencji na stronie podstawowej albo nie jest lokalny):
- Devstral Small 2 24B: dokumentacja Mistral podaje Apache 2.0, 256k, function-calling,
  structured outputs, 2025-12-09, ale status API to Deprecated (wycofany
  2026-03-31) i nie podano rozmiaru lokalnego.
- Qwen3-Coder-30B-A3B: karta Qwen mówi o wywoływaniu narzędzi i programowaniu agentowym, kontekst 262,144,
  ale nie podaje licencji ani rozmiaru; wymienia go wiersz 209 README colibri.
- Granite 4.2: dokumentacja IBM opisuje wywoływanie narzędzi i kontekst 128K, bez rozmiaru.
- Destylat MiMo, Mellum2 (programowanie agentowe deklarowane tylko na stronach, których nie czytano),
  Nemotron 3.5 Bolt (tylko vLLM).

Ograniczenia: małe modele wywołują narzędzia zawodnie, a odznaka mówi, że szablon czatu
obsługuje narzędzia, a nie że model dobrze wybiera. Nic tutaj nie uruchomiono na przepływach
Companiona.

## Ponowne sprawdzenie 2026-11-17 (pełny katalog)
Przeczytano ponownie dzisiaj: Ollama gemma4 (wszystkie rozmiary/konteksty się zgadzają), qwen3.5 (rozmiary, odznaki; strona nie podaje licencji), gpt-oss:20b (14 GB, tools, Apache 2.0, brak kontekstu); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; dokumentacja IBM Granite 4.2.
Poprawiono: kontekst LFM2.5 (131,072, wcześniej „not stated"); wywoływanie narzędzi LFM3 jest teraz udokumentowane; dodano Qwen3.5 9B.
Nie czytano ponownie: OLMoE (dane z README), licencji Gemma 4 E2B/E4B/26B (kartę rodziny czytano wcześniej; kartę 12B czytano dzisiaj), rozmiaru GGUF LFM3, rozmiaru LFM2.5 Q4_K_M (strona HF tylko linkuje), miesięcy wydań (żadna strona podstawowa ich nie podaje; 27 października dla LFM3 pochodzi z zestawienia).
Strony Ollama gemma4, qwen3.5 i gpt-oss nie podają licencji; licencje pochodzą z kart HF/Google.
