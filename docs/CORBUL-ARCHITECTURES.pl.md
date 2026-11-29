# Modele, które corbul uruchamia, a colibri nie

Companion uruchamia **corbul**, własny silnik, dla każdego pliku GGUF, którego colibri nie potrafi zaimportować. Od alpha.18 przechodzi do niego **bezpośrednio** w przypadku poniższych rodzin, bez wcześniejszej nieudanej próby importu.

## Co uruchamia corbul
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), z pliku `.gguf`: mieszana uwaga przesuwnego okna i globalna, rozmiary głowic zależne od warstwy, klucze używane jako wartości w warstwach globalnych, proporcjonalny RoPE, współdzielone K/V w ostatnich warstwach, osadzenia na warstwę, gęsty MLP obok kierowanych ekspertów, końcowe ograniczanie logitów typu soft-capping.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, z pliku `.gguf`: LayerNorm, połączone lub osobne QKV, pozycje uczone / rotacyjne / ALiBi, równoległy residual. Przetestowano wyłącznie na małych modelach syntetycznych. OPT nie ma konwersji do GGUF.
- **DeepSeek-V2/V3 i Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (gęsty i MoE)**, z pliku `.gguf`, każdy z własnym modelem i GPU dla uwagi, warstw gęstych i ekspertów. Napisane na podstawie opublikowanych architektur; nazwy tensorów i kluczy opierają się na mojej lekturze zwykłych konwerterów i **nie zostały sprawdzone na prawdziwych plikach**.
- **`corbul scan [FOLDER…]`** znajduje modele `.gguf` na dysku lub w folderze i dla każdego pliku wypisuje, co mówi nagłówek (architektura, rozmiar, kwantyzacja, kontekst, eksperci, szablon czatu, wywołania narzędzi), czy corbul go uruchamia, czy mieści się w pamięci i karcie graficznej tego komputera oraz **szacunkową** szybkość dekodowania w tokenach/s na CPU i na GPU. Fakty o pliku są dokładne; szybkości pochodzą z modelu przepustowości pamięci (przepustowość CPU jest mierzona na miejscu, karty — z tabeli według nazwy) i nie są pomiarami. Te same informacje pojawiają się pod każdym plikiem w oknie Modele.
- **DBRX, Phi-3.5-MoE**, z pliku `.gguf` (własny model, kierowani eksperci odczytywani dla każdego tokenu). Phi-3.5-MoE używa tylko krótkich współczynników rope, więc konteksty powyżej 4096 nie są jeszcze skalowane. Tylko testy syntetyczne.
- **gpt-oss (20B, 120B)**, z pliku `.gguf` (w tym eksperci MXFP4): attention sinks, okno przesuwne, YaRN, ograniczona aktywacja ekspertów. Przetestowano wyłącznie na małych modelach syntetycznych. **GraniteMoE, GLM-4.5/4.6 MoE**: również z `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama i Mistral, Qwen oraz pozostałe rodziny mixture-of-experts, które silnik już miał.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurencyjne i hybrydowe).

`corbul serve MODEL` odpowiada na `/health`, `/v1/models`, `/v1/chat/completions` i `/v1/completions` (także strumieniowo) z użyciem własnego szablonu czatu modelu, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` i `seed`. Rozmowa, która kontynuuje poprzednią, nie czyta jej historii ponownie.

## Czego nie robi dla tych modeli
Wywołania narzędzi, wyjście strukturalne, kilka odpowiedzi na żądanie, osadzenia, pakiety kontekstu (Companion używa wtedy zwykłego czatu), wejście obrazowe, kilka modeli naraz. Gemma 4 jest wczytywana tylko z `.gguf`, nie z folderów safetensors. GGUF bez własnego słownika może użyć pliku `tokenizer.json` umieszczonego obok.

## Czego nie sprawdzono
Wszystko to przetestowano na **małych modelach syntetycznych** (ich własne niezmienniki: buforowanie równa się przeliczaniu, okna przesuwne, współdzielone K/V, routing, kwantyzowani eksperci, odpowiedzi HTTP). **Nic nie porównano z prawdziwym plikiem Gemma 4.** Jeśli odpowiedzi prawdziwego pliku wyglądają źle, uruchom samodzielnie `corbul serve FILE.gguf` i prześlij jego wyjście; pierwszą rzeczą do sprawdzenia jest wzorzec okno przesuwne/globalne oraz tablice RoPE.

## Nadal nieobsługiwane
Jeszcze nie: uwaga, softmax i routery rodzin z własnym modelem na GPU (pozostają na CPU; odciążane są tylko duże macierze), szybkość na prawdziwym sprzęcie oraz HQQ z kwantyzowanymi skalami/zerami. Każda inna wymieniona tu architektura działa jako własny model z GGUF lub z folderu safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), z odciążaniem na GPU i awaryjnym powrotem na CPU; tylko testy syntetyczne.
