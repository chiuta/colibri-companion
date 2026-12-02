# Összehasonlítás más helyi MI-alkalmazásokkal (2026. december 2.)

Hol áll a Colibri Companion és a corbul motorja azokhoz a programokhoz képest, amelyekkel leggyakrabban futtatnak nyelvi modelleket a saját gépen. 2026. december 2-án ellenőrizve az egyes projektek saját oldalai és kiadási jegyzetei alapján; a verziók gyorsan változnak, egy sorra támaszkodás előtt ellenőrizze újra.

## Táblázat

| Funkció | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Nyílt forrású licenc | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Saját következtetőmotor (nem llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Asztali alkalmazás hétköznapi felhasználóknak | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Videokártyás gyorsítás a mindennapokban | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| OpenAI-stílusú szerver | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Anthropic-stílusú szerver | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Beszélgetés a saját dokumentumokkal | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Idézetek szó szerinti ellenőrzése íráskor | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP-eszközök | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Több gép oszt meg egy modellt | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Képbemenet | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Beszédből szöveg | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Képgenerálás | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Spekulatív dekódolás | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Hosszú kérdés állapota lemezen | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Reprodukálható mód igazolásokkal | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Alkalmazás sok nyelven | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Legutóbb látott verzió | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ dokumentált · ~ részben vagy csak másik programon át · ✗ nem található az ellenőrzött dokumentációban (nem bizonyíték a hiányra) · ? ebben a frissítésben nem ellenőrzött · — nem értelmezhető (másik motort használ).

## A táblázat olvasása

A Colibri Companion fiatal (alfa). Az Ollamának, az LM Studiónak, a llama.cpp-nek és a Jannak sokkal több felhasználója van, sokkal több modellen futnak, és érett videokártya-támogatással, mobilalkalmazásokkal, MCP-eszközökkel és nagyobb ökoszisztémával rendelkeznek; a mi videokártyás utunk kísérleti, a sebessége valódi modelleken nincs lemérve (lásd BENCHMARKS.md). Ez a projekt az ellenőrzésben és a határokban más: szó szerint ellenőrzött idézetek, reprodukálható futások igazolásokkal, tervező, amely betöltés előtt megmondja, elfér-e a modell, egy gép memóriájánál nagyobb modellek, román nyelvi eszközök és 27 nyelvű felület. A legszélesebb modelltámogatáshoz ma használjon llama.cpp-alapú eszközt.

## Források

- https://lmstudio.ai/changelog
- https://github.com/ollama/ollama/releases
- https://en.wikipedia.org/wiki/Ollama
- https://github.com/janhq/jan
- https://jan.ai/platforms
- https://realpython.com/ref/ai-coding-tools/gpt4all/
- https://docs.gpt4all.io
- https://github.com/ggml-org/llama.cpp
- https://github.com/LostRuins/koboldcpp
- https://docs.anythingllm.com/changelog/v1.20.0
- https://openwebui.com/blog
- https://localai.io/basics/news/
- https://msty.ai/resources/changelog/studio/
- https://msty.ai/studio/pricing
