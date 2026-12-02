# Összehasonlítás más helyi MI-alkalmazásokkal (2026. december 2.)

Hol áll a Colibri Companion és a corbul motorja azokhoz a programokhoz képest, amelyekkel leggyakrabban futtatnak nyelvi modelleket a saját gépen. 2026. december 2-án ellenőrizve az egyes projektek saját oldalai és kiadási jegyzetei alapján; a verziók gyorsan változnak, egy sorra támaszkodás előtt ellenőrizze újra.

## Táblázat

| Funkció | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nyílt forrású licenc | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ? | ✓ | ~ AGPL-3.0 |
| Saját következtetőmotor (nem llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ~ | ✓ | ✗ | ✗ | — |
| Asztali alkalmazás hétköznapi felhasználóknak | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ |
| Videokártyás gyorsítás a mindennapokban | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — |
| OpenAI-stílusú szerver | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? |
| Anthropic-stílusú szerver | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ? | ✓ | ? | ✓ | ? |
| Beszélgetés a saját dokumentumokkal | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ |
| Idézetek szó szerinti ellenőrzése íráskor | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP-eszközök | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ✓ | ✓ |
| Több gép oszt meg egy modellt | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — |
| Képbemenet | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? |
| Beszédből szöveg | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Képgenerálás | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ |
| Spekulatív dekódolás | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Hosszú kérdés állapota lemezen | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Reprodukálható mód igazolásokkal | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Alkalmazás sok nyelven | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? |
| Eszközhívás (függvényhívás) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Strukturált kimenet (JSON-séma, nyelvtanok) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Embeddingek (szövegvektorok) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Webes keresés | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ |
| Kódfuttatás vagy ügynökök | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ |
| Több felhasználó szerepkörökkel | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ |
| Szövegfelolvasás | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ✓ | ✓ |
| NPU-támogatás | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Parancssor / felület nélküli mód | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Teljesen offline, telemetria nélkül | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Felhőmodelleket is használhat | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ |
| Hordozható, telepítés nélkül | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? |
| Docker / szerveres telepítés | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Mutatja a modell „gondolkodását” | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Finomhangolás (LoRA) az alkalmazásban | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Beépített modellkatalógus és letöltés | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Legutóbb látott verzió | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 |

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
- https://docs.ollama.com/api/anthropic-compatibility.md
- https://docs.ollama.com/web-search
- https://lmstudio.ai/docs/app
- https://github.com/oobabooga/textgen
- https://www.librechat.ai/changelog/v0.8.9
- https://enterprisedna.co/directories/open-source/librechat
- https://docs.rs/crate/mistralrs-cli/latest/source/README.md
- https://phoronix.com/news/Llamafile-0.10.4
- https://phoronix.com/news/Lemonade-2026.45.3
- https://phoronix.com/news/amd-lemonade-10.7-released
- https://github.com/cherryhq/cherry-studio
- https://codersera.com/blog/install-and-run-cherry-studio-on-linux-ubuntu-a-complete-guide/
- https://github.com/mintplex-labs/anything-llm
- https://docs.anythingllm.com/installation-desktop/overview
