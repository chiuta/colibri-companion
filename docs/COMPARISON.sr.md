# Поређење са другим апликацијама за локални ВИ (2. децембар 2026.)

Где су Colibri Companion и његов погон corbul у односу на програме којима се најчешће покрећу језички модели на сопственом рачунару. Проверено 2. децембра 2026. према страницама и белешкама о издањима сваког пројекта; верзије се брзо мењају, проверите поново пре него што се ослоните на ред.

## Табела

| Функција | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio | vLLM | Chatbox | SillyTavern | Foundry Local | LobeChat | Dify | MLC LLM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Лиценца отвореног кода | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ✓ Apache-2.0 | ✓ | ~ AGPL-3.0 | ✓ Apache-2.0 | ✓ GPL-3.0 | ✓ AGPL-3.0 | ~ SDK MIT | ~ custom | ~ custom | ✓ Apache-2.0 |
| Сопствени погон за закључивање (није llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ✗ | ✓ | ✗ | ✗ | — | ✓ | — | — | ✗ | — | — | ✓ |
| Десктоп апликација за обичне кориснике | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| Убрзање графичком картицом у свакодневној употреби | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — | ✓ | — | — | ✓ | — | — | ✓ |
| Сервер у стилу OpenAI-ја | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ✓ | — | ? | ✓ |
| Сервер у стилу Anthropic-а | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ? | — | ? | ? |
| Разговор са сопственим документима | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Цитати проверени реч по реч при писању | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP алати | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ~ | ✓ | ~ | ? | ? | ? | ✓ | ✓ | ? |
| Више рачунара дели један модел | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — | ✓ | — | — | ? | — | — | ? |
| Улаз слика | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ? | ✓ | ? | ? | ? |
| Говор у текст | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Генерисање слика | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Спекулативно декодирање | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Стање дугог питања сачувано на диску | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Поновљив режим са потврдама | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Апликација на много језика | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ 9 | ? | ? | ? | ? | ? |
| Позивање алата (функција) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? |
| Структурисани излаз (JSON шема, граматике) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ |
| Embeddings (текстуални вектори) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Претрага веба | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? |
| Извршавање кода или агенти | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ? |
| Више корисника са улогама | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ~ | ? |
| Претварање текста у говор | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ~ | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Подршка за NPU | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Командна линија / режим без интерфејса | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ✓ |
| Потпуно ван мреже, без телеметрије | ~ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Може да користи и моделе у облаку | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Преносиво, без инсталације | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? |
| Docker / постављање на сервер | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ✓ | ? | ✓ | ✓ | ? |
| Приказује „размишљање” модела | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? |
| Фино подешавање (LoRA) у апликацији | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? |
| Уграђени каталог модела и преузимање | ✓ | ✓ | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Последња виђена верзија | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 | 0.24.0 | 1.23.5 | 1.18.0 | ? | 2.2.0 | 1.19.0 | 0.2.85 (WebLLM) |

✓ документовано · ~ делимично или само преко другог програма · ✗ није нађено у провереној документацији (не доказује да не постоји) · ? није проверено у овом ажурирању · — није применљиво (користи други погон).

## Како читати табелу

Colibri Companion је млад (алфа). Ollama, LM Studio, llama.cpp и Jan имају знатно више корисника, раде на знатно више модела и имају зрелу подршку за графичке картице, мобилне апликације, MCP алате и веће екосистеме; наш пут преко графичке картице је експериментални, а његова брзина на правим моделима није измерена (види BENCHMARKS.md). Овај пројекат се разликује у провери и ограничењима: цитати проверени реч по реч, поновљива извођења са потврдама, планер који пре учитавања каже да ли модел стаје, модели већи од меморије једног рачунара, алати за румунски и интерфејс на 27 језика. За најширу подршку моделима данас користите алат заснован на llama.cpp.

## Извори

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
- https://simple-repository.app.cern.ch/project/vllm
- https://docs.vllm.ai/en/stable/api/vllm/entrypoints/openai/models/
- https://docs.vllm.ai/en/v0.24.0/api/vllm/entrypoints/anthropic/api_router/
- https://github.com/chatboxai/chatbox
- https://www.majorgeeks.com/files/details/chatbox_ai.html
- https://docs.sillytavern.app/
- https://dev.co/ai/frameworks/sillytavern
- https://github.com/microsoft/foundry-local
- https://www.developersdigest.tech/local-models/runtimes/foundry-local
- https://devblogs.microsoft.com/foundry/foundry-local-v1-1/
- https://wiki.linux-server-admin.com/web-apps/genai/lobechat/history
- https://gitcode.com/GitHub_Trending/lo/lobe-chat/blob/canary/CHANGELOG.md
- https://github.com/langgenius/dify/releases
- https://www.everydev.ai/tools/dify/llms.txt
- https://sourceforge.net/projects/mlc-llm.mirror/
- https://www.everydev.ai/tools/webllm/llms.txt
