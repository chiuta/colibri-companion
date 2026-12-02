# Порівняння з іншими застосунками локального ШІ (2 грудня 2026 р.)

Де перебувають Colibri Companion і його рушій corbul поруч із програмами, якими найчастіше запускають мовні моделі на власному комп'ютері. Перевірено 2 грудня 2026 р. за сторінками й нотатками про випуски кожного проєкту; версії швидко змінюються, перевірте знову, перш ніж покладатися на рядок.

## Таблиця

| Функція | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio | vLLM | Chatbox | SillyTavern | Foundry Local | LobeChat | Dify | MLC LLM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ліцензія з відкритим кодом | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ✓ Apache-2.0 | ✓ | ~ AGPL-3.0 | ✓ Apache-2.0 | ✓ GPL-3.0 | ✓ AGPL-3.0 | ~ SDK MIT | ~ custom | ~ custom | ✓ Apache-2.0 |
| Власний рушій виведення (не llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ✗ | ✓ | ✗ | ✗ | — | ✓ | — | — | ✗ | — | — | ✓ |
| Настільний застосунок для звичайних користувачів | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| Прискорення відеокартою в повсякденному використанні | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — | ✓ | — | — | ✓ | — | — | ✓ |
| Сервер у стилі OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ✓ | — | ? | ✓ |
| Сервер у стилі Anthropic | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ? | — | ? | ? |
| Чат зі своїми документами | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Цитати, перевірені слово в слово під час запису | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Інструменти MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ~ | ✓ | ~ | ? | ? | ? | ✓ | ✓ | ? |
| Кілька комп'ютерів ділять одну модель | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — | ✓ | — | — | ? | — | — | ? |
| Введення зображень | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ? | ✓ | ? | ? | ? |
| Мовлення в текст | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Генерація зображень | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Спекулятивне декодування | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Стан довгого запитання на диску | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Відтворюваний режим із квитанціями | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Застосунок багатьма мовами | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ 9 | ? | ? | ? | ? | ? |
| Виклик інструментів (функцій) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? |
| Структурований вивід (JSON-схема, граматики) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ |
| Embeddings (текстові вектори) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Пошук в інтернеті | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? |
| Виконання коду або агенти | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ? |
| Кілька користувачів з ролями | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ~ | ? |
| Синтез мовлення | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ~ | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Підтримка NPU | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Командний рядок / режим без інтерфейсу | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ✓ |
| Повністю офлайн, без телеметрії | ~ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Може працювати і з хмарними моделями | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Портативна, без встановлення | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? |
| Docker / розгортання на сервері | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ✓ | ? | ✓ | ✓ | ? |
| Показує «міркування» моделі | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? |
| Донавчання (LoRA) у застосунку | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? |
| Вбудований каталог моделей і завантаження | ✓ | ✓ | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Остання побачена версія | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 | 0.24.0 | 1.23.5 | 1.18.0 | ? | 2.2.0 | 1.19.0 | 0.2.85 (WebLLM) |

✓ задокументовано · ~ частково або лише через іншу програму · ✗ не знайдено в перевіреній документації (не доводить відсутність) · ? не перевірено в цьому оновленні · — незастосовно (використовує інший рушій).

## Як читати таблицю

Colibri Companion молодий (альфа). Ollama, LM Studio, llama.cpp і Jan мають значно більше користувачів, працюють із набагато більшою кількістю моделей і мають зрілу підтримку відеокарт, мобільні застосунки, інструменти MCP та більші екосистеми; наш шлях через відеокарту експериментальний, а його швидкість на справжніх моделях не виміряна (див. BENCHMARKS.md). Цей проєкт відрізняється перевіркою та межами: цитати, перевірені слово в слово, відтворювані запуски з квитанціями, планувальник, що перед завантаженням каже, чи вміститься модель, моделі більші за пам'ять одного комп'ютера, інструменти для румунської та інтерфейс 27 мовами. Для найширшої підтримки моделей сьогодні користуйтеся інструментом на основі llama.cpp.

## Джерела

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
