# Porównanie z innymi aplikacjami lokalnej SI (2 grudnia 2026)

Gdzie stoją Colibri Companion i jego silnik corbul obok programów najczęściej używanych do uruchamiania modeli językowych na własnym komputerze. Sprawdzone 2 grudnia 2026 na stronach i w notatkach wydań każdego projektu; wersje szybko się zmieniają, sprawdź ponownie, zanim zaufasz wierszowi.

## Tabela

| Funkcja | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio | vLLM | Chatbox | SillyTavern | Foundry Local | LobeChat | Dify | MLC LLM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Licencja open source | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ✓ Apache-2.0 | ✓ | ~ AGPL-3.0 | ✓ Apache-2.0 | ✓ GPL-3.0 | ✓ AGPL-3.0 | ~ SDK MIT | ~ custom | ~ custom | ✓ Apache-2.0 |
| Bezpłatne | ✓ | ? | ? | ✓ | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ? | ~ | ? |
| Bez konta i rejestracji | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Aplikacja desktopowa dla zwykłych użytkowników | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| Windows, macOS i Linux | ✓ | ✓ | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ? | — | ✓ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ~ | ✓ | ? | — | ? |
| Jasny i ciemny motyw | ✓ | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? |
| Etykiety dla czytników ekranu i motyw o wysokim kontraście | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Przeciąganie plików do rozmowy | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Aplikacja w wielu językach | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ 9 | ? | ? | ? | ? | ? |
| Przenośna, bez instalacji | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? |
| W pełni offline, bez telemetrii | ~ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Wbudowany katalog modeli i pobieranie | ✓ | ✓ | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Poleca model pasujący do Twojego komputera | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Wznawialne pobieranie modeli | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Wyszukiwanie i eksport rozmów | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Biblioteka promptów / ustawień wstępnych | ✗ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? |
| Aplikacja mobilna (Android / iOS) | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ~ | ~ | ? | ? | ✓ |
| Pokazuje „myślenie” modelu | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? |
| Wbudowane tłumaczenie | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? |
| Może też używać modeli w chmurze | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Wiersz poleceń / tryb bez interfejsu | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ✓ |
| Biblioteka / SDK dla programistów | ~ | ✓ | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Przyspieszenie kartą graficzną na co dzień | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — | ✓ | — | — | ✓ | — | — | ✓ |
| Skwantyzowana pamięć kontekstu (cache KV) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Wiele formatów kwantyzacji (GGUF, AWQ, GPTQ…) | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Serwer w stylu OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ✓ | — | ? | ✓ |
| Serwer w stylu Anthropic | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ? | — | ? | ? |
| OpenAI Responses API | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Backend dla agentów programistycznych (Claude Code) | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Wywoływanie narzędzi (funkcji) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? |
| Wyjście strukturalne (schemat JSON, gramatyki) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ |
| Zaawansowane samplery (Mirostat, DRY, XTC) | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Embeddings (wektory tekstu) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Wejście obrazu | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ? | ✓ | ? | ? | ? |
| OCR dla zeskanowanych plików | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? |
| Mowa na tekst | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Zamiana tekstu na mowę | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ~ | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| API głosowe w czasie rzeczywistym | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Generowanie obrazów | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Wyszukiwanie w sieci | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? |
| Czat z własnymi dokumentami | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Wiedza ze stron WWW, YouTube lub GitHub | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? |
| Wybór wektorowej bazy danych | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Pamięć między rozmowami | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? | ? |
| Narzędzia MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ~ | ✓ | ~ | ? | ? | ? | ✓ | ✓ | ? |
| Artefakty / kanwa dla generowanych dokumentów | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ? |
| Persony / karty postaci | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? |
| Kilka modeli załadowanych naraz | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Ładowanie adapterów LoRA w locie | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Wtyczki lub rozszerzenia | ✗ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Zaplanowane zadania i automatyzacje | ✗ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Docker / wdrożenie na serwerze | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ✓ | ? | ✓ | ✓ | ? |
| Osadzalny widżet czatu | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Wielu użytkowników z rolami | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ~ | ? |
| Panel administracyjny dla zespołów | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? |
| Wdrożenie Kubernetes / Helm | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? |
| Własny silnik wnioskowania (nie llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ✗ | ✓ | ✗ | ✗ | — | ✓ | — | — | ✗ | — | — | ✓ |
| Modele poza transformerami (Mamba, RWKV) | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Modele mieszanki ekspertów | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Dekodowanie spekulatywne | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Reranking (zmiana kolejności) | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Obsługa NPU | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Kilka kart graficznych w jednym komputerze | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Podział CPU + GPU dla modeli większych niż pamięć wideo | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Działa w przeglądarce | ✗ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ |
| Kilka komputerów dzieli jeden model | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — | ✓ | — | — | ? | — | — | ? |
| Stan długiego pytania zapisany na dysku | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Wiele zapytań naraz (batching) | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Wykonywanie kodu lub agenci | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ? |
| Dostrajanie (LoRA) w aplikacji | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? |
| Wizualny kreator przepływów pracy | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Jednokrotne logowanie (OIDC) | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? |
| Metryki użycia i śledzenie | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? |
| Cytaty sprawdzane słowo w słowo podczas pisania | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Tryb powtarzalny z potwierdzeniami | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Ostatnia widziana wersja | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 | 0.24.0 | 1.23.5 | 1.18.0 | ? | 2.2.0 | 1.19.0 | 0.2.85 (WebLLM) |

✓ udokumentowane · ~ częściowo lub tylko przez inny program · ✗ nie znaleziono w sprawdzonej dokumentacji (nie dowodzi braku) · ? niesprawdzone w tej aktualizacji · — nie dotyczy (używa innego silnika).

## Jak czytać tabelę

Colibri Companion jest młody (alfa). Ollama, LM Studio, llama.cpp i Jan mają znacznie więcej użytkowników, działają na znacznie większej liczbie modeli i mają dojrzałą obsługę kart graficznych, aplikacje mobilne, narzędzia MCP i większe ekosystemy; nasza ścieżka przez kartę graficzną jest eksperymentalna, a jej szybkość na prawdziwych modelach nie jest zmierzona (zob. BENCHMARKS.md). Ten projekt różni się weryfikacją i granicami: cytaty sprawdzane słowo w słowo, powtarzalne uruchomienia z potwierdzeniami, planista, który przed załadowaniem mówi, czy model się zmieści, modele większe niż pamięć jednego komputera, narzędzia dla rumuńskiego i interfejs w 27 językach. Dla najszerszej obsługi modeli dziś użyj narzędzia opartego na llama.cpp.

## Źródła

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
