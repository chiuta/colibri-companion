# Porównanie z innymi aplikacjami lokalnej SI (2 grudnia 2026)

Gdzie stoją Colibri Companion i jego silnik corbul obok programów najczęściej używanych do uruchamiania modeli językowych na własnym komputerze. Sprawdzone 2 grudnia 2026 na stronach i w notatkach wydań każdego projektu; wersje szybko się zmieniają, sprawdź ponownie, zanim zaufasz wierszowi.

## Tabela

| Funkcja | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Licencja open source | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ? | ✓ | ~ AGPL-3.0 |
| Własny silnik wnioskowania (nie llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ~ | ✓ | ✗ | ✗ | — |
| Aplikacja desktopowa dla zwykłych użytkowników | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ |
| Przyspieszenie kartą graficzną na co dzień | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — |
| Serwer w stylu OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? |
| Serwer w stylu Anthropic | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ? | ✓ | ? | ✓ | ? |
| Czat z własnymi dokumentami | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ |
| Cytaty sprawdzane słowo w słowo podczas pisania | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Narzędzia MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ✓ | ✓ |
| Kilka komputerów dzieli jeden model | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — |
| Wejście obrazu | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? |
| Mowa na tekst | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Generowanie obrazów | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ |
| Dekodowanie spekulatywne | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Stan długiego pytania zapisany na dysku | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Tryb powtarzalny z potwierdzeniami | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Aplikacja w wielu językach | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? |
| Wywoływanie narzędzi (funkcji) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Wyjście strukturalne (schemat JSON, gramatyki) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Embeddings (wektory tekstu) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Wyszukiwanie w sieci | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ |
| Wykonywanie kodu lub agenci | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ |
| Wielu użytkowników z rolami | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ |
| Zamiana tekstu na mowę | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ✓ | ✓ |
| Obsługa NPU | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Wiersz poleceń / tryb bez interfejsu | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| W pełni offline, bez telemetrii | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Może też używać modeli w chmurze | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ |
| Przenośna, bez instalacji | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? |
| Docker / wdrożenie na serwerze | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Pokazuje „myślenie” modelu | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Dostrajanie (LoRA) w aplikacji | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Wbudowany katalog modeli i pobieranie | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Ostatnia widziana wersja | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 |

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
