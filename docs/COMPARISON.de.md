# Vergleich mit anderen lokalen KI-Anwendungen (2. Dezember 2026)

Wo Colibri Companion und seine Engine corbul neben den Programmen stehen, mit denen man am häufigsten Sprachmodelle auf dem eigenen Rechner ausführt. Geprüft am 2. Dezember 2026 anhand der eigenen Seiten und Release-Notizen jedes Projekts; Versionen ändern sich schnell, prüfen Sie erneut, bevor Sie sich auf eine Zeile verlassen.

## Tabelle

| Funktion | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Open-Source-Lizenz | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ? | ✓ | ~ AGPL-3.0 |
| Eigene Inferenz-Engine (nicht llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ~ | ✓ | ✗ | ✗ | — |
| Desktop-App für gewöhnliche Nutzer | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ |
| GPU-Beschleunigung im Alltag | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — |
| Server im OpenAI-Stil | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? |
| Server im Anthropic-Stil | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ? | ✓ | ? | ✓ | ? |
| Chat mit eigenen Dokumenten | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ |
| Zitate beim Schreiben wortgenau geprüft | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP-Werkzeuge | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ✓ | ✓ |
| Mehrere Rechner teilen ein Modell | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — |
| Bildeingabe | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? |
| Sprache zu Text | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Bilderzeugung | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ |
| Spekulatives Dekodieren | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Zustand einer langen Frage auf der Platte | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Reproduzierbarer Modus mit Belegen | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| App in vielen Sprachen | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? |
| Werkzeugaufrufe (Funktionen) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Strukturierte Ausgabe (JSON-Schema, Grammatiken) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Embeddings (Textvektoren) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Websuche | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ |
| Code-Ausführung oder Agenten | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ |
| Mehrere Benutzer mit Rollen | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ |
| Sprachausgabe | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ✓ | ✓ |
| NPU-Unterstützung | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Kommandozeile / Betrieb ohne Oberfläche | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Komplett offline, ohne Telemetrie | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Kann auch Cloud-Modelle nutzen | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ |
| Portabel, ohne Installation | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? |
| Docker / Server-Betrieb | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Zeigt das „Denken” des Modells | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Feinabstimmung (LoRA) in der App | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Integrierter Modellkatalog mit Download | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Zuletzt gesehene Version | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 |

✓ dokumentiert · ~ teilweise oder nur über ein anderes Programm · ✗ in der geprüften Dokumentation nicht gefunden (kein Beweis für das Fehlen) · ? in dieser Aktualisierung nicht geprüft · — nicht zutreffend (nutzt eine andere Engine).

## So liest man die Tabelle

Colibri Companion ist jung (Alpha). Ollama, LM Studio, llama.cpp und Jan haben weit mehr Nutzer, laufen mit weit mehr Modellen und bieten ausgereifte Grafikkartenunterstützung, mobile Apps, MCP-Werkzeuge und größere Ökosysteme; unser Grafikkartenweg ist experimentell, und seine Geschwindigkeit mit echten Modellen ist nicht gemessen (siehe BENCHMARKS.md). Anders macht dieses Projekt die Prüfung und die Grenzen: wortgenau geprüfte Zitate, reproduzierbare Läufe mit Belegen, ein Planer, der vor dem Laden sagt, ob das Modell passt, Modelle größer als der Speicher eines Rechners, Werkzeuge für Rumänisch und eine Oberfläche in 27 Sprachen. Für die breiteste Modellunterstützung heute nutzen Sie ein Werkzeug auf Basis von llama.cpp.

## Quellen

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
