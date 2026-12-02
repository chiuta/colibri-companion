# Die Clean-Room-Engine (`companion-engine` und `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md)

Weitere Dokumente: [INNOVATIONS.md](INNOVATIONS.de.md) · [QUICKSTART.md](QUICKSTART.de.md) · [CLEANROOM.md](CLEANROOM.de.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.de.md)

**Status: Alpha.** Alles Folgende wurde mit kleinen synthetischen Checkpoints, mit Tokenizer-Referenzdateien und mit aufgezeichnetem Beispieltext getestet. **Kein echtes, von Hugging Face heruntergeladenes Modell wurde von den Autoren durch diese Engine laufen gelassen**, eine GPU hat es nur im Protokoll eines Testers ausgeführt (RTX 2080: ein Teil der Matrizen eines Gemma-4-Modells; Genauigkeit gegenüber der CPU und Geschwindigkeit wurden nicht gemessen), und die Codepfade für ARM, macOS und Windows wurden hier nicht ausgeführt. Lies „Verifiziert und nicht verifiziert“, bevor du einer Aussage traust. `corbul capabilities` gibt dieselben Grenzen aus der Binärdatei selbst aus.

## Was es ist

Eine lokale Inferenz-Engine für Sprachmodelle, von Grund auf in Rust geschrieben, auf Basis öffentlicher Dateiformat-Beschreibungen und veröffentlichter Fachartikel.

| Crate | Was es ist |
|---|---|
| `crates/engine` (`companion-engine`) | Die Bibliothek: Dateiformate, Tokenizer, Quantisierung, Vorwärtsdurchläufe, Sampling und die zusätzlichen Werkzeuge aus INNOVATIONS.md. Laufzeitabhängigkeiten: nur `serde_json` und `memmap2`. |
| `crates/engine-cli` (`corbul`) | Die Kommandozeile und ein lokaler Server, kompatibel mit OpenAI, Ollama und Anthropic, mit eingebauter Weboberfläche. Hängt von der Bibliothek und von `serde_json` ab. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL-Kernel und eine CPU-Emulation davon. Der Geräte-Runner (`wgpu`, `pollster`) liegt hinter dem Cargo-Feature `wgpu`, das standardmäßig aus ist. **Die veröffentlichten `corbul`-Builds nutzen `--features wgpu`: dichte Modelle und Gemma 4 legen ihre großen Matrizen innerhalb eines Speicherbudgets auf die Karte (90 % der Karte, immer 1,5 GB frei) und lassen den Rest auf der CPU; ohne das Feature gibt `corbul doctor` nur den Fähigkeitsbericht aus.** |

Sie ist von der Desktop-App Colibri Companion getrennt und ersetzt sie nicht; die App steuert weiterhin das colibri von JustVugg. Diese Engine als alternatives Back-End der App zu nutzen, ist geplant, aber nicht umgesetzt.

## Was unterstützt wird

**Dateien.** GGUF v2 und v3 (Header und Tensortabelle werden gelesen, ohne die Gewichte zu berühren); ein streamender GGUF-Writer für Ausgaben, die größer als der RAM sind; safetensors, einzeln oder in Shards mit Index; Hugging-Face-`config.json`, `tokenizer.json` und Chat-Templates; ein Modell-Downloader (Modul `hub`, über `curl`, mit `wget` als anonymem Ersatz; Fortsetzen, SHA-256-Prüfungen, an einen Commit gebundene Downloads, Größenobergrenzen, Ablehnung von Weiterleitungen auf reines http).

**Quantisierung.** Dekodiert: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 Typen). Für dieselben Typen gibt es Encoder, mit Gewichtung durch eine Importance-Matrix und mit Rezepten pro Tensor. Die Gewichte bleiben im Speicher quantisiert; das Matrix-Vektor-Produkt entpackt nie die ganze Matrix. **Nicht unterstützt:** die übrigen i-Quants (IQ1, IQ2, IQ3), deren Nachschlagetabellen hier nicht nachgebaut sind, und jeder Typ, der nicht in der Liste steht. IQ4_NL und IQ4_XS wurden nach der Formatbeschreibung geschrieben und mit von Hand gebauten Blöcken geprüft; keine mit einem anderen Werkzeug erzeugte Datei wurde gelesen.

**Architekturen.**

| Familie | Zustand in `corbul` |
|---|---|
| Dichte Decoder: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 und ähnliche (RMS- oder Layer-Norm, GQA/MQA, RoPE mit linearer, Llama-3-, YaRN- und LongRoPE-Skalierung und partieller Rotation, QK-Norm, Biases, Soft-Capping, Gleitfenster, gated oder einfaches MLP) | Geladen und ausgeführt (Chat-Template, serve, alle Optionen) |
| Mixture of Experts: Mixtral, Qwen-MoE, gestapelte GGUF-Experten, geteilte Experten, geroutete Experten, die mit einem LRU-Cache von der Platte gestreamt werden | Geladen und ausgeführt |
| Zustandsraum: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (Modul `ssm`) | Von `generate` und `chat` als **reine Textfortsetzung** ausgeführt: kein Chat-Template, keine strukturierte Ausgabe, kein `serve`. RWKV in GGUF-Form wird nicht unterstützt (nur safetensors) |
| Hybrid: Jamba und Bamba (Modul `hybrid`) | Wie die Zeile zum Zustandsraum. Zamba und Zamba2 werden nicht unterstützt |
| Multi-Head Latent Attention (DeepSeek-V2/V3, Kimi-K2; Modul `mla`) | **Nur Bibliothek.** Der Baustein existiert und ist auf interne Konsistenz getestet, aber `corbul` setzt ein solches Modell nicht zusammen (`corbul capabilities` sagt nein) |
| Vision-Encoder (ViT, CLIP, SigLIP; Modul `vision`, Decoder in `imageio`) und Sprach-Front-End plus ein Runner im Whisper-Layout (Modul `audio`) | **Nur Bibliothek.** `corbul` nimmt nur Text an |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, Encoder-Decoder-Modelle (T5…), RoBERTa/XLM-R- und andere Nicht-BERT-Encoder | Nicht unterstützt; `corbul` sagt das, statt zu raten |
| Encoder der BERT-Familie (BERT, MiniLM, bge, e5, ms-marco-Cross-Encoder; Module `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Nur Hugging-Face-Ordner. Geprüft gegen eine schlichte f64-Referenz, der WordPiece-Tokenizer gegen die BERT-Referenz von llama.cpp (46 von 46 Fällen); kein echter Checkpoint wurde ausgeführt |
| Endpunkte für Embeddings (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Funktionieren: zusammengefasste letzte Hidden-States (Mittel, letzter oder erster), standardmäßig Einheitslänge |
| Endpunkte für Reranking | Antworten mit 501 (nicht implementiert) |

**Tokenizer.** Byte-Level-BPE und Modelle im SentencePiece-Stil, Pre-Tokenizer-Regeln für 12 Familien, hinzugefügte Tokens, Byte-Fallback, Templates aus `tokenizer_config.json` und aus GGUF-Metadaten. WordPiece (BERT-Familie) hat im Modul `wordpiece` einen eigenen Tokenizer: Hugging-Face-`tokenizer.json` und GGUF-`bert`-Vokabulare, 46 von 46 Fällen gleich der BERT-Referenz von llama.cpp.

**Sampling.** Temperatur, Top-k, Top-p, Min-p, Typical-p, Wiederholungs-, Präsenz- und Häufigkeitsstrafen, Mirostat 1 und 2, DRY, XTC, eine JSON-Sampler-Spezifikation, Zufall mit Seed; eingeschränktes Dekodieren per JSON, JSON Schema, regulärem Ausdruck oder GBNF-Grammatik (mit Arbeitsbudgets, damit eine feindliche Grammatik den Prozess nicht aufhängen kann); Logit-Bias und Stopp-Strings über den Server. Spekulatives Dekodieren: Entwurfsmodell, Prompt-Lookup, Selbstspekulation (siehe INNOVATIONS.md).

**Server.** `corbul serve` bietet `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` und `/v1/messages/count_tokens` (Anthropic-Stil), die Ollama-Endpunkte `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, die Modellverwaltung `/models`, `/models/load`, `/models/unload`, dazu `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` und die Weboberfläche unter `/` und `/ui` (acht Sprachen). Tool-Calling wird über die Chat-Templates unterstützt. Die Embedding-Routen (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) liefern pro Eingabe einen Vektor aus den normierten Hidden-States der letzten Schicht; der Body nimmt `input` (ein Text, Token-IDs oder eine Liste von beidem; höchstens 64 Eingaben und 65.536 Token), `pooling` (`mean` Standard, `last`, `first`), `normalize` (Standard true), `dimensions`, `truncate` und `encoding_format` (`float` oder `base64`). Sie sind für Decoder-Modelle gedacht, deren Vektoren brauchbar, aber nicht für die Suche trainiert sind. Mit `--encoder ORDNER` (ein Ordner der BERT-Familie) antworten dieselben Routen aus diesem Encoder, wenn `model` der Ordnername ist oder kein Decoder geladen ist, mit dem Pooling, mit dem er trainiert wurde (`pooling` kann `cls` oder `mean` sein); `/v1/rerank` und `/rerank` bewerten dann `documents` gegen `query` mit einem Cross-Encoder (`top_n`, `return_documents`). Ohne `--encoder` antworten die Rerank-Routen mit 501; ein Encoder ohne Klassifikationskopf antwortet mit 400. Streaming-Antworten enthalten keinen Zitatblock.

**Hardware.** CPU-Kernel werden zur Laufzeit gewählt: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon und neon+dotprod (aarch64); `ENGINE_SIMD` erzwingt einen davon. Ein dauerhafter Thread-Pool, Hardware- und NUMA-Erkennung und ein Planer (`corbul plan`, `corbul doctor`) entscheiden, was im RAM bleibt. Die GPU-Kernel sind nie auf einer GPU gelaufen (siehe unten).

## Exaktheit

- **Dichte f32-Gewichte:** Die gebündelten und die Ein-Token-Pfade, das Mesh, das Layer-Streaming und die Caches liefern bitidentische Logits.
- **Quantisierte Gewichte:** Bitidentität zwischen gebündelter und Ein-Token-Auswertung gilt nur, wenn `exact_batch` eingeschaltet ist. Die Verifikation, die Verifikationsrunden der Selbstspekulation und der Batching-Executor schalten es ein. Das normale Prefill nutzt einen schnelleren Pfad (erst dequantisieren, dann kacheln) und unterscheidet sich von der Ein-Token-Auswertung nur durch Rundungsrauschen.
- **Reproduzierbarer Modus** (`--reproducible` oder `ENGINE_REPRODUCIBLE=1`): identische Ergebnisse über die x86-Kernelvarianten und Thread-Zahlen, die wir testen konnten. ARM wurde nicht getestet. Er kostet Geschwindigkeit.
- Mirostat 1 verwendet in seiner Schätzung die Zahl der verbleibenden Kandidaten, nicht die Vokabulargröße (dokumentierte Abweichung).

## Verifiziert und nicht verifiziert

| Bereich | Zustand |
|---|---|
| Unit-, Integrations-, adversariale und Fuzz-Tests mit synthetischen Checkpoints (Linux x86-64). Die Zahlen ändern sich mit jedem Commit; führe `cargo test --workspace` aus, um die aktuelle Zahl zu sehen | Beim letzten vollständigen Lauf bestanden. Feindliche und abgeschnittene Dateien liefern Fehler. |
| Tokenizer gegen llama.cpp-Referenzdateien, 12 Familien | 46 von 46 Fällen stimmen überein (Referenzdateien von GitHub geholt; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Nur der Tokenizer, keine ganzen Modelle. |
| Echtes Hugging-Face-Modell über `corbul` (beliebige Familie) | **Von den Autoren nicht ausgeführt.** Die Build-Sandbox konnte huggingface.co nicht erreichen. Ein manueller CI-Job lässt ein winziges Llama-GGUF (`stories260K`) durch die CLI laufen; er ist noch nicht gelaufen |
| Q/K-Zeilenpermutation im llama.cpp-Stil, GGUF-Metadatenvarianten | Nach öffentlichen Beschreibungen implementiert; an echten Dateien nicht geprüft |
| Quantisierer und Dequantisierer | Von Hand berechnete Blöcke und Rundreisen; nicht mit Dateien anderer Werkzeuge verglichen |
| GPU-Ausführung | **Teilweise ausgeführt.** Die Kernel sind durch `naga` und eine Rust-Emulation validiert; `corbul` startet mit einem Selbsttest auf der Karte und fällt für Matrizen ohne Kernel auf die CPU zurück. Das Protokoll eines Testers (RTX 2080) zeigt 181 von 329 Matrizen auf der Karte; Geschwindigkeit, Genauigkeit gegenüber der CPU und andere Hersteller sind ungeprüft |
| ARM / NEON, macOS, Windows | **Hier nicht ausgeführt.** Die Sonden sind an aufgezeichnetem Beispieltext getestet. Der CI-Workflow hat dafür eine Matrix, ist aber nie gelaufen |
| Mamba, RWKV, Jamba/Bamba, MLA, Vision, Audio | Nur Tests auf interne Konsistenz; kein echter Checkpoint wurde verwendet |
| Mesh | Nur Loopback; authentifiziert, nicht verschlüsselt; keine Geschwindigkeitsmessung |
| Geschwindigkeit | **Keine verlässlichen Zahlen.** Die Build-Maschine hatte zwei geteilte Kerne. Die Geschwindigkeiten des Autopiloten sind Schätzungen |
| Lizenzen der Abhängigkeiten | Mit `cargo-deny` bei Commit b496ba5 geprüft; spätere Änderungen wurden nicht erneut geprüft |
| Übersetzungen der Dokumente | Maschinell unterstützt; noch keine Prüfung durch Muttersprachler |

## Umgebungsvariablen

| Variable | Wirkung |
|---|---|
| `COLIBRI_THREADS` | Größe des globalen Thread-Pools (Standard: nutzbare Kerne). Wird zuerst von der Bibliothek gelesen |
| `ENGINE_SIMD` | Erzwingt eine Kernelvariante per Namen (Benchmarks, Fehlerberichte) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` oder `on`: reproduzierbarer Modus von Anfang an |
| `ENGINE_BACKEND` | `cpu`, `gpu` oder `auto` (nicht gesetzt = auto). Auch `corbul` liest sie: `ENGINE_BACKEND=cpu` hält alles auf der CPU (nützlich zum Vergleich der Geschwindigkeiten oder um die Grafikkarte auszuschließen) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Adapterwahl für das GPU-Crate: Index, Grafik-API, Software-Adapter erlauben. Vom Fähigkeitsbericht von `corbul doctor` gelesen; die Engine selbst wählt den Adapter nach ihren Standardregeln |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Zugriffstoken für geschützte Repositories (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Spiegel des Hugging-Face-Hosts |
| `CORBUL_TOKEN` | Gemeinsames Bearer-Token von `corbul serve` (wie `--token`) |
| `CORBUL_MESH_KEY` | Mesh-Schlüssel für `worker` und `--workers`/`--discover` (wie `--key`) |
| `CORBUL_CONFIG_DIR` | Wo die von `POST /api/create` erzeugten Modelfiles liegen (wie `--config-dir`; Standard `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Ordner der auf der Festplatte gehaltenen Prüfpunkte langer Fragen (wie `--state-dir`; die App setzt ihn auf den Ordner `state` ihrer Daten; Größenlimit `--state-max`, standardmäßig 2 GB). Nur Gemma 4 speichert seinen Zustand |
| `CORBUL_PREFILL_DEVICE` | `gpu` oder `cpu`: wer einen langen Prompt liest (Standard: die ersten Stücke werden auf beiden gemessen und die schnellere Seite bleibt; das Protokoll nennt sie) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Werden unter Windows von der Hardware-Sonde gelesen; du setzt sie nicht |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Steuerung der Testsuite: Vokabularordner, Familien einschränken, einen übersprungenen Test fehlschlagen lassen, fehlendes `curl`/`wget` fehlschlagen lassen, Golden-Hashes neu erzeugen, Größe des adversarialen Laufs |

## Clean-Room-Erklärung

Beim Schreiben dieser Engine wurde kein Code von colibri, llama.cpp oder einer anderen Inferenz-Engine gelesen oder kopiert. Die Formate und Algorithmen stammen aus öffentlichen Spezifikationen, Fachartikeln und Dateilayouts. Das Modell, das den Code geschrieben hat, wurde mit öffentlichen Texten trainiert, die solche Projekte enthalten können; den Prozess und seine Grenzen beschreibt [CLEANROOM.md](CLEANROOM.de.md).

## Vergleich mit anderen lokalen Engines

Wir haben keinen direkten Benchmark durchgeführt, deshalb gibt es hier keine Aussagen zu Geschwindigkeit oder Qualität.

- Etablierte Engines (llama.cpp, Ollama, mistral.rs, vLLM) wurden mit Tausenden echter Checkpoints betrieben, haben funktionierende GPU-Back-Ends, decken mehr Architekturen und Quantisierungsformate ab, einschließlich i-Quants, und verarbeiten Vision-Modelle. Diese Engine hat davon noch nichts nachzuweisen. Wenn du heute etwas brauchst, das mit einem bestimmten großen Modell funktioniert, nimm eine davon.
- Was diese Engine anders zu machen versucht: eingebaute Integritätswerkzeuge (zitatgesperrte Quellenangaben, reproduzierbarer Modus mit Quittungen, Unsicherheitsanalysen, ein Planer, der „das läuft nicht“ sagt, statt abzustürzen), Sprachwerkzeuge mit Rumänisch an erster Stelle, Modelle, die größer sind als dein RAM oder deine Maschine, eine kleine Rust-Codebasis mit zwei Bibliotheksabhängigkeiten und ausschließlich permissive Lizenzen.
- Seit alpha.26 liest die Engine eine lange Frage in Stücken von bis zu 256 Token, kann die schweren Produkte auf der Grafikkarte rechnen (sie misst beide Seiten und behält die schnellere; eine Karte, die falsch antwortet, wird abgeschaltet) und legt Prüfpunkte langer Fragen auf der Platte ab, damit eine wiederholte Frage nicht erneut gelesen wird. Nichts davon wurde gegen llama.cpp, Ollama oder LM Studio gemessen. Deren Lesen auf der Grafikkarte (CUDA, Vulkan, ROCm) ist ausgereift und dürfte auf demselben Rechner schneller sein. Mit `corbul bench model.gguf` messen Sie auf Ihrem eigenen Computer.

## Bibliothekskarte

Formate und Laden: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modelle: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Laufzeit: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Besondere Funktionen: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Rechenaufwand zur Laufzeit, Abstimmung, Retrieval: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodal: `vision`, `audio`. Welche davon `corbul` erreicht, steht in INNOVATIONS.md; die Bibliotheks-APIs können sich noch ändern.
