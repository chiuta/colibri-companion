# Modelle, die corbul ausführt und colibri nicht

Companion startet **corbul**, die eigene Engine, für jede GGUF-Datei, die colibri nicht importieren kann. Seit alpha.18 geht es für die folgenden Familien **direkt** dorthin, ohne vorher einen fehlschlagenden Import.

## Was corbul ausführt
- **Gemma 4** (E2B, E4B, 26B-A4B mit Experten, 31B) aus einer `.gguf`: gemischte gleitende und globale Aufmerksamkeit, Kopfgrößen je Schicht, Schlüssel als Werte auf globalen Schichten, proportionales RoPE, geteiltes K/V in den letzten Schichten, Embeddings je Schicht, das dichte MLP neben den gerouteten Experten, Begrenzung der Ausgabe-Logits.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, aus einer `.gguf`: LayerNorm, fusioniertes oder getrenntes QKV, gelernte / rotierende / ALiBi-Positionen, paralleles Residuum. Nur an kleinen synthetischen Modellen getestet. OPT hat keine GGUF-Konvertierung.
- **DeepSeek-V2/V3 und Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (dicht und MoE)**, aus einer `.gguf`, jeweils mit eigenem Modell und GPU für Attention, dichte Schichten und Experten. Nach den veröffentlichten Architekturen geschrieben; Tensor- und Schlüsselnamen folgen meiner Lesart der üblichen Konverter und sind **nicht an echten Dateien geprüft**.
- **`corbul scan [ORDNER…]`** findet die `.gguf`-Modelle auf einem Laufwerk oder in einem Ordner und gibt pro Datei aus, was der Header sagt (Architektur, Größe, Quantisierung, Kontext, Experten, Chat-Vorlage, Werkzeugaufrufe), ob corbul es ausführt, ob es in Speicher und Grafikkarte dieses Rechners passt, und eine **geschätzte** Dekodiergeschwindigkeit in Token/s auf CPU und GPU. Die Dateiangaben sind exakt; die Geschwindigkeiten stammen aus einem Speicherbandbreiten-Modell (die CPU-Bandbreite wird vor Ort gemessen, die der Karte kommt aus einer Tabelle nach Namen) und sind keine Messungen. Dieselben Angaben stehen im Modelle-Fenster unter jeder Datei.
- **DBRX, Phi-3.5-MoE**, aus einer `.gguf` (eigenes Modell, Experten pro Token gelesen). Phi-3.5-MoE nutzt nur die kurzen Rope-Faktoren, Kontexte über 4096 werden noch nicht skaliert. Nur synthetische Tests.
- **gpt-oss (20B, 120B)**, aus einer `.gguf` (inkl. MXFP4-Experten): Attention-Sinks, Gleitfenster, YaRN, begrenzte Experten-Aktivierung. Nur an kleinen synthetischen Modellen getestet. **GraniteMoE, GLM-4.5/4.6 MoE**: ebenfalls aus `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama und Mistral, Qwen und die übrigen Expertenfamilien, die die Engine schon hatte.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurrent und hybrid).

`corbul serve MODELL` beantwortet `/health`, `/v1/models`, `/v1/chat/completions` und `/v1/completions` (auch als Stream) mit der Chatvorlage des Modells, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` und `seed`. Eine Unterhaltung, die die vorige fortsetzt, liest ihren Verlauf nicht erneut.

## Was für diese Modelle nicht geht
Werkzeugaufrufe, strukturierte Ausgabe, mehrere Antworten je Anfrage, Embeddings, Kontextpakete (Companion nutzt dann den gewöhnlichen Chat), Bildeingabe, mehrere Modelle gleichzeitig. Gemma 4 wird nur aus `.gguf` gelesen, nicht aus safetensors-Ordnern. Eine GGUF ohne eigenes Vokabular kann eine danebenliegende `tokenizer.json` verwenden.

## Was nicht geprüft ist
Alles ist an **kleinen synthetischen Modellen** getestet (eigene Invarianten: Cache gleich Neuberechnung, gleitende Fenster, geteiltes K/V, Routing, quantisierte Experten, die HTTP-Antworten). **Nichts wurde mit einer echten Gemma-4-Datei verglichen.** Wirken die Antworten einer echten Datei falsch, führe `corbul serve DATEI.gguf` selbst aus und schicke die Ausgabe; zuerst prüft man das Muster gleitend/global und die RoPE-Tabellen.

## Noch nicht unterstützt
Noch nicht: Attention, Softmax und Router der eigenen Modellfamilien auf der GPU (bleiben auf der CPU; nur die großen Matrizen werden ausgelagert), Geschwindigkeit auf echter Hardware und HQQ mit quantisierten Scales/Zeros oder `view_as_float`. Alle übrigen hier genannten Architekturen laufen als eigenes Modell aus GGUF oder einem safetensors-Ordner (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), mit GPU und CPU-Rückfall; nur synthetische Tests.
