# Gemessene Geschwindigkeiten (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Gemessen mit `corbul bench MODELL --prompt-tokens 32,128,512 --gen-tokens 24` auf einem kleinen Rechner: 2 Threads, AVX-512, 7 GB RAM, **ohne Grafikkarte**. Lesen ist die eingehende Frage (in Stücken, im Stapel); Schreiben ist die ausgehende Antwort, ein Token nach dem anderen. Ein Lauf pro Modell, auf einem einzigen Rechner; kein Vergleich mit anderen Programmen.

| Modell (GGUF) | Token der Frage | Lesen Tok/s | Schreiben Tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Das Diagramm zeigt die Zeile mit 128 Token. Bei Gemma 4 E2B enthält die Zeile mit 32 Token das erste Laden der Gewichte von der Platte. Vor dem Stapellesen lief das Lesen mit der Geschwindigkeit des Schreibens; hier ist es etwa 5- bis 10-mal schneller.

Nicht gemessen: Geschwindigkeit auf der Grafikkarte, größere Modelle und jedes andere Programm. Um Ihre Zahlen beizusteuern, führen Sie `corbul bench` aus und senden Sie das Ergebnis.
