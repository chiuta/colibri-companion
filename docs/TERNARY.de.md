# Ternäre Gewichte (TQ2_0)

Die Engine liest, multipliziert, schreibt und erzeugt ternäre Tensoren: Jedes Gewicht ist −1, 0 oder +1 mal ein Skalierungsfaktor pro Block von 256 Gewichten (2 Bit pro Gewicht, 66 Byte pro Block). GGUF-Typ 35, Name `TQ2_0`.

## Was vorhanden ist

- Dekodierung, quantisiertes Matrixprodukt und GGUF-Ausgabe.
- Ein Quantisierer, der die beste Skalierung jedes Blocks durch exakte Suche findet (gewichtet mit der Wichtigkeitsmatrix, falls vorhanden).
- Das Rezept `TQ2_0` von `corbul quantize`; Embeddings und Ausgabeschicht bleiben bei 6 Bit.
- Tests: Hin- und Rückweg, feindliche Bytes und Werte sowie ein ganzes kleines Modell, das konvertiert, gespeichert, neu geladen und ausgeführt wird.

## Gemessen

Ein Thread, Matrix 1024 × 4096, synthetische Daten, AVX-512 VNNI, virtuelle Maschine mit 2 Kernen, 12. Dezember 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Das ist nur das Matrixprodukt, nicht die Token pro Sekunde eines Modells; andere Prozessoren liefern andere Werte.

## Grenzen

- Das Rezept ist für Modelle gedacht, die mit ternären Gewichten trainiert wurden. Ein gewöhnliches Modell, auf drei Werte reduziert, verliert den größten Teil seiner Qualität (relativer Logit-Fehler 0,63 beim Testmodell gegenüber 0,15 bei Q4_0).
- Die Bitanordnung wurde nach der öffentlichen Beschreibung des Formats geschrieben und nur mit unserem eigenen Kodierer geprüft; es wurde keine Datei eines anderen Werkzeugs gelesen.
- Die Modelldatei von openset-llm (`PTQ1_0`) wird nicht unterstützt: Ihr Aufbau ist auf den gelesenen Seiten nicht dokumentiert.

## Clean Room

Geschrieben, ohne den Quellcode von openset-llm, llama.cpp oder Locally Uncensored zu lesen; nur deren öffentliche Seiten wurden gelesen.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
