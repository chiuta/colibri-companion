# GGUF-Dateien mit corbul ausführen

Colibri importiert nur die Modellfamilien, die es implementiert (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo und einige weitere). Ein GGUF einer anderen Familie, etwa Gemma, lässt sich nicht importieren. Colibri Companion versucht dann die eigene Engine **corbul**, die die `.gguf`-Datei direkt liest.

- Unter *Meine Modelle → GGUF-Modelle aus einem Ordner laden* hat jede Datei die Schaltfläche *Mit corbul ausführen* (sichtbar, wenn `corbul` neben der App oder im PATH liegt; die Release-Archive enthalten es).
- Scheitert ein Import, nennt die Meldung die Datei, ihre erklärte Architektur und die letzten Logzeilen; corbul wird automatisch versucht.
- corbul antwortet unter der Adresse aus den Einstellungen (`server_url`, Standard `http://127.0.0.1:8000`), sodass CartaColibri und andere Programme, die dort nachsehen, es finden; ist dieser Port belegt, nimmt es einen anderen und die App meldet das. Es wartet eine halbe Sekunde, bis das vorher laufende Modell den Port freigibt. Das Regal der Kontextpakete liegt im Datenordner der App (siehe CONTEXT-PACKS). Es endet, wenn du das Modell stoppst, ein anderes startest oder die App schließt. Das Log zeigt *Protokoll anzeigen*.
- *Engine für .gguf-Dateien* (Fenster Modelle und Einstellungen): corbul (eigener, direkt) oder colibri (nativ, konvertiert zuerst). corbul ist Standard, wenn installiert; *Konvertieren und verwenden* nutzt immer colibri, und eine `.gguf` einer Familie, die corbul nicht implementiert, geht an colibri, auch wenn corbul gewählt ist. *Mit corbul ausführen* startet auch einen safetensors-Modellordner.
- *Empfohlen für die corbul-Engine* hat pro Modell eine Download-Schaltfläche (braucht Python 3.10 oder neuer): Sie holt die im Hugging-Face-Repository des Modells gelisteten Dateien nach `<Modellordner>/<Eigentümer>__<Name>`, prüft den freien Platz, zeigt den Fortschritt, lässt sich abbrechen, setzt eine halb geschriebene Datei fort und prüft die Größen anhand der Repository-Liste. Geschützte Repositories mit Anmeldepflicht werden gemeldet, nicht umgangen. Nur gegen einen lokalen Testserver getestet, nicht gegen Hugging Face selbst.
- *Ordner wählen…* (neben dem Feld für den Archivordner, und *Wählen…* neben Einstellungen > Modelle) öffnet den Ordnerdialog des Systems (PowerShell unter Windows, `osascript` unter macOS, `zenity` oder `kdialog` unter Linux); gibt es keinen, wirst du informiert, und das Einfügen des Pfads funktioniert weiterhin. *Modelle aus einem Ordner laden* durchsucht die hinzugefügten Ordner und die darunter und listet jede `.gguf` und jeden Modellordner. Auf einem echten Desktop nicht ausprobiert.
- Grenzen: corbul ist bei sehr großen Modellen langsamer als colibri, streamt keine Experten von der Platte und unterstützt die Familien der eigenen Engine; kann es die Datei nicht laden, sagt die Meldung warum.

## Bilder, Ton, i-Quants, RoBERTa (alpha.24)
Von Hand mit `corbul serve` gestartet: `--mmproj PROJEKTOR.gguf` erlaubt Bilder in Chat-Nachrichten (`image_url`, nur `data:`-URIs); `--whisper ORDNER` bietet `POST /v1/audio/transcriptions` (nur WAV); i-Quant-Dateien (IQ1–IQ3) laufen auf der CPU; RoBERTa-/XLM-RoBERTa-Ordner funktionieren mit `--encoder`. Nur an kleinen synthetischen Modellen und Referenzvektoren geprüft, nie an einer echten Datei.

## Eine lange Frage schnell lesen (alpha.27)

Gemma 4 liest die Frage in Stücken von bis zu 256 Tokens: Jede Gewichtsmatrix wird einmal pro Stück gelesen statt einmal pro Token. Die Antwort wird weiterhin Token für Token geschrieben. Neu in alpha.27: Bei einer langen Frage probiert die App bei den ersten Stücken Grafikkarte und Prozessor aus, behält die schnellere Seite und schaltet die Karte ab, wenn ihre Antwort von der des Prozessors abweicht; `CORBUL_PREFILL_DEVICE=gpu` oder `=cpu` erzwingt eine Seite. Wie viel schneller das auf einem echten Rechner ist, wurde noch nicht gemessen.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` misst, wie schnell ein Modell auf diesem Computer liest und schreibt. Schicken Sie die Ausgabe mit einem Bericht über die Geschwindigkeit.

Nach einer langen Frage (ab 768 Tokens) speichert corbul den Zustand des Modells im Ordner `state` der App-Daten (oder in `--state-dir` / `CORBUL_STATE_DIR`; Grenze 2 GB, `--state-max`). Eine neue Frage zum selben Text beginnt dort, statt den Text erneut zu lesen, auch nach einem Neustart. Das kann nur Gemma 4. Die Dateien sind nur für ihren Besitzer lesbar und stammen aus Ihrem Text: Löschen Sie den Ordner, um sie zu entfernen. Ein Prüfpunkt wird nur behalten, wenn das Lesen bis dorthin mindestens 5 Sekunden dauerte (`--state-min-secs`), damit schnelle Texte die Festplatte nicht füllen.
