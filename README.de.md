# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · **Deutsch** · [Magyar](README.hu.md)

**Website: https://colibri-companion.chiuta.ro** — Download, Video-Anleitungen, Hilfe. Außerdem: ein Vergleich mit anderen lokalen KI-Anwendungen und ein Folienmodus (Schaltfläche **Folien**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Eine benutzerfreundliche Desktop-App für [colibri](https://github.com/JustVugg/colibri): Wähle ein Modell, das zu deinem Computer passt, lade es mit einem Klick herunter und chatte – das Modell läuft auf deinem Computer, ohne Konto und ohne Cloud-Dienst.

## Starten

```bash
cargo run --release -p colibri-companion            # die echte App
cargo run --release -p colibri-companion -- --demo  # Demo, ohne colibri
# Optionen: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Die vier Schritte

(1) findet Python und colibri (und bietet an, colibri herunterzuladen, falls es fehlt), (2) lässt dich ein Modell wählen (was nicht in den RAM passt, ist ausgeblendet; das empfohlene ist markiert), (3) lädt herunter und installiert mit Fortschrittsanzeige, Pause und Fortsetzen, (4) startet den Server und öffnet den Chat.

Chat: Antworten im Datenstrom, sofortiger Stopp, Markdown, einklappbares Denken, gespeicherte Unterhaltungen, Stil (Präzise / Ausgewogen / Kreativ), Kopieren und Neu generieren. Designs: hell, dunkel, hoher Kontrast.

**Jedes Modell auf deiner Festplatte, und dein Verlauf:** **Modelle** listet auch Modelle auf, die colibri nicht heruntergeladen hat (ein Ordner mit `config.json` und Gewichten, zum Beispiel Gemma, erscheint als „Lokale Kopie“; die App löscht sie nie). **Modelle aus einem Ordner laden** merkt sich die hinzugefügten Ordner (per Pfad oder Ziehen), listet die darin liegenden .gguf-Dateien auf, und **Umwandeln und verwenden** wandelt eine um und startet sie. In der Seitenleiste speichert **Verlauf: Export / Import** alle Unterhaltungen als eine JSON-Datei in einem offenen Format ([docs/CHAT-HISTORY.de.md](docs/CHAT-HISTORY.de.md), auch von CartaColibri gelesen) oder als eine Markdown-Datei pro Chat und importiert sie wieder (eine neuere Kopie ersetzt eine ältere, nie umgekehrt). Nur mit simulierten Dateien getestet, nicht mit einem echten Modell.

**corbul in der App (alpha.20):** In **Modelle** hat jeder Eintrag unter „Empfohlen für die corbul-Engine“ eine Download-Schaltfläche (braucht Python 3.10 oder neuer): Sie holt die für das Modell gelisteten Dateien aus seinem Hugging-Face-Repository in den Modellordner aus den Einstellungen (`<Modellordner>/<Eigentümer>__<Name>`), prüft den freien Platz, zeigt den Fortschritt, lässt sich abbrechen, setzt eine halb geschriebene Datei fort und prüft die Größen anhand der Liste des Repositorys. Ein **Engine-Umschalter** (Modelle und Einstellungen) legt fest, ob eine `.gguf` mit corbul (Standard, wenn installiert) oder mit colibri (konvertiert zuerst) läuft. **Ordner wählen…** öffnet den Ordnerdialog des Systems, und **Modelle aus einem Ordner laden** durchsucht einen Archivordner (und die Ordner darunter) und listet die gefundenen Modelle. corbul antwortet jetzt unter der Adresse aus den Einstellungen (`server_url`, Standard `http://127.0.0.1:8000`), sodass CartaColibri und andere Programme es sehen können; ist dieser Port belegt, nimmt corbul einen anderen und die App meldet das. HQQ-Dateien mit `view_as_float` lassen sich jetzt öffnen. Noch nicht überprüft: ein echter Desktop (Ordnerdialog), ein Download von Hugging Face selbst und die Geschwindigkeit auf einer Grafikkarte.

**Neu in alpha.23:** Fenster und Schaltflächen der App gibt es jetzt in **27 Sprachen** (mit KI-Hilfe übersetzt, nicht von Muttersprachlern geprüft; Jiddisch läuft von rechts nach links, aber nur kurze Beschriftungen sind in Anzeigereihenfolge). corbul hat ein eigenes Chat-Format für Gemma 4, Antworten werden nicht mehr bei 512 Token abgeschnitten, und ein Modell, das sich wiederholt, wird gestoppt. **Leichte Modelle** lassen sich ohne Ollama direkt von Hugging Face laden, in der besten Quantisierung (Q8_0, Q6_K oder Q4_K_M), die in den Speicher passt. **Einstellungen > Ordner** nimmt Archive mit `.gguf`-Modellen an.

## So funktioniert es

Die App enthält colibri nicht. Sie führt die JSON-Befehle von colibri aus (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) und spricht mit dessen OpenAI-kompatiblem Gateway auf `127.0.0.1`. Sie installiert nie Systempakete: Fehlt etwas, zeigt sie dir den Befehl zum Kopieren. Deine Daten (Einstellungen, Unterhaltungen) bleiben lokal im Datenordner des Benutzers; `COLIBRI_COMPANION_HOME` kann ihn ändern.

**Neu in alpha.28:** Ternäre Gewichte (TQ2_0) — [docs/TERNARY.de.md](docs/TERNARY.de.md)

**Neu in alpha.27:** Gemma 4 liest Ihre Frage jetzt in Stücken von bis zu 256 Tokens statt Token für Token und hält den Zustand eines langen Textes auf der Festplatte, damit die nächste Frage dazu ihn nicht erneut liest. `corbul bench` misst Lese- und Schreibgeschwindigkeit auf Ihrem Computer. Bisher nur an einer Matrix auf einem kleinen Rechner gemessen, nicht an einem echten Modell. Neu in alpha.27: Bei einer langen Frage probiert die App bei den ersten Stücken Grafikkarte und Prozessor aus, behält die schnellere Seite und schaltet die Karte ab, wenn ihre Antwort von der des Prozessors abweicht; `CORBUL_PREFILL_DEVICE=gpu` oder `=cpu` erzwingt eine Seite. Wie viel schneller das auf einem echten Rechner ist, wurde noch nicht gemessen.

![corbul bench](assets/bench.svg)

*Gemessen, nicht geschätzt: `corbul bench` mit vier echten Modellen auf einem kleinen Rechner mit 2 Kernen ohne Grafikkarte (alpha.27). Ein Lauf pro Modell; kein Vergleich mit anderen Programmen. Einzelheiten: docs/BENCHMARKS.md.*

## corbul: die Clean-Room-Engine (Alpha)

Neben der Desktop-App enthält das Repository eine von Grund auf in Rust geschriebene Inferenz-Engine und `corbul`, ihre Kommandozeile und ihren lokalen Server (im Stil von OpenAI, Ollama und Anthropic, mit einer Weboberfläche unter `/`). Sie ersetzt colibri in der App nicht.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # was funktioniert und was nicht
corbul generate ./model --prompt "Hello"     # ein Ordner mit safetensors oder eine .gguf-Datei
```

**Ehrlicher Stand:** nur mit winzigen synthetischen Modellen und mit Tokenizer-Referenzdateien getestet (12 Modellfamilien, 46 von 46 Fällen gleich den Referenzdaten von llama.cpp). Echte Modelle liefen bisher nur auf dem Windows-Rechner eines Testers (Gemma 4 aus GGUF-Dateien, teilweise auf einer Grafikkarte), langsam und mit Hängern, denen wir noch nachgehen; kein macOS- oder ARM-Rechner hat sie ausgeführt; die Geschwindigkeiten sind Schätzungen. Dichte Modelle und Mixture-of-Experts-Modelle werden geladen; Mamba, RWKV und Jamba/Bamba laufen als reine Fortsetzung; Attention im DeepSeek-Stil, alle i-Quants (IQ1–IQ4) und RoBERTa/XLM-R-Encoder sind umgesetzt, und `corbul serve` nimmt Bilder (`--mmproj`) an und transkribiert WAV-Ton (`--whisper`), aber nichts davon lief an einer echten Datei; die GPU wird in `corbul` nur teilweise genutzt. Embeddings funktionieren, und Reranking funktioniert mit einem BERT- oder RoBERTa-Cross-Encoder über `--encoder`.

Dokumentation (auch auf Deutsch): [was sie ist und was sie nicht kann](docs/engine/ENGINE.de.md) · [Schnellstart und jedes Flag](docs/engine/QUICKSTART.de.md) · [Funktionen, die anders sind](docs/engine/INNOVATIONS.de.md) · [Clean-Room-Prozess](docs/engine/CLEANROOM.de.md) · [Sicherheitsänderungen](docs/engine/CHANGES-SECURITY.de.md).

<!-- fff:quality:start -->
## Qualität und Sicherheit

- **Schwachstellen melden:** siehe `SECURITY.md`.
- **Abhängigkeits-Updates:** Dependabot ist aktiviert (`.github/dependabot.yml`).

Details zu den letzten Prüfungen (Formatierung, Linting, Tests, Abhängigkeitsprüfung) stehen in der Haupt-README.
<!-- fff:quality:end -->

## Lizenzen

- Dieses Projekt: Apache-2.0 (`LICENSE`, `NOTICE`), wie colibri.
- Abhängigkeiten: nur freizügige Lizenzen, geprüft mit `cargo deny check licenses` (`deny.toml`); vollständige Liste in `THIRD_PARTY_LICENSES.md`. Schriften: Inter und JetBrains Mono (SIL OFL 1.1, in `licenses/`).
- Modelle haben eigene Lizenzen; die App zeigt sie an und bittet vor dem Download um Bestätigung.

## Plattformen

Linux (x86-64, ARM64; Wayland und X11), Windows 10/11 und macOS (Intel und Apple Silicon) — eine Codebasis, OpenGL-Darstellung (läuft auch auf alten Grafikkarten und in virtuellen Maschinen). `.github/workflows/build.yml` baut und testet alle Varianten und erzeugt fertige Archive. Unter Linux fügt `packaging/linux/install.sh` die App dem Menü hinzu. HiDPI-Skalierung, Kürzel Strg/⌘+N, Strg/⌘+, und Esc sowie Unterstützung für Screenreader (AccessKit). Automatische Builds und Tests decken alle drei Systeme ab; manuelle Tests auf echten Windows- und macOS-Rechnern sind noch begrenzt, und die Beschriftungen für Screenreader (AccessKit) wurden noch nicht mit echten Screenreadern ausprobiert.

Ältere Linux-Systeme (Debian 8+, Ubuntu 14.04+, CentOS 7+): zusätzliche Builds `linux-x86_64-glibc2.17` und `linux-aarch64-glibc2.17`, gegen glibc 2.17 gelinkt; die CI prüft die Symbol-Basis und lädt das Programm in Ubuntu 16.04. Fenster- und Grafikbibliotheken kommen weiterhin von deinem System.

**Dokumente und Werkzeuge:** Füge Dateien hinzu (**Mehr → Dokumente**) und stelle Fragen: Die App durchsucht sie auf deinem Computer (Stichwörter, keine Cloud) und zeigt unter jeder Antwort die genutzten Stellen. **Mehr → MCP-Werkzeuge** verbindet MCP-Server, die du hinzufügst und startest; das Modell kann ein Werkzeug anfordern, jeder Aufruf braucht deine Zustimmung (frühe Funktion, hängt davon ab, ob das Modell das Format befolgt).

Modelle: Halte mehrere auf dem Computer bereit, wechsle zwischen ihnen oder füge in einem Fenster weitere hinzu (**Modelle**); zuerst wird das leistungsfähigste vorgeschlagen, das dein Computer ausführen kann (bei wenig RAM werden die Experten von der SSD gelesen). Tempo: CUDA für NVIDIA, Vulkan für andere Grafikchips, sonst der Prozessor, automatisch gewählt. **Ressourcen** zeigt live Prozessor, Speicher, Grafikkarte und Festplatte sowie den Beweis, dass nichts deinen Computer verlässt (alle offenen Verbindungen der App und der Engine, mit dem Befehl zur eigenen Überprüfung). Fehlt colibri, wird es für dich heruntergeladen (ohne git). Nach neuen Versionen von colibri oder dieser App wird nur gesucht, wenn du in den Einstellungen „Nach neuer Version suchen“ drückst (dabei wird api.github.com kontaktiert, das deine IP-Adresse sieht); dort lässt sich eine tägliche Prüfung einschalten, sie ist standardmäßig aus.

**Dein Computer, analysiert:** Unter **Ressourcen** findet die App deine Grafikkarten selbst und sagt einfach, ob das Modell in den Speicher passt und warum es langsam sein kann (Swap, andere Programme, ungenutzte Karte). Sie berät nur; sie ändert nie von selbst eine Einstellung.

**Neuere Werkzeuge (alle ohne echtes Modell getestet; die Website sagt, was geprüft ist und was nicht):** ein Geschwindigkeitsbereich unter jedem Modell vor dem Herunterladen (aus deinem Speicher, Laufwerk und dem Katalog; nie eine Messung) und die ROUTE_TRACE-Aufzeichnung mit einer Analyse, was Laufwerkszugriffe sparen würde; die automatische Abstimmung von festgesetztem Speicher und Threads (**Ressourcen**); **Leichte Modelle für deinen Speicher** im Fenster Modelle (11 kleine Modelle, Filter für dokumentierte Werkzeugaufrufe, Kopieren des Befehls `ollama run`); **Zitate prüfen** und **Gescannte Dateien (LegatorOCR)** im Fenster Dokumente (Letzteres braucht das separate Programm LegatorOCR, Apache-2.0-Lizenz; OCR-Text ist keine geprüfte Abschrift); und ein Feld **Verbrauch** neben jeder Antwort (Zeit, erstes Token, Tokens ein und aus, aktuelle, mittlere und höchste Geschwindigkeit, genutzter Kontext, Prozessor, Speicher, Swap und Grafikkarte dieses Computers; Zahlen mit ≈ sind Schätzungen). Der Abschnitt **Literaturverzeichnis** im Fenster Dokumente wandelt BibTeX, RIS und CSL JSON um und kopiert eine Literaturliste (APA, Harvard, IEEE); nur an erzeugten Einträgen getestet. Dasselbe Fenster hat jetzt **Recherche-Werkzeuge**: Suche mit Seitenzahlen, Zitatprüfung mit echten Seiten, Herkunftsbelege und ihre Prüfung, eine KI-Nutzungserklärung in 8 Sprachen und eine Messung der Suche; das Literaturverzeichnis speichert außerdem Dateien, vereint Dubletten, prüft DOI/ISBN/ISSN/ORCID und schreibt Zitate in den Text. Die Bedeutungssuche funktioniert auch im Fenster, wenn du selbst einen Embeddings-Server startest (zum Beispiel `corbul serve --encoder`); sie ist nur mit einem Ersatzserver getestet, und die Zitierstile umfassen jetzt Chicago und Vancouver. Alles ist an kleinen erzeugten Dateien getestet, nicht an echten Abschlussarbeiten. Mehr in `docs/`, jede Datei in allen acht Sprachen (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Neu in alpha.7: Ein Abschnitt **Zitate** im Fenster Dokumente gibt jedem Dokument eine Zitierung (`[@name]`), die die Zitatprüfung erkennt, und kopiert die ganze Liste als BibTeX, RIS, CSL JSON, APA, Harvard oder IEEE; Fenster werden nie größer als der Bildschirm (der Inhalt scrollt, die Titelleiste mit dem Schließen-Knopf bleibt erreichbar) und Esc schließt das offene Fenster auch aus einem Textfeld heraus.

## Sprachen

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — gewählt in den Einstellungen, mit `--lang en|ro|fr|it|es|pt|de|hu` oder beim ersten Start nach der Systemsprache. Die Übersetzungen stehen in `crates/app/src/i18n.rs` (der Schlüssel ist der englische Text); ein Test prüft, dass jeder Text der Oberfläche alle Übersetzungen hat. Sie entstanden mit KI-Hilfe und wurden nicht von Muttersprachlern geprüft.

## Entwicklung

```bash
cargo test --workspace   # enthält einen Ende-zu-Ende-Test mit einem falschen `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Neu: Suche in Unterhaltungen (Strg/⌘+K), Umbenennen (Rechtsklick), letzte Nachricht bearbeiten, Textdateien in die Nachricht ziehen und als .md speichern.
