# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · **Italiano** · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md)

**Sito web: https://colibri-companion.chiuta.ro** — download, video tutorial, aiuto. Inoltre: un confronto con altre app di IA locale e una modalità diapositive (pulsante **Diapositive**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Un'app desktop semplice per [colibri](https://github.com/JustVugg/colibri): scegli un modello adatto al tuo computer, scaricalo con un clic, poi conversa — il modello gira sul tuo computer, senza account e senza servizi cloud.

## Avvio

```bash
cargo run --release -p colibri-companion            # l'app vera
cargo run --release -p colibri-companion -- --demo  # demo, senza colibri
# opzioni: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### I quattro passi

(1) trova Python e colibri (e propone di scaricare colibri se manca), (2) ti fa scegliere un modello (quelli che non stanno nella RAM sono nascosti; quello consigliato è segnalato), (3) scarica e installa con avanzamento, pausa e ripresa, (4) avvia il server e apre la chat.

Chat: risposte in streaming, Stop immediato, Markdown, ragionamento comprimibile, conversazioni salvate, stile (Preciso / Equilibrato / Creativo), copia e rigenera. Temi: chiaro, scuro, alto contrasto.

**Ogni modello sul tuo disco, e la tua cronologia:** **Modelli** elenca anche i modelli che colibri non ha scaricato (una cartella con `config.json` e pesi, per esempio Gemma, compare come «Copia locale»; l'app non li elimina mai). **Carica modelli da una cartella** ricorda le cartelle aggiunte (con il percorso o trascinandole), elenca i file .gguf al loro interno e **Converti e usa** ne converte e avvia uno. Nella barra laterale, **Cronologia: esporta / importa** salva tutte le conversazioni in un solo file JSON in formato aperto ([docs/CHAT-HISTORY.it.md](docs/CHAT-HISTORY.it.md), letto anche da CartaColibri) o in un file Markdown per chat, e le reimporta (una copia più recente sostituisce una più vecchia, mai il contrario). Provato solo con file simulati, non con un modello reale.

**corbul nell'app (alpha.20):** in **Modelli**, ogni voce di «Consigliati per il motore corbul» ha un pulsante di download (richiede Python 3.10 o più recente): scarica i file elencati per il modello dal suo repository Hugging Face nella cartella dei modelli impostata in Impostazioni (`<cartella modelli>/<proprietario>__<nome>`), controlla lo spazio libero, mostra l'avanzamento, può essere annullato, riprende un file scritto a metà e verifica le dimensioni con l'elenco del repository. Un **selettore di motore** (Modelli e Impostazioni) sceglie se un `.gguf` gira su corbul (predefinito, se installato) o su colibri (prima converte). **Scegli cartella…** apre la finestra di selezione cartella del sistema, e **Carica modelli da una cartella** esplora una cartella d'archivio (e quelle al suo interno) ed elenca i modelli trovati. corbul ora risponde all'indirizzo di Impostazioni (`server_url`, predefinito `http://127.0.0.1:8000`), così CartaColibri e altri programmi possono vederlo; se la porta è occupata, corbul ne usa un'altra e l'app lo segnala. I file HQQ `view_as_float` ora si aprono. Non ancora verificati: un desktop reale (finestra cartelle), un download da Hugging Face stesso e la velocità su scheda grafica.

**Novità di alpha.23:** finestre e pulsanti dell'app sono ora in **27 lingue** (traduzioni fatte con l'aiuto di un'IA, non verificate da madrelingua; lo yiddish è da destra a sinistra, ma solo le etichette brevi sono in ordine di visualizzazione). corbul ha un proprio formato di chat per Gemma 4, le risposte non sono più tagliate a 512 token e un modello che si ripete viene fermato. I **modelli leggeri** si scaricano direttamente da Hugging Face, senza Ollama, nella migliore quantizzazione (Q8_0, Q6_K o Q4_K_M) che entra in memoria. **Impostazioni > Cartelle** accetta archivi di modelli `.gguf`.

## Come funziona

L'app non include colibri. Esegue i comandi JSON di colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) e dialoga con il suo gateway compatibile OpenAI su `127.0.0.1`. Non installa mai pacchetti di sistema: se manca qualcosa, ti mostra il comando da copiare. I tuoi dati (impostazioni, conversazioni) restano in locale nella cartella dati dell'utente; `COLIBRI_COMPANION_HOME` può cambiarla.

**Novità di alpha.28:** Pesi ternari (TQ2_0) — [docs/TERNARY.it.md](docs/TERNARY.it.md)

**Novità di alpha.27:** Gemma 4 ora legge la domanda a blocchi di al massimo 256 token invece di un token alla volta e conserva su disco lo stato di un testo lungo, così la domanda successiva non lo rilegge. `corbul bench` misura la velocità di lettura e di scrittura sul tuo computer. Misurato finora solo su una matrice di un computer piccolo, non su un modello reale. Novità di alpha.27: per una domanda lunga l'app prova sia la scheda video sia il processore sui primi pezzi, tiene il più veloce e spegne la scheda se la sua risposta differisce da quella del processore; `CORBUL_PREFILL_DEVICE=gpu` o `=cpu` ne impone uno. Quanto sia più veloce su un computer reale non è ancora stato misurato.

![corbul bench](assets/bench.svg)

*Misurato, non stimato: `corbul bench` su quattro modelli reali, su un piccolo computer a 2 core senza scheda video (alpha.27). Una prova per modello; non è un confronto con altri programmi. Dettagli: docs/BENCHMARKS.md.*

## corbul: il motore clean-room (alpha)

Oltre all'app desktop, il repository contiene un motore di inferenza scritto da zero in Rust e `corbul`, la sua riga di comando e il suo server locale (stili OpenAI, Ollama e Anthropic, con un'interfaccia web su `/`). Non sostituisce colibri nell'app.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Stato, in tutta onestà:** provato solo su minuscoli modelli sintetici e su file di riferimento del tokenizer (12 famiglie di modelli, 46 casi su 46 uguali ai dati di riferimento di llama.cpp). Modelli reali hanno girato finora solo sul computer Windows di un tester (Gemma 4 da file GGUF, in parte su una scheda grafica), lentamente e con blocchi che stiamo ancora cercando di capire; nessuna macchina macOS o ARM lo ha eseguito; le velocità sono stime. I modelli densi e mixture-of-experts vengono caricati; Mamba, RWKV e Jamba/Bamba girano come semplice continuazione; l'attenzione in stile DeepSeek, tutte le i-quant (da IQ1 a IQ4) e gli encoder RoBERTa/XLM-R sono implementati, e `corbul serve` accetta immagini (`--mmproj`) e trascrive l'audio WAV (`--whisper`), ma nulla di tutto ciò ha girato su un file reale; la GPU è usata in `corbul` solo in parte. Gli embedding funzionano, e il reranking funziona con un cross-encoder BERT o RoBERTa tramite `--encoder`.

Documentazione: [che cos'è e che cosa non fa](docs/engine/ENGINE.it.md) · [avvio rapido e tutte le opzioni](docs/engine/QUICKSTART.it.md) · [funzioni diverse](docs/engine/INNOVATIONS.it.md) · [processo clean-room](docs/engine/CLEANROOM.it.md) · [modifiche di sicurezza](docs/engine/CHANGES-SECURITY.it.md).

<!-- fff:quality:start -->
## Qualità e sicurezza

- **Segnalazione delle vulnerabilità:** vedere `SECURITY.md`.
- **Aggiornamenti delle dipendenze:** Dependabot è attivo (`.github/dependabot.yml`).

I dettagli degli ultimi controlli (formattazione, linting, test, audit delle dipendenze) si trovano nel README principale.
<!-- fff:quality:end -->

## Licenze

- Questo progetto: Apache-2.0 (`LICENSE`, `NOTICE`), come colibri.
- Dipendenze: solo licenze permissive, verificate con `cargo deny check licenses` (`deny.toml`); elenco completo in `THIRD_PARTY_LICENSES.md`. Caratteri: Inter e JetBrains Mono (SIL OFL 1.1, in `licenses/`).
- I modelli hanno licenze proprie; l'app le mostra e chiede conferma prima del download.

## Piattaforme

Linux (x86-64, ARM64; Wayland e X11), Windows 10/11 e macOS (Intel e Apple Silicon) — un solo codice sorgente, rendering OpenGL (funziona anche su vecchie schede grafiche e in macchine virtuali). `.github/workflows/build.yml` compila e testa ogni variante e produce archivi pronti da distribuire. Su Linux, `packaging/linux/install.sh` aggiunge l'app al menu. Scalatura HiDPI, scorciatoie Ctrl/⌘+N, Ctrl/⌘+, ed Esc, supporto per lettori di schermo (AccessKit). Compilazioni e test automatici coprono tutti e tre i sistemi; le prove manuali su veri computer Windows e macOS sono ancora limitate e le etichette per i lettori di schermo (AccessKit) non sono state ancora provate con lettori reali.

Linux più vecchi (Debian 8+, Ubuntu 14.04+, CentOS 7+): build aggiuntive `linux-x86_64-glibc2.17` e `linux-aarch64-glibc2.17`, collegate a glibc 2.17; la CI verifica la base dei simboli e carica il programma in Ubuntu 16.04. Le librerie di finestre e grafica arrivano comunque dal tuo sistema.

**Documenti e strumenti:** aggiungi file (**Altro → Documenti**) e poni domande: l'app li cerca sul tuo computer (parole chiave, senza cloud) e mostra sotto ogni risposta i passaggi utilizzati. **Altro → Strumenti MCP** collega server MCP che tu aggiungi e avvii; il modello può richiedere uno strumento e ogni chiamata richiede la tua approvazione (funzione iniziale, dipende da quanto il modello segue il formato).

Modelli: conservane più d'uno sul computer, passa dall'uno all'altro o aggiungine altri da un'unica finestra (**Modelli**); per primo viene proposto il più capace che il tuo computer può eseguire (con poca RAM gli esperti vengono letti dall'SSD). Velocità: CUDA per NVIDIA, Vulkan per gli altri chip grafici, altrimenti il processore, scelti automaticamente. **Risorse** mostra in tempo reale processore, memoria, scheda grafica e disco, più la prova che nulla esce dal tuo computer (tutte le connessioni aperte dell'app e del motore, con il comando per verificare in autonomia). Se colibri manca viene scaricato per te (senza git). Le nuove versioni di colibri o di questa app vengono cercate solo quando premi «Cerca una nuova versione» nelle Impostazioni (si contatta api.github.com, che vede il tuo indirizzo IP); lì si può attivare un controllo giornaliero, disattivato per impostazione predefinita.

**Il tuo computer, analizzato:** in **Risorse**, l'app trova da sola le schede video e dice in modo semplice se il modello sta in memoria e perché può essere lento (swap, altri programmi, scheda inutilizzata). Si limita a consigliare; non cambia impostazioni da sola.

**Strumenti più recenti (tutti provati senza un vero modello; il sito dice cosa è verificato e cosa no):** un intervallo di velocità sotto ogni modello prima di scaricarlo (dalla tua memoria, dal disco e dal catalogo; mai una misura) e la registrazione ROUTE_TRACE con un'analisi di cosa farebbe risparmiare letture dal disco; la regolazione automatica di memoria fissata e thread (**Risorse**); **Modelli leggeri per la tua memoria** nella finestra Modelli (11 piccoli modelli, filtro per chiamata di strumenti documentata, copia del comando `ollama run`); **Verifica le citazioni** e **File scansionati (LegatorOCR)** nella finestra Documenti (il secondo richiede il programma separato LegatorOCR, licenza Apache-2.0; il testo OCR non è una trascrizione verificata); e un pannello **Consumo** accanto a ogni risposta (tempo, primo token, token in ingresso e in uscita, velocità attuale, media e massima, contesto usato, processore, memoria, swap e scheda video di questo computer; le cifre con ≈ sono stime). La sezione **Bibliografia** della finestra Documenti converte BibTeX, RIS e CSL JSON e copia un elenco di riferimenti (APA, Harvard, IEEE); provata solo su voci generate. La stessa finestra ha ora **Strumenti di ricerca**: ricerca con numeri di pagina, verifica delle citazioni con pagine reali, ricevute di provenienza e loro verifica, dichiarazione d'uso dell'IA in 8 lingue e misura della ricerca; la Bibliografia salva anche file, unisce i duplicati, verifica DOI/ISBN/ISSN/ORCID e scrive citazioni nel testo. La ricerca per significato funziona anche nella finestra se avvii tu un server di embeddings (per esempio `corbul serve --encoder`); è provata solo con un server sostitutivo, e gli stili di citazione ora includono Chicago e Vancouver. Tutto è provato su piccoli file generati, non su tesi vere. Altro in `docs/`, ogni file in tutte e otto le lingue (`NOME.md`, `NOME.ro.md`, `NOME.fr.md`, `NOME.it.md`, `NOME.es.md`, `NOME.pt.md`, `NOME.de.md`, `NOME.hu.md`). Novità in alpha.7: una sezione **Citazioni** nella finestra Documenti dà a ogni documento una citazione (`[@nome]`) che la verifica delle citazioni riconosce, e copia l'intero elenco come BibTeX, RIS, CSL JSON, APA, Harvard o IEEE; le finestre non superano più lo schermo (il contenuto scorre e la barra del titolo con il pulsante di chiusura resta raggiungibile) ed Esc chiude la finestra aperta anche da una casella di testo.

## Lingue

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — scelte dalle Impostazioni, con `--lang en|ro|fr|it|es|pt|de|hu`, o in base alla lingua del sistema al primo avvio. Le traduzioni sono in `crates/app/src/i18n.rs` (la chiave è il testo inglese); un test verifica che ogni testo dell'interfaccia abbia tutte le traduzioni. Sono state fatte con l'aiuto di un'IA e non sono state riviste da madrelingua.

## Sviluppo

```bash
cargo test --workspace   # include un test end-to-end con un `coli` finto (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Nuovo: ricerca nelle conversazioni (Ctrl/⌘+K), rinomina (clic destro), modifica dell'ultimo messaggio, file di testo trascinati nel messaggio e salvataggio in .md.
