# Eseguire file GGUF con corbul

Colibri importa solo le famiglie di modelli che implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo e poche altre). Un GGUF di un'altra famiglia, per esempio Gemma, non si importa. Colibri Companion prova allora il proprio motore, **corbul**, che legge direttamente il `.gguf`.

- In *I miei modelli → Carica modelli GGUF da una cartella* ogni file ha il pulsante *Esegui con corbul* (appare quando `corbul` è accanto all'app o nel PATH; gli archivi di rilascio lo includono).
- Quando un'importazione fallisce, il messaggio indica il file, l'architettura dichiarata e le ultime righe del registro, e corbul viene provato automaticamente.
- corbul risponde all'indirizzo impostato in Impostazioni (`server_url`, predefinito `http://127.0.0.1:8000`), così CartaColibri e gli altri programmi che guardano lì possono vederlo; se la porta è occupata ne usa un'altra e l'app lo segnala. Attende mezzo secondo che la porta sia liberata dal modello precedente. Lo scaffale dei pacchetti di contesto è nella cartella dati dell'app (vedi CONTEXT-PACKS). Si ferma quando fermi il modello, ne avvii un altro o chiudi l'app. Il registro si vede con *Mostra il registro*.
- *Motore per i file .gguf* (finestra Modelli e Impostazioni): corbul (proprio, diretto) o colibri (nativo, prima converte). corbul è predefinito se installato; *Converti e usa* usa sempre colibri, e un `.gguf` di una famiglia che corbul non implementa va a colibri anche se è scelto corbul. *Esegui con corbul* avvia anche una cartella di modello safetensors.
- *Consigliati per il motore corbul* ha un pulsante di download per ogni modello (richiede Python 3.10 o più recente): scarica i file elencati nel repository Hugging Face del modello in `<cartella modelli>/<proprietario>__<nome>`, controlla lo spazio libero, mostra l'avanzamento, può essere annullato, riprende un file scritto a metà e verifica le dimensioni con l'elenco del repository. I repository ad accesso limitato che richiedono un login vengono segnalati, non aggirati. Provato solo con un server di prova locale, non con Hugging Face stesso.
- *Scegli cartella…* (accanto al campo della cartella d'archivio, e *Scegli…* accanto a Impostazioni > Modelli) apre la finestra di selezione cartella del sistema (PowerShell su Windows, `osascript` su macOS, `zenity` o `kdialog` su Linux); se non ce n'è nessuna, vieni avvisato e incollare il percorso funziona comunque. *Carica modelli da una cartella* esplora le cartelle aggiunte e quelle al loro interno ed elenca ogni `.gguf` e cartella di modello. Non provato su un desktop reale.
- Limiti: corbul è più lento di colibri sui modelli molto grandi, senza streaming degli esperti dal disco, e supporta le famiglie del proprio motore; se non riesce a caricare il file, il messaggio dice perché.

## Immagini, audio, i-quant, RoBERTa (alpha.24)
Si avviano a mano con `corbul serve`: `--mmproj PROIETTORE.gguf` permette immagini nei messaggi (`image_url`, solo URI `data:`); `--whisper CARTELLA` serve `POST /v1/audio/transcriptions` (solo WAV); i file i-quant (IQ1–IQ3) girano sulla CPU; le cartelle RoBERTa/XLM-RoBERTa funzionano con `--encoder`. Verificati solo su piccoli modelli sintetici e vettori di riferimento, mai su un file reale.

## Leggere in fretta una domanda lunga (alpha.27)

Gemma 4 legge la domanda a blocchi di al massimo 256 token: ogni matrice di pesi viene letta una volta per blocco e non una volta per token. La scrittura della risposta resta un token alla volta. Novità di alpha.27: per una domanda lunga l'app prova sia la scheda video sia il processore sui primi pezzi, tiene il più veloce e spegne la scheda se la sua risposta differisce da quella del processore; `CORBUL_PREFILL_DEVICE=gpu` o `=cpu` ne impone uno. Quanto sia più veloce su un computer reale non è ancora stato misurato.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` misura la velocità di lettura e di scrittura di un modello su questo computer. Invia il risultato insieme a una segnalazione sulla velocità.

Dopo una domanda lunga (768 token o più) corbul conserva lo stato del modello nella cartella `state` dei dati dell'app (o in `--state-dir` / `CORBUL_STATE_DIR`; limite 2 GB, `--state-max`). Una nuova domanda sullo stesso testo parte da lì invece di rileggerlo, anche dopo un riavvio. Solo Gemma 4 può farlo. I file sono leggibili solo dal proprietario e derivano dal tuo testo: elimina la cartella per rimuoverli. Un checkpoint viene conservato solo se leggere fino a lì ha richiesto almeno 5 secondi (`--state-min-secs`), così i testi veloci non riempiono il disco.
