# Γρήγορη εκκίνηση: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · **Ελληνικά** · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

Το `corbul` είναι η γραμμή εντολών της μηχανής clean-room ([ENGINE.md](ENGINE.md)). Κάθε εντολή και σημαία σε αυτή τη σελίδα υπάρχει στο `crates/engine-cli` και τυπώνεται από το `corbul help`· ένα script (`tools/check_engine_docs.py`) αποτυγχάνει αν ο κώδικας έχει σημαία, υποεντολή ή μεταβλητή περιβάλλοντος που αυτή η σελίδα δεν αναφέρει. Το `corbul help` παραμένει ο τελικός κριτής.

**Ειλικρινής προειδοποίηση:** το `corbul` έχει δοκιμαστεί μόνο σε μικροσκοπικά συνθετικά μοντέλα και σε αρχεία αναφοράς tokenizer. Κανένα πραγματικό μοντέλο που κατέβηκε δεν έχει τρέξει από τους συγγραφείς. Περιμένετε ανωμαλίες και παρακαλούμε αναφέρετέ τες. Το `corbul capabilities` τυπώνει τι δουλεύει και τι όχι.

## Μεταγλώττιση

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Ένα μοντέλο είναι ένας φάκελος με `config.json` + `*.safetensors` + `tokenizer.json`, ή ένα μεμονωμένο αρχείο `.gguf`.

## Δείτε, κατεβάστε, τρέξτε

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Ορίστε το `HF_TOKEN` (ή `HUGGING_FACE_HUB_TOKEN`) για αποθετήρια με περιορισμένη πρόσβαση και το `HF_ENDPOINT` για mirror. Οι λήψεις χρειάζονται `curl` (το ανώνυμο `wget` είναι εφεδρικό).

Κοινές επιλογές για τα `generate`, `chat` και `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (και `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (επαναλαμβανόμενο· φάκελος PEFT ή προσαρμογέας GGUF με κλίμακα).

Πρόσθετες επιλογές δειγματοληψίας για τα `generate` και `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Τα μοντέλα state-space και υβριδικά (Mamba, RWKV, Jamba, Bamba) τρέχουν μέσω των `generate` και `chat` ως συνέχιση απλού κειμένου: χωρίς πρότυπο συνομιλίας, χωρίς δομημένη έξοδο, χωρίς `serve`.

## Θα τρέξει σε αυτό το μηχάνημα;

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Οι ταχύτητες είναι εκτιμήσεις, όχι μετρήσεις του μοντέλου σας. Το `ENGINE_SIMD` επιβάλλει έναν πυρήνα, το `ENGINE_REPRODUCIBLE=1` ενεργοποιεί την αναπαραγώγιμη λειτουργία, το `ENGINE_BACKEND=cpu|gpu|auto` διαβάζεται από τη βιβλιοθήκη (το `corbul` υπολογίζει πάντα στη CPU).

## Μεγαλύτερα από τη RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Πολλά μηχανήματα (δίκτυο LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

Το `--wire-f16` μειώνει στο μισό την κίνηση των κρυφών καταστάσεων (και παραιτείται από την ταυτότητα bit προς bit)· το `--local-speed` λέει στον διαχωριστή πόσο γρήγορο είναι αυτό το μηχάνημα σε σχέση με τους workers· τα `--discover-target HOST:PORT` και `--discover-wait-ms N` αλλάζουν τη διεύθυνση της ανίχνευσης (προεπιλογή `255.255.255.255:47813`) και την αναμονή (προεπιλογή 2000 ms). Η κίνηση πιστοποιείται αλλά **δεν κρυπτογραφείται**: χρησιμοποιήστε αξιόπιστο δίκτυο ή VPN. Δοκιμάστηκε μόνο σε loopback.

## Δομημένη έξοδος, παραπομπές, προσαρμογείς

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Ο διακομιστής δέχεται `response_format`, `grammar` και `sources` στα αιτήματα και προσφέρει το `POST /v1/quotes/verify`.

## Μακριές συνομιλίες, συνεδρίες, αναπαραγωγιμότητα

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # reuse the longest saved prompt prefix; --compress shrinks saved files (not with --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; lossy by design
corbul generate M --governor --verbose --prompt "…"            # adapt to temperature, memory and battery (Linux); --no-governor turns it off
corbul generate M --lang ro --prompt "…"                         # forbid tokens of foreign scripts; Romanian: no ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # checks the seal (and the weights if --model is given)
corbul replay r.json --model M --key-file receipt.key              # re-runs the generation and compares
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # when the receipt keeps no prompt text; or --prompt-tokens FILE
```

Οι αποδείξεις (receipts) λειτουργούν με τον απλό βρόχο παραγωγής, όχι με μοντέλα MoE ή state-space. Προαιρετικά: `--receipt-key K` (ορατό στη λίστα διεργασιών· προτιμήστε το `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Ταχύτερη αποκωδικοποίηση

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Ίδια άπληστη απάντηση και ίδια κατανομή δειγματοληψίας· το κείμενο εμφανίζεται στο τέλος. Ισχύουν μόνο τα `--temperature`, `--top-k`, `--top-p`· όχι με δομημένη έξοδο, αποδείξεις, συνεδρίες ή το mesh.

## Αναζήτηση, κβάντωση, συγχώνευση, καθοδήγηση, ανάκτηση, υδατογράφηση, γλώσσα

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # also --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # or text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g or Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # or --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (repeatable) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # or pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # answers with quote-locked citations
corbul lang detect "Aceasta este o propoziție."                          # or --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, quotes
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # or --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # a BERT-family folder; or --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # needs a cross-encoder
```

Δεν δουλεύει κάθε συνδυασμός σημαιών· κάθε εντολή τυπώνει ένα μονόγραμμο σφάλμα χρήσης όταν δεν δουλεύει. Τίποτα εδώ δεν έχει τρέξει σε πραγματικό checkpoint.

## Εξυπηρέτηση (serving)

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Ανοίξτε το `http://127.0.0.1:8080/` για τη διεπαφή ιστού (και `/ui`). Η σελίδα είναι δημόσια· κάθε κλήση που κάνει χρειάζεται το token. Το `--token T` είναι το ίδιο με το `CORBUL_TOKEN` (ορατό στη λίστα διεργασιών, γι' αυτό προτιμήστε το `--token-file`). Το `--keys-file` κρατά κλειδιά API με λίστες μοντέλων και όρια ρυθμού ανά κλειδί. Το `--allow-admin` επιτρέπει στους κατόχους κλειδιών να χρησιμοποιούν τα `/api/create`, `/api/delete`, `/models/load` και `/models/unload`· από προεπιλογή μπορεί μόνο το κύριο token. Το `--max-kv` απορρίπτει αιτήματα των οποίων η cache KV θα ξεπερνούσε το μέγεθος (προεπιλογή 8g)· το `--max-heavy` περιορίζει τα ταυτόχρονα αιτήματα tokenize, template και verify (προεπιλογή 4). Το `--no-log` σιγάζει το αρχείο καταγραφής αιτημάτων. Το `GET /v1/capabilities` απαριθμεί τι δουλεύει. Οι διαδρομές embedding δουλεύουν (`/v1/embeddings`, `/api/embed`)· το rerank χρειάζεται `--encoder`.

## Μη διαθέσιμα στο `corbul` (προς το παρόν)

- Μοντέλα multi-head latent attention (τύπου DeepSeek), RWKV σε μορφή GGUF, Zamba/Zamba2, τα άλλα i-quants (IQ1–IQ3), μοντέλα RoBERTa/XLM-R.
- Είσοδοι εικόνας και ήχου (η βιβλιοθήκη έχει τα μπλοκ), το back end GPU.
- Ταυτότητα bit προς bit του συνηθισμένου κβαντισμένου prefill (βλ. ENGINE.md, "Exactness").
