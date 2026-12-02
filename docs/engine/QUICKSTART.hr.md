# Brzi početak: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Hrvatski**

`corbul` je naredbeni redak clean-room pogonskog sustava ([ENGINE.md](ENGINE.hr.md)). Svaka naredba i zastavica na ovoj stranici postoji u `crates/engine-cli` i ispisuje ih `corbul help`; skripta (`tools/check_engine_docs.py`) pada ako kod ima zastavicu, podnaredbu ili varijablu okoline koju ova stranica ne spominje. Zadnju riječ uvijek ima `corbul help`.

**Iskreno upozorenje:** `corbul` je testiran samo na sitnim sintetičkim modelima i referentnim datotekama tokenizatora. Autori nisu pokrenuli nijedan stvarni preuzeti model. Očekujte grube rubove i molimo vas da ih prijavite. `corbul capabilities` ispisuje što radi, a što ne.

## Izgradnja

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Model je mapa s `config.json` + `*.safetensors` + `tokenizer.json` ili jedna `.gguf` datoteka.

## Pogledaj, preuzmi, pokreni

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Postavite `HF_TOKEN` (ili `HUGGING_FACE_HUB_TOKEN`) za zaštićene repozitorije i `HF_ENDPOINT` za zrcalo. Preuzimanja trebaju `curl` (anonimni `wget` je rezervna opcija).

Zajedničke opcije za `generate`, `chat` i `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (također `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (može se ponavljati; PEFT mapa ili GGUF adapter s mjerilom).

Dodatne opcije uzorkivača za `generate` i `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Modeli prostora stanja i hibridni modeli (Mamba, RWKV, Jamba, Bamba) rade kroz `generate` i `chat` kao nastavak običnog teksta: bez predloška razgovora, bez strukturiranog izlaza, bez `serve`.

## Hoće li raditi na ovom računalu?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Brzine su procjene, a ne mjerenja vašeg modela. `ENGINE_SIMD` prisiljava jezgru, `ENGINE_REPRODUCIBLE=1` uključuje reproducibilni način, `ENGINE_BACKEND=cpu|gpu|auto` čitaju biblioteka i `corbul` (`ENGINE_BACKEND=cpu` drži `corbul` podalje od grafičke kartice).

## Veće od RAM-a

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Više računala (LAN mreža)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` prepolovljuje promet skrivenih stanja (i odriče se bit-identičnosti); `--local-speed` govori razdjelniku koliko je ovo računalo brzo u odnosu na radnike (workers); `--discover-target HOST:PORT` i `--discover-wait-ms N` mijenjaju adresu sonde (zadano `255.255.255.255:47813`) i čekanje (zadano 2000 ms). Promet je autenticiran, ali **nije šifriran**: koristite pouzdanu mrežu ili VPN. Testirano samo na loopbacku.

## Strukturirani izlaz, citati, adapteri

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Poslužitelj u zahtjevima prihvaća `response_format`, `grammar` i `sources` te nudi `POST /v1/quotes/verify`.

## Dugi razgovori, sesije, reproducibilnost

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

Potvrde (receipts) rade s običnom petljom generiranja, ne s MoE ni modelima prostora stanja. Neobvezno: `--receipt-key K` (vidljivo u popisu procesa; radije koristite `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Brže dekodiranje

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Isti pohlepni (greedy) odgovor i ista distribucija uzorkovanja; tekst se pojavljuje na kraju. Primjenjuju se samo `--temperature`, `--top-k`, `--top-p`; ne sa strukturiranim izlazom, potvrdama, sesijama ni mrežom.

## Pretraživanje, kvantizacija, spajanje, usmjeravanje, dohvaćanje, vodeni žig, jezik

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

Ne radi svaka kombinacija zastavica; kad ne radi, svaka naredba ispisuje jednorednu pogrešku o uporabi. Ništa od ovoga nije pokrenuto na stvarnoj kontrolnoj točki.

## Posluživanje

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Otvorite `http://127.0.0.1:8080/` za web-sučelje (također `/ui`). Stranica je javna; svaki poziv koji upućuje treba token. `--token T` isto je što i `CORBUL_TOKEN` (vidljivo u popisu procesa, pa radije koristite `--token-file`). `--keys-file` sadrži API ključeve s popisima modela i ograničenjima učestalosti po ključu. `--allow-admin` omogućuje vlasnicima ključeva korištenje `/api/create`, `/api/delete`, `/models/load` i `/models/unload`; zadano to smije samo glavni token. `--max-kv` odbija zahtjeve čija bi KV predmemorija premašila zadanu veličinu (zadano 8g); `--max-heavy` ograničava istodobne zahtjeve za tokenizaciju, predloške i provjeru (zadano 4). `--no-log` utišava zapisnik zahtjeva. `GET /v1/capabilities` navodi što radi. Rute za ugradnje (embeddings) rade (`/v1/embeddings`, `/api/embed`); ponovno rangiranje treba `--encoder`.

## Nije dostupno u `corbul` (još)

- RWKV u obliku GGUF, Zamba/Zamba2. Pažnja u stilu DeepSeek, sve i-kvantizacije i RoBERTa/XLM-R implementirani su, ali nisu pokrenuti na stvarnoj datoteci.
- Potpuna pokrivenost GPU-a. Slike (`--mmproj`) i zvuk (`--whisper`) rade u `corbul serve`, ne u poslužitelju za Gemma 4, modele stanja i hibridne modele; ništa od toga nije pokrenuto na stvarnoj datoteci.
- Bit-identičnost običnog kvantiziranog predpopunjavanja (prefill) (vidi ENGINE.md, „Točnost“).
