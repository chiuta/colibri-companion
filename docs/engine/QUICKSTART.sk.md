# Rýchly štart: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · **Slovenčina** · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` je príkazový riadok enginu clean-room ([ENGINE.md](ENGINE.md)). Každý príkaz a prepínač na tejto stránke existuje v `crates/engine-cli` a vypisuje ho `corbul help`; skript (`tools/check_engine_docs.py`) zlyhá, ak kód obsahuje prepínač, podpríkaz alebo premennú prostredia, ktoré táto stránka nespomína. `corbul help` zostáva posledným slovom.

**Úprimné varovanie:** `corbul` bol testovaný iba na drobných syntetických modeloch a referenčných súboroch tokenizéra. Autori nespustili žiadny skutočný stiahnutý model. Počítajte s hrubými hranami a prosím nahláste ich. `corbul capabilities` vypíše, čo funguje a čo nie.

## Zostavenie

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Model je priečinok s `config.json` + `*.safetensors` + `tokenizer.json`, alebo jediný súbor `.gguf`.

## Pozrieť, stiahnuť, spustiť

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Pre chránené repozitáre nastavte `HF_TOKEN` (alebo `HUGGING_FACE_HUB_TOKEN`) a pre zrkadlo `HF_ENDPOINT`. Sťahovanie vyžaduje `curl` (anonymný `wget` je záložná možnosť).

Spoločné voľby pre `generate`, `chat` a `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (aj `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (opakovateľné; priečinok PEFT alebo adaptér GGUF s mierkou).

Ďalšie voľby samplera pre `generate` a `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Modely stavového priestoru a hybridné modely (Mamba, RWKV, Jamba, Bamba) bežia cez `generate` a `chat` ako pokračovanie obyčajného textu: bez šablóny chatu, bez štruktúrovaného výstupu, bez `serve`.

## Pobeží to na tomto stroji?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Rýchlosti sú odhady, nie merania vášho modelu. `ENGINE_SIMD` vynúti jadro (kernel), `ENGINE_REPRODUCIBLE=1` zapne reprodukovateľný režim, `ENGINE_BACKEND=cpu|gpu|auto` číta knižnica (`corbul` vždy počíta na CPU).

## Väčšie než RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Viac strojov (sieť LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` zníži na polovicu prenos skrytých stavov (a vzdá sa bitovej zhody); `--local-speed` povie rozdeľovaču, aký rýchly je tento stroj voči workerom; `--discover-target HOST:PORT` a `--discover-wait-ms N` menia adresu sondy (predvolene `255.255.255.255:47813`) a čakanie (predvolene 2000 ms). Prenos je autentifikovaný, ale **nie šifrovaný**: použite dôveryhodnú sieť alebo VPN. Testované iba na loopbacku.

## Štruktúrovaný výstup, citácie, adaptéry

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Server prijíma v požiadavkách `response_format`, `grammar` a `sources` a ponúka `POST /v1/quotes/verify`.

## Dlhé chaty, relácie, reprodukovateľnosť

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

Potvrdenky (receipts) fungujú s obyčajnou generačnou slučkou, nie s modelmi MoE ani stavového priestoru. Voliteľné: `--receipt-key K` (viditeľné v zozname procesov; uprednostnite `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Rýchlejšie dekódovanie

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Rovnaká greedy odpoveď a rovnaké rozdelenie vzorkovania; text sa objaví na konci. Platia iba `--temperature`, `--top-k`, `--top-p`; nie so štruktúrovaným výstupom, potvrdenkami, reláciami ani mesh.

## Hľadanie, kvantizácia, zlučovanie, riadenie, získavanie, vodoznak, jazyk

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

Nie každá kombinácia prepínačov funguje; každý príkaz, keď nefunguje, vypíše jednoriadkovú chybu použitia. Nič z toho nebolo spustené na skutočnom checkpointe.

## Servovanie

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Webové rozhranie otvorte na `http://127.0.0.1:8080/` (aj `/ui`). Stránka je verejná; každé volanie, ktoré robí, vyžaduje token. `--token T` je to isté ako `CORBUL_TOKEN` (viditeľné v zozname procesov, preto uprednostnite `--token-file`). `--keys-file` obsahuje kľúče API so zoznamami modelov a limitmi rýchlosti pre každý kľúč. `--allow-admin` umožní držiteľom kľúčov používať `/api/create`, `/api/delete`, `/models/load` a `/models/unload`; predvolene to smie iba hlavný token. `--max-kv` odmietne požiadavky, ktorých cache KV by prekročila veľkosť (predvolene 8g); `--max-heavy` obmedzuje súbežné požiadavky na tokenizáciu, šablóny a overovanie (predvolene 4). `--no-log` umlčí záznam požiadaviek. `GET /v1/capabilities` vypíše, čo funguje. Trasy embeddingov fungujú (`/v1/embeddings`, `/api/embed`); rerank vyžaduje `--encoder`.

## V `corbul` (zatiaľ) nie je k dispozícii

- Modely s multi-head latent attention (v štýle DeepSeek), RWKV vo forme GGUF, Zamba/Zamba2, ostatné i-kvanty (IQ1–IQ3), modely RoBERTa/XLM-R.
- Vstupy videnia a zvuku (knižnica má bloky), back end GPU.
- Bitová zhoda obyčajného kvantizovaného prefillu (pozri ENGINE.md, „Exactness“).
