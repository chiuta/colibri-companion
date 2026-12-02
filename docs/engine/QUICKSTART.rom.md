# Jekhto start: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Romani**

`corbul` si i komanda-riga le clean-room motoreski ([ENGINE.md](ENGINE.rom.md)). Sako komanda thaj flag ande kadi patrin si ando `crates/engine-cli` thaj si ramome avri le `corbul help`; jekh script (`tools/check_engine_docs.py`) pelel te si ando kodo jekh flag, subcomanda vaj variabla le environmentoski so kadi patrin ni phenel la. `corbul help` ačhel o agoruno lav.

**Čačutni upozorinipen:** `corbul` sas probimo numa pe zurale tikne sintetike modelja thaj pe referencija fišierja le tokenizereske. Khanči čačo ladino modeli ni sas startisardo le autorenge. Ažukere nekobor bukja so ni kerel buči sar trebul, thaj mangas tut te phenes amenge. `corbul capabilities` ramol avri so kerel buči thaj so na.

## Kerdipen

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Jekh modeli si jekh foldero le `config.json` + `*.safetensors` + `tokenizer.json`, vaj jekh korkoro `.gguf` fišieri.

## Dikh, ladin, startin

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Thov `HF_TOKEN` (vaj `HUGGING_FACE_HUB_TOKEN`) vaš e phandle repozitorja thaj `HF_ENDPOINT` vaš jekh mirror. E ladinipena mangen `curl` (o anonimo `wget` si fallback).

E opcije so si vaš `generate`, `chat` thaj `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (also `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (šaj te ramos les but drom; PEFT foldero vaj GGUF adapteri le skalaha).

Extra sampler opcije vaš `generate` thaj `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

E state-space thaj hybrid modelja (Mamba, RWKV, Jamba, Bamba) kerel buči prekal `generate` thaj `chat` sar sado teksto so džal majdur: bi chat template, bi structured output, bi `serve`.

## Kerela buči pe kadi mašina?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

E sigipena si kalkulo, na merimata le tire modeleskere. `ENGINE_SIMD` zorali jekh kernel, `ENGINE_REPRODUCIBLE=1` phundravel o reproducible mod, `ENGINE_BACKEND=cpu|gpu|auto` genel les i biblioteka thaj `corbul` (`ENGINE_BACKEND=cpu` ankhel `corbul` dur katar i grafikaki karta).

## Maj baro sar i RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## But mašine (LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` xarčil le pol o trafiko le hidden state (thaj mukhel o bit-jekhipen); `--local-speed` phenel le splitereske sar sigo si kadi mašina pale e workerja; `--discover-target HOST:PORT` thaj `--discover-wait-ms N` pharuven i adresa le probeski (implicito `255.255.255.255:47813`) thaj o ažukeripen (implicito 2000 ms). O trafiko si autentifikisardo, ama **ni kriptisardo**: hasnisar jekh patjardo retea vaj jekh VPN. Probimo numa pe loopback.

## Structured output, citacije, adapterja

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

O server lel `response_format`, `grammar` thaj `sources` ande mangipena thaj del `POST /v1/quotes/verify`.

## Lungi vakeripena, sesije, reproducibility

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

E receipturja keren buči le sade generation loopeha, na le MoE vaj state-space modelenca. Opcionali: `--receipt-key K` (dikhlo ande lista le procesurengiri; maj lašo `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Maj sigo dekodipen

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

O isto greedy javapi thaj i isto sampling distribucija; o teksto avel ando agor. Keren buči numa `--temperature`, `--top-k`, `--top-p`; na le structured output, le receipturenca, le sesijenca vaj le mesh.

## Search, kvantizacija, merge, steer, rodipen, watermark, čhib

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

Naj sa e flag-ongere kombinacije so keren buči; kana ni kerel buči, sako komanda ramol jekh error ande jekh riga vaš o hasnisaripen. Khanči kote ni sas startisardo pe jekh čačo checkpoint.

## Server

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Phundrav `http://127.0.0.1:8080/` vaš o web interfejso (vi `/ui`). I patrin si publiko; sako mangipen so kerel lel o token. `--token T` si sar `CORBUL_TOKEN` (dikhlo ande lista le procesurengiri, aleske maj lašo `--token-file`). `--keys-file` rakhel API-kluči le listenca le modelengiri thaj le limiturjenca le rate vaš sako kluči. `--allow-admin` mukhel e kluči te hasnisaren `/api/create`, `/api/delete`, `/models/load` thaj `/models/unload`; implicito šaj numa o master token. `--max-kv` ni lel e mangipena kai o KV cache nakhel o baripen (implicito 8g); `--max-heavy` limitil e mangipena tokenize, template thaj verify so keren buči andek vakti (implicito 4). `--no-log` skinel o jurnali le mangipnengo. `GET /v1/capabilities` ramol so kerel buči. E embedding drumurja keren buči (`/v1/embeddings`, `/api/embed`); rerank mangel `--encoder`.

## Naj ando `corbul` (dži akana)

- RWKV ande forma GGUF, Zamba/Zamba2. Attention sar DeepSeek, sa e i-kvantizacije thaj RoBERTa/XLM-R si kerde, ali ni phirde pe čačipnaskero fišieri.
- Sasto GPU. E slike (`--mmproj`) thaj o glaso (`--whisper`) keren buči ande `corbul serve`, na ando server vaš Gemma 4, vaš modelja le stanjenge thaj vaš hibridnone; khanči katar lende ni phirda pe čačipnaskero fišieri.
- Bit-jekhipen le sade kvantizisarde prefill (dikh ENGINE.md, “Exactness”).
