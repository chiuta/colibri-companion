# Sig start: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · **Romani čhib** · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` si e komanda rindo le clean-room motorkako ([ENGINE.md](ENGINE.md)). Sako komanda thaj flag pe kaja phurd si ande `crates/engine-cli` thaj si ćhindi le `corbul help`; jekh script (`tools/check_engine_docs.py`) našalol te o kodo ćhinel jekh flag, subkomanda vaj environment variable save kaja phurd na phenel. `corbul help` ačhel o agoresko lav.

**Ćaći sikhavipe:** `corbul` si probime numa pe fórte tikne sintetike modelura thaj pe tokenizer referencia fișierura. Nijekh ćaćo telejardo model na ćelda le autorenge. Ušar te si nalašo thaj mukh amen e raportura. `corbul capabilities` ćhinel so kerel buti thaj so na.

## Build

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Jekh model si jekh dosar le `config.json` + `*.safetensors` + `tokenizer.json`, vaj jekh korkoro `.gguf` fișieri.

## Dikh, telejar, ćel

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Čhiv `HF_TOKEN` (vaj `HUGGING_FACE_HUB_TOKEN`) pala e repozitorie phandle thaj `HF_ENDPOINT` pala jekh mirror. E telejaribe kamen `curl` (o anonimo `wget` si o aver drom).

Jekhetane opcie pala `generate`, `chat` thaj `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (ni `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (šaj te ćhivel pes maj but vari; PEFT dosar vaj GGUF adapter le jekh scale).

Maj but sampler opcie pala `generate` thaj `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

E state-space thaj hybrid modelura (Mamba, RWKV, Jamba, Bamba) ćelen prin `generate` thaj `chat` sar kontinuacia le sade lilvareskiri: bi chat template, bi structured output, bi `serve`.

## Ćelelas pe kaja mašina?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

E vitezi si kalkulime, na ćhindi pe tiro model. `ENGINE_SIMD` mangel jekh kernel, `ENGINE_REPRODUCIBLE=1` ćelel o reproducible mode, `ENGINE_BACKEND=cpu|gpu|auto` si genlo katar e biblioteka (`corbul` sagda kalkulil pe CPU).

## Maj baro sar e RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## But mašini (LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` kerel jarim e hidden-state trafik (thaj mukhel o bit-identity); `--local-speed` phenel le splitter-oske sar užo si kaja mašina maškar e workers; `--discover-target HOST:PORT` thaj `--discover-wait-ms N` paruven e probe adresa (kana na ginavel khanči `255.255.255.255:47813`) thaj o užaripe (kana na ginavel khanči 2000 ms). O trafik si autentifikuime ali **na kriptime**: folosin jekh pačivalo rjeta vaj jekh VPN. Probime numa pe loopback.

## Structured output, citacie, adapteri

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

O serveri lel `response_format`, `grammar` thaj `sources` ande mangipa thaj del `POST /v1/quotes/verify`.

## Lungo chat-ura, sesii, reproducibility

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

E receipt-ura kerenbuti le sade generation loop, na le MoE vaj state-space modelurenca. Opcionalo: `--receipt-key K` (dikhlo ando process lista; maj lašo `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Maj užo decoding

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Jekh greedy rezposta thaj jekh sampling distribucia; o lilvaro avel ando agor. Kerenbuti numa `--temperature`, `--top-k`, `--top-p`; na le structured output, receipt-urenca, sesienca vaj le mesh.

## Rodipe, kvantizacia, merge, steer, retrieve, watermark, čhib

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

Na kerel buti sako flag jekhetane; sako komanda ćhinel jekh rindo greša kana na. Khanči adaj na sas ćelo pe jekh ćaćo checkpoint.

## Serving

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Putr `http://127.0.0.1:8080/` pala e web interfaso (ni `/ui`). E phurd si publiko; sako akharipe so kerel mangel o token. `--token T` si jekh le `CORBUL_TOKEN` (dikhlo ando process lista, aleske maj lašo `--token-file`). `--keys-file` ačhavel API keys le model listenca thaj rate limit pala sako key. `--allow-admin` mukhel e key-urenge te folosinen `/api/create`, `/api/delete`, `/models/load` thaj `/models/unload`; kana na ginavel khanči numa o master token šaj. `--max-kv` odhivel e mangipa save lengo KV cache ka nakhel o baripa (kana na ginavel khanči 8g); `--max-heavy` limitinel e jekhetane tokenize, template thaj verify mangipa (kana na ginavel khanči 4). `--no-log` mukhel e mangipengero log te si ćipo. `GET /v1/capabilities` ginavel so kerel buti. E embedding drumura kerenbuti (`/v1/embeddings`, `/api/embed`); rerank kamel `--encoder`.

## Na si ande `corbul` (dži akana)

- Multi-head latent attention (DeepSeek-style) modelura, RWKV ando GGUF formato, Zamba/Zamba2, e avera i-quants (IQ1–IQ3), RoBERTa/XLM-R modelura.
- Dikhibe thaj audio sar input (e biblioteka si le blokuri), o GPU back end.
- Bit-identity le normale kvantizime prefill (dikh ENGINE.md, "Exactness").
