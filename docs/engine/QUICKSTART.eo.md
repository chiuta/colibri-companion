# Rapida komenco: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Esperanto](QUICKSTART.eo.md)

`corbul` estas la komandlinio de la clean-room-motoro ([ENGINE.md](ENGINE.eo.md)). Ĉiu komando kaj flago en ĉi tiu paĝo ekzistas en `crates/engine-cli` kaj estas printata de `corbul help`; skripto (`tools/check_engine_docs.py`) malsukcesas, se la kodo havas flagon, subkomandon aŭ medivariablon, kiun ĉi tiu paĝo ne mencias. `corbul help` restas la lasta vorto.

**Honesta averto:** `corbul` estis testita nur per etaj sintezaj modeloj kaj tokenigilaj referencaj dosieroj. Neniu reala elŝutita modelo estis rulita de la aŭtoroj. Atendu malglataĵojn kaj bonvolu raporti ilin. `corbul capabilities` printas, kio funkcias kaj kio ne.

## Konstrui

```bash
cargo build --release -p colibri-rs-cli     # produktas target/release/corbul
```

Modelo estas dosierujo kun `config.json` + `*.safetensors` + `tokenizer.json`, aŭ unuopa dosiero `.gguf`.

## Rigardi, elŝuti, ruli

```bash
corbul inspect  ./my-model                  # aŭ file.gguf aŭ owner/repo[@rev]: arkitekturo, grandeco, subteno
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: sen babila ŝablono
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` estas `generate`
corbul serve    ./my-model --port 8080                        # implicite ligita al 127.0.0.1
```

Agordu `HF_TOKEN` (aŭ `HUGGING_FACE_HUB_TOKEN`) por ŝlositaj deponejoj kaj `HF_ENDPOINT` por spegulo. Elŝutoj bezonas `curl` (anonima `wget` estas rezervo).

Komunaj opcioj por `generate`, `chat` kaj `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (ankaŭ `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (ripetebla; PEFT-dosierujo aŭ GGUF-adaptilo kun skalo).

Aldonaj opcioj de specimenilo por `generate` kaj `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # ajna kampo de specimenilo, aplikata antaŭ la supraj flagoj
```

Ŝtat-spacaj kaj hibridaj modeloj (Mamba, RWKV, Jamba, Bamba) rulas per `generate` kaj `chat` kiel simpla teksta daŭrigo: neniu babila ŝablono, neniu strukturita eligo, neniu `serve`.

## Ĉu ĝi rulos sur ĉi tiu maŝino?

```bash
corbul doctor                # CPU-instrukciaroj, elektita kerno, RAM, disko, sensiloj, GPU-sondo
corbul plan ./my-model --context 8192          # verdikto (enpasas / streĉite / fluas / tro malrapide / ne rulos), rapido, konsilo
corbul plan ./my-model --ram-budget 8g --calibrate   # ŝajnigu, ke vi havas 8 GB; unue mezuru ĉi tiun maŝinon dum ĉirkaŭ sekundo
corbul capabilities [--json]                   # kion ĉi tiu konstruo povas kaj ne povas (alinomo: corbul features)
```

Rapidoj estas taksoj, ne mezuroj de via modelo. `ENGINE_SIMD` devigas kernon, `ENGINE_REPRODUCIBLE=1` ŝaltas la reproduktan reĝimon, `ENGINE_BACKEND=cpu|gpu|auto` estas legata de la biblioteko kaj de `corbul` (`ENGINE_BACKEND=cpu` tenas `corbul` for de la grafika karto).

## Pli granda ol la RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: vojigitaj spertuloj fluas de disko
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # densa: tavoloj fluas; la rapido estas limigita de la disko; --disk-mbps (implicite 500) nur nutras la rapidotakson, kiun ĝi printas
```

## Pluraj maŝinoj (LAN-maŝo)

```bash
# sur ĉiu helpa maŝino (la ŝlosilo bezonas 8+ signojn; aŭ agordu CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # respondu ankaŭ al UDP-malkovraj sondoj (laŭvole); --discovery-port N; --no-discovery malŝaltas ĝin
# sur la ĉefa maŝino
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # dissendu sondon, uzu laborantojn, kiuj tenas la saman modelon
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` duonigas la trafikon de kaŝitaj statoj (kaj rezignas pri bita identeco); `--local-speed` diras al la dividilo, kiom rapida ĉi tiu maŝino estas kompare kun la laborantoj; `--discover-target HOST:PORT` kaj `--discover-wait-ms N` ŝanĝas la adreson de la sondo (implicite `255.255.255.255:47813`) kaj la atendon (implicite 2000 ms). La trafiko estas aŭtentigita, sed **ne ĉifrita**: uzu fidindan reton aŭ VPN. Testita nur en loopback.

## Strukturita eligo, citaĵoj, adaptiloj

```bash
corbul generate M --json --prompt "…"                       # valida JSON
corbul generate M --json-schema schema.json --prompt "…"    # dosiero aŭ JSON en la linio
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regula esprimo
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF-gramatiko; uzu nur unu el la kvar
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # citaĵoj ŝlositaj al la fonto
corbul generate M --sources notes.txt --no-lock --prompt "…"   # nur kontroli la citaĵojn poste
corbul generate M --lora ./adapter:0.8
```

La servilo akceptas `response_format`, `grammar` kaj `sources` en petoj kaj ofertas `POST /v1/quotes/verify`.

## Longaj babiloj, sesioj, reprodukteblo

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # reuzu la plej longan konservitan promptan prefikson; --compress malgrandigas konservitajn dosierojn (ne kun --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; laŭdezajne perdiga
corbul generate M --governor --verbose --prompt "…"            # adaptiĝu al temperaturo, memoro kaj baterio (Linukso); --no-governor malŝaltas ĝin
corbul generate M --lang ro --prompt "…"                         # malpermesu ĵetonojn de fremdaj skribsistemoj; rumane: neniu ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # kontrolas la sigelon (kaj la pezojn, se --model estas donita)
corbul replay r.json --model M --key-file receipt.key              # re-rulas la generadon kaj komparas
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # kiam la kvitanco ne tenas promptan tekston; aŭ --prompt-tokens FILE
```

Kvitancoj funkcias kun la simpla generada buklo, ne kun MoE- aŭ ŝtat-spacaj modeloj. Laŭvole: `--receipt-key K` (videbla en la listo de procezoj; preferu `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Pli rapida malkodado

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # skiza modelo proponas, M kontrolas
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompta serĉo, sen plia modelo
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M skizas per subaro de siaj tavoloj; aŭ --skip-layers 4,6,8-11
```

Sama avida respondo kaj sama distribuo de specimenado; la teksto aperas ĉe la fino. Nur `--temperature`, `--top-k`, `--top-p` validas; ne kun strukturita eligo, kvitancoj, sesioj aŭ la maŝo.

## Serĉo, kvantigo, kunfando, direktado, retrovado, akvomarko, lingvo

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # ankaŭ --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # aŭ text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g aŭ Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # aŭ --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (ripetebla) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # aŭ pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # respondas per citaĵoj ŝlositaj al la fonto
corbul lang detect "Aceasta este o propoziție."                          # aŭ --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, citiloj
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # aŭ --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # dosierujo de la BERT-familio; aŭ --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # bezonas krucan kodilon
```

Ne ĉiu kombino de flagoj funkcias; ĉiu komando printas unuliniaan uzan eraron, kiam ĝi ne funkcias. Nenio ĉi tie estis rulita per reala kontrolpunkto.

## Servado

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # enkorpigoj (kaj /v1/rerank por kruca kodilo) sen malkodilo
```

Malfermu `http://127.0.0.1:8080/` por la reta interfaco (ankaŭ `/ui`). La paĝo estas publika; ĉiu voko, kiun ĝi faras, postulas la ĵetonon. `--token T` samas kiel `CORBUL_TOKEN` (videbla en la listo de procezoj, do preferu `--token-file`). `--keys-file` tenas API-ŝlosilojn kun po-ŝlosilaj listoj de modeloj kaj rapidlimoj. `--allow-admin` lasas posedantojn de ŝlosiloj uzi `/api/create`, `/api/delete`, `/models/load` kaj `/models/unload`; implicite nur la ĉefa ĵetono rajtas. `--max-kv` rifuzas petojn, kies KV-kaŝmemoro superus la grandecon (implicite 8g); `--max-heavy` limigas samtempajn petojn de tokenigo, ŝablono kaj kontrolo (implicite 4). `--no-log` silentigas la peto-protokolon. `GET /v1/capabilities` listigas, kio funkcias. Enkorpigaj vojoj funkcias (`/v1/embeddings`, `/api/embed`); reordigo bezonas `--encoder`.

## Ne disponebla en `corbul` (ankoraŭ)

- RWKV en formo GGUF, Zamba/Zamba2. Atento de speco DeepSeek, ĉiuj i-kvantigoj kaj RoBERTa/XLM-R estas realigitaj, sed ne funkciis per reala dosiero.
- Plena kovro de la GPU. Bildoj (`--mmproj`) kaj sono (`--whisper`) funkcias en `corbul serve`, ne en la servilo por Gemma 4, statspacaj kaj hibridaj modeloj; neniu funkciis per reala dosiero.
- Bita identeco de ordinara kvantigita antaŭplenigo (vidu ENGINE.md, «Ĝusteco»).
