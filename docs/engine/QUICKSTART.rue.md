# Швыдкый старт: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Русиньскый**

`corbul` є командный рядок двигуна «з чістого листа» ([ENGINE.md](ENGINE.rue.md)). Кажда команда і прапорець на той сторінці єст в `crates/engine-cli` і выписує го `corbul help`; скрипт (`tools/check_engine_docs.py`) не пройде, кед код має прапорець, підкоманду або змінну середовища, котру тота сторінка не споминат. `corbul help` зостає остатнім словом.

**Чесне застереженя:** `corbul` ся тестовав лем на малых синтетічных моделах і на референчных файлах токенізатора. Автории не запустили жаден справжній звантажёный модел. Чекай нерівности і просиме, повідомляй о них. `corbul capabilities` выписує, што фунґує а што не.

## Зложіня

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Модел є папка з `config.json` + `*.safetensors` + `tokenizer.json`, або єден файл `.gguf`.

## Позри, звантаж, запусти

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Наставь `HF_TOKEN` (або `HUGGING_FACE_HUB_TOKEN`) про обмежены репозиторії і `HF_ENDPOINT` про дзеркало. Звантажіня потребуют `curl` (анонімный `wget` є запасный варіант).

Спільны опції про `generate`, `chat` і `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (тоже `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (можна повторити; папка PEFT або адаптер GGUF з масштабом).

Додатковы опції семплера про `generate` і `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Моделы простору станів і гібрідны (Mamba, RWKV, Jamba, Bamba) бігают через `generate` і `chat` як продовжіня простого тексту: без шаблону чату, без структурованого выступу, без `serve`.

## Запустить ся то на тім комп'ютері?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Скорости суть оцінкы, не мераня твого модела. `ENGINE_SIMD` вынутит ядро, `ENGINE_REPRODUCIBLE=1` включит репродукованый режім, `ENGINE_BACKEND=cpu|gpu|auto` читать бібліотека і `corbul` (`ENGINE_BACKEND=cpu` тримать `corbul` далеко од ґрафічной карты).

## Векше як RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Декілько комп'ютерів (мережа LAN)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` зменшує обіг схованых станів на половину (і одказує ся біт-ідентічности); `--local-speed` повість розділёвачу, як швыдкый є тот комп'ютер проти робітників; `--discover-target HOST:PORT` і `--discover-wait-ms N` змінят адресу запыту (за замовчаніём `255.255.255.255:47813`) і чекань (за замовчаніём 2000 ms). Обіг є автентіфікованый, але **не шіфрованый**: хосный довірену мережу або VPN. Тестоване лем на loopback.

## Структурованый выступ, цітаты, адаптеры

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Сервер приймат в запросах `response_format`, `grammar` і `sources` і понукат `POST /v1/quotes/verify`.

## Довгы чаты, сесії, репродукованость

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

Квітанції фунґуют з простов петлёв ґенерованя, не з моделами MoE або простору станів. Неповинне: `--receipt-key K` (видно в списку процесів; волій `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Швыдше декодованя

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Така сама одповідь при greedy-декодованю і тото саме розділіня семплованя; текст ся указує на конци. Платят лем `--temperature`, `--top-k`, `--top-p`; не з структурованым выступом, квітанціями, сесіями або мережов.

## Пошук, квантізація, злучіня, керованя, вышуківаня, водяный значок, язык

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

Не кажда комбінація прапорцїв фунґує; кажда команда выпише однорядкову хыбу хосновання, кед не фунґує. Нич з того ся не запущало на справжнім чекпойнті.

## Обслужованя (serving)

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Отвор `http://127.0.0.1:8080/` про веб-інтерфейс (тоже `/ui`). Сторінка є публічна; кажде єй выкликаня потребує токен. `--token T` є то саме як `CORBUL_TOKEN` (видно в списку процесів, так же волій `--token-file`). `--keys-file` містить API-ключі з списками моделів і лімітами частоты про кажды ключ. `--allow-admin` дозволят властникам ключів хосновати `/api/create`, `/api/delete`, `/models/load` і `/models/unload`; за замовчаніём то може лем головный токен. `--max-kv` одмітать запросы, при котрых бы KV-кеш превышів розмір (за замовчаніём 8g); `--max-heavy` обмежує число єдночасных запросів на токенізацію, шаблон і перевірку (за замовчаніём 4). `--no-log` вытишит лоґ запросів. `GET /v1/capabilities` выписує, што фунґує. Траси embeddings фунґуют (`/v1/embeddings`, `/api/embed`); rerank потребує `--encoder`.

## Не є в `corbul` (ещі)

- RWKV у форматі GGUF, Zamba/Zamba2. Увага в стілю DeepSeek, вшыткы i-квантізації і RoBERTa/XLM-R реалізованы, але не бігали на справжнім файлі.
- Повне покрытя GPU. Образы (`--mmproj`) і звук (`--whisper`) робят в `corbul serve`, але не в серверї про Gemma 4, моделї простору стану і гібридны; ниякый не бігав на справжнім файлі.
- Біт-ідентічность звычайного квантізованого prefill (дивися ENGINE.md, «Точность»).
