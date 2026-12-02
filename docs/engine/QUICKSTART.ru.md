# Быстрый старт: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Русский**

`corbul` — командная строка движка, написанного с нуля ([ENGINE.md](ENGINE.ru.md)). Каждая команда и параметр на этой странице существуют в `crates/engine-cli` и печатаются командой `corbul help`; скрипт (`tools/check_engine_docs.py`) завершается ошибкой, если в коде есть параметр, подкоманда или переменная окружения, которых нет на этой странице. Последнее слово остаётся за `corbul help`.

**Честное предупреждение:** `corbul` проверялся только на крошечных синтетических моделях и эталонных файлах токенизатора. Авторы не запускали ни одной настоящей скачанной модели. Ожидайте шероховатостей и, пожалуйста, сообщайте о них. `corbul capabilities` печатает, что работает, а что нет.

## Сборка

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Модель — это папка с `config.json` + `*.safetensors` + `tokenizer.json` либо один файл `.gguf`.

## Посмотреть, скачать, запустить

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Задайте `HF_TOKEN` (или `HUGGING_FACE_HUB_TOKEN`) для закрытых репозиториев и `HF_ENDPOINT` для зеркала. Для загрузки нужен `curl` (запасной вариант — анонимный `wget`).

Общие параметры для `generate`, `chat` и `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (также `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (можно повторять; папка PEFT или адаптер GGUF с масштабом).

Дополнительные параметры сэмплера для `generate` и `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Модели пространств состояний и гибридные модели (Mamba, RWKV, Jamba, Bamba) запускаются через `generate` и `chat` как простое продолжение текста: без шаблона чата, без структурированного вывода, без `serve`.

## Запустится ли это на этой машине?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Скорости — оценки, а не измерения вашей модели. `ENGINE_SIMD` принудительно выбирает ядро, `ENGINE_REPRODUCIBLE=1` включает воспроизводимый режим, `ENGINE_BACKEND=cpu|gpu|auto` читают библиотека и `corbul` (`ENGINE_BACKEND=cpu` не подпускает `corbul` к видеокарте).

## Больше, чем ОЗУ

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Несколько машин (mesh в локальной сети)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` вдвое сокращает трафик скрытых состояний (и отказывается от побитового совпадения); `--local-speed` сообщает разделителю, насколько быстра эта машина по сравнению с рабочими узлами; `--discover-target HOST:PORT` и `--discover-wait-ms N` меняют адрес зонда (по умолчанию `255.255.255.255:47813`) и время ожидания (по умолчанию 2000 мс). Трафик аутентифицирован, но **не зашифрован**: используйте доверенную сеть или VPN. Проверено только на loopback.

## Структурированный вывод, цитаты, адаптеры

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Сервер принимает в запросах `response_format`, `grammar` и `sources` и предлагает `POST /v1/quotes/verify`.

## Длинные чаты, сеансы, воспроизводимость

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

Квитанции работают с простым циклом генерации, но не с моделями MoE и пространств состояний. Необязательно: `--receipt-key K` (виден в списке процессов; лучше `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Более быстрое декодирование

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Тот же жадный ответ и то же распределение сэмплирования; текст появляется в конце. Применяются только `--temperature`, `--top-k`, `--top-p`; не с структурированным выводом, квитанциями, сеансами или mesh.

## Поиск, квантование, слияние, управление, извлечение, водяной знак, язык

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

Не каждое сочетание параметров работает; в таком случае каждая команда печатает однострочное сообщение об ошибке использования. Ничто из этого не запускалось на настоящем наборе весов.

## Работа сервера

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Откройте `http://127.0.0.1:8080/` для веб-интерфейса (также `/ui`). Страница общедоступна; каждый её вызов требует токен. `--token T` — то же, что `CORBUL_TOKEN` (виден в списке процессов, поэтому лучше `--token-file`). `--keys-file` содержит ключи API со списками моделей и ограничениями частоты для каждого ключа. `--allow-admin` позволяет владельцам ключей использовать `/api/create`, `/api/delete`, `/models/load` и `/models/unload`; по умолчанию это может только главный токен. `--max-kv` отклоняет запросы, для которых кэш KV превысил бы заданный размер (по умолчанию 8g); `--max-heavy` ограничивает число одновременных запросов на токенизацию, шаблон и проверку (по умолчанию 4). `--no-log` отключает журнал запросов. `GET /v1/capabilities` перечисляет, что работает. Маршруты эмбеддингов работают (`/v1/embeddings`, `/api/embed`); для переранжирования нужен `--encoder`.

## Недоступно в `corbul` (пока)

- RWKV в формате GGUF, Zamba/Zamba2. Внимание в стиле DeepSeek, все i-кванты и RoBERTa/XLM-R реализованы, но не запускались на реальном файле.
- Полное покрытие GPU. Изображения (`--mmproj`) и звук (`--whisper`) работают в `corbul serve`, но не в сервере для Gemma 4, моделей пространства состояний и гибридных; ни то ни другое не запускалось на реальном файле.
- Побитовое совпадение обычного квантованного предзаполнения (см. ENGINE.md, «Точность»).
