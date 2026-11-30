# Бърз старт: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · **Български** · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` е командният ред на clean-room двигателя ([ENGINE.md](ENGINE.md)). Всяка команда и флаг на тази страница съществува в `crates/engine-cli` и се отпечатва от `corbul help`; скрипт (`tools/check_engine_docs.py`) се проваля, ако в кода има флаг, подкоманда или променлива на средата, които тази страница не споменава. `corbul help` остава последната дума.

**Честно предупреждение:** `corbul` е тестван само върху малки синтетични модели и референтни файлове на токенизатора. Авторите не са стартирали нито един истински изтеглен модел. Очаквайте неравности и, моля, съобщавайте за тях. `corbul capabilities` отпечатва какво работи и какво не.

## Изграждане

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Моделът е папка с `config.json` + `*.safetensors` + `tokenizer.json`, или единичен файл `.gguf`.

## Прегледайте, изтеглете, стартирайте

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Задайте `HF_TOKEN` (или `HUGGING_FACE_HUB_TOKEN`) за защитени хранилища и `HF_ENDPOINT` за огледало. Изтеглянията изискват `curl` (анонимният `wget` е резервен вариант).

Общи опции за `generate`, `chat` и `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (също `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (повтаряема; папка PEFT или адаптер GGUF с мащаб).

Допълнителни опции на семплера за `generate` и `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Моделите на пространството на състоянията и хибридните (Mamba, RWKV, Jamba, Bamba) работят през `generate` и `chat` като обикновено продължение на текст: без шаблон на чата, без структуриран изход, без `serve`.

## Ще работи ли на тази машина?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Скоростите са приблизителни оценки, а не измервания на вашия модел. `ENGINE_SIMD` налага ядро, `ENGINE_REPRODUCIBLE=1` включва възпроизводим режим, `ENGINE_BACKEND=cpu|gpu|auto` се чете от библиотеката (`corbul` винаги изчислява на процесора).

## По-голям от RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Няколко машини (мрежа в LAN)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` намалява наполовина трафика на скритото състояние (и се отказва от побитова идентичност); `--local-speed` казва на разделителя колко бърза е тази машина спрямо работниците; `--discover-target HOST:PORT` и `--discover-wait-ms N` променят адреса на пробата (по подразбиране `255.255.255.255:47813`) и изчакването (по подразбиране 2000 ms). Трафикът е удостоверен, но **не е шифрован**: използвайте доверена мрежа или VPN. Тествано само на loopback.

## Структуриран изход, цитати, адаптери

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Сървърът приема `response_format`, `grammar` и `sources` в заявките и предлага `POST /v1/quotes/verify`.

## Дълги чатове, сесии, възпроизводимост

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

Разписките работят с обикновения цикъл на генериране, не с MoE или модели на пространството на състоянията. По избор: `--receipt-key K` (видим в списъка с процеси; предпочитайте `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## По-бързо декодиране

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Същият greedy отговор и същото разпределение на семплирането; текстът се появява накрая. Прилагат се само `--temperature`, `--top-k`, `--top-p`; не и със структуриран изход, разписки, сесии или мрежата.

## Търсене, квантуване, сливане, насочване, извличане, воден знак, език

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

Не всяка комбинация от флагове работи; когато не работи, всяка команда отпечатва едноредова грешка за употреба. Нищо тук не е стартирано върху истински чекпойнт.

## Обслужване

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Отворете `http://127.0.0.1:8080/` за уеб интерфейса (също `/ui`). Страницата е публична; всяко извикване, което прави, изисква токена. `--token T` е същото като `CORBUL_TOKEN` (видим в списъка с процеси, затова предпочитайте `--token-file`). `--keys-file` държи API ключове със списъци с модели и ограничения на честотата за всеки ключ. `--allow-admin` позволява на притежателите на ключове да използват `/api/create`, `/api/delete`, `/models/load` и `/models/unload`; по подразбиране само главният токен може. `--max-kv` отхвърля заявки, чийто KV кеш би надвишил размера (по подразбиране 8g); `--max-heavy` ограничава едновременните заявки за токенизиране, шаблон и проверка (по подразбиране 4). `--no-log` заглушава журнала на заявките. `GET /v1/capabilities` изброява какво работи. Маршрутите за вграждания работят (`/v1/embeddings`, `/api/embed`); rerank изисква `--encoder`.

## Не е налично в `corbul` (още)

- Модели с многоглаво латентно внимание (в стил DeepSeek), RWKV във форма GGUF, Zamba/Zamba2, другите i-квантове (IQ1–IQ3), модели RoBERTa/XLM-R.
- Вход от изображения и аудио (библиотеката има блоковете), GPU бекендът.
- Побитова идентичност на обикновеното квантувано предварително зареждане (вижте ENGINE.md, „Точност“).
