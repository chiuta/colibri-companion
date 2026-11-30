# Брз почеток: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · **Македонски** · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` е командната линија на clean-room моторот ([ENGINE.md](ENGINE.md)). Секоја команда и секое знаме на оваа страница постои во `crates/engine-cli` и го печати `corbul help`; скрипта (`tools/check_engine_docs.py`) не успева ако кодот има знаме, поткоманда или променлива на околината што оваа страница не ја спомнува. `corbul help` останува последниот збор.

**Искрено предупредување:** `corbul` е тестиран само на ситни синтетички модели и референтни датотеки за токенизатор. Авторите не извршиле ниту еден вистински преземен модел. Очекувајте груби рабови и пријавете ги. `corbul capabilities` печати што работи, а што не.

## Градење

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Модел е папка со `config.json` + `*.safetensors` + `tokenizer.json`, или една `.gguf` датотека.

## Погледнете, преземете, извршете

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Поставете `HF_TOKEN` (или `HUGGING_FACE_HUB_TOKEN`) за заштитени складишта и `HF_ENDPOINT` за огледало. Преземањата бараат `curl` (анонимен `wget` е резерва).

Вообичаени опции за `generate`, `chat` и `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (исто така `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (повторливо; PEFT папка или GGUF адаптер со скала).

Дополнителни опции за семплерот за `generate` и `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Моделите на состојбен простор и хибридните (Mamba, RWKV, Jamba, Bamba) се извршуваат преку `generate` и `chat` како продолжување на обичен текст: без шаблон за разговор, без структуриран излез, без `serve`.

## Дали ќе работи на оваа машина?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Брзините се проценки, не мерења на вашиот модел. `ENGINE_SIMD` наметнува јадро, `ENGINE_REPRODUCIBLE=1` го вклучува репродуцибилниот режим, `ENGINE_BACKEND=cpu|gpu|auto` го чита библиотеката (`corbul` секогаш пресметува на процесорот).

## Поголем од RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Повеќе машини (LAN мрежа)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` го преполовува сообраќајот на скриените состојби (и се откажува од бит-идентичност); `--local-speed` му кажува на делителот колку е брза оваа машина во однос на работниците; `--discover-target HOST:PORT` и `--discover-wait-ms N` ја менуваат адресата на пробата (по основно `255.255.255.255:47813`) и чекањето (по основно 2000 ms). Сообраќајот е автентициран, но **не е шифриран**: користете доверлива мрежа или VPN. Тестирано само на loopback.

## Структуриран излез, цитати, адаптери

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Серверот прифаќа `response_format`, `grammar` и `sources` во барањата и нуди `POST /v1/quotes/verify`.

## Долги разговори, сесии, репродуцибилност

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

Потврдите работат со обичната јамка на генерирање, не со MoE или модели на состојбен простор. По избор: `--receipt-key K` (видлив во списокот на процеси; претпочитајте `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Побрзо декодирање

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Ист greedy одговор и иста распределба на семплирање; текстот се појавува на крајот. Важат само `--temperature`, `--top-k`, `--top-p`; не со структуриран излез, потврди, сесии или мрежата.

## Пребарување, квантизација, спојување, насочување, пронаоѓање, воден жиг, јазик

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

Не секоја комбинација на знамиња работи; секоја команда печати порака за грешка во употребата од еден ред кога не работи. Ништо од ова не е извршено на вистинска контролна точка.

## Служење

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Отворете `http://127.0.0.1:8080/` за веб-интерфејсот (исто така `/ui`). Страницата е јавна; секој повик што го прави бара токен. `--token T` е исто што и `CORBUL_TOKEN` (видлив во списокот на процеси, затоа претпочитајте `--token-file`). `--keys-file` содржи API-клучеви со списоци на модели и ограничувања на брзина по клуч. `--allow-admin` им дозволува на сопствениците на клучеви да користат `/api/create`, `/api/delete`, `/models/load` и `/models/unload`; по основно тоа може само главниот токен. `--max-kv` одбива барања чиј KV кеш би ја надминал големината (по основно 8g); `--max-heavy` ги ограничува истовремените барања за tokenize, template и verify (по основно 4). `--no-log` го замолчува дневникот на барања. `GET /v1/capabilities` наведува што работи. Рутите за вградувања работат (`/v1/embeddings`, `/api/embed`); rerank бара `--encoder`.

## Не е достапно во `corbul` (сè уште)

- Модели со multi-head latent attention (во стил на DeepSeek), RWKV во GGUF форма, Zamba/Zamba2, останатите i-quants (IQ1–IQ3), модели RoBERTa/XLM-R.
- Влезови на слика и звук (библиотеката ги има блоковите), GPU заднината.
- Бит-идентичност на обичен квантизиран prefill (видете ENGINE.md, „Точност“).
