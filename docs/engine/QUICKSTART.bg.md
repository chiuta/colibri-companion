# Бърз старт: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Български**

`corbul` е командният ред на engine-а „clean-room“ ([ENGINE.md](ENGINE.bg.md)). Всяка команда и всеки флаг на тази страница съществува в `crates/engine-cli` и се отпечатва от `corbul help`; скрипт (`tools/check_engine_docs.py`) се проваля, ако кодът има флаг, подкоманда или променлива на средата, които тази страница не споменава. Последната дума остава на `corbul help`.

**Честно предупреждение:** `corbul` е тестван само върху мънички синтетични модели и еталонни файлове за токенизатора. Авторите не са пускали истински изтеглен модел. Очаквайте шероховатини и, моля, докладвайте за тях. `corbul capabilities` отпечатва какво работи и какво не.

## Изграждане

```bash
cargo build --release -p colibri-rs-cli     # създава target/release/corbul
```

Моделът е папка с `config.json` + `*.safetensors` + `tokenizer.json` или един файл `.gguf`.

## Разгледайте, изтеглете, пуснете

```bash
corbul inspect  ./my-model                  # или file.gguf или owner/repo[@rev]: архитектура, размер, поддръжка
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: без шаблон за чат
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` е `generate`
corbul serve    ./my-model --port 8080                        # по подразбиране вързан към 127.0.0.1
```

Задайте `HF_TOKEN` (или `HUGGING_FACE_HUB_TOKEN`) за защитени хранилища и `HF_ENDPOINT` за огледало. Изтеглянията изискват `curl` (анонимният `wget` е резервен вариант).

Общи опции за `generate`, `chat` и `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (също `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (може да се повтаря; папка PEFT или адаптер GGUF с мащаб).

Допълнителни опции на семплера за `generate` и `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # всяко поле на семплера, прилага се преди горните флагове
```

Моделите на пространства на състоянията и хибридните модели (Mamba, RWKV, Jamba, Bamba) работят през `generate` и `chat` като продължение на обикновен текст: без шаблон за чат, без структуриран изход, без `serve`.

## Ще работи ли на тази машина?

```bash
corbul doctor                # набори инструкции на CPU, избрано ядро, RAM, диск, сензори, проверка на GPU
corbul plan ./my-model --context 8192          # присъда (събира се / на ръба / върви поточно / твърде бавно / няма да работи), скорост, съвет
corbul plan ./my-model --ram-budget 8g --calibrate   # преструвайте се, че имате 8 GB; първо измерва времето на тази машина за около секунда
corbul capabilities [--json]                   # какво може и какво не може това изграждане (псевдоним: corbul features)
```

Скоростите са оценки, а не измервания на вашия модел. `ENGINE_SIMD` налага ядро, `ENGINE_REPRODUCIBLE=1` включва възпроизводимия режим, `ENGINE_BACKEND=cpu|gpu|auto` се чете от библиотеката и от `corbul` (`ENGINE_BACKEND=cpu` държи `corbul` далеч от видеокартата).

## По-голям от RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: маршрутизираните експерти се зареждат поточно от диска
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # плътен: слоевете се зареждат поточно; скоростта е ограничена от диска; --disk-mbps (по подразбиране 500) захранва само оценката на скоростта, която отпечатва
```

## Няколко машини (LAN mesh)

```bash
# на всяка помощна машина (ключът иска 8+ знака; или задайте CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # отговаря и на UDP запитвания за откриване (по желание); --discovery-port N; --no-discovery го изключва принудително
# на главната машина
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # разпраща запитване, ползва работници, които държат същия модел
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` намалява наполовина трафика на скритите състояния (и се отказва от идентичността бит по бит); `--local-speed` казва на разделителя колко бърза е тази машина спрямо работниците; `--discover-target HOST:PORT` и `--discover-wait-ms N` променят адреса на запитването (по подразбиране `255.255.255.255:47813`) и времето за изчакване (по подразбиране 2000 ms). Трафикът е удостоверен, но **не е шифрован**: ползвайте доверена мрежа или VPN. Тествано само на loopback.

## Структуриран изход, цитати, адаптери

```bash
corbul generate M --json --prompt "…"                       # валиден JSON
corbul generate M --json-schema schema.json --prompt "…"    # файл или вграден JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # регулярен израз
corbul generate M --grammar rules.gbnf --prompt "…"         # граматика GBNF; ползвайте само един от четирите
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # заключено към цитати
corbul generate M --sources notes.txt --no-lock --prompt "…"   # само проверява цитатите след това
corbul generate M --lora ./adapter:0.8
```

Сървърът приема `response_format`, `grammar` и `sources` в заявките и предлага `POST /v1/quotes/verify`.

## Дълги разговори, сесии, възпроизводимост

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # използва най-дългия записан префикс на запитването; --compress смалява записаните файлове (не с --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; със загуби по замисъл
corbul generate M --governor --verbose --prompt "…"            # приспособява се към температурата, паметта и батерията (Linux); --no-governor го изключва
corbul generate M --lang ro --prompt "…"                         # забранява токени от чужди писмености; румънски: без ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # проверява печата (и теглата, ако е зададено --model)
corbul replay r.json --model M --key-file receipt.key              # изпълнява генерирането отново и сравнява
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # когато разписката не пази текст на запитването; или --prompt-tokens FILE
```

Разписките работят с обикновения цикъл на генериране, не с модели MoE или пространства на състоянията. По желание: `--receipt-key K` (вижда се в списъка с процеси; предпочитайте `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## По-бързо декодиране

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # чернови модел предлага, M проверява
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # търсене в запитването, без допълнителен модел
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M чернова с подмножество от слоевете си; или --skip-layers 4,6,8-11
```

Същият алчен отговор и същото разпределение на семплиране; текстът се появява накрая. Прилагат се само `--temperature`, `--top-k`, `--top-p`; не и със структуриран изход, разписки, сесии или mesh.

## Търсене, квантизация, сливане, насочване, извличане, воден знак, език

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # също --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # или text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g или Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # или --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (може да се повтаря) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # или pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # отговаря с цитати, заключени към текста
corbul lang detect "Aceasta este o propoziție."                          # или --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, кавички
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # или --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # папка от семейство BERT; или --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # изисква кръстосан енкодер
```

Не всяка комбинация от флагове работи; когато не работи, всяка команда отпечатва едноредова грешка за употреба. Нищо от това не е пускано върху истински checkpoint.

## Обслужване

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (и /v1/rerank за кръстосан енкодер) без декодер
```

Отворете `http://127.0.0.1:8080/` за уеб интерфейса (също `/ui`). Страницата е публична; всяка заявка, която прави, изисква токена. `--token T` е същото като `CORBUL_TOKEN` (вижда се в списъка с процеси, затова предпочитайте `--token-file`). `--keys-file` съдържа API ключове със списъци с модели и ограничения на честотата за всеки ключ. `--allow-admin` позволява на притежателите на ключове да ползват `/api/create`, `/api/delete`, `/models/load` и `/models/unload`; по подразбиране само главният токен може. `--max-kv` отказва заявки, чийто KV кеш би надвишил размера (по подразбиране 8g); `--max-heavy` ограничава едновременните заявки за токенизиране, шаблони и проверка (по подразбиране 4). `--no-log` заглушава дневника на заявките. `GET /v1/capabilities` изброява какво работи. Маршрутите за embeddings работят (`/v1/embeddings`, `/api/embed`); за пренареждане е нужно `--encoder`.

## Още не е налично в `corbul`

- RWKV във формат GGUF, Zamba/Zamba2. Вниманието в стила на DeepSeek, всички i-квантувания и RoBERTa/XLM-R са реализирани, но не са работили с реален файл.
- Пълно покритие на GPU. Изображенията (`--mmproj`) и звукът (`--whisper`) работят в `corbul serve`, но не в сървъра за Gemma 4, моделите със състояния и хибридните; нито едното не е работило с реален файл.
- Идентичност бит по бит на обикновеното квантизирано предварително попълване (вижте ENGINE.md, „Точност“).
