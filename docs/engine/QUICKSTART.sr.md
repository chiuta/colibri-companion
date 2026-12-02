# Брзи почетак: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Српски**

`corbul` је командна линија clean-room мотора ([ENGINE.md](ENGINE.sr.md)). Свака команда и опција на овој страници постоји у `crates/engine-cli` и исписује је `corbul help`; скрипта (`tools/check_engine_docs.py`) пада ако код има опцију, поткоманду или променљиву окружења коју ова страница не помиње. `corbul help` остаје последња реч.

**Искрено упозорење:** `corbul` је тестиран само на сићушним синтетичким моделима и референтним датотекама токенизатора. Аутори нису покренули ниједан прави преузети модел. Очекујте неравнине и молимо вас да их пријавите. `corbul capabilities` исписује шта ради, а шта не.

## Изградња

```bash
cargo build --release -p colibri-rs-cli     # ствара target/release/corbul
```

Модел је фасцикла са `config.json` + `*.safetensors` + `tokenizer.json`, или једна `.gguf` датотека.

## Погледајте, преузмите, покрените

```bash
corbul inspect  ./my-model                  # или file.gguf или owner/repo[@rev]: архитектура, величина, подршка
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: без шаблона ћаскања
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` је `generate`
corbul serve    ./my-model --port 8080                        # подразумевано везан за 127.0.0.1
```

Поставите `HF_TOKEN` (или `HUGGING_FACE_HUB_TOKEN`) за ограничене репозиторијуме и `HF_ENDPOINT` за огледало. За преузимања је потребан `curl` (анонимни `wget` је резервна опција).

Уобичајене опције за `generate`, `chat` и `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (такође `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (понављајуће; PEFT фасцикла или GGUF адаптер са скалом).

Додатне опције узорковача за `generate` и `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # било које поље узорковача, примењено пре горњих опција
```

Модели простора стања и хибридни модели (Mamba, RWKV, Jamba, Bamba) раде преко `generate` и `chat` као наставак обичног текста: без шаблона ћаскања, без структурираног излаза, без `serve`.

## Хоће ли радити на овој машини?

```bash
corbul doctor                # скупови инструкција CPU-а, изабрано језгро, RAM, диск, сензори, GPU сонда
corbul plan ./my-model --context 8192          # пресуда (стаје / на ивици / стримује се / престоро / неће радити), брзина, савет
corbul plan ./my-model --ram-budget 8g --calibrate   # претпоставите да имате 8 GB; прво измери ову машину око једне секунде
corbul capabilities [--json]                   # шта ова верзија може, а шта не (алијас: corbul features)
```

Брзине су процене, а не мерења вашег модела. `ENGINE_SIMD` намеће језгро, `ENGINE_REPRODUCIBLE=1` укључује репродуцибилан режим, `ENGINE_BACKEND=cpu|gpu|auto` читају библиотека и `corbul` (`ENGINE_BACKEND=cpu` држи `corbul` даље од графичке картице).

## Веће од RAM-а

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: усмеравани експерти се стримују са диска
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # густи: слојеви се стримују; брзина је ограничена диском; --disk-mbps (подразумевано 500) само храни процену брзине коју исписује
```

## Више машина (LAN mesh)

```bash
# на свакој помоћној машини (кључ треба да има 8+ знакова; или поставите CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # такође одговара на UDP сонде откривања (опционо); --discovery-port N; --no-discovery га намеће као искљученог
# на главној машини
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # емитује сонду, користи раднике који држе исти модел
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` преполовљава саобраћај скривених стања (и одриче се бит-идентичности); `--local-speed` каже разделнику колико је ова машина брза у односу на раднике; `--discover-target HOST:PORT` и `--discover-wait-ms N` мењају адресу сонде (подразумевано `255.255.255.255:47813`) и чекање (подразумевано 2000 ms). Саобраћај је аутентификован, али **није шифрован**: користите поуздану мрежу или VPN. Тестирано само на loopback-у.

## Структурирани излаз, цитати, адаптери

```bash
corbul generate M --json --prompt "…"                       # исправан JSON
corbul generate M --json-schema schema.json --prompt "…"    # датотека или JSON у реду
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # регуларни израз
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF граматика; користите само једну од четири
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # закључано на извор
corbul generate M --sources notes.txt --no-lock --prompt "…"   # цитате само накнадно проверити
corbul generate M --lora ./adapter:0.8
```

Сервер у захтевима прима `response_format`, `grammar` и `sources` и нуди `POST /v1/quotes/verify`.

## Дуга ћаскања, сесије, репродуцибилност

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # поново користи најдужи сачувани префикс упита; --compress смањује сачуване датотеке (не са --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; са губицима по дизајну
corbul generate M --governor --verbose --prompt "…"            # прилагођава се температури, меморији и батерији (Linux); --no-governor га искључује
corbul generate M --lang ro --prompt "…"                         # забрањује токене страних писама; румунски: без ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # проверава печат (и тежине ако је дат --model)
corbul replay r.json --model M --key-file receipt.key              # поново покреће генерисање и пореди
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # када потврда не чува текст упита; или --prompt-tokens FILE
```

Потврде раде са обичном петљом генерисања, не са MoE моделима или моделима простора стања. Опционо: `--receipt-key K` (видљиво у списку процеса; радије користите `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Брже декодирање

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # модел-нацрт предлаже, M проверава
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # претрага по упиту, без додатног модела
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M прави нацрт са подскупом својих слојева; или --skip-layers 4,6,8-11
```

Исти похлепни (greedy) одговор и иста расподела узорковања; текст се појављује на крају. Примењују се само `--temperature`, `--top-k`, `--top-p`; не са структурираним излазом, потврдама, сесијама или mesh-ом.

## Претрага, квантизација, спајање, усмеравање, претраживање, водени жиг, језик

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # такође --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # или text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g или Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # или --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (понављајуће) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # или pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # одговара са цитатима закључаним на извор
corbul lang detect "Aceasta este o propoziție."                          # или --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, наводници
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # или --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # фасцикла породице BERT; или --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # потребан је крос-енкодер
```

Не ради свака комбинација опција; када не ради, свака команда исписује једноредну грешку о употреби. Ништа од овога није покренуто на правом checkpoint-у.

## Сервирање

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # уградње (и /v1/rerank за крос-енкодер) без декодера
```

Отворите `http://127.0.0.1:8080/` за веб-интерфејс (такође `/ui`). Страница је јавна; сваки позив који она упућује захтева токен. `--token T` је исто што и `CORBUL_TOKEN` (видљиво у списку процеса, зато радије користите `--token-file`). `--keys-file` садржи API кључеве са списковима модела и ограничењима учесталости по кључу. `--allow-admin` дозвољава власницима кључева да користе `/api/create`, `/api/delete`, `/models/load` и `/models/unload`; подразумевано то сме само главни токен. `--max-kv` одбија захтеве чији би KV кеш премашио величину (подразумевано 8g); `--max-heavy` ограничава истовремене захтеве за токенизацију, шаблоне и верификацију (подразумевано 4). `--no-log` утишава дневник захтева. `GET /v1/capabilities` наводи шта ради. Руте за уградње раде (`/v1/embeddings`, `/api/embed`); за рангирање је потребан `--encoder`.

## Није доступно у `corbul` (још)

- RWKV у GGUF облику, Zamba/Zamba2. Пажња у стилу DeepSeek-а, све i-квантизације и RoBERTa/XLM-R су имплементирани, али нису покретани на стварној датотеци.
- Потпуно покривање GPU-а. Слике (`--mmproj`) и звук (`--whisper`) раде у `corbul serve`, не у серверу за Gemma 4, моделе стања и хибридне моделе; ништа од тога није покретано на стварној датотеци.
- Бит-идентичност обичног квантизованог попуњавања (видите ENGINE.md, „Тачност“).
