# Արագ մեկնարկ. `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · **Հայերեն** · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul`-ը clean-room շարժիչի հրամանի տողն է ([ENGINE.md](ENGINE.md))։ Այս էջի յուրաքանչյուր հրաման և դրոշակ գոյություն ունի `crates/engine-cli`-ում և տպվում է `corbul help`-ով. սկրիպտը (`tools/check_engine_docs.py`) ձախողվում է, եթե կոդն ունի դրոշակ, ենթահրաման կամ միջավայրի փոփոխական, որը այս էջը չի նշում։ `corbul help`-ը մնում է վերջին խոսքը։

**Ազնիվ զգուշացում.** `corbul`-ը փորձարկվել է միայն փոքրիկ սինթետիկ մոդելների և թոքենիզատորի հղումային ֆայլերի վրա։ Հեղինակները ոչ մի իրական ներբեռնված մոդել չեն գործարկել։ Սպասեք կոպտություններ և խնդրում ենք հաղորդել դրանց մասին։ `corbul capabilities`-ը տպում է, թե ինչն է աշխատում և ինչը՝ ոչ։

## Կառուցում

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Մոդելը թղթապանակ է՝ `config.json` + `*.safetensors` + `tokenizer.json`, կամ մեկ `.gguf` ֆայլ։

## Նայել, ներբեռնել, գործարկել

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Փակ պահոցների համար սահմանեք `HF_TOKEN` (կամ `HUGGING_FACE_HUB_TOKEN`), իսկ հայելու համար՝ `HF_ENDPOINT`։ Ներբեռնումները պահանջում են `curl` (անանուն `wget`-ը պահեստային տարբերակ է)։

`generate`, `chat` և `serve` հրամանների ընդհանուր ընտրանքներ. `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (նաև `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (կրկնելի. PEFT թղթապանակ կամ GGUF ադապտեր՝ մասշտաբով)։

Լրացուցիչ նմուշառիչի ընտրանքներ `generate` և `chat` հրամանների համար.

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Վիճակային-տարածական և հիբրիդ մոդելները (Mamba, RWKV, Jamba, Bamba) `generate` և `chat` հրամաններով աշխատում են որպես սովորական տեքստի շարունակություն. առանց զրույցի ձևանմուշի, առանց կառուցվածքային ելքի, առանց `serve`-ի։

## Կաշխատի՞ արդյոք այս մեքենայի վրա

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Արագությունները գնահատականներ են, ոչ թե ձեր մոդելի չափումներ։ `ENGINE_SIMD`-ը պարտադրում է միջուկ, `ENGINE_REPRODUCIBLE=1`-ը միացնում է վերարտադրելի ռեժիմը, `ENGINE_BACKEND=cpu|gpu|auto`-ն կարդում է գրադարանը (`corbul`-ը միշտ հաշվարկում է CPU-ով)։

## Ավելի մեծ, քան RAM-ը

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Մի քանի մեքենա (LAN ցանց)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16`-ը կիսում է թաքնված վիճակների երթևեկությունը (և հրաժարվում է բիթային նույնականությունից). `--local-speed`-ը ասում է բաժանիչին, թե այս մեքենան որքան արագ է օգնականների համեմատ. `--discover-target HOST:PORT` և `--discover-wait-ms N`-ը փոխում են զոնդի հասցեն (լռելյայն՝ `255.255.255.255:47813`) և սպասումը (լռելյայն՝ 2000 ms)։ Երթևեկությունը վավերացված է, բայց **գաղտնագրված չէ**. օգտագործեք վստահելի ցանց կամ VPN։ Փորձարկված է միայն loopback-ով։

## Կառուցվածքային ելք, մեջբերումներ, ադապտերներ

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Սերվերը հարցումներում ընդունում է `response_format`, `grammar` և `sources` և առաջարկում է `POST /v1/quotes/verify`։

## Երկար զրույցներ, նիստեր, վերարտադրելիություն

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

Անդորրագրերը աշխատում են սովորական գեներացման ցիկլի հետ, ոչ թե MoE կամ վիճակային-տարածական մոդելների։ Ընտրովի. `--receipt-key K` (երևում է գործընթացների ցանկում. նախընտրեք `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`։

## Ավելի արագ վերծանում

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Նույն ագահ պատասխանը և նույն նմուշառման բաշխումը. տեքստը հայտնվում է վերջում։ Կիրառվում են միայն `--temperature`, `--top-k`, `--top-p`. ոչ կառուցվածքային ելքի, անդորրագրերի, նիստերի կամ ցանցի հետ։

## Որոնում, քվանտացում, միավորում, ուղղորդում, առբերում, ջրանիշ, լեզու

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

Ոչ յուրաքանչյուր դրոշակների համադրություն է աշխատում. երբ չի աշխատում, յուրաքանչյուր հրաման տպում է մեկ տողանոց օգտագործման սխալ։ Այստեղ ոչինչ չի գործարկվել իրական checkpoint-ի վրա։

## Սպասարկում

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Վեբ ինտերֆեյսի համար բացեք `http://127.0.0.1:8080/` (նաև `/ui`)։ Էջը հանրային է. նրա կատարած յուրաքանչյուր կանչ պահանջում է թոքենը։ `--token T`-ը նույնն է, ինչ `CORBUL_TOKEN`-ը (երևում է գործընթացների ցանկում, ուստի նախընտրեք `--token-file`)։ `--keys-file`-ը պահում է API բանալիներ՝ ըստ բանալու մոդելների ցանկերով և արագության սահմանափակումներով։ `--allow-admin`-ը թույլ է տալիս բանալիների տերերին օգտագործել `/api/create`, `/api/delete`, `/models/load` և `/models/unload`. լռելյայն թույլատրվում է միայն գլխավոր թոքենին։ `--max-kv`-ը մերժում է այն հարցումները, որոնց KV քեշը կգերազանցի չափսը (լռելյայն՝ 8g). `--max-heavy`-ը սահմանափակում է միաժամանակյա tokenize, template և verify հարցումները (լռելյայն՝ 4)։ `--no-log`-ը լռեցնում է հարցումների մատյանը։ `GET /v1/capabilities`-ը թվարկում է, թե ինչն է աշխատում։ Ներդրումների երթուղիները աշխատում են (`/v1/embeddings`, `/api/embed`). rerank-ը պահանջում է `--encoder`։

## Չկա `corbul`-ում (դեռ)

- Multi-head latent attention (DeepSeek-ի ոճով) մոդելներ, RWKV GGUF տեսքով, Zamba/Zamba2, մյուս i-quant-ները (IQ1–IQ3), RoBERTa/XLM-R մոդելներ։
- Տեսողական և աուդիո մուտքեր (գրադարանն ունի բլոկները), GPU հետնամասը։
- Սովորական քվանտացված prefill-ի բիթային նույնականություն (տես ENGINE.md, «Exactness»)։
