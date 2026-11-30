# שנעלער אָנהייב: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · **ייִדיש** · [Čeština](QUICKSTART.cs.md) · [Polski](QUICKSTART.pl.md) · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` איז די באַפֿעל־שורה פֿון דעם clean-room־מאָטאָר ([ENGINE.md](ENGINE.md)). יעדער באַפֿעל און יעדע פֿלאַג אויף דער דאָזיקער זײַט עקזיסטירט אין `crates/engine-cli` און ווערט געדרוקט פֿון `corbul help`; אַ סקריפּט (`tools/check_engine_docs.py`) פֿאַלט דורך אויב דער קאָד האָט אַ פֿלאַג, אַ סובבאַפֿעל אָדער אַן סבֿיבֿה־וואַריאַבל וואָס די דאָזיקע זײַט דערמאָנט נישט. `corbul help` בלײַבט דאָס לעצטע וואָרט.

**ערלעכע וואָרענונג:** `corbul` איז געטעסט נאָר אויף קליינע סינטעטישע מאָדעלן און טאָקענייזער־רעפֿערענץ־טעקעס. קיין עכטער אַראָפּגעלאָדענער מאָדעל איז נישט געלאָפֿן געוואָרן דורך די מחברים. דערוואַרט רוישע ראַנדן און מעלדט זיי ביטע. `corbul capabilities` דרוקט וואָס אַרבעט און וואָס נישט.

## בויען

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

אַ מאָדעל איז אַ טעקע מיט `config.json` + `*.safetensors` + `tokenizer.json`, אָדער אַן איינציקע `.gguf`־טעקע.

## קוקן, אַראָפּלאָדן, לאָזן לויפֿן

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

שטעלט `HF_TOKEN` (אָדער `HUGGING_FACE_HUB_TOKEN`) פֿאַר רעפּאָזיטאָריעס מיט צוטריט־באַגרענעצונג און `HF_ENDPOINT` פֿאַר אַ שפּיגל. אַראָפּלאָדן דאַרפֿן `curl` (אַנאָנימער `wget` איז אַ צוריקפֿאַל).

געמיינזאַמע אָפּציעס פֿאַר `generate`, `chat` און `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (אויך `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (איבערחזרבאַר; PEFT־טעקע אָדער GGUF־אַדאַפּטער מיט אַ סקאַלע).

עקסטרע סאַמפּלער־אָפּציעס פֿאַר `generate` און `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

סטאַטוס־ראַום־ און היבריד־מאָדעלן (Mamba, RWKV, Jamba, Bamba) לויפֿן דורך `generate` און `chat` ווי פּשוטע טעקסט־פֿאָרזעצונג: קיין שמועס־טעמפּלייט, קיין סטרוקטורירטע אויסגאַבע, קיין `serve`.

## וועט עס לויפֿן אויף דער דאָזיקער מאַשין?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

גיכקייטן זענען אָפּשאַצונגען, נישט קיין מעסונגען פֿון אײַער מאָדעל. `ENGINE_SIMD` צווינגט אַ קערנל, `ENGINE_REPRODUCIBLE=1` שאַלט אָן רעפּראָדוצירבאַרן רעזשים, `ENGINE_BACKEND=cpu|gpu|auto` ווערט געלייענט פֿון דער ביבליאָטעק (`corbul` רעכנט תּמיד אויפֿן CPU).

## גרעסער ווי RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## עטלעכע מאַשינען (LAN־mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` האַלבירט דעם פֿאַרקער פֿון באַהאַלטענע צושטאַנדן (און גיט אויף ביט־אידענטיטעט); `--local-speed` זאָגט דעם צעטיילער ווי שנעל די דאָזיקע מאַשין איז לגבי די ווערקערס; `--discover-target HOST:PORT` און `--discover-wait-ms N` ענדערן די פּראָבע־אַדרעס (ברירת־מחדל `255.255.255.255:47813`) און דאָס וואַרטן (ברירת־מחדל 2000 ms). פֿאַרקער איז אויטענטיפֿיצירט אָבער **נישט פֿאַרשפּאַרט**: נוצט אַ פֿאַרטרויטס נעץ אָדער אַ VPN. געטעסט נאָר אויף loopback.

## סטרוקטורירטע אויסגאַבע, ציטאַטן, אַדאַפּטערס

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

דער סערווער נעמט אָן `response_format`, `grammar` און `sources` אין בקשות און באָט `POST /v1/quotes/verify`.

## לאַנגע שמועסן, סעסיעס, רעפּראָדוצירבאַרקייט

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

קוויטלען אַרבעטן מיטן פּשוטן גענערירן־שלייף, נישט מיט MoE־ אָדער סטאַטוס־ראַום־מאָדעלן. אָפּציאָנעל: `--receipt-key K` (זעבאַר אין דער פּראָצעס־רשימה; בעסער `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## שנעלערע דעקאָדירן

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

דער זעלבער גריידי־ענטפֿער און די זעלבע סאַמפּלינג־פֿאַרשפּרייטונג; דער טעקסט דערשײַנט בײַם סוף. נאָר `--temperature`, `--top-k`, `--top-p` גילטן; נישט מיט סטרוקטורירטע אויסגאַבע, קוויטלען, סעסיעס אָדער דער mesh.

## זוכן, קוואַנטיזירן, צונויפֿפֿאַראייניקן, לענקען, אָפּזוכן, וואַסער־צייכן, שפּראַך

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

נישט יעדע קאָמבינאַציע פֿון פֿלאַגן אַרבעט; יעדער באַפֿעל דרוקט אַ איין־שורה־באַניץ־טעות ווען עס אַרבעט נישט. גאָרנישט דאָ איז נישט געלאָפֿן אויף אַ עכטן טשעקפּוינט.

## דינען

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

עפֿנט `http://127.0.0.1:8080/` פֿאַר דעם וועב־אינטערפֿייס (אויך `/ui`). די זײַט איז עפֿנטלעך; יעדער רוף וואָס זי מאַכט דאַרף דעם טאָקען. `--token T` איז דאָס זעלבע ווי `CORBUL_TOKEN` (זעבאַר אין דער פּראָצעס־רשימה, דעריבער בעסער `--token-file`). `--keys-file` האַלט API־שליסלען מיט מאָדעל־רשימות און ראַטע־באַגרענעצונגען פּער שליסל. `--allow-admin` לאָזט שליסל־האָלדערס נוצן `/api/create`, `/api/delete`, `/models/load` און `/models/unload`; אין ברירת־מחדל מעג נאָר דער הויפּט־טאָקען. `--max-kv` וויזט אָפּ בקשות וועמענס KV־קעש וואָלט איבערשטײַגן די גרייס (ברירת־מחדל 8g); `--max-heavy` באַגרענעצט גלײַכצײַטיקע טאָקענייז־, טעמפּלייט־ און verify־בקשות (ברירת־מחדל 4). `--no-log` שווײַגט דעם בקשה־לאָג. `GET /v1/capabilities` רשימהט וואָס אַרבעט. Embedding־וועגן אַרבעטן (`/v1/embeddings`, `/api/embed`); rerank דאַרף `--encoder`.

## נישט פֿאַראַן אין `corbul` (נאָך)

- Multi-head latent attention־מאָדעלן (DeepSeek־סטיל), RWKV אין GGUF־פֿאָרעם, Zamba/Zamba2, די אַנדערע i-quants (IQ1–IQ3), RoBERTa/XLM-R־מאָדעלן.
- זעונג־ און אַודיאָ־אײַנגאַבעס (די ביבליאָטעק האָט די בלאָקן), דער GPU־באַקענד.
- ביט־אידענטיטעט פֿון געוויינטלעכן קוואַנטיזירטן prefill (זעט ENGINE.md, „Exactness“).
