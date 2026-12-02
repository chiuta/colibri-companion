# שנעלער אָנהייב: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **ייִדיש**

`corbul` איז די באַפֿעלסשורה פֿון דעם clean-room־ענדזשין ([ENGINE.md](ENGINE.yi.md)). יעדער באַפֿעל און יעדע פֿלאַג אויף דעם דאָזיקן בלאַט עקזיסטירט אין `crates/engine-cli` און ווערט אָפּגעדרוקט פֿון `corbul help`; אַ סקריפּט (`tools/check_engine_docs.py`) פֿאַלט דורך אויב דער קאָד האָט אַ פֿלאַג, אַ סובקאָמאַנדע אָדער אַ סבֿיבֿה־ענדערלעכע וואָס דער דאָזיקער בלאַט דערמאָנט נישט. `corbul help` בלײַבט דאָס לעצטע וואָרט.

**ערלעכע וואָרענונג:** `corbul` איז געפּרוּווט געוואָרן נאָר אויף קליינינקע סינטעטישע מאָדעלן און טאָקענייזער־רעפֿערענץ־טעקעס. קיין אמתער אַראָפּגעלאָדענער מאָדעל איז נישט געלאָפֿן בײַ די מחברים. דערוואַרט ראַוע ערטער און ביטע מעלדט זיי. `corbul capabilities` דרוקט אָפּ וואָס אַרבעט און וואָס נישט.

## בויען

```bash
cargo build --release -p colibri-rs-cli     # מאַכט target/release/corbul
```

אַ מאָדעל איז אַ פּאַפּקע מיט `config.json` + `*.safetensors` + `tokenizer.json`, אָדער אַן איינציקע `.gguf`־טעקע.

## באַקוקן, אַראָפּלאָדן, לאָזן לויפֿן

```bash
corbul inspect  ./my-model                  # אָדער file.gguf אָדער owner/repo[@rev]: אַרכיטעקטור, גרייס, שטיצע
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: קיין טשאַט־שאַבלאָן
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` איז `generate`
corbul serve    ./my-model --port 8080                        # סטאַנדאַרטיק געבונדן צו 127.0.0.1
```

שטעל אײַן `HF_TOKEN` (אָדער `HUGGING_FACE_HUB_TOKEN`) פֿאַר פֿאַרשפּאַרטע רעפּאָזיטאָריעס און `HF_ENDPOINT` פֿאַר אַ שפּיגל. אַראָפּלאָדן דאַרפֿן `curl` (אַנאָנימער `wget` איז אַן אויסוועג).

געמיינזאַמע אָפּציעס פֿאַר `generate`, `chat` און `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (אויך `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (קען ווערן איבערגעחזרט; אַ PEFT־פּאַפּקע אָדער אַן GGUF־אַדאַפּטער מיט אַ מאַסשטאַב).

נאָך סעמפּלער־אָפּציעס פֿאַר `generate` און `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # יעדעס סעמפּלער־פֿעלד, אָנגעווענדט פֿאַר די פֿלאַגן אויבן
```

State-space־ און היבריד־מאָדעלן (Mamba, RWKV, Jamba, Bamba) לויפֿן דורך `generate` און `chat` ווי פּשוטע טעקסט־פֿאָרזעצונג: קיין טשאַט־שאַבלאָן, קיין סטרוקטורירטער אויסגאַנג, קיין `serve`.

## וועט עס לויפֿן אויף דעם דאָזיקן קאָמפּיוטער?

```bash
corbul doctor                # CPU־אינסטרוקציע־סעטס, אויסגעקליבענער קערנל, RAM, דיסק, סענסאָרן, GPU־פּראָבע
corbul plan ./my-model --context 8192          # אורטייל (פּאַסט / ענג / שטרימט / צו לאַנגזאַם / וועט נישט לויפֿן), גיכקייט, עצה
corbul plan ./my-model --ram-budget 8g --calibrate   # טו אַזוי ווי דו האָסט 8 GB; מעס פֿריִער דעם דאָזיקן קאָמפּיוטער אַרום אַ סעקונדע
corbul capabilities [--json]                   # וואָס די דאָזיקע build קען און קען נישט (אַליאַס: corbul features)
```

גיכקייטן זענען אָפּשאַצונגען, נישט מעסונגען פֿון דײַן מאָדעל. `ENGINE_SIMD` צווינגט אַ קערנל, `ENGINE_REPRODUCIBLE=1` שאַלט אָן רעפּראָדוצירבאַרן מאָדוס, `ENGINE_BACKEND=cpu|gpu|auto` ווערט געלייענט פֿון דער ביבליאָטעק און פֿון `corbul` (`ENGINE_BACKEND=cpu` האַלט `corbul` ווײַט פֿון דער גראַפֿיק־קאַרטע).

## גרעסער פֿון RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: געראָוטעטע עקספּערטן שטרימען פֿון דער דיסק
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # געדיכט: שיכטן שטרימען; די גיכקייט איז באַגרענעצט דורך דער דיסק; --disk-mbps (סטאַנדאַרטיק 500) שפּײַזט נאָר די גיכקייט־אָפּשאַצונג וואָס עס דרוקט
```

## עטלעכע מאַשינען (LAN־מעש)

```bash
# אויף יעדער העלפֿער־מאַשין (דער שליסל דאַרף 8+ צייכנס; אָדער שטעל אײַן CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # ענטפֿער אויך אויף UDP־אַנטדעקונג־פּראָבעס (אויף בקשה); --discovery-port N; --no-discovery שטעלט עס געוואַלדיק אָפּ
# אויף דער הויפּט־מאַשין
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # שיק אַרויס אַ פּראָבע, ניץ worker־ס וואָס האַלטן דעם זעלבן מאָדעל
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` האַלבט דעם פֿאַרקער פֿון באַהאַלטענע צושטענדן (און גיט אָפּ די ביט־גלײַכקייט); `--local-speed` זאָגט דעם צעטיילער ווי שנעל דער דאָזיקער קאָמפּיוטער איז לעומת די worker־ס; `--discover-target HOST:PORT` און `--discover-wait-ms N` ענדערן די אַדרעס פֿון דער פּראָבע (סטאַנדאַרטיק `255.255.255.255:47813`) און די ווארטצײַט (סטאַנדאַרטיק 2000 ms). דער פֿאַרקער ווערט אויטענטיפֿיצירט נאָר **נישט פֿאַרשליסלט**: ניץ אַ פֿאַרטרויט נעץ אָדער אַ VPN. נאָר אויף loopback געפּרוּווט.

## סטרוקטורירטער אויסגאַנג, ציטאַטן, אַדאַפּטערס

```bash
corbul generate M --json --prompt "…"                       # גילטיקער JSON
corbul generate M --json-schema schema.json --prompt "…"    # אַ טעקע אָדער JSON אין דער שורה
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # רעגולערער אויסדרוק
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF־גראַמאַטיק; ניץ נאָר איינע פֿון די פֿיר
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # ציטאַטן מיט שלאָס
corbul generate M --sources notes.txt --no-lock --prompt "…"   # קאָנטראָלירט די ציטאַטן נאָר שפּעטער
corbul generate M --lora ./adapter:0.8
```

דער סערווער נעמט אָן `response_format`, `grammar` און `sources` אין בקשות און בעט אָן `POST /v1/quotes/verify`.

## לאַנגע שמועסן, סעסיעס, רעפּראָדוצירבאַרקייט

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # ניצט ווידער דעם לענגסטן אָפּגעהיטענעם אָנהייב פֿון פּראָמפּט; --compress פֿאַרקלענערט אָפּגעהיטענע טעקעס (נישט מיט --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; פֿאַרלירט אינפֿאָרמאַציע לויט פּלאַן
corbul generate M --governor --verbose --prompt "…"            # פּאַסט זיך צו טעמפּעראַטור, זיכּרון און באַטעריע (Linux); --no-governor שטעלט עס אָפּ
corbul generate M --lang ro --prompt "…"                         # פֿאַרווערט טאָקענס פֿון פֿרעמדע שריפֿטן; רומעניש: קיין ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # קאָנטראָלירט דעם זיגל (און די וואָגן ווען --model ווערט אָנגעגעבן)
corbul replay r.json --model M --key-file receipt.key              # לאָזט ווידער לויפֿן די גענעראַציע און פֿאַרגלײַכט
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # ווען דער קוויט האַלט קיין פּראָמפּט־טעקסט נישט; אָדער --prompt-tokens FILE
```

קוויטלעך אַרבעטן מיט דעם פּשוטן גענעראַציע־לופּ (generation loop), נישט מיט MoE־ אָדער state-space־מאָדעלן. אָפּציאָנעל: `--receipt-key K` (זעבאַר אין דער רשימה פֿון פּראָצעסן; בעסער `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## גיכערע דעקאָדירונג

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # אַ ענטוואָרף־מאָדעל שלאָגט פֿאָר, M באַשטעטיקט
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # פּראָמפּט־אָפּקוק, קיין נאָך אַ מאָדעל נישט
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M שרײַבט ענטוואָרפֿן מיט אַ טייל פֿון זײַנע שיכטן; אָדער --skip-layers 4,6,8-11
```

דער זעלבער גריידי־ענטפֿער און די זעלבע סעמפּלינג־פֿאַרטיילונג; דער טעקסט דערשײַנט בײַם סוף. נאָר `--temperature`, `--top-k`, `--top-p` גילטן; נישט מיט סטרוקטורירטן אויסגאַנג, קוויטלעך, סעסיעס אָדער דער מעש.

## זוכן, קוואַנטיזירן, צונויפֿפֿלעכטן, שטײַערן, געפֿינען, וואָטערמאַרקירן, שפּראַך

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # אויך --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # אָדער text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g אָדער Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # אָדער --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (קען ווערן איבערגעחזרט) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # אָדער pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # ענטפֿערט מיט ציטאַטן מיט שלאָס
corbul lang detect "Aceasta este o propoziție."                          # אָדער --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, ציטאַט־צייכנס
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # אָדער --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # אַ פּאַפּקע פֿון דער BERT־משפּחה; אָדער --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # דאַרף אַ cross-encoder
```

נישט יעדע קאָמבינאַציע פֿון פֿלאַגן אַרבעט; יעדער באַפֿעל דרוקט אָפּ אַ איין־שורה־טעות פֿון באַנוץ ווען זי אַרבעט נישט. גאָרנישט דאָ איז געלאָפֿן אויף אַן אמתן טשעקפּוינט.

## סערווירן (serving)

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # עמבעדינגס (און /v1/rerank פֿאַר אַ cross-encoder) אָן אַ דעקאָדער
```

עפֿן `http://127.0.0.1:8080/` פֿאַרן וועב־אינטערפֿייס (אויך `/ui`). דאָס בלאַט איז עפֿנטלעך; יעדער רוף וואָס עס מאַכט דאַרף דעם טאָקען. `--token T` איז דאָס זעלבע ווי `CORBUL_TOKEN` (זעבאַר אין דער רשימה פֿון פּראָצעסן, דעריבער בעסער `--token-file`). `--keys-file` האַלט API־שליסלען מיט רשימות פֿון מאָדעלן און ראַטע־לימיטן פּער שליסל. `--allow-admin` לאָזט האַלטערס פֿון שליסלען ניצן `/api/create`, `/api/delete`, `/models/load` און `/models/unload`; סטאַנדאַרטיק מעג נאָר דער הויפּט־טאָקען. `--max-kv` וויזט אָפּ בקשות וועמענס KV־קעש וואָלט איבערגיין די גרייס (סטאַנדאַרטיק 8g); `--max-heavy` באַגרענעצט גלײַכצײַטיקע tokenize־, template־ און verify־בקשות (סטאַנדאַרטיק 4). `--no-log` שווײַגט דעם בקשה־לאָג. `GET /v1/capabilities` רשימט וואָס אַרבעט. עמבעדינג־ראָוטס אַרבעטן (`/v1/embeddings`, `/api/embed`); rerank דאַרף `--encoder`.

## נישט פֿאַראַן אין `corbul` (נאָך)

- RWKV אין GGUF־פֿאָרעם, Zamba/Zamba2. DeepSeek־סטיל־אַטענשאַן, אַלע i-quants און RoBERTa/XLM-R זענען איינגעפֿירט, אָבער זענען נישט געלאָפֿן אויף אַן עכטער טעקע.
- פֿולע GPU־דעקונג. בילדער (`--mmproj`) און קלאַנג (`--whisper`) אַרבעטן אין `corbul serve`, נישט אין דעם סערווער פֿאַר Gemma 4, שטאַט־ראַום־ און היבריד־מאָדעלן; קיינס פֿון זיי איז נישט געלאָפֿן אויף אַן עכטער טעקע.
- ביט־גלײַכקייט פֿון געוויינטלעכן קוואַנטיזירטן prefill (זע ENGINE.md, „פּינקטלעכקייט“).
