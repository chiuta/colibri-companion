# Rýchly štart: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Slovenčina**

`corbul` je príkazový riadok motora clean-room ([ENGINE.md](ENGINE.sk.md)). Každý príkaz a voľba na tejto stránke existuje v `crates/engine-cli` a vypíše ich `corbul help`; skript (`tools/check_engine_docs.py`) zlyhá, ak kód obsahuje voľbu, podpríkaz alebo premennú prostredia, ktorú táto stránka nespomína. Posledné slovo má vždy `corbul help`.

**Úprimné upozornenie:** `corbul` bol testovaný len na drobných syntetických modeloch a referenčných súboroch tokenizátora. Autori nespustili žiadny skutočný stiahnutý model. Počítajte s nedostatkami a prosím nahláste ich. `corbul capabilities` vypíše, čo funguje a čo nie.

## Zostavenie

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Model je priečinok s `config.json` + `*.safetensors` + `tokenizer.json` alebo jeden súbor `.gguf`.

## Pozrieť, stiahnuť, spustiť

```bash
corbul inspect  ./my-model                  # alebo file.gguf alebo owner/repo[@rev]: architektúra, veľkosť, podpora
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: bez šablóny chatu
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` je `generate`
corbul serve    ./my-model --port 8080                        # predvolene viazané na 127.0.0.1
```

Nastavte `HF_TOKEN` (alebo `HUGGING_FACE_HUB_TOKEN`) pre chránené (gated) repozitáre a `HF_ENDPOINT` pre zrkadlo. Sťahovanie potrebuje `curl` (anonymný `wget` je záloha).

Bežné voľby pre `generate`, `chat` a `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (aj `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (opakovateľné; priečinok PEFT alebo adaptér GGUF so škálou).

Ďalšie voľby samplera pre `generate` a `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # ľubovoľné pole samplera, uplatnené pred voľbami vyššie
```

Modely so stavovým priestorom a hybridné modely (Mamba, RWKV, Jamba, Bamba) bežia cez `generate` a `chat` ako pokračovanie obyčajného textu: bez šablóny chatu, bez štruktúrovaného výstupu, bez `serve`.

## Pobeží to na tomto stroji?

```bash
corbul doctor                # sady inštrukcií CPU, zvolené jadro, RAM, disk, senzory, sonda GPU
corbul plan ./my-model --context 8192          # verdikt (zmestí sa / tesne / streamuje / príliš pomalé / nepobeží), rýchlosť, rada
corbul plan ./my-model --ram-budget 8g --calibrate   # predstierajte, že máte 8 GB; najprv zmerajte tento stroj približne sekundu
corbul capabilities [--json]                   # čo táto zostava dokáže a nedokáže (alias: corbul features)
```

Rýchlosti sú odhady, nie merania vášho modelu. `ENGINE_SIMD` vynúti jadro, `ENGINE_REPRODUCIBLE=1` zapne reprodukovateľný režim, `ENGINE_BACKEND=cpu|gpu|auto` číta knižnica aj `corbul` (`ENGINE_BACKEND=cpu` drží `corbul` mimo grafickej karty).

## Väčšie než RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: smerovaní experti sa streamujú z disku
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # husté: vrstvy sa streamujú; rýchlosť je obmedzená diskom; --disk-mbps (predvolene 500) len vstupuje do odhadu rýchlosti, ktorý vypíše
```

## Viac strojov (mesh v lokálnej sieti)

```bash
# na každom pomocnom stroji (kľúč potrebuje 8+ znakov; alebo nastavte CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # odpovedá aj na sondy objavovania cez UDP (voliteľné); --discovery-port N; --no-discovery ho natvrdo vypne
# na hlavnom stroji
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # rozošle sondu, použije pracovné uzly, ktoré držia ten istý model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` zníži prenos skrytého stavu na polovicu (a vzdáva sa bitovej zhody); `--local-speed` povie rozdeľovaču, aký rýchly je tento stroj v porovnaní s pracovnými uzlami; `--discover-target HOST:PORT` a `--discover-wait-ms N` menia adresu sondy (predvolene `255.255.255.255:47813`) a čakanie (predvolene 2000 ms). Prevádzka je overená, ale **nie je šifrovaná**: použite dôveryhodnú sieť alebo VPN. Testované len na loopbacku.

## Štruktúrovaný výstup, citácie, adaptéry

```bash
corbul generate M --json --prompt "…"                       # platný JSON
corbul generate M --json-schema schema.json --prompt "…"    # súbor alebo vložený JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regulárny výraz
corbul generate M --grammar rules.gbnf --prompt "…"         # gramatika GBNF; použite len jednu zo štyroch
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # zamknuté na citát
corbul generate M --sources notes.txt --no-lock --prompt "…"   # citáty sa len dodatočne skontrolujú
corbul generate M --lora ./adapter:0.8
```

Server prijíma v požiadavkách `response_format`, `grammar` a `sources` a ponúka `POST /v1/quotes/verify`.

## Dlhé chaty, relácie, reprodukovateľnosť

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # znovu použije najdlhší uložený prefix promptu; --compress zmenší uložené súbory (nie s --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; stratové zo svojej podstaty
corbul generate M --governor --verbose --prompt "…"            # prispôsobí sa teplote, pamäti a batérii (Linux); --no-governor ho vypne
corbul generate M --lang ro --prompt "…"                         # zakáže tokeny cudzích písem; rumunčina: žiadne ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # skontroluje pečať (a váhy, ak je zadané --model)
corbul replay r.json --model M --key-file receipt.key              # spustí generovanie znova a porovná
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # keď potvrdenka neuchováva text promptu; alebo --prompt-tokens FILE
```

Potvrdenky fungujú s obyčajnou generovacou slučkou, nie s modelmi MoE ani so stavovým priestorom. Voliteľné: `--receipt-key K` (viditeľné v zozname procesov; uprednostnite `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Rýchlejšie dekódovanie

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # draftový model navrhuje, M overuje
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # vyhľadávanie v prompte, bez ďalšieho modelu
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M navrhuje s podmnožinou svojich vrstiev; alebo --skip-layers 4,6,8-11
```

Rovnaká greedy odpoveď a rovnaké rozdelenie vzorkovania; text sa zobrazí na konci. Platia len `--temperature`, `--top-k`, `--top-p`; nie so štruktúrovaným výstupom, potvrdenkami, reláciami ani mesh.

## Vyhľadávanie, kvantizácia, zlučovanie, riadenie, získavanie, vodoznak, jazyk

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # aj --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # alebo text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g alebo Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # alebo --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (opakovateľné) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # alebo pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # odpovedá s citáciami zamknutými na citát
corbul lang detect "Aceasta este o propoziție."                          # alebo --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, úvodzovky
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # alebo --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # priečinok rodiny BERT; alebo --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # vyžaduje krížový enkodér
```

Nie každá kombinácia volieb funguje; každý príkaz vtedy vypíše jednoriadkovú chybu použitia. Nič z toho nebolo spustené na skutočnom checkpointe.

## Servírovanie

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddingy (a /v1/rerank pre krížový enkodér) bez dekodéra
```

Webové rozhranie otvoríte na `http://127.0.0.1:8080/` (aj `/ui`). Stránka je verejná; každé jej volanie vyžaduje token. `--token T` je to isté ako `CORBUL_TOKEN` (viditeľné v zozname procesov, preto uprednostnite `--token-file`). `--keys-file` obsahuje kľúče API so zoznamami modelov a limitmi rýchlosti pre každý kľúč. `--allow-admin` dovolí držiteľom kľúčov používať `/api/create`, `/api/delete`, `/models/load` a `/models/unload`; predvolene to môže iba hlavný token. `--max-kv` odmietne požiadavky, ktorých cache KV by presiahla danú veľkosť (predvolene 8g); `--max-heavy` obmedzuje počet súbežných požiadaviek na tokenizáciu, šablóny a overenie (predvolene 4). `--no-log` umlčí záznam požiadaviek. `GET /v1/capabilities` uvádza, čo funguje. Cesty pre embeddingy fungujú (`/v1/embeddings`, `/api/embed`); rerank vyžaduje `--encoder`.

## V `corbul` (zatiaľ) nie je k dispozícii

- RWKV vo formáte GGUF, Zamba/Zamba2. Pozornosť v štýle DeepSeek, všetky i-kvanty a RoBERTa/XLM-R sú implementované, ale neboli spustené na skutočnom súbore.
- Úplné pokrytie GPU. Obrázky (`--mmproj`) a zvuk (`--whisper`) fungujú v `corbul serve`, nie však v serveri pre Gemma 4, stavové a hybridné modely; ani jedno nebolo spustené na skutočnom súbore.
- Bitová zhoda bežného kvantizovaného prefillu (pozri ENGINE.md, „Presnosť“).
