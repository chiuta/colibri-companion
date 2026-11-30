# Szybki start: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · [Українська](QUICKSTART.uk.md) · [Romani čhib](QUICKSTART.rmy.md) · [Türkçe](QUICKSTART.tr.md) · [Qırımtatarca](QUICKSTART.crh.md) · [Русский](QUICKSTART.ru.md) · [Српски](QUICKSTART.sr.md) · [Slovenčina](QUICKSTART.sk.md) · [Български](QUICKSTART.bg.md) · [Hrvatski](QUICKSTART.hr.md) · [Ελληνικά](QUICKSTART.el.md) · [ייִדיש](QUICKSTART.yi.md) · [Čeština](QUICKSTART.cs.md) · **Polski** · [Հայերեն](QUICKSTART.hy.md) · [Русиньскый язык](QUICKSTART.rue.md) · [Shqip](QUICKSTART.sq.md) · [Македонски](QUICKSTART.mk.md) · [Esperanto](QUICKSTART.eo.md) · [Latina](QUICKSTART.la.md)

`corbul` to wiersz poleceń silnika clean-room ([ENGINE.md](ENGINE.md)). Każde polecenie i flaga na tej stronie istnieje w `crates/engine-cli` i jest wypisywane przez `corbul help`; skrypt (`tools/check_engine_docs.py`) kończy się niepowodzeniem, jeśli w kodzie jest flaga, podpolecenie lub zmienna środowiskowa, których ta strona nie wspomina. Ostatnie słowo należy do `corbul help`.

**Uczciwe ostrzeżenie:** `corbul` przetestowano wyłącznie na malutkich modelach syntetycznych i referencyjnych plikach tokenizatora. Autorzy nie uruchomili żadnego prawdziwego pobranego modelu. Spodziewaj się szorstkich krawędzi i prosimy o ich zgłaszanie. `corbul capabilities` wypisuje, co działa, a co nie.

## Budowanie

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Model to folder z `config.json` + `*.safetensors` + `tokenizer.json` albo pojedynczy plik `.gguf`.

## Obejrzyj, pobierz, uruchom

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Ustaw `HF_TOKEN` (lub `HUGGING_FACE_HUB_TOKEN`) dla repozytoriów z ograniczonym dostępem oraz `HF_ENDPOINT` dla lustra. Pobieranie wymaga `curl` (anonimowy `wget` jest rozwiązaniem zapasowym).

Wspólne opcje dla `generate`, `chat` i `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (także `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (powtarzalna; folder PEFT lub adapter GGUF ze skalą).

Dodatkowe opcje próbkowania dla `generate` i `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Modele przestrzeni stanów i hybrydowe (Mamba, RWKV, Jamba, Bamba) działają przez `generate` i `chat` jako kontynuacja zwykłego tekstu: bez szablonu czatu, bez danych strukturalnych, bez `serve`.

## Czy to zadziała na tej maszynie?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Szybkości są szacunkami, a nie pomiarami Twojego modelu. `ENGINE_SIMD` wymusza jądro, `ENGINE_REPRODUCIBLE=1` włącza tryb odtwarzalny, `ENGINE_BACKEND=cpu|gpu|auto` jest odczytywane przez bibliotekę (`corbul` zawsze liczy na CPU).

## Większe niż RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Kilka maszyn (sieć LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` zmniejsza o połowę ruch stanów ukrytych (i rezygnuje z identyczności bitowej); `--local-speed` mówi dzielnikowi, jak szybka jest ta maszyna względem workerów; `--discover-target HOST:PORT` i `--discover-wait-ms N` zmieniają adres sondy (domyślnie `255.255.255.255:47813`) oraz czas oczekiwania (domyślnie 2000 ms). Ruch jest uwierzytelniany, ale **nieszyfrowany**: użyj zaufanej sieci lub VPN. Przetestowano tylko na pętli zwrotnej.

## Dane strukturalne, cytaty, adaptery

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Serwer akceptuje w żądaniach `response_format`, `grammar` i `sources` oraz oferuje `POST /v1/quotes/verify`.

## Długie czaty, sesje, odtwarzalność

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

Paragony działają ze zwykłą pętlą generowania, nie z modelami MoE ani przestrzeni stanów. Opcjonalnie: `--receipt-key K` (widoczne na liście procesów; lepiej użyć `--receipt-key-file`), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Szybsze dekodowanie

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Ta sama zachłanna odpowiedź i ten sam rozkład próbkowania; tekst pojawia się na końcu. Mają zastosowanie tylko `--temperature`, `--top-k`, `--top-p`; nie z danymi strukturalnymi, paragonami, sesjami ani meshem.

## Wyszukiwanie, kwantyzacja, łączenie, sterowanie, odzyskiwanie, znak wodny, język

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

Nie każda kombinacja flag działa; każde polecenie wypisuje jednowierszowy błąd użycia, gdy nie działa. Nic tutaj nie uruchomiono na prawdziwym punkcie kontrolnym.

## Serwowanie

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Otwórz `http://127.0.0.1:8080/`, aby zobaczyć interfejs WWW (także `/ui`). Strona jest publiczna; każde wywołanie, które wykonuje, wymaga tokenu. `--token T` jest tym samym co `CORBUL_TOKEN` (widoczne na liście procesów, więc lepiej użyć `--token-file`). `--keys-file` zawiera klucze API z listami modeli i limitami szybkości dla każdego klucza. `--allow-admin` pozwala posiadaczom kluczy używać `/api/create`, `/api/delete`, `/models/load` i `/models/unload`; domyślnie może to robić tylko token główny. `--max-kv` odrzuca żądania, których pamięć podręczna KV przekroczyłaby ten rozmiar (domyślnie 8g); `--max-heavy` ogranicza liczbę równoczesnych żądań tokenizacji, szablonu i weryfikacji (domyślnie 4). `--no-log` wycisza dziennik żądań. `GET /v1/capabilities` wypisuje, co działa. Trasy embeddingów działają (`/v1/embeddings`, `/api/embed`); rerank wymaga `--encoder`.

## Niedostępne w `corbul` (jeszcze)

- Modele z wielogłowicową uwagą latentną (w stylu DeepSeek), RWKV w postaci GGUF, Zamba/Zamba2, pozostałe i-quanty (IQ1–IQ3), modele RoBERTa/XLM-R.
- Wejścia wizyjne i dźwiękowe (biblioteka ma bloki), backend GPU.
- Identyczność bitowa zwykłego skwantowanego prefillu (zob. ENGINE.md, „Exactness").
