# Initium celere: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md) · **Latina**

`corbul` est linea imperativa machinae clean-room ([ENGINE.md](ENGINE.la.md)). Omne mandatum et vexillum in hac pagina in `crates/engine-cli` exstat et per `corbul help` imprimitur; scriptum (`tools/check_engine_docs.py`) deficit si codex vexillum, subcommandum vel variabilem ambientis habet quae haec pagina non memorat. `corbul help` ultimum verbum manet.

**Monitio sincera:** `corbul` in exemplaribus syntheticis minimis et fasciculis referentiae tokenizatoris solis probatum est. Nullum exemplar verum depositum ab auctoribus cucurrit. Asperitates exspecta et eas, quaeso, nuntia. `corbul capabilities` imprimit quid operetur et quid non.

## Aedificare

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Exemplar est plica cum `config.json` + `*.safetensors` + `tokenizer.json`, vel unus fasciculus `.gguf`.

## Inspicere, deponere, currere

```bash
corbul inspect  ./my-model                  # vel file.gguf vel owner/repo[@rev]: architectura, magnitudo, sustentatio
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: sine formula colloquii
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` est `generate`
corbul serve    ./my-model --port 8080                        # ex defectu ad 127.0.0.1 ligatum
```

Pone `HF_TOKEN` (vel `HUGGING_FACE_HUB_TOKEN`) pro repositoriis clausis et `HF_ENDPOINT` pro speculo. Depositiones `curl` requirunt (`wget` anonymum est subsidium).

Optiones communes pro `generate`, `chat` et `serve`: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (etiam `COLIBRI_THREADS`), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (iterabile; plica PEFT vel adaptator GGUF cum scala).

Optiones samplatoris additae pro `generate` et `chat`:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # quodlibet campum samplatoris, ante vexilla superiora applicatum
```

Exemplaria spatii status et hybrida (Mamba, RWKV, Jamba, Bamba) per `generate` et `chat` ut continuatio textus simplicis currunt: nulla formula colloquii, nullus exitus structuratus, nullum `serve`.

## Curretne in hac machina?

```bash
corbul doctor                # copiae instructionum CPU, nucleus electus, RAM, discus, sensores, sonda GPU
corbul plan ./my-model --context 8192          # iudicium (capitur / angustum / per fluxum / nimis lentum / non curret), celeritas, consilium
corbul plan ./my-model --ram-budget 8g --calibrate   # fingere te 8 GB habere; machinam hanc prius per circiter unam secundam metiri
corbul capabilities [--json]                   # quid haec aedificatio possit et non possit (alias: corbul features)
```

Celeritates aestimationes sunt, non mensurae exemplaris tui. `ENGINE_SIMD` nucleum cogit, `ENGINE_REPRODUCIBLE=1` modum reproducibilem accendit, `ENGINE_BACKEND=cpu|gpu|auto` a bibliotheca et a `corbul` legitur (`ENGINE_BACKEND=cpu` `corbul` a charta graphica arcet).

## Maius quam RAM

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: periti directi ex disco per fluxum veniunt
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # densum: strata per fluxum veniunt; celeritas disco circumscribitur; --disk-mbps (ex defectu 500) solum aestimationem celeritatis quam imprimit alit
```

## Plures machinae (reticulum LAN)

```bash
# in omni machina adiutrice (clavis 8+ litteras requirit; vel pone CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # etiam sondis inventionis UDP respondet (ex voluntate); --discovery-port N; --no-discovery exstinguit
# in machina principali
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # sondam diffundere, operarios qui idem exemplar tenent adhibere
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` commercium status occulti dimidiat (et bit-identitatem relinquit); `--local-speed` divisori dicit quam celeris haec machina sit relate ad operarios; `--discover-target HOST:PORT` et `--discover-wait-ms N` inscriptionem sondae (ex defectu `255.255.255.255:47813`) et exspectationem (ex defectu 2000 ms) mutant. Commercium authenticum est sed **non cryptatum**: utere rete fido vel VPN. In loopback solo probatum.

## Exitus structuratus, citationes, adaptatores

```bash
corbul generate M --json --prompt "…"                       # JSON validum
corbul generate M --json-schema schema.json --prompt "…"    # fasciculus vel JSON in linea
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # expressio regularis
corbul generate M --grammar rules.gbnf --prompt "…"         # grammatica GBNF; utere uno solo ex quattuor
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # clausura citationum
corbul generate M --sources notes.txt --no-lock --prompt "…"   # citationes solum postea verificare
corbul generate M --lora ./adapter:0.8
```

Servitor `response_format`, `grammar` et `sources` in petitionibus accipit et `POST /v1/quotes/verify` praebet.

## Colloquia longa, sessiones, reproducibilitas

```bash
corbul generate M --session ./sessions --session-cap 2g --prompt "…"   # prefixum suggesti servatum longissimum reutere; --compress fasciculos servatos minuit (non cum --kv-policy)
corbul generate M --kv-policy h2o --kv-budget 2048 --kv-sinks 4 --prompt "…"   # streaming | h2o | snapkv; ex consilio cum damno
corbul generate M --governor --verbose --prompt "…"            # temperaturae, memoriae et pilae se accommodare (Linux); --no-governor exstinguit
corbul generate M --lang ro --prompt "…"                         # tokens scripturarum alienarum vetare; Romanice: non ş ţ
corbul generate M --reproducible --temperature 0 --prompt "hi" --receipt r.json --receipt-key-file receipt.key
corbul verify-receipt r.json --key-file receipt.key --model M      # sigillum verificat (et pondera si --model datur)
corbul replay r.json --model M --key-file receipt.key              # generationem iterum currit et comparat
corbul replay r.json --model M --key-file receipt.key --prompt "…" --raw     # cum apocha textum suggesti non servat; vel --prompt-tokens FILE
```

Apochae cum circulo generationis simplici operantur, non cum exemplaribus MoE vel spatii status. Optiones: `--receipt-key K` (in indice processuum visibilis; `--receipt-key-file` praefer), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Decodificatio celerior

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # exemplar adumbrationis proponit, M verificat
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, sine exemplari addito
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M cum parte stratorum suorum adumbrat; vel --skip-layers 4,6,8-11
```

Idem responsum avidum et eadem distributio samplingis; textus in fine apparet. Solum `--temperature`, `--top-k`, `--top-p` valent; non cum exitu structurato, apochis, sessionibus vel mesh.

## Quaestio, quantizatio, mixtura, gubernatio, inquisitio, aqua-signum, lingua

```bash
corbul search M --prompt "Q" --method beam --width 4 --all --explain --json     # etiam --length-penalty L
corbul search M --prompt "2+2?" --method best-of-n --samples 5
corbul search M --prompt "2+2?" --method vote --samples 5 --answer number       # vel text
corbul autoquant ./model --budget 4.5bpw --recipe recipe.json --report report.txt   # 4.5bpw, 6g vel Q4_K; --candidates Q4_K,Q6_K --base Q8_0 --imatrix I --sample-rows 256 --json
corbul quantize ./model out.gguf --type Q4_K_M --imatrix imatrix.dat    # vel --recipe recipe.json; --name NAME
corbul merge merge.json --out merged.safetensors --dry-run              # --model PATH (iterabile) --max-memory 8g --overwrite --verbose
corbul steer train M --positive polite.txt --negative rude.txt --out polite.cvec --method mean-diff   # vel pca
corbul steer apply M --vector polite.cvec --strength 1 --layers 8-20 --positions last --prompt "…" --no-attention
corbul steer lens M --prompt "The capital of France is"
corbul rag add ./lib notes.txt paper.txt --chunk-chars 800 --overlap 120 --embed-model ./embedder
corbul rag search ./lib --query "refund policy" --k 5 --json
corbul rag ask ./lib M --question "What is the refund period?"             # respondet cum citationibus clausura firmatis
corbul lang detect "Aceasta este o propoziție."                          # vel --file text.txt
corbul lang normalize --file text.txt                                    # ș/ț, mojibake, signa citationis
corbul generate M --prompt "…" --watermark SECRETKEY --wm-gamma 0.25 --wm-delta 2 --wm-context 4
corbul watermark detect M --key SECRETKEY --file answer.txt --no-dedup   # vel --text "…"
corbul embed ./bge-small "first text" "second text" --pool cls --json    # plica familiae BERT; vel --file lines.txt, --no-normalize
corbul rerank ./ms-marco-minilm --query "refund policy" "doc one" "doc two" --top 3 --json   # cross-encoder requirit
```

Non omnis combinatio vexillorum operatur; quodque mandatum, cum non operatur, errorem usus unius lineae imprimit. Nihil horum in puncto salvo vero cucurrit.

## Servire

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (et /v1/rerank pro cross-encoder) sine decoder
```

Aperi `http://127.0.0.1:8080/` pro facie interretiali (etiam `/ui`). Pagina publica est; omnis vocatio quam facit indicium requirit. `--token T` idem est quod `CORBUL_TOKEN` (in indice processuum visibile, itaque `--token-file` praefer). `--keys-file` claves API cum indicibus exemplarium et limitibus frequentiae per clavem tenet. `--allow-admin` possessoribus clavium `/api/create`, `/api/delete`, `/models/load` et `/models/unload` uti sinit; ex defectu solum indicium principale potest. `--max-kv` petitiones recusat quarum cella KV magnitudinem excederet (ex defectu 8g); `--max-heavy` petitiones simul currentes tokenizandi, formularum et verificandi limitat (ex defectu 4). `--no-log` diarium petitionum silere facit. `GET /v1/capabilities` quae operentur recenset. Viae embeddings operantur (`/v1/embeddings`, `/api/embed`); rerank `--encoder` requirit.

## In `corbul` (adhuc) non praesto

- RWKV forma GGUF, Zamba/Zamba2. Attentio DeepSeek-modo, omnes i-quants et RoBERTa/XLM-R perfecti sunt, sed in vero fasciculo non cucurrerunt.
- Plena GPU tegmen. Imagines (`--mmproj`) et sonus (`--whisper`) in `corbul serve` operantur, non in servitore pro Gemma 4, exemplaribus status-spatii et hybridis; neutrum in vero fasciculo cucurrit.
- Bit-identitas prefill quantizati ordinarii (vide ENGINE.md, “Exactitudo”).
