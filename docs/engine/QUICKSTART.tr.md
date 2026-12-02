# Hızlı başlangıç: `corbul`

[English](QUICKSTART.md) · [Română](QUICKSTART.ro.md) · [Français](QUICKSTART.fr.md) · [Italiano](QUICKSTART.it.md) · [Español](QUICKSTART.es.md) · [Português](QUICKSTART.pt.md) · [Deutsch](QUICKSTART.de.md) · [Magyar](QUICKSTART.hu.md)

`corbul`, temiz oda (clean-room) motorunun ([ENGINE.md](ENGINE.tr.md)) komut satırıdır. Bu sayfadaki her komut ve bayrak `crates/engine-cli` içinde vardır ve `corbul help` ile yazdırılır; kodda bu sayfanın anmadığı bir bayrak, alt komut veya ortam değişkeni varsa bir betik (`tools/check_engine_docs.py`) başarısız olur. Son söz yine `corbul help`'indir.

**Dürüst uyarı:** `corbul` yalnızca küçük sentetik modellerde ve belirteçleyici (tokenizer) referans dosyalarında denendi. Yazarlar tarafından gerçek bir indirilmiş model çalıştırılmadı. Pürüzler bekleyin ve lütfen bildirin. `corbul capabilities`, nelerin çalıştığını ve nelerin çalışmadığını yazdırır.

## Derleme

```bash
cargo build --release -p colibri-rs-cli     # produces target/release/corbul
```

Bir model, `config.json` + `*.safetensors` + `tokenizer.json` içeren bir klasördür veya tek bir `.gguf` dosyasıdır.

## Bak, indir, çalıştır

```bash
corbul inspect  ./my-model                  # or file.gguf or owner/repo[@rev]: architecture, size, support
corbul download owner/repo --quant Q4_K_M --dest ./models     # --format gguf|safetensors
corbul generate ./my-model --prompt "Hello" --max-tokens 64
corbul generate ./my-model --prompt-file question.txt --raw   # --raw: no chat template
corbul chat     ./my-model --system "You are concise."
corbul run      ./my-model --prompt "Hello"                   # `run` is `generate`
corbul serve    ./my-model --port 8080                        # bound to 127.0.0.1 by default
```

Kapılı (gated) depolar için `HF_TOKEN` (veya `HUGGING_FACE_HUB_TOKEN`), bir yansı (mirror) için `HF_ENDPOINT` ayarlayın. İndirmeler `curl` gerektirir (anonim `wget` bir yedektir).

`generate`, `chat` ve `serve` için ortak seçenekler: `--max-tokens N`, `--temperature T`, `--top-p P`, `--top-k K`, `--seed S`, `--kv f32|f16|q8`, `--no-mmap`, `--model-name NAME`, `--threads N` (`COLIBRI_THREADS` de), `--ctx N`, `--quiet`, `--ram-budget SIZE`, `--lora PATH[:S]` (tekrarlanabilir; PEFT klasörü veya ölçekli GGUF adaptörü).

`generate` ve `chat` için ek örnekleyici seçenekleri:

```bash
corbul generate M --prompt "…" --min-p 0.05 --typical-p 0.9 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --mirostat 2 --mirostat-tau 5 --mirostat-eta 0.1 \
  --dry-multiplier 0.8 --xtc-probability 0.1
corbul generate M --prompt "…" --sampler-json '{"top_k": 20}'   # any sampler field, applied before the flags above
```

Durum uzayı (state-space) ve melez (hybrid) modeller (Mamba, RWKV, Jamba, Bamba) `generate` ve `chat` ile düz metin devamı olarak çalışır: sohbet şablonu yok, yapılandırılmış çıktı yok, `serve` yok.

## Bu makinede çalışır mı?

```bash
corbul doctor                # CPU instruction sets, chosen kernel, RAM, disk, sensors, GPU probe
corbul plan ./my-model --context 8192          # verdict (fits / tight / streams / too slow / won't run), speed, advice
corbul plan ./my-model --ram-budget 8g --calibrate   # pretend you have 8 GB; time this machine for about a second first
corbul capabilities [--json]                   # what this build can and cannot do (alias: corbul features)
```

Hızlar kestirimdir, modelinizin ölçümü değildir. `ENGINE_SIMD` bir çekirdeği (kernel) zorlar, `ENGINE_REPRODUCIBLE=1` tekrarlanabilir kipi açar, `ENGINE_BACKEND=cpu|gpu|auto` kitaplık ve `corbul` tarafından okunur (`ENGINE_BACKEND=cpu`, `corbul`'u grafik kartından uzak tutar).

## RAM'den büyük

```bash
corbul generate ./big-moe --ram-budget 16g --prompt "…"     # MoE: routed experts stream from disk
corbul generate ./big-dense --stream-layers --ram-budget 16g --stream-window 4 --disk-mbps 800 --prompt "…"   # dense: layers stream; speed is bounded by the disk; --disk-mbps (default 500) only feeds the speed estimate it prints
```

## Birkaç makine (LAN mesh)

```bash
# on every helper machine (the key needs 8+ characters; or set CORBUL_MESH_KEY)
corbul worker ./my-model --key MESHKEY12345 --bind 0.0.0.0:7471
corbul worker ./my-model --key-file mesh.key --discovery            # also answer UDP discovery probes (opt-in); --discovery-port N; --no-discovery forces it off
# on the main machine
corbul generate ./my-model --workers 192.168.1.20:7471,192.168.1.21:7471 --key MESHKEY12345 --prompt "…"
corbul generate ./my-model --discover --key MESHKEY12345 --prompt "…"      # broadcast a probe, use workers that hold the same model
corbul generate ./my-model --workers h:7471 --key MESHKEY12345 --wire-f16 --local-speed 2.5 --prompt "…"
```

`--wire-f16` gizli durum trafiğini yarıya indirir (ve bit eşitliğinden vazgeçer); `--local-speed` bölücüye bu makinenin çalışanlara (worker) göre ne kadar hızlı olduğunu söyler; `--discover-target HOST:PORT` ve `--discover-wait-ms N` yoklama adresini (varsayılan `255.255.255.255:47813`) ve bekleme süresini (varsayılan 2000 ms) değiştirir. Trafik doğrulanır ama **şifrelenmez**: güvenilir bir ağ veya bir VPN kullanın. Yalnızca loopback üzerinde denendi.

## Yapılandırılmış çıktı, atıflar, adaptörler

```bash
corbul generate M --json --prompt "…"                       # valid JSON
corbul generate M --json-schema schema.json --prompt "…"    # a file or inline JSON
corbul generate M --regex '[A-Z]{3}-[0-9]{4}' --prompt "…"  # regular expression
corbul generate M --grammar rules.gbnf --prompt "…"         # GBNF grammar; use only one of the four
corbul generate M --sources notes.txt --sources paper.txt --prompt "Answer with quotes" --citations report.json   # quote-locked
corbul generate M --sources notes.txt --no-lock --prompt "…"   # only check the quotes afterwards
corbul generate M --lora ./adapter:0.8
```

Sunucu isteklerde `response_format`, `grammar` ve `sources` kabul eder ve `POST /v1/quotes/verify` sunar.

## Uzun sohbetler, oturumlar, tekrarlanabilirlik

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

Makbuzlar (receipt) düz üretim döngüsüyle çalışır, MoE veya durum uzayı modelleriyle çalışmaz. İsteğe bağlı: `--receipt-key K` (işlem listesinde görünür; `--receipt-key-file` tercih edin), `--receipt-topk N`, `--keep-steps`, `--leaves`.

## Daha hızlı kod çözme

```bash
corbul generate M --draft ./small-model --draft-len 4 --prompt "…"      # a draft model proposes, M verifies
corbul generate M --lookahead --ngram-min 1 --ngram-max 4 --prompt "…"   # prompt-lookup, no extra model
corbul generate M --self-spec --skip-layers auto --prompt "…"            # M drafts with a subset of its layers; or --skip-layers 4,6,8-11
```

Aynı açgözlü (greedy) yanıt ve aynı örnekleme dağılımı; metin sonunda görünür. Yalnızca `--temperature`, `--top-k`, `--top-p` geçerlidir; yapılandırılmış çıktı, makbuzlar, oturumlar veya mesh ile birlikte olmaz.

## Arama, niceleme, birleştirme, yönlendirme, bilgi getirme, filigran, dil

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

Her bayrak birleşimi çalışmaz; çalışmadığında her komut tek satırlık bir kullanım hatası yazdırır. Buradakilerin hiçbiri gerçek bir kontrol noktasında (checkpoint) çalıştırılmadı.

## Sunma

```bash
corbul serve --models-dir ./models --host 127.0.0.1 --port 8080 --token-file token.txt --default-model qwen
corbul serve --models-dir ./models --alias fast=qwen-0.5b --max-loaded 2 --sleep-idle-seconds 600
corbul serve --models-dir ./models --keys-file keys.json --allow-admin --max-kv 8g --max-heavy 4
corbul serve --models-dir ./models --cors "https://app.example" --log-prompts --drain-seconds 10 --config-dir ./cfg
corbul serve --encoder ./bge-small --port 8081                                  # embeddings (and /v1/rerank for a cross-encoder) without a decoder
```

Web arayüzü için `http://127.0.0.1:8080/` adresini açın (`/ui` de). Sayfa herkese açıktır; yaptığı her çağrı belirteç ister. `--token T`, `CORBUL_TOKEN` ile aynıdır (işlem listesinde görünür, bu yüzden `--token-file` tercih edin). `--keys-file`, anahtar başına model listeleri ve hız sınırları olan API anahtarlarını tutar. `--allow-admin`, anahtar sahiplerinin `/api/create`, `/api/delete`, `/models/load` ve `/models/unload` yollarını kullanmasına izin verir; varsayılan olarak yalnızca ana belirteç (master token) kullanabilir. `--max-kv`, KV önbelleği bu boyutu aşacak istekleri reddeder (varsayılan 8g); `--max-heavy`, eşzamanlı belirteçleme, şablon ve doğrulama isteklerini sınırlar (varsayılan 4). `--no-log` istek günlüğünü susturur. `GET /v1/capabilities` nelerin çalıştığını listeler. Gömme (embedding) yolları çalışır (`/v1/embeddings`, `/api/embed`); yeniden sıralama `--encoder` gerektirir.

## `corbul`'da (henüz) bulunmayanlar

- GGUF biçiminde RWKV, Zamba/Zamba2. DeepSeek tarzı dikkat, tüm i-niceleme türleri ve RoBERTa/XLM-R gerçekleştirilmiştir ama gerçek bir dosyada çalıştırılmadı.
- GPU için tam kapsama. Görüntüler (`--mmproj`) ve ses (`--whisper`) `corbul serve` içinde çalışır; Gemma 4, durum uzayı ve hibrit modeller için olan sunucuda çalışmaz; ikisi de gerçek bir dosyada çalıştırılmadı.
- Sıradan nicelenmiş ön doldurmanın (prefill) bit eşitliği (bkz. ENGINE.md, “Kesinlik”).
