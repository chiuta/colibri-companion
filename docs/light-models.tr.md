# Hafif yerel modeller (denetlendi 2026-11-17)

"Hafif" yalnızca indirmenin 4/8/16/32 GB RAM'e rahatça sığdığı anlamına gelir.
Kalite hakkında hiçbir şey söylemez; buradaki hiçbir sıralama bir kıyaslama değildir. Doğruluk kaynağı:
`crates/core/src/light_models.rs`. Tüm girdiler, `server_url` içinde ayarlanmış
OpenAI uyumlu herhangi bir sunucu (Ollama, llama.cpp, LM Studio) üzerinden çalışır; hiçbiri colibri
kataloğunda yer almaz.

RAM kademeleri: en az = boyut + 2 GB, rahat = 1,5 x boyut + 2 GB, 4/8/16/32'ye yukarı yuvarlanır.

| id | boyut GB (düşük-yüksek yazılan) | bağlam | lisans | en az / rahat RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**standart dışı**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**standart dışı**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, eski 2024) | 7 (int8 dönüştürülmüş) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Ollama sayfaları her etiket için bir boyut aralığı yazar ve varsayılan nicemlemeyi asla belirtmez;
bu yüzden kademeler üst uç değeri kullanır. Yalnızca LFM2.5 (Q4_K_M), gpt-oss (MXFP4) ve OLMoE (README)
için boyut tek bir adlandırılmış biçime bağlıdır. Gemma 4 E2B'nin 7.5 GB değeri ayrı
`e2b-mlx` etiketine eşittir; sayfa hangi varyantın hangisi olduğunu söylemez.
Nemotron 3.5 Bolt E4B yalnızca GPU-vLLM içindir ve `for_ram` tarafından hiçbir zaman sunulmaz.

## Doğrulanmadı (listede yok)
- Qwen3.5 2B: Ollama boyutu okundu, HF lisansı okunamadı (0.8B, 4B, 9B Apache-2.0'dır).
- Granite 4.2 3B/8B/30B: IBM belgeleri Apache 2.0, 128K, araç çağırma diyor; 25 Ağustos 2026 tarihi yalnızca ikincil sayfalardan; GB boyutu yok.
- MiMo-V2.6-Distill-Qwen-9B: özgün HF kartı okunamadı; yalnızca yansı.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 bağlam, ancak GGUF boyutu ya da yıl yok; hiçbir sayfa "Mellum2.1"den söz etmiyor.
- Nemotron 3.5 Bolt E4B: yalnızca GPU-vLLM, hariç tutuldu.
- Qwen3.8: Qwen 27B'nin altında model yayımlamıyor; empero-ai Qwen3.8-4B üçüncü taraf bir damıtmadır.
- Flint 40B-A2.5B ve LFM3-VL-2B (colibri README satır 252-253), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; Gemma 4 QAT etiketleri Ollama sayfasında görünmüyor.
- Eylül-Kasım 2026 sürümleri için yapılan aramada yalnızca üçüncü taraf sıralama sayfaları çıktı, hiçbiri birincil kaynak olarak okunmadı.
- Hafif değil: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Kaynaklar
Ollama: gemma4, qwen3.5, gpt-oss:20b kitaplık sayfaları. Google Gemma 4 model kartı
(ai.google.dev) ve huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Hiçbir sayfada bulunmadı: Gemma 4
yayım ayı, gpt-oss bağlam uzunluğu, llama.cpp komutları (hiçbiri üretilmiyor).

## Ajanlar (araç çağırma, ajan tabanlı kodlama, uzun bağlam)

Companion'ın bir modelden beklediği (`chat.rs`, `mcp.rs` içinde okundu): MCP araçları
düz metin olarak sunulur; modelin yazabileceği ve `mcp::parse_tool_request`'in
ayrıştırdığı çitli bir `tool` bloğu biçiminde, dolayısıyla **hiçbir model OpenAI `tools` alanına ihtiyaç duymaz**.
Model bu biçimi izlemeli, `include_usage` ile SSE üzerinden akış yapmalı, `reasoning_content` ya da `<think>` metni
üretebilir (`chat.rs` tarafından ayrılır) ve en fazla 5 tur araç çıktısı için bağlama ihtiyaç duyar. `image_url` parçaları yalnızca görü kullanımında önemlidir. Bu nedenle bir
"tools" rozeti yararlı bir işarettir, bir gereklilik değil.

`for_agents(ram_gb)`, yalnızca araç çağırması birincil bir sayfada belgelenmiş modelleri döndürür;
`for_ram` ile aynı sığma kuralını kullanır. Belgelenmiş kaynaklar:

| model | araç çağırma (kaynak) | ajan tabanlı kodlama | yapılandırılmış çıktı |
|---|---|---|---|
| gpt-oss-20b | Ollama `tools` rozeti; "designed for agentic tasks" | doğrulanmadı | doğrulanmadı |
| gemma4 e2b / e4b / 12b / 26b-a4b | Ollama `tools` rozeti, "native function-calling support" | doğrulanmadı | doğrulanmadı |
| qwen3.5 0.8b / 4b | Ollama `tools` rozeti (aile) | doğrulanmadı | doğrulanmadı |
| lfm3-1.7b | HF kartı: "designed for local agents, tool calling" (XML çağrıları) | doğrulanmadı | HF kartı: "structured outputs" (bir test olarak doğrulanmadı) |
| qwen3.5 9b | Ollama `tools` rozeti | doğrulanmadı | doğrulanmadı |
| lfm2.5-2.6b, olmoe-1b-7b | doğrulanmadı | doğrulanmadı | doğrulanmadı |

Ajan listesinde yok (birincil sayfada boyut ya da lisans yok, ya da yerel değil):
- Devstral Small 2 24B: Mistral belgeleri Apache 2.0, 256k, işlev çağırma,
  yapılandırılmış çıktı, 2025-12-09 diyor, ancak API durumu Deprecated (2026-03-31'de
  kullanımdan kaldırıldı) ve yerel boyut yazılmamış.
- Qwen3-Coder-30B-A3B: Qwen kartı araç çağırma ve ajan tabanlı kodlama, 262,144
  bağlam diyor, ancak lisans ya da boyut yazmıyor; colibri README satır 209 onu listeliyor.
- Granite 4.2: IBM belgeleri araç çağırmayı ve 128K bağlamı belgeliyor, boyut yok.
- MiMo damıtması, Mellum2 (ajan tabanlı kodlama yalnızca okunmayan sayfalarda iddia ediliyor),
  Nemotron 3.5 Bolt (yalnızca vLLM).

Sınırlar: küçük modeller araçları güvenilmez biçimde çağırır ve bir rozet, sohbet şablonunun
araçları desteklediğini söyler, modelin iyi seçim yaptığını değil. Burada hiçbir şey
Companion'ın akışlarına karşı çalıştırılmadı.

## Yeniden denetim 2026-11-17 (tam katalog)
Bugün yeniden okundu: Ollama gemma4 (tüm boyutlar/bağlamlar uyuşuyor), qwen3.5 (boyutlar, rozetler; sayfa lisans belirtmiyor), gpt-oss:20b (14 GB, tools, Apache 2.0, bağlam yok); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; IBM Granite 4.2 belgeleri.
Düzeltildi: LFM2.5 bağlamı (131,072, önceden "belirtilmemiş"); LFM3 araç çağırma artık belgelenmiş; Qwen3.5 9B eklendi.
Yeniden okunmadı: OLMoE (README değerleri), Gemma 4 E2B/E4B/26B lisansı (aile kartı daha önce okundu; 12B kartı bugün okundu), LFM3 GGUF boyutu, LFM2.5 Q4_K_M boyutu (HF sayfası yalnızca bağlantı veriyor), yayım ayları (hiçbir birincil sayfa yazmıyor; LFM3'ün 27 Ekim tarihi bir derlemeden geliyor).
Ollama gemma4, qwen3.5 ve gpt-oss sayfaları lisans yazmaz; lisanslar HF/Google kartlarından gelir.
