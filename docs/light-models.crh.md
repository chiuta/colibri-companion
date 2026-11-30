# Yeñil yerli modeller (2026-11-17 tarihında tekşerilgen)

"Yeñil" yalıñız yüklenüvniñ 4/8/16/32 GB RAM içinde rahat sığmasını añlata. Bu sıfat
keyfiyet aqqında eç bir şey demey; bu yerdeki eç bir sıralama benchmark degil. Asıl çeşme:
`crates/core/src/light_models.rs`. Barlıq yazılar `server_url` içinde berilgen er hangi
OpenAI-uyumlı server (Ollama, llama.cpp, LM Studio) vasıtasınen çalışa; olarnıñ
eç biri colibri kataloğında yoq.

RAM basamaqları: asğarı = büyüklik + 2 GB, rahat = 1.5 x büyüklik + 2 GB, 4/8/16/32'ge
yuqarıya doğru yuvarlaqlanğan.

| id | büyüklik GB (asğarı-yuqarı yazılğan) | context | lisenziya | asğarı / rahat RAM |
|---|---|---|---|---|
| lfm3-1.7b | ~1.0 (4-bit) | 256K | LFM Open License v1.0 (**standart degil**) | 4 / 4 |
| qwen3.5-0.8b | 1.2-1.3 | 256K | apache-2.0 | 4 / 4 |
| lfm2.5-2.6b | 1.67 (Q4_K_M) | 131,072 | lfm1.0 (**standart degil**) | 4 / 8 |
| qwen3.5-4b | 3.3-4.0 | 256K | apache-2.0 | 8 / 8 |
| qwen3.5-9b | 6.6-7.6 | 256K | apache-2.0 | 16 / 16 |
| olmoe-1b-7b (colibri, legacy 2024) | 7 (int8 converted) | n/s | Apache-2.0 | 8 (README) / 16 |
| gemma4-e2b | 4.6-7.5 | 128K | Apache 2.0 | 16 / 16 |
| gemma4-12b | 7.7-8.0 | 256K | Apache 2.0 | 16 / 16 |
| gemma4-e4b | 6.6-9.5 | 128K | Apache 2.0 | 16 / 16 |
| gpt-oss-20b | 14 (MXFP4) | n/s | Apache 2.0 | 16 / 32 |
| gemma4-26b-a4b | 16-19 | 256K | Apache 2.0 | 32 / 32 |

Ollama saifeleri er tag içün büyüklik aralığını yaza ve kelişken quantizatsiyanı aslâ añdırmay,
şuña köre basamaqlar yuqarı uçnı qullana. Yalıñız LFM2.5 (Q4_K_M), gpt-oss (MXFP4) ve OLMoE (README)
bir adlandırılğan formatqa bağlı büyüklikke sahip. Gemma 4 E2B'niñ 7.5 GB'ı ayrı
`e2b-mlx` tag'ına teñ; saife qaysı variant qaysısı olğanını aytmay.
Nemotron 3.5 Bolt E4B yalıñız GPU-vLLM içün ve `for_ram` tarafından aslâ teklif etilmey.

## Tekşerilmegen (cedvelde yoq)
- Qwen3.5 2B: Ollama büyükligi oqulğan, HF lisenziyası oqulmağan (0.8B, 4B, 9B Apache-2.0).
- Granite 4.2 3B/8B/30B: IBM hüjjetleri Apache 2.0, 128K, alet çağırışı deyler; 25 Aug 2026 tarihı yalıñız ikinci derece saifelerden; GB büyüklik yoq.
- MiMo-V2.6-Distill-Qwen-9B: asıl HF kartı oqulmağan; yalıñız ayna.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, amma GGUF büyüklik yoq ve yıl yoq; "Mellum2.1" añdıran saife yoq.
- Nemotron 3.5 Bolt E4B: yalıñız GPU-vLLM, çıqarılğan.
- Qwen3.8: Qwen 27B'den kiçik model neşir etmey; empero-ai Qwen3.8-4B üçünci taraf distillyatıdır.
- Flint 40B-A2.5B ve LFM3-VL-2B (colibri README 252-253 satırları), PLaMo 3 Translate,
  Phi-4-mini, Granite 4.1, Bonsai 2; Gemma 4 QAT tag'ları Ollama saifesinde körünmey.
- 2026 Sentyabr-Noyabr çıqarılışlarını izlegen qıdıruv yalıñız üçünci taraf sıralama saifelerini qaytarğan, birev de birinci çeşme olaraq oqulmağan.
- Yeñil degil: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Çeşmeler
Ollama: gemma4, qwen3.5, gpt-oss:20b kütüphane saifeleri. Google Gemma 4 model kartı
(ai.google.dev) ve huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B.
huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Eç bir saifede tapılmağan: Gemma 4
çıqarılış ayı, gpt-oss context uzunlığı, llama.cpp komandaları (eç biri yaratılmay).

## Agentler (alet çağırışı, agent kodlaması, uzun context)

Companion modelden ne talap etkenini (`chat.rs`, `mcp.rs` içinde oqulğan): MCP aletleri
adiy metin olaraq teklif etile, model yazıp bilgen çitlengen `tool` bloğı ve onı
`mcp::parse_tool_request` ayrıştıra, şuña köre **eç bir model OpenAI `tools` qutasını talap etmey**.
Model o formatqa uymalı, `include_usage` ile SSE üzerinden aqmalı, `reasoning_content`
yaki `<think>` metni çıqara bile (`chat.rs` onı ayıra) ve 5 turğa qadar alet çıqtısı
içün contextke muhtac. `image_url` qısımları yalıñız körüv qullanuvında ehemiyetli.
"tools" nışanı şuña köre yardımcı bir işaret, talap degil.

`for_agents(ram_gb)` yalıñız birinci derece saifede alet çağırışı hüjjetlengen modellerni
qaytara, `for_ram` ile aynı sığuv qaidesinen. Hüjjetlengen çeşmeler:

| model | alet çağırışı (çeşme) | agent kodlaması | strukturlı çıqtı |
|---|---|---|---|
| gpt-oss-20b | Ollama `tools` nışanı; "designed for agentic tasks" | tekşerilmegen | tekşerilmegen |
| gemma4 e2b / e4b / 12b / 26b-a4b | Ollama `tools` nışanı, "native function-calling support" | tekşerilmegen | tekşerilmegen |
| qwen3.5 0.8b / 4b | Ollama `tools` nışanı (aile) | tekşerilmegen | tekşerilmegen |
| lfm3-1.7b | HF kartı: "designed for local agents, tool calling" (XML çağırışları) | tekşerilmegen | HF kartı: "structured outputs" (sınav olaraq tekşerilmegen) |
| qwen3.5 9b | Ollama `tools` nışanı | tekşerilmegen | tekşerilmegen |
| lfm2.5-2.6b, olmoe-1b-7b | tekşerilmegen | tekşerilmegen | tekşerilmegen |

Agent cedvelinde yoq (birinci derece saifede büyüklik yaki lisenziya yoq, yaki yerli degil):
- Devstral Small 2 24B: Mistral hüjjetleri Apache 2.0, 256k, function-calling,
  structured outputs, 2025-12-09 deyler, amma API statusı Deprecated (2026-03-31'de
  çekilgen) ve yerli büyüklik yazılmağan.
- Qwen3-Coder-30B-A3B: Qwen kartı alet çağırışını ve agent kodlamasını, 262,144
  contextni ayta, amma lisenziya yaki büyüklik yazmay; colibri README 209 satırında sanalğan.
- Granite 4.2: IBM hüjjetleri alet çağırışını ve 128K contextni hüjjetley, büyüklik yoq.
- MiMo distill, Mellum2 (agent kodlaması yalıñız oqulmağan saifelerde da'va etilgen),
  Nemotron 3.5 Bolt (yalıñız vLLM).

Çeklemeler: kiçik modeller aletlerni ışanılmaz çağıra, ve nışan yalıñız chat şablonı aletlerni
destekley deydi, modelniñ yahşı saylağanını degil. Bu yerde eç bir şey Companion'nıñ
aqışlarına qarşı çalıştırılmağan.

## 2026-11-17 tekrar tekşerüvi (tam katalog)
Bugün tekrar oqulğan: Ollama gemma4 (barlıq büyüklikler/contextler uyğun), qwen3.5 (büyüklikler, nışanlar; saife lisenziya añdırmay), gpt-oss:20b (14 GB, tools, Apache 2.0, context yoq); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; IBM Granite 4.2 hüjjetleri.
Tüzetilgen: LFM2.5 context (131,072, evelce "not stated"); LFM3 alet çağırışı endi hüjjetlengen; Qwen3.5 9B qoşulğan.
Tekrar oqulmağan: OLMoE (README sanları), Gemma 4 E2B/E4B/26B lisenziyası (aile kartı evel oqulğan; 12B kartı bugün oqulğan), LFM3 GGUF büyüklik, LFM2.5 Q4_K_M büyüklik (HF saifesi yalıñız bağlay), çıqarılış ayları (birinci derece saifede yoq; LFM3'niñ 27 Oct tarihı bir toplamadan kele).
Ollama gemma4, qwen3.5 ve gpt-oss saifeleri lisenziya yazmay; lisenziyalar HF/Google kartlarından kele.
