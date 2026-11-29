# Yengil yerli modeller (2026-11-17 künü teşkerildi)

"Yengil" yalñız endirüvniñ 4/8/16/32 GB RAM’qa raatça sığğanını ayta. Sıfat aqqında hiç bir şey aytmay; bu yerdeki hiç bir sıra benchmark degil. Aqiqat menbası: `crates/core/src/light_models.rs`. Er yazuv `server_url`’de sazlanğan er OpenAI-uyumlı server (Ollama, llama.cpp, LM Studio) arqalı çalışa; hiç biri colibri katalogında yoq.

RAM basamaqları: minimum = ölçü + 2 GB, raat = 1.5 x ölçü + 2 GB, 4/8/16/32’ge yuqarı yuvarlaqlanğan.

| id | ölçü GB (eñ az-eñ çoq basılğan) | kontekst | lisenziya | min / raat RAM |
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

Ollama sahifeleri er tag içün ölçü aralığını basa ve kendi ayarındaki kvantizatsiyanıñ adını asla ayta, şuña köre basamaqlar yuqarı uçnı qullana. Yalñız LFM2.5 (Q4_K_M), gpt-oss (MXFP4) ve OLMoE (README) bir adlı formatqa bağlı ölçüge malik. Gemma 4 E2B’niñ 7.5 GB’ı ayrı `e2b-mlx` tag’ına eş; sahife qaysı variant qaysısı olğanını aytmay.
Nemotron 3.5 Bolt E4B yalñız GPU-vLLM ve `for_ram` onı asla teklif etmey.

## Teşkerilmedi (listede yoq)
- Qwen3.5 2B: Ollama ölçüsi oqulğan, HF lisenziyası oqulamadı (0.8B, 4B, 9B Apache-2.0).
- Granite 4.2 3B/8B/30B: IBM hüjjetleri Apache 2.0, 128K, vasta çağırıvı deyler; 25 Avgust 2026 tarihı yalñız ikinci derece sahifelerden; GB ölçüsi yoq.
- MiMo-V2.6-Distill-Qwen-9B: asıl HF kartası oqulamadı; yalñız ayna.
- Mellum2 12B-A2.5B: Apache 2.0, 131,072 ctx, amma GGUF ölçüsi yaki yılı yoq; hiç bir sahife "Mellum2.1”ni zikr etmey.
- Nemotron 3.5 Bolt E4B: yalñız GPU-vLLM, çıqarıldı.
- Qwen3.8: Qwen 27B’dan kiçik model neşir etmey; empero-ai Qwen3.8-4B üçünci taraf distill’i.
- Flint 40B-A2.5B ve LFM3-VL-2B (colibri README 252-253 satırları), PLaMo 3 Translate, Phi-4-mini, Granite 4.1, Bonsai 2; Gemma 4 QAT tag’ları Ollama sahifesinde körünmey.
- Sentyabr–Noyabr 2026 çıqarılışları içün izlev yalñız üçünci taraf sıralama sahifelerini qaytardı, hiç biri birinci derece olaraq oqulmadı.
- Yengil degil: Ripple-65B, Kimi K3.1 Pro, ERNIE-5.5-Flash-Base, Qwen3.5 122B, PLaMo 3 31B.

## Menbalar
Ollama: gemma4, qwen3.5, gpt-oss:20b kitaphane sahifeleri. Google Gemma 4 model kartası (ai.google.dev) ve huggingface.co/google/gemma-4-12B. huggingface.co/Qwen/Qwen3.5-0.8B. huggingface.co/LiquidAI/LFM3-1.7B (+ -GGUF). Hiç bir sahifede tapılmadı: Gemma 4 çıqarılış ayı, gpt-oss kontekst uzunlığı, llama.cpp komandaları (hiç biri çıqarılmay).

## Agentler (vasta çağırıvı, agentlik kodlav, uzun kontekst)

Companion modelden ne kerek (`chat.rs`, `mcp.rs`’de oqulğan): MCP vastaları adiy metin olaraq teklif etile, modelniñ yaza bilgen çerçevelengen `tool` bloqı ve `mcp::parse_tool_request` onı tahlil ete, şuña köre **hiç bir model OpenAI `tools` alanına muhtac degil**. Model o formatqa uyğmaq, SSE ile `include_usage` ile aqmaq kerek, `reasoning_content` yaki `<think>` metin çıqara bile (`chat.rs` onı böle), ve 5 devrege qadar vasta çıqışı içün kontekstke muhtac. `image_url` parçaları yalñız körüv qullanuvında ehemiyetli. "tools" nişanı şuña köre yardımcı işaret, şart degil.

`for_agents(ram_gb)` yalñız birinci derece sahifede hüjjetlengen vasta çağırıvı bar modellerni qaytara, `for_ram` ile aynı sığuv qaidesi ile. Hüjjetlengen menbalar:

| model | vasta çağırıvı (menba) | agentlik kodlav | strukturalı çıqış |
|---|---|---|---|
| gpt-oss-20b | Ollama `tools` nişanı; "designed for agentic tasks" | teşkerilmedi | teşkerilmedi |
| gemma4 e2b / e4b / 12b / 26b-a4b | Ollama `tools` nişanı, "native function-calling support" | teşkerilmedi | teşkerilmedi |
| qwen3.5 0.8b / 4b | Ollama `tools` nişanı (aile) | teşkerilmedi | teşkerilmedi |
| lfm3-1.7b | HF kartası: "designed for local agents, tool calling" (XML çağırıvlar) | teşkerilmedi | HF kartası: "structured outputs" (sınaq olaraq teşkerilmedi) |
| qwen3.5 9b | Ollama `tools` nişanı | teşkerilmedi | teşkerilmedi |
| lfm2.5-2.6b, olmoe-1b-7b | teşkerilmedi | teşkerilmedi | teşkerilmedi |

Agent listesinde yoq (birinci derece sahifede ölçü yaki lisenziya yoq, yaki yerli degil):
- Devstral Small 2 24B: Mistral hüjjetleri Apache 2.0, 256k, function-calling, structured outputs, 2025-12-09 deyler, amma API vaziyeti Deprecated (2026-03-31’de çekilgen) ve yerli ölçü basılmay.
- Qwen3-Coder-30B-A3B: Qwen kartası vasta çağırıvı ve agentlik kodlav, 262,144 kontekst deyler, amma lisenziya yaki ölçü basmay; colibri README 209-ncı satırı onı listeley.
- Granite 4.2: IBM hüjjetleri vasta çağırıvını ve 128K kontekstni hüjjetley, ölçü yoq.
- MiMo distill, Mellum2 (agentlik kodlav yalñız oqulmağan sahifelerde iddia etile), Nemotron 3.5 Bolt (yalñız vLLM).

Sıñırlar: kiçik modeller vasta çağırıvını ışançsız yapa, ve nişan sohbet şablonınıñ vastalarnı destekleginini ayta, modelniñ yahşı saylağanını degil. Bu yerdeki hiç bir şey Companion’nıñ cereyanlarına qarşı çalıştırılmadı.

## 2026-11-17 qayta teşkerüv (tam katalog)
Bugün yañıdan oqulğan: Ollama gemma4 (er ölçü/kontekst eş), qwen3.5 (ölçüler, nişanlar; sahife lisenziya aytmay), gpt-oss:20b (14 GB, tools, Apache 2.0, kontekst yoq); HF gemma-4-12B, Qwen3.5-0.8B/4B, LFM3-1.7B, LFM2.5-2.6B; IBM Granite 4.2 hüjjetleri.
Tüzetilgen: LFM2.5 konteksti (131,072, evel "not stated" edi); LFM3 vasta çağırıvı endi hüjjetlengen; Qwen3.5 9B qoşuldı.
Yañıdan oqulmağan: OLMoE (README rakamları), Gemma 4 E2B/E4B/26B lisenziyası (aile kartası evel oqulğan; 12B kartası bugün oqulğan), LFM3 GGUF ölçüsi, LFM2.5 Q4_K_M ölçüsi (HF sahifesi yalñız bağlantı bere), çıqarılış ayları (hiç bir birinci derece sahife olarnı basmay; LFM3’niñ 27 Oktyabri bir obzordan).
Ollama gemma4, qwen3.5 ve gpt-oss sahifeleri lisenziya basmay; lisenziyalar HF/Google kartalarından.
