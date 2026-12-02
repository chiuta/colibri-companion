# Diğer yerel YZ uygulamalarıyla karşılaştırma (2 Aralık 2026)

Colibri Companion ve motoru corbul, dil modellerini kendi bilgisayarında çalıştırmak için en sık kullanılan programların yanında nerede duruyor. 2 Aralık 2026'da her projenin kendi sayfaları ve sürüm notlarından kontrol edildi; sürümler hızla değişir, bir satıra güvenmeden önce yeniden kontrol edin.

## Tablo

| İşlev | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Açık kaynak lisansı | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Kendi çıkarım motoru (llama.cpp değil) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Sıradan kullanıcılar için masaüstü uygulaması | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Günlük kullanımda ekran kartı hızlandırması | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| OpenAI tarzı sunucu | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Anthropic tarzı sunucu | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Kendi belgelerinizle sohbet | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Yazarken kelimesi kelimesine doğrulanan alıntılar | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP araçları | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Birkaç bilgisayar bir modeli paylaşır | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Görüntü girişi | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Konuşmadan metne | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Görüntü üretimi | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Spekülatif kod çözme | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Uzun sorunun durumu diskte | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Makbuzlarla tekrarlanabilir kip | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Çok dilli uygulama | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Görülen son sürüm | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ belgelenmiş · ~ kısmen veya yalnızca başka bir program aracılığıyla · ✗ kontrol edilen belgelerde bulunamadı (yokluğunu kanıtlamaz) · ? bu güncellemede doğrulanmadı · — uygulanamaz (başka bir motor kullanır).

## Tablo nasıl okunur

Colibri Companion genç (alfa). Ollama, LM Studio, llama.cpp ve Jan'ın çok daha fazla kullanıcısı var, çok daha fazla modelde çalışıyorlar ve olgun ekran kartı desteği, mobil uygulamalar, MCP araçları ve daha büyük ekosistemlere sahipler; bizim ekran kartı yolumuz deneysel ve gerçek modellerdeki hızı ölçülmedi (bkz. BENCHMARKS.md). Bu projenin farklı yaptığı şey doğrulama ve sınırlar: kelimesi kelimesine doğrulanan alıntılar, makbuzlarla tekrarlanabilir çalıştırmalar, yüklemeden önce modelin sığıp sığmadığını söyleyen bir planlayıcı, bir bilgisayarın belleğinden büyük modeller, Rumence araçları ve 27 dilde arayüz. Bugün en geniş model desteği için llama.cpp tabanlı bir araç kullanın.

## Kaynaklar

- https://lmstudio.ai/changelog
- https://github.com/ollama/ollama/releases
- https://en.wikipedia.org/wiki/Ollama
- https://github.com/janhq/jan
- https://jan.ai/platforms
- https://realpython.com/ref/ai-coding-tools/gpt4all/
- https://docs.gpt4all.io
- https://github.com/ggml-org/llama.cpp
- https://github.com/LostRuins/koboldcpp
- https://docs.anythingllm.com/changelog/v1.20.0
- https://openwebui.com/blog
- https://localai.io/basics/news/
- https://msty.ai/resources/changelog/studio/
- https://msty.ai/studio/pricing
