# Diger mahalliy YZ ilovaları ile qarşılaştırma (2026 senesi dekabrniñ 2-si)

Colibri Companion ve onıñ corbul motoru, öz kompyuterinde til modellerini çalıştırmaq içün eñ çoq qullanılğan programlarnıñ yanında qayerde tura. 2026 senesi dekabrniñ 2-sinde er proyektniñ öz sayfaları ve çıqaruv notalarına köre teşkerildi; versiyalar tez deñişe, bir satırğa ışanuvden evel yañıdan teşkeriñiz.

## Cedvel

| Fonktsiya | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Açıq kodlı lisenziya | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ? | ✓ | ~ AGPL-3.0 |
| Öz çıqarım motoru (llama.cpp degil) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ~ | ✓ | ✗ | ✗ | — |
| Adiy qullanıcılar içün masaüstü ilova | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ |
| Video kartasınen tezlenüv kündelik qullanuvda | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — |
| OpenAI üslübında server | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? |
| Anthropic üslübında server | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ? | ✓ | ? | ✓ | ? |
| Öz vesiqalarıñıznen sohbet | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ |
| Yazğanda söz-söz teşkerilgen alıntılar | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP aletleri | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ✓ | ✓ |
| Bir qaç kompyuter bir modelni paylaşa | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — |
| Resim kirişi | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? |
| Sesten metinge | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Resim yaratuv | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ |
| Spekulyativ dekodlama | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Uzun suâlniñ halı diskte | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Tekrarlanır tarz makbuzlarnen | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Çoq tilli ilova | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? |
| Vasıta (funktsiya) çağırması | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Yapılğan çıqış (JSON şema, grammatikalar) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| Embeddings (metin vektorları) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? |
| İnternette qıdırma | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ |
| Kod çalıştırmaq yaki agentler | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ |
| Rollü bir qaç qullanıcı | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ |
| Metinden sesge | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ✓ | ✓ |
| NPU desteği | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Komanda satırı / interfeyssiz rejim | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Tam offline, telemetriyasız | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Bulut modellerini de qullanabilir | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ |
| Taşınıp olğan, kurulumsız | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? |
| Docker / server kurulumı | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? |
| Modelniñ «oylavını» köstere | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Programmada ince ayar (LoRA) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Ögbirikli model katalogı ve yükleme | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Soñki körgen versiya | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 |

✓ vesiqalanğan · ~ qısmen yaki sadece başqa programma vastasınen · ✗ teşkerilgen vesiqalarda tapılmadı (yoqlığını isbat etmey) · ? bu yañılanuvda teşkerilmedi · — tatbiq etilmey (başqa motor qullana).

## Cedveldi nasıl oqumalı

Colibri Companion yaş (alfa). Ollama, LM Studio, llama.cpp ve Jan'nıñ qullanıcıları añcaq çoq, añcaq çoq modelde çalışalar ve video kartası, mobil ilovalar, MCP aletleri ve büyük ekosistemler içün olğun destekleri bar; bizim video kartası yolumız tecribeviy ve cerçek modellerde tezligi ölçülmegen (bax BENCHMARKS.md). Bu proyekt teşkerüv ve sınırlarda başqadır: söz-söz teşkerilgen alıntılar, makbuzlarnen tekrarlanır çalıştırmalar, yüklemezden evel modelniñ sığıp sığmağanını aytqan planlayıcı, bir kompyuternen hafızasından büyük modeller, romen tili aletleri ve 27 tilde interfeys. Bugün eñ keniş model destegi içün llama.cpp esaslı alet qullanıñız.

## Menbalar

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
- https://docs.ollama.com/api/anthropic-compatibility.md
- https://docs.ollama.com/web-search
- https://lmstudio.ai/docs/app
- https://github.com/oobabooga/textgen
- https://www.librechat.ai/changelog/v0.8.9
- https://enterprisedna.co/directories/open-source/librechat
- https://docs.rs/crate/mistralrs-cli/latest/source/README.md
- https://phoronix.com/news/Llamafile-0.10.4
- https://phoronix.com/news/Lemonade-2026.45.3
- https://phoronix.com/news/amd-lemonade-10.7-released
- https://github.com/cherryhq/cherry-studio
- https://codersera.com/blog/install-and-run-cherry-studio-on-linux-ubuntu-a-complete-guide/
- https://github.com/mintplex-labs/anything-llm
- https://docs.anythingllm.com/installation-desktop/overview
