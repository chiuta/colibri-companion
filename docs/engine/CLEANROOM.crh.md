# Clean-room usulı

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Qırımtatarca**

`crates/engine` ve `crates/engine-cli` içindeki motornıñ nasıl yazılğanı ve "clean-room" bu yerde neni añlatqanı ve neni añlatmağanı aqqında qısqa ve açıq bir not. Bu — usulnıñ beyanatı, hukuqiy fikir degil.

## Taqip etilgen qaideler

1. **Menbalar.** Açıq spesifikatsiyalar ve makaleler: GGUF ve safetensors fayl ruyları, Hugging Face `config.json` ve `tokenizer.json` alanları, blok-kvantlaştırma ruylarınıñ neşir etilgen tarifleri, resim ve ses çözgüçleriniñ artında duran format standartları (RFC 1950/1951, PNG spesifikatsiyası, ITU T.81, BMP ve Netpbm tarifleri, RIFF/WAVE) ve er usulnıñ artındaki makaleler (attention variantları, MoE yönelticisi, Mamba, RWKV, speculative decoding, H2O, StreamingLLM, SnapKV, TIES, DARE, green-list watermarking, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Köçürüv yoq, kaynaq kodğa baqıv yoq.** Motor yazılğanda colibri’niñ, llama.cpp’niñ ve diger çıqarım motorlarınıñ kaynaq kodu açılmadı ve köçürilmedi. Bir ruy añlaşılmağanda, iş açıq tarifte toqtadı ve şübe kodqa ve hüjjetlerge yazıldı.
3. **Taqlit yerine oracle’lar.** Er tez kernel evel yazılğan adiy skalyar nusha ile sınala; er kvantlaştırıcı qol ile esaplanğan bloklar ve round trip’ler ile; bölünip çalışqan yollar (mesh, streaming, keşler) bir maşinadaki yol ile, hüjjetler söz bergen yerde bit-bit. Tokenizer içün ayrıca llama.cpp deposında neşir etilgen ve adiy malümat olaraq alınğan **referans malümat fayllarını** (leğat fayllarını ve beklengen token sıralarını) qıyaslaymız: bular kod degil, sınaq kirişleri ve beklengen çıqışlardır; ve netice (46 hal içinde 46, 12 aile) bütün modelniñ davranışı aqqında hiç bir şey ayta bilmey.
4. **Yalñız müsaadeli lisenziyalar.** Kitaphane işleme vaqtında `serde_json` ve `memmap2`ge bağlı. Komanda satırı kitaphane ve `serde_json`dan başqa bir şey qoşmay. GPU crate `wgpu` feature artında (kendi ayarında qapalı) `wgpu` ve `pollster`ni, sınaqlar içün `naga`nı qoşa. Lisenziyalar commit b496ba5’te `cargo-deny` ile teşkerildi; soñraki deñişiklikler daa yañıdan teşkerilmedi, şuña körä "yalñız müsaadeli" iddiası o commit içün teşkerilgen, amma şimdiki ağaç içün beklengen, isbatlanmağan.
5. **Düşmanca kiriş — adiy hâl.** Fayllardan oqulğan ölçüler ve ofsetler er şeyden evel, qaysı sıñır tatbiq olunsa, oña qarşı teşkerile: format imkân bergen yerde faylnıñ real uzunlığı (GGUF çözüv fayl uzunlığını ala), ayrı yerlerde hüjjetlengen tavan (resim `Limits`, endirüv tavanları, grammar ve quote-lock iş büdceleri, tokenizer parça sıñırları, qabz ve qol sıqışuv sıñırları). Fuzz tarzı ve adversarial sınaqlar kesilgen ve bozuq fayllar bere ve çöküv degil, hata alması kerek. Bu riskni azalta; hiç bir kirişniñ panic çıqarmağanınıñ isbatı degil.

## Bunıñ iddia etmegenleri

- Clean-room — usuldır, kefalet degil. Kodnı yazğan model, er bir model kibi, açıq metinlerde, olarnıñ arasında açıq kaynaq kodta da, oquttırılğan, ve yuqarıda ismi keçken proektlerni körgenini inkâr ete bilmeymiz. Olarğa baqmadıq, ve usulnı körünür etmege tırıştıq: oracle’lar, sınaqlar ve er formulanıñ menbası kodta saqlandı.
- Bir qaç formula (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix ve GGUF eklentileri, vision ve audio blokları) neşir etilgen tariflerden ve olarnıñ esinden yazıldı ve yalñız ic tutarlılığa köre teşkerildi, çünki real checkpoint yoq edi. Olar tafsilâtlarda referanstan ferqlene bilir; kimse olarnı real modellerde çalıştırğanğa qadar teşkerilmegen dep sayıñız.
- Diger motorlarnıñ fayllarınen sığışuv — maqsattır, teşkerilgen fakt degil ([ENGINE.md](ENGINE.md) içinde "Verified and unverified"ge baqıñız).
- Beyanat kodnı qaplay, siz çalıştırğan modellerni degil: modellerniñ öz lisenziyaları bar.

Motor birev başqanıñ kodunı pek yaqın tekrarlağan yerni tapsañız, lütfen issue açıñız; biz onı yañıdan yazarız.
