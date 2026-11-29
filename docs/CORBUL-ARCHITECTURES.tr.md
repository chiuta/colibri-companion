# corbul'un çalıştırdığı, colibri'nin çalıştırmadığı modeller

Companion, colibri'nin içe aktaramadığı her GGUF için kendi motoru **corbul**'u başlatır. alpha.18'den beri aşağıdaki aileler için önce başarısız bir içe aktarma denemeden **doğrudan** corbul'a gider.

## corbul neleri çalıştırır
- **Gemma 4** (E2B, E4B, 26B-A4B uzman karışımı, 31B), bir `.gguf` dosyasından: karma kayan pencereli ve genel dikkat (attention), katman başına kafa boyutları, genel katmanlarda değer olarak kullanılan anahtarlar, orantılı RoPE, son katmanlarda paylaşılan K/V, katman başına gömmeler, yönlendirilmiş uzmanların yanında yoğun MLP, son logit yumuşak sınırlaması.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, bir `.gguf` dosyasından: LayerNorm, birleşik veya ayrı QKV, öğrenilmiş / döner / ALiBi konumlar, paralel artık (residual). Yalnızca küçük sentetik modellerde denendi. OPT için GGUF dönüştürmesi yoktur.
- **DeepSeek-V2/V3 ve Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (yoğun ve MoE)**, bir `.gguf` dosyasından; her biri kendi modeliyle ve dikkat, yoğun katmanlar ve uzmanlar için GPU ile. Yayımlanmış mimarilerden yazıldı; tensör ve anahtar adları, olağan dönüştürücüleri okuyuşuma dayanır ve **gerçek dosyalara karşı denetlenmemiştir**.
- **`corbul scan [FOLDER…]`**, bir sürücüdeki veya klasördeki `.gguf` modellerini bulur ve her dosya için başlığın söylediklerini (mimari, boyut, niceleme, bağlam, uzmanlar, sohbet şablonu, araç çağrıları), corbul'un onu çalıştırıp çalıştırmadığını, bu bilgisayarın belleğine ve ekran kartına sığıp sığmadığını ve işlemcide ile GPU'da saniyedeki token olarak **tahmini** bir kod çözme hızını yazdırır. Dosya bilgileri kesindir; hızlar bir bellek bant genişliği modelinden gelir (işlemci bant genişliği yerinde ölçülür, bir kartınki ada göre bir tablodan alınır) ve ölçüm değildir. Aynı bilgi Modeller penceresinde her dosyanın altında da görünür.
- **DBRX, Phi-3.5-MoE**, bir `.gguf` dosyasından (kendi modeli, yönlendirilmiş uzmanlar token başına okunur). Phi-3.5-MoE yalnızca kısa rope çarpanlarını kullanır; bu yüzden 4096'yı aşan bağlamlar henüz ölçeklenmez. Yalnızca sentetik sınamalar.
- **gpt-oss (20B, 120B)**, bir `.gguf` dosyasından (MXFP4 uzmanlar dahil): dikkat çukurları (attention sinks), kayan pencere, YaRN, sınırlandırılmış uzman etkinleştirmesi. Yalnızca küçük sentetik modellerde denendi. **GraniteMoE, GLM-4.5/4.6 MoE**: bunlar da `.gguf` dosyasından.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama ve Mistral, Qwen ve motorun zaten sahip olduğu diğer uzman karışımı aileler.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (yinelemeli ve hibrit).

`corbul serve MODEL`, `/health`, `/v1/models`, `/v1/chat/completions` ve `/v1/completions` isteklerine (akışlı da) modelin kendi sohbet şablonuyla, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` ve `seed` ile yanıt verir. Bir öncekini sürdüren bir sohbet geçmişini yeniden okumaz.

## Bu modeller için neleri yapmaz
Araç çağrıları, yapılandırılmış çıktı, istek başına birden çok yanıt, gömmeler, bağlam paketleri (Companion bu durumda sıradan sohbeti kullanır), görüntü girdisi, aynı anda birden çok model. Gemma 4 yalnızca `.gguf` dosyasından okunur, safetensors klasörlerinden değil. Kendi sözlüğü olmayan bir GGUF, yanına konmuş bir `tokenizer.json` kullanabilir.

## Nelerin denetlenmediği
Hepsi **küçük sentetik modellerde** denendi (kendi değişmezleri: önbellekleme yeniden hesaplamaya eşittir, kayan pencereler, paylaşılan K/V, yönlendirme, niceleştirilmiş uzmanlar, HTTP yanıtları). **Hiçbir şey gerçek bir Gemma 4 dosyasıyla karşılaştırılmadı.** Gerçek bir dosyanın yanıtları yanlış görünüyorsa `corbul serve FILE.gguf` komutunu kendiniz çalıştırın ve çıktısını gönderin; denetlenecek ilk şey kayan/genel örüntüsü ve RoPE tablolarıdır.

## Hâlâ desteklenmeyenler
Henüz yok: kendi modeli olan ailelerin dikkat, softmax ve yönlendiricilerinin GPU'da çalışması (işlemcide kalırlar; yalnızca büyük matrisler aktarılır), gerçek donanımda hız ve niceleştirilmiş ölçek/sıfır noktalı HQQ. Burada listelenen diğer her mimari, GGUF'tan veya bir safetensors klasöründen (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ) kendi modeli olarak, GPU aktarımı ve işlemciye geri dönüşle çalışır; yalnızca sentetik sınamalar.
