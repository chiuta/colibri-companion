# corbul'un çalıştırdığı, colibri'nin çalıştırmadığı modeller

Companion, colibri'nin içe aktaramadığı her GGUF için kendi motoru **corbul**'u başlatır. alpha.18'den beri aşağıdaki aileler için önce başarısız bir içe aktarma olmadan **doğrudan** ona gider.

## corbul'un çalıştırdıkları
- **Gemma 4** (E2B, E4B, 26B-A4B uzman karışımı, 31B), bir `.gguf` dosyasından: karışık kayan ve genel dikkat, katman başına kafa boyutları, genel katmanlarda değer olarak kullanılan anahtarlar, orantılı RoPE, son katmanlarda paylaşılan K/V, katman başına gömmeler, yönlendirilen uzmanların yanında yoğun MLP, nihai logit yumuşak sınırlaması.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, bir `.gguf` dosyasından: LayerNorm, birleşik ya da ayrı QKV, öğrenilmiş / döner / ALiBi konumlar, paralel artık. Yalnızca küçük sentetik modellerde denenmiştir. OPT için GGUF dönüşümü yoktur.
- **DeepSeek-V2/V3 ve Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (yoğun ve MoE)**, bir `.gguf` dosyasından, her biri kendi modeliyle ve dikkat, yoğun katmanlar ve uzmanlar için GPU ile. Yayımlanmış mimarilerden yazılmıştır; tensör ve anahtar adları olağan dönüştürücüleri okuyuşumu izler ve **gerçek dosyalara karşı denetlenmemiştir**.
- **`corbul scan [FOLDER…]`** bir sürücüde ya da klasörde `.gguf` modellerini bulur ve her dosya için başlığın söylediklerini (mimari, boyut, nicemleme, bağlam, uzmanlar, sohbet şablonu, araç çağrıları), corbul'un onu çalıştırıp çalıştırmadığını, bu bilgisayarın belleğine ve ekran kartına sığıp sığmadığını ve CPU'da ve GPU'da saniyedeki belirteç olarak **tahmini** bir kod çözme hızını yazdırır. Dosya olguları kesindir; hızlar bir bellek bant genişliği modelinden gelir (CPU bant genişliği yerinde ölçülür, bir kartınki ada göre bir tablodan) ve ölçüm değildir. Aynı bilgi Modeller penceresinde her dosyanın altında görünür.
- **DBRX, Phi-3.5-MoE**, bir `.gguf` dosyasından (kendi modeli, yönlendirilen uzmanlar belirteç başına okunur). Phi-3.5-MoE yalnızca kısa rope çarpanlarını kullanır, bu yüzden 4096'yı aşan bağlamlar henüz ölçeklenmez. Yalnızca sentetik testler.
- **gpt-oss (20B, 120B)**, bir `.gguf` dosyasından (MXFP4 uzmanlar dahil): dikkat çukurları, kayan pencere, YaRN, sınırlanmış uzman etkinleştirmesi. Yalnızca küçük sentetik modellerde denenmiştir. **GraniteMoE, GLM-4.5/4.6 MoE**: bunlar da `.gguf` dosyasından.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama ve Mistral, Qwen ve motorun zaten sahip olduğu diğer uzman karışımı aileleri.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (yinelemeli ve melez).

`corbul serve MODEL`, `/health`, `/v1/models`, `/v1/chat/completions` ve `/v1/completions` isteklerini (akışlı da) modelin kendi sohbet şablonu, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` ve `seed` ile yanıtlar. Öncekini sürdüren bir konuşma geçmişini yeniden okumaz.

## Bu modeller için yapmadıkları
Araç çağrıları, yapılandırılmış çıktı, istek başına birkaç yanıt, gömmeler, bağlam paketleri (Companion bu durumda olağan sohbeti kullanır), görüntü girdisi, aynı anda birkaç model. Gemma 4 yalnızca `.gguf` dosyasından okunur, safetensors klasörlerinden değil. Kendi sözlüğü olmayan bir GGUF, yanına konmuş bir `tokenizer.json` kullanabilir.

## Denetlenmeyenler
Hepsi **küçük sentetik modellerde** denenmiştir (kendi değişmezleri: önbelleklemenin yeniden hesaplamaya eşitliği, kayan pencereler, paylaşılan K/V, yönlendirme, nicemlenmiş uzmanlar, HTTP yanıtları). **Hiçbir şey gerçek bir Gemma 4 dosyasıyla karşılaştırılmadı.** Gerçek bir dosyanın yanıtları yanlış görünüyorsa, `corbul serve FILE.gguf` komutunu kendiniz çalıştırın ve çıktısını gönderin; denetlenecek ilk şey kayan/genel desen ve RoPE tablolarıdır.

## Hâlâ desteklenmeyenler
Henüz yok: kendi model ailelerinin dikkat, softmax ve yönlendiricilerinin GPU'da çalışması (CPU'da kalırlar; yalnızca büyük matrisler aktarılır), gerçek donanımda hız ve nicemlenmiş ölçek/sıfır noktalı HQQ. Burada listelenen diğer her mimari, GGUF'tan ya da bir safetensors klasöründen (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ) kendi modeli olarak, GPU aktarımı ve CPU yedeğiyle çalışır; yalnızca sentetik testler.
