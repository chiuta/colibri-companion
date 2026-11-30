# Corbul'nıñ çalıştırğan, colibri'niñ çalıştırmağan modelleri

Companion colibri'niñ alıp kele bilmegen er GGUF içün öz motorı **corbul**'nı başlata. alpha.18'den berli aşağıdaki aileler içün muvafaqiyetsiz alıp keliv olmadan evel **bilvasıta** oraya bara.

## Corbul neni çalıştıra
- **Gemma 4** (E2B, E4B, 26B-A4B uzmanlar qarışığı, 31B), `.gguf`'tan: qarışıq sürüşken ve küresel diqqat, qatlam başına baş büyüklikleri, küresel qatlamlarda deger olaraq qullanılğan açarlar, proporsional RoPE, soñki qatlamlarda ortaq K/V, qatlam başına embedding'ler, yönlendirilgen uzmanlar yanında yoğun MLP, soñki logit yumşaq-çeklemesi.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, `.gguf`'tan: LayerNorm, birleşik yaki ayrı QKV, öğrenilgen / rotary / ALiBi mevqeler, paralel qalıq. Yalıñız kiçik sintetik modellerde sınalğan. OPT içün GGUF çevirüvi yoq.
- **DeepSeek-V2/V3 ve Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (yoğun ve MoE)**, `.gguf`'tan, er biri öz modeli ve diqqat, yoğun qatlamlar ve uzmanlar içün GPU ile. Neşir etilgen mimarilerden yazılğan; tensor ve açar adları adetiy çeviriciler aqqındaki oquvıma köre ve aqiqiy dosyelerge qarşı **tekşerilmegen**.
- **`corbul scan [FOLDER…]`** diskte yaki papkada `.gguf` modellerni tapa ve er dosye içün başlıq neni ayta (mimari, büyüklik, quantizatsiya, context, uzmanlar, chat şablonı, alet çağırışları), corbul onı çalıştıra mı, bu kompyuterniñ hafızasına ve ekran kartına sığa mı, ve CPU'da ve GPU'da saniyede token olaraq **tahmin etilgen** deşifrleme tezligini yaza. Dosye malümatı doğru; tezlikler hafıza keçirgenlik modelinden kele (CPU keçirgenligi yerinde ölçüle, kartnıñkı ad boyunca cedvelden) ve ölçüv degil. Aynı malümat Models penceresinde er dosyeniñ altında körüne.
- **DBRX, Phi-3.5-MoE**, `.gguf`'tan (öz model, yönlendirilgen uzmanlar er token içün oqula). Phi-3.5-MoE yalıñız qısqa rope çarpanlarını qullana, şuña köre 4096'dan uzun contextler daa ölçeklenmey. Yalıñız sintetik sınavlar.
- **gpt-oss (20B, 120B)**, `.gguf`'tan (MXFP4 uzmanlar dail): diqqat çöküleri, sürüşken pencere, YaRN, çeklengen uzman aktivatsiyası. Yalıñız kiçik sintetik modellerde sınalğan. **GraniteMoE, GLM-4.5/4.6 MoE**: bunlar da `.gguf`'tan.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama ve Mistral, Qwen ve motorda evelden bar olğan diger uzmanlar qarışığı aileleri.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (tekrarlanuvçı ve melez).

`corbul serve MODEL` `/health`, `/v1/models`, `/v1/chat/completions` ve `/v1/completions`'qa (aqım ile de) modelniñ öz chat şablonı, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` ve `seed` ile cevap bere. Evelkisini devam ettirgen söhbet öz tarihını tekrar oqumay.

## Bu modeller içün neni yapmay
Alet çağırışları, strukturlı çıqtı, talap başına bir qaç cevap, embedding'ler, context paketleri (Companion o vaqıt adiy chat'nı qullana), resim kirdisi, bir qaç modelni bir vaqıtta. Gemma 4 yalıñız `.gguf`'tan oqula, safetensors papkalarından degil. Öz lüğatı olmağan GGUF onıñ yanına qoyulğan `tokenizer.json`'nı qullana bile.

## Neler tekşerilmegen
Barısı **kiçik sintetik modellerde** sınalğan (olarnıñ öz tutarlılıq qaideleri: cache tekrar esaplavğa teñ, sürüşken pencereler, ortaq K/V, yönlendirüv, quantizatsiyalanğan uzmanlar, HTTP cevapları). **Eç bir şey aqiqiy Gemma 4 dosyesi ile qıyaslanmağan.** Aqiqiy dosyeniñ cevapları yañlış körünse, `corbul serve FILE.gguf`'nı özüñiz çalıştırıñız ve onıñ çıqtısını yollañız; evel tekşerilecek şey sürüşken/küresel nümune ve RoPE cedvelleri.

## Daa desteklenmey
Daa yoq: öz-model ailelerniñ diqqat, softmax ve yönlendirüvçileriniñ GPU'da olması (olar CPU'da qala; yalıñız büyük matritsalar yükleme ile kete), aqiqiy aparatta tezlik, ve quantizatsiyalanğan ölçek/sıfır ile HQQ. Bu yerde sanalğan diger er mimari GGUF'tan yaki safetensors papkasından (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ) öz model olaraq, GPU yüklemesi ve CPU'ğa keri qaytuv ile çalışa; yalıñız sintetik sınavlar.
