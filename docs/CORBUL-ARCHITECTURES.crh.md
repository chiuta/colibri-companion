# corbul’nıñ çalıştırğan, colibri’niñ çalıştırmağan modelleri

Companion colibri’niñ ithal etalmağan er GGUF içün öz motorı **corbul**’nı başlata. alpha.18’den berli aşağıdaki ailelerge evel muvafaqiyetsiz ithalsız, **doğrudan** bara.

## corbul ne çalıştıra
- **Gemma 4** (E2B, E4B, 26B-A4B uzman qarışıqlı, 31B), `.gguf`’tan: qarışıq sürüşken ve global diqqat, qat başına baş ölçüleri, global qatlarda açarlar qıymet olaraq qullanıla, proporsional RoPE, soñki qatlarda ortaq K/V, qat başına embeddings, yönelticili uzmanlarnıñ yanında sıqlı MLP, soñki logit soft-capping.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, `.gguf`’tan: LayerNorm, birleşken yaki ayrı QKV, oqulğan / rotary / ALiBi mevqeler, paralel residual. Yalñız kiçik sintetik modellerde sınaldı. OPT içün GGUF çevirüvi yoq.
- **DeepSeek-V2/V3 ve Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (sıqlı ve MoE)**, `.gguf`’tan, er biri öz modeli ile ve diqqat, sıqlı qatlar ve uzmanlar içün GPU ile. Neşir etilgen arhitekturalardan yazıldı; tensor ve açar adları adiy çevirgiçlerni oqığanıma köre ve **real fayllarğa qarşı teşkerilmedi**.
- **`corbul scan [FOLDER…]`** diskte yaki papkada `.gguf` modellerni tapa ve er fayl içün başlıq ne ayta (arhitektura, ölçü, kvantizatsiya, kontekst, uzmanlar, sohbet şablonı, vasta çağırıvları), corbul onı çalıştıra mı, bu kompüterniñ bellegine ve grafik kartasına sığa mı, ve CPU’da ve GPU’da **taxmin etilgen** deşifrelev tezligini tokens/s ile bastıra. Fayl faktları tam; tezlikler bellek keñligi modelinden kele (CPU keñligi yerinde ölçüle, kartanıñ keñligi ad ile tablodan) ve ölçüv degil. Aynı malümat Models penceresinde er faylnıñ altında körüne.
- **DBRX, Phi-3.5-MoE**, `.gguf`’tan (öz model, yönelticili uzmanlar er token içün oqula). Phi-3.5-MoE yalñız qısqa rope faktorlarını qullana, şuña köre 4096’dan büyük kontekstler alâ ölçeklenmey. Yalñız sintetik sınaqlar.
- **gpt-oss (20B, 120B)**, `.gguf`’tan (MXFP4 uzmanlar da dahil): diqqat batırmaları, sürüşken pencere, YaRN, sıñırlanğan uzman aktivatsiyası. Yalñız kiçik sintetik modellerde sınaldı. **GraniteMoE, GLM-4.5/4.6 MoE**: bunlar da `.gguf`’tan.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama ve Mistral, Qwen ve motornıñ evelden bilgen ğayrı uzman qarışıqlı ailelerı.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (tekrarlayıcı ve gibrid).

`corbul serve MODEL` `/health`, `/v1/models`, `/v1/chat/completions` ve `/v1/completions`’qa (aqıp da) modelniñ öz sohbet şablonı, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` ve `seed` ile cevap bere. Evelkisini devam etken sohbet öz tarihını yañıdan oqumay.

## Bu modeller içün ne yapmay
Vasta çağırıvları, strukturalı çıqış, bir istekte bir qaç cevap, embeddings, kontekst paketleri (Companion o vaqıt adiy sohbetni qullana), resim kirişi, bir vaqıtta bir qaç model. Gemma 4 yalñız `.gguf`’tan oqula, safetensors papkalarından degil. Öz lüğatı olmağan GGUF yanına qoyulğan `tokenizer.json`’nı qullana bile.

## Ne teşkerilmedi
Er şey **kiçik sintetik modellerde** sınaldı (olarnıñ öz invariantları: keşlemek tekrar esaplavğa eş, sürüşken pencereler, ortaq K/V, yönelticilik, kvantizatsiyalanğan uzmanlar, HTTP cevapları). **Hiç bir şey real Gemma 4 faylı ile qıyaslanmadı.** Real faylnıñ cevapları yañlış körünse, `corbul serve FILE.gguf`’nı özüñiz çalıştırıñız ve çıqışını yollañız; evelki teşkerilecek şey — sürüşken/global nümüne ve RoPE tablaları.

## Alâ desteklenmey
Alâ yoq: öz model ailelerniñ diqqat, softmax ve yönelticileriniñ GPU’da çalışması (olar CPU’da qala; yalñız büyük matritsalar GPU’ğa yüklene), real qurallarda tezlik, ve kvantizatsiyalanğan scale/zero ile HQQ. Bu yerde listelengen er ğayrı arhitektura öz model olaraq GGUF’tan yaki safetensors papkasından (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), GPU yüklemesi ve CPU’ğa qayta ile çalışa; yalñız sintetik sınaqlar.
