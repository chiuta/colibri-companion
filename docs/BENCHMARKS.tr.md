# Ölçülen hızlar (corbul alpha.27)

![corbul bench](../assets/bench.svg)

`corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` ile küçük bir bilgisayarda ölçüldü: 2 iş parçacığı, AVX-512, 7 GB RAM, **ekran kartı yok**. Okuma, giren sorudur (parçalar hâlinde, toplu); yazma, çıkan yanıttır, her seferinde bir belirteç. Model başına bir çalıştırma, tek makinede; başka programlarla karşılaştırma değildir.

| Model (GGUF) | Sorudaki belirteçler | Okuma bel/sn | Yazma bel/sn |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Grafik 128 belirteçlik satırı gösterir. Gemma 4 E2B'de 32 belirteçlik satır, ağırlıkların diskten ilk yüklenmesini de içerir. Toplu okumadan önce okuma yazma hızında gidiyordu; burada yaklaşık 5 ila 10 kat daha hızlıdır.

Ölçülmedi: ekran kartındaki hız, daha büyük modeller ve başka herhangi bir program. Kendi sayılarınızı eklemek için `corbul bench` çalıştırın ve sonucu gönderin.
