# Ölçülgen tezlikler (corbul alpha.27)

![corbul bench](../assets/bench.svg)

`corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` ile kiçik bir kompyuterde ölçülgen: 2 ip, AVX-512, 7 GB RAM, **video kartasız**. Oqumaq kirgen suâldir (parçalarnen, paketnen); yazmaq çıqqan cevaptır, bir token er sefer. Model başına bir çalıştırma, bir makinede; başqa programlarnen qarşılaştırma degil.

| Model (GGUF) | Suâldeki tokenler | Oqumaq tok/s | Yazmaq tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Grafik 128 tokenlik satırnı kösterir. Gemma 4 E2B'de 32 tokenlik satır ağırlıqlarnıñ diskten ilk yüklenüvini de ihtiva etir. Paket oquvından evel oquv yazuv tezligi ile kete edi; bu yerde taqriben 5 ilâ 10 kere tezdir.

Ölçülmegen: video kartasındaki tezlik, daa büyük modeller ve er bir diger program. Öz sanlarıñıznı ilâve etmek içün `corbul bench` çalıştırıñ ve neticeni yollañ.
