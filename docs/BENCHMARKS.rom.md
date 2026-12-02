# Mothodine zoralipe (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Mothodilo e `corbul bench MODELO --prompt-tokens 32,128,512 --gen-tokens 24` pe jekh cini kompjutera: 2 kovlora, AVX-512, 7 GB RAM, **bi grafikane kartako**. O genipe si i puchipe so ulavel (taro kotora, ando kuči); o ginipe si o ćaćipen so nikalel, jekh token jekhe drom. Jekh kerdipen vaś o model, pe jekh mašina; na si paruvipen aver programencar.

| Model (GGUF) | Tokenura ando puchipe | Genipe tok/s | Ginipe tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

O grafiko sikavel o rindo le 128 tokenurendar. Ko Gemma 4 E2B o rindo le 32 tokenurendar ulavel o angluno ladipe le kilongo katar o disko. Angle o genipe ando kuči, o genipe džalas e zorasa le ginipeskere; kathe si sar 5 dži ko 10 droma maj zoralo.

Na mothodilo: i zoralipe pe grafikani karta, e maj bare modelurja thaj sa aver programa. Te pučhes ćire numere, kerdan `corbul bench` thaj bičhal o rezultato.
