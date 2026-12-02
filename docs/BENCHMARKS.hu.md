# Mért sebességek (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Mérve a `corbul bench MODELL --prompt-tokens 32,128,512 --gen-tokens 24` paranccsal egy kis gépen: 2 szál, AVX-512, 7 GB RAM, **videokártya nélkül**. Az olvasás a bemenő kérdés (darabokban, kötegelve); az írás a kimenő válasz, egyszerre egy token. Modellenként egy futás, egyetlen gépen; nem összehasonlítás más programokkal.

| Modell (GGUF) | A kérdés tokenjei | Olvasás tok/s | Írás tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

A grafikon a 128 tokenes sort mutatja. A Gemma 4 E2B 32 tokenes sora tartalmazza a súlyok első betöltését a lemezről. A kötegelt olvasás előtt az olvasás az írás sebességén ment; itt nagyjából 5–10-szer gyorsabb.

Nem mértük: a videokártyás sebességet, a nagyobb modelleket és bármely más programot. Saját számaid hozzáadásához futtasd a `corbul bench` parancsot, és küldd el az eredményt.
