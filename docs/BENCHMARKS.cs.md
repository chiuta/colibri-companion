# Naměřené rychlosti (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Změřeno příkazem `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` na malém počítači: 2 vlákna, AVX-512, 7 GB RAM, **bez grafické karty**. Čtení je vstupující otázka (po kusech, v dávce); psaní je vycházející odpověď, jeden token po druhém. Jedno spuštění na model, na jednom stroji; není to srovnání s jinými programy.

| Model (GGUF) | Tokeny otázky | Čtení tok/s | Psaní tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Graf ukazuje řádek se 128 tokeny. U Gemma 4 E2B řádek s 32 tokeny zahrnuje první načtení vah z disku. Před dávkovým čtením šlo čtení rychlostí psaní; tady je asi 5 až 10krát rychlejší.

Neměřeno: rychlost na grafické kartě, větší modely a jakýkoli jiný program. Chcete-li přidat svá čísla, spusťte `corbul bench` a pošlete výsledek.
