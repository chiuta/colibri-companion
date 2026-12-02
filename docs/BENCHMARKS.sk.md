# Namerané rýchlosti (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Zmerané príkazom `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` na malom počítači: 2 vlákna, AVX-512, 7 GB RAM, **bez grafickej karty**. Čítanie je vstupujúca otázka (po kusoch, v dávke); písanie je vychádzajúca odpoveď, jeden token po druhom. Jedno spustenie na model, na jednom stroji; nie je to porovnanie s inými programami.

| Model (GGUF) | Tokeny otázky | Čítanie tok/s | Písanie tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Graf ukazuje riadok so 128 tokenmi. Pri Gemma 4 E2B riadok s 32 tokenmi zahŕňa prvé načítanie váh z disku. Pred dávkovým čítaním išlo čítanie rýchlosťou písania; tu je približne 5- až 10-krát rýchlejšie.

Nezmerané: rýchlosť na grafickej karte, väčšie modely a akýkoľvek iný program. Ak chcete pridať svoje čísla, spustite `corbul bench` a pošlite výsledok.
