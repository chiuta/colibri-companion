# Izmjerene brzine (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Izmjereno s `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` na malom računalu: 2 niti, AVX-512, 7 GB RAM-a, **bez grafičke kartice**. Čitanje je pitanje koje ulazi (u dijelovima, u skupu); pisanje je odgovor koji izlazi, jedan token po jedan. Jedno pokretanje po modelu, na jednom računalu; nije usporedba s drugim programima.

| Model (GGUF) | Tokeni pitanja | Čitanje tok/s | Pisanje tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Grafikon prikazuje redak od 128 tokena. Kod Gemma 4 E2B redak od 32 tokena uključuje prvo učitavanje težina s diska. Prije skupnog čitanja čitanje je išlo brzinom pisanja; ovdje je otprilike 5 do 10 puta brže.

Nije izmjereno: brzina na grafičkoj kartici, veći modeli i bilo koji drugi program. Da dodate svoje brojke, pokrenite `corbul bench` i pošaljite rezultat.
