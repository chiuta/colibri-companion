# Zmierzone prędkości (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Zmierzone poleceniem `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` na małym komputerze: 2 wątki, AVX-512, 7 GB RAM, **bez karty graficznej**. Czytanie to pytanie wchodzące (kawałkami, wsadowo); pisanie to odpowiedź wychodząca, token po tokenie. Jedno uruchomienie na model, na jednej maszynie; to nie porównanie z innymi programami.

| Model (GGUF) | Tokeny pytania | Czytanie tok/s | Pisanie tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Wykres pokazuje wiersz ze 128 tokenami. W Gemma 4 E2B wiersz z 32 tokenami obejmuje pierwsze wczytanie wag z dysku. Przed czytaniem wsadowym czytanie szło z prędkością pisania; tu jest około 5 do 10 razy szybsze.

Nie zmierzono: prędkości na karcie graficznej, większych modeli i żadnego innego programu. Aby dodać własne liczby, uruchom `corbul bench` i wyślij wynik.
