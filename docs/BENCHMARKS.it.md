# Velocità misurate (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Misurato con `corbul bench MODELLO --prompt-tokens 32,128,512 --gen-tokens 24` su un piccolo computer: 2 thread, AVX-512, 7 GB di RAM, **senza scheda video**. La lettura è la domanda che entra (a pezzi, in blocco); la scrittura è la risposta che esce, un token alla volta. Una prova per modello, su una sola macchina; non è un confronto con altri programmi.

| Modello (GGUF) | Token della domanda | Lettura tok/s | Scrittura tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Il grafico mostra la riga da 128 token. In Gemma 4 E2B la riga da 32 token include il primo caricamento dei pesi dal disco. Prima della lettura a blocchi, la lettura andava alla velocità della scrittura; qui è circa da 5 a 10 volte più veloce.

Non misurati: la velocità su scheda video, i modelli più grandi e qualsiasi altro programma. Per aggiungere i tuoi numeri, esegui `corbul bench` e invia il risultato.
