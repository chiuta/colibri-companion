# Celeritates mensae (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Mensum cum `corbul bench EXEMPLAR --prompt-tokens 32,128,512 --gen-tokens 24` in parvo computatro: 2 fila, AVX-512, 7 GB RAM, **sine tabula graphica**. Lectio est quaestio ingrediens (in partibus, in fasciculo); scriptio est responsum egrediens, unum tokenum semel. Una cursio per exemplar, in una machina; non comparatio cum aliis programmatis.

| Exemplar (GGUF) | Tokena quaestionis | Lectio tok/s | Scriptio tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Diagramma lineam CXXVIII tokenorum ostendit. In Gemma 4 E2B linea XXXII tokenorum primum pondera ex disco onerata includit. Ante lectionem in fasciculis lectio celeritate scriptionis ibat; hic circiter quinquies ad decies celerior est.

Non mensum: celeritas in tabula graphica, exemplaria maiora et quodvis aliud programma. Ut numeros tuos addas, `corbul bench` age et eventum mitte.
