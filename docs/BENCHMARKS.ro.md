# Viteze măsurate (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Măsurat cu `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` pe un calculator mic: 2 fire, AVX-512, 7 GB RAM, **fără placă video**. Citirea este întrebarea care intră (în bucăți, în lot); scrierea este răspunsul care iese, un jeton pe rând. O rulare pe model, pe un singur calculator; nu este o comparație cu alte programe.

| Model (GGUF) | Jetoane în întrebare | Citire jet/s | Scriere jet/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Graficul arată rândul de 128 de jetoane. La Gemma 4 E2B, rândul de 32 de jetoane include prima încărcare a greutăților de pe disc. Înainte de citirea în lot, citirea mergea cu viteza scrierii; aici citirea este de aproximativ 5 până la 10 ori mai rapidă decât scrierea.

Nemăsurat: viteza pe placa video, modelele mai mari și orice alt program. Ca să adaugi cifrele tale, rulează `corbul bench` și trimite rezultatul.
