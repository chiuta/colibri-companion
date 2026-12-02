# Velocidades medidas (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Medido con `corbul bench MODELO --prompt-tokens 32,128,512 --gen-tokens 24` en un ordenador pequeño: 2 hilos, AVX-512, 7 GB de RAM, **sin tarjeta gráfica**. La lectura es la pregunta que entra (por trozos, en lote); la escritura es la respuesta que sale, un token cada vez. Una ejecución por modelo, en una sola máquina; no es una comparación con otros programas.

| Modelo (GGUF) | Tokens de la pregunta | Lectura tok/s | Escritura tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

El gráfico muestra la fila de 128 tokens. En Gemma 4 E2B la fila de 32 tokens incluye la primera carga de los pesos desde el disco. Antes de la lectura por lotes, la lectura iba a la velocidad de la escritura; aquí es de 5 a 10 veces más rápida.

No medido: la velocidad en tarjeta gráfica, los modelos más grandes y cualquier otro programa. Para añadir tus cifras, ejecuta `corbul bench` y envía el resultado.
