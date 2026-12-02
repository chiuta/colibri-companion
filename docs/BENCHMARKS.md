# Measured speeds (corbul alpha.27)

![Reading and writing speed of four real models](../assets/bench.svg)

Measured with `corbul bench MODEL --prompt-tokens 32,128,512 --gen-tokens 24` on one small computer: 2 threads, AVX-512, 7 GB of RAM, **no graphics card**. Reading is the question going in (batched pieces); writing is the answer coming out, one token at a time. This is one run per model, on one machine, not a comparison with other programs.

| Model (GGUF) | Prompt tokens | Read tok/s | Write tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

The chart shows the 128-token row. Gemma 4 E2B at 32 tokens includes the first load of the weights from disk, which is why it is slow there. Before batching, reading ran at the speed of writing (one token at a time); here reading is about 5 to 10 times faster than writing.

Not measured: graphics-card speed, larger models and any other program. To add your numbers, run `corbul bench` and send its output.
