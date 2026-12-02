# Shpejtësitë e matura (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Matur me `corbul bench MODELI --prompt-tokens 32,128,512 --gen-tokens 24` në një kompjuter të vogël: 2 fije, AVX-512, 7 GB RAM, **pa kartë grafike**. Leximi është pyetja që hyn (në copa, në grup); shkrimi është përgjigjja që del, një token çdo herë. Një ekzekutim për model, në një makinë; nuk është krahasim me programe të tjera.

| Modeli (GGUF) | Tokenët e pyetjes | Leximi tok/s | Shkrimi tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Grafiku tregon rreshtin me 128 tokenë. Te Gemma 4 E2B rreshti me 32 tokenë përfshin ngarkimin e parë të peshave nga disku. Para leximit në grup, leximi shkonte me shpejtësinë e shkrimit; këtu është afërsisht 5 deri 10 herë më i shpejtë.

Nuk është matur: shpejtësia në kartë grafike, modelet më të mëdha dhe çdo program tjetër. Për të shtuar numrat tuaj, ekzekutoni `corbul bench` dhe dërgoni rezultatin.
