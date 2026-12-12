# Ternary weights (TQ2_0)

The engine reads, multiplies, writes and produces ternary tensors: each weight is −1, 0 or +1 times one scale per block of 256 weights (2 bits per weight, 66 bytes per block). GGUF type 35, name `TQ2_0`.

## What exists

- Decoding, the quantised matrix product and the GGUF writer.
- A quantiser that finds the best scale of each block by exact search (weighted by the importance matrix when one is given).
- The recipe `TQ2_0` of `corbul quantize`; embeddings and the output head stay at 6 bits.
- Tests: round trip, hostile bytes and values, and a whole small model converted, saved, reloaded and run.

## Measured

One thread, 1024 × 4096 matrix, synthetic data, AVX-512 VNNI, a 2-core virtual machine, 12 December 2026: TQ2_0 0.53 ms · Q4_K 2.07 ms · Q4_0 3.57 ms · Q8_0 3.67 ms · Q2_K 4.98 ms. This is the matrix product alone, not the tokens per second of a model; other processors will differ.

## Limits

- The recipe is meant for models trained with ternary weights. An ordinary model squeezed to three values loses most of its quality (relative logit error 0.63 on the test model, against 0.15 for Q4_0).
- The bit layout was written from the public description of the format and checked only against our own encoder; no file made by another tool was read.
- The model file of openset-llm (`PTQ1_0`) is not supported: its layout is not documented on the pages read.

## Clean room

Written without reading the source code of openset-llm, llama.cpp or Locally Uncensored; only their public pages were read.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
