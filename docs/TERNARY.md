# Ternary weights (TQ2_0) — clean-room notes

Colibri Companion's engine reads, decodes, multiplies and writes **ternary** tensors: every weight is
one of {−1, 0, +1} times one f16 scale per block of 256 weights, stored in 2 bits each
(66 bytes per block, 0.258 bytes per weight). GGUF type id 35, name `TQ2_0`.

## What exists

- `DType::TQ2_0` — geometry, GGUF id, name, `dequantize`, the quantised matrix product (the same
  unpack-then-integer-dot path every other block type uses) and the writer id.
- `quant::enc_tq2_0` — absmean quantiser (scale = mean |w| of the block, each weight rounded to the
  nearest of −d, 0, +d). `quantize_row_into(DType::TQ2_0, …)` calls it.
- Tests: block round trip, nearest-value rule, all-zero block, position of every weight inside the
  block, and the product against an f64 reference built from `dequantize`.

## What does not exist (said plainly)

- **No hand-written ternary SIMD kernel.** Ternary goes through the generic integer path, so it is
  correct but not faster than other 2-bit types. Whatever speed a dedicated add/subtract kernel
  gives is still to be measured, on a real model, and is not claimed here.
- **No file made by another tool was ever read.** The bit layout follows the public description of
  the format as I understand it; it was checked only against this repository's own encoder. A real
  `TQ2_0` file may reveal a different ordering; `tq2_0_unpack` is the single place to change.
- **Bonsai/`PTQ1_0` is not supported.** The model file used by openset-llm has a format whose layout
  is not documented on the pages read, so it was not guessed.
- **No multi-token-prediction head.** Speculative decoding already exists in the engine (draft model,
  layer-skipping self-speculation, n-gram lookup, exact verification); a grafted MTP head as a
  fourth drafter is not implemented.

## Clean-room statement

Written without reading the source code of openset-llm (MIT), llama.cpp, PrismML's fork or Locally
Uncensored (AGPL-3.0). The only inputs were these public pages, read for behaviour and figures:

- openset-llm — <https://ai-tldr.dev/tools/openset-llm/>, <https://computingforgeeks.com/openset-llm-linux/>
- Locally Uncensored — <https://github.com/PurpleDoubleD/locally-uncensored> (README only)

Locally Uncensored is an application (chat, image/video, agent, remote access), not an engine.
Its engine-side parts are already covered here: OpenAI-compatible serving with API keys and rate
limits, many local back-ends, speculative decoding. Its pairing-by-QR remote window and image/video
studio are not reimplemented.
