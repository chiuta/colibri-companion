# Running GGUF files with corbul

Colibri imports only the model families it implements (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo and a few more). A GGUF of another family, Gemma for one, fails to import. Colibri Companion then tries its own engine, **corbul**, which reads the `.gguf` directly.

- In *My models → Load GGUF models from folder* every file has a *Run with corbul* button (shown when `corbul` sits next to the app or on the PATH; the release archives include it).
- When an import fails, the message names the file, its declared architecture and the last log lines, and corbul is tried automatically.
- corbul answers on the address set in Settings (`server_url`, default `http://127.0.0.1:8000`), so CartaColibri and other programs that look there can see it; if that port is busy it uses another one and the app says so. It waits half a second for the port to be freed by the model that ran before. The context packs shelf is in the app's data folder (see CONTEXT-PACKS). It stops when you stop the model, start another or close the app. Its log is shown by *Show the log*.
- *Engine for .gguf files* (Models window and Settings): corbul (own, direct) or colibri (native, converts first). corbul is the default when it is installed; *Convert and use* always uses colibri, and a `.gguf` of a family corbul does not implement goes to colibri even when corbul is chosen. *Run with corbul* also starts a safetensors model folder.
- *Recommended for the corbul engine* has a download button per model (needs Python 3.10 or newer): it fetches the files listed in the model's Hugging Face repository into `<models folder>/<owner>__<name>`, checks free space, shows progress, can be cancelled, resumes a half-written file and checks sizes against the repository's listing. Gated repositories that need a login are reported, not worked around. Tested against a local test server only, not against Hugging Face itself.
- *Choose folder…* (next to the archive-folder field, and *Choose…* next to Settings > Models) opens the system's own folder dialog (PowerShell on Windows, `osascript` on macOS, `zenity` or `kdialog` on Linux); if none exists you are told, and pasting the path still works. *Load models from a folder* scans the folders you add and the ones under them and lists every `.gguf` and model folder. Not tried on a real desktop.
- Limits: corbul is slower than colibri on very large models, has no expert streaming, and supports the families its own engine implements; if it cannot load the file, the message says why.

## Images, sound, i-quants, RoBERTa (alpha.24)
Run by hand with `corbul serve` (Companion does not start these options for you yet):

- **Images:** `corbul serve MODEL.gguf --mmproj PROJECTOR.gguf`. A chat message may then hold `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` parts (PNG, JPEG and the other formats `imageio` reads). Pictures must be sent as `data:` URIs; the server never fetches a web address. At most 8 pictures per request; without `--mmproj` a request with pictures is refused, not ignored. `GET /props` reports `modalities.vision`.
- **Sound:** `corbul serve --whisper WHISPER_FOLDER` (Hugging Face Whisper folder: `config.json`, `tokenizer.json`, safetensors). `POST /v1/audio/transcriptions` takes a WAV file as `multipart/form-data` (`file`, optional `language`), as JSON (`{"file":"<base64>","language":"ro"}`) or as the raw body. Only WAV; the body limit of the server (4 MiB by default) allows about two minutes of 16 kHz mono 16-bit audio. Reply: `{"text": "..."}`.
- **i-quants:** `.gguf` files in IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S are read and run on the CPU (the graphics card path falls back to the CPU for them).
- **RoBERTa and XLM-RoBERTa** folders work with `--encoder` (embeddings and reranking), including the SentencePiece tokenizer of XLM-R.

**Checked only on small synthetic models and reference vectors** (the i-quant decoder against the reference decoder, the tokenizers against reference ids). No real projector, Whisper checkpoint, IQ file or RoBERTa checkpoint has been run, so the quality of the answers is unknown. Images are supported for ordinary text-model files, not for the Gemma 4 / family servers.

## Reading a long question fast (alpha.27)

Gemma 4 reads the question in pieces of up to 256 tokens: each weight matrix is read once per piece instead of once per token. Writing the answer is still one token at a time. New in alpha.27: for a long question the app tries both the graphics card and the processor on the first pieces, keeps the faster one, and switches the card off if its answer disagrees with the processor's; `CORBUL_PREFILL_DEVICE=gpu` or `=cpu` forces one side. How much faster this is on a real computer has not been measured yet.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` measures how fast a model reads and writes on this computer. Send its output with a report about speed.

After a long question (768 tokens or more) corbul keeps the state of the model in the `state` folder of the app's data (or in `--state-dir` / `CORBUL_STATE_DIR`; limit 2 GB, `--state-max`). A new question about the same text starts from it instead of reading the text again, even after a restart. Only Gemma 4 can do this. The files can be read only by their owner and are derived from your text: delete the folder to remove them. A checkpoint is kept only if reading up to it took at least 5 seconds (`--state-min-secs`), so quick texts do not fill the drive.
