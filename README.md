# Colibri Companion

**English** · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md)

**Website: https://colibri-companion.chiuta.ro** — download, video tutorials, help. Also: a comparison with other local-AI apps and a slide mode (the **Slides** button).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

A friendly desktop app for [colibri](https://github.com/JustVugg/colibri): pick a model that fits your computer, download it in one click, then chat — the model runs on your computer; no account, no cloud service.

## Screenshots

![The chat window with the Debug log button in the sidebar and the log window open](assets/img/debug-log.webp)
![Settings: the 27 languages](assets/img/languages.webp)
![Settings > Folders: archives of .gguf models](assets/img/folders.webp)

*Real captures of the window (alpha.24), taken on a virtual screen with the `--demo` stand-in engine and no real model, so the log shows only its header.*

## Run

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### The four steps

(1) finds Python and colibri (and offers to download colibri if it is missing), (2) lets you choose a model (those that do not fit your RAM are hidden; the recommended one is marked), (3) downloads and installs with progress, pause and resume, (4) starts the server and opens the chat.

Chat: streaming answers, instant Stop, Markdown, collapsible reasoning, saved conversations, style (Precise / Balanced / Creative), copy and regenerate; search your conversations (Ctrl/⌘+K), rename them (right-click), edit your last message, drop text files into the message, and save a conversation as a .md file. Themes: light, dark, high contrast.

**Documents and tools:** add files (**More → Documents**) and ask questions about them: the app searches them on your computer (keyword search, no cloud) and shows the passages it used under each answer. **More → MCP tools** connects MCP servers that you add and start yourself; the model can ask to use a tool, and every call needs your approval (early feature, depends on the model following the format).

Models: keep several on the computer, switch between them or add more from one window (**Models**), with the most capable model your computer can run suggested first (small-RAM computers stream experts from the SSD). Speed: CUDA for NVIDIA, Vulkan for other graphics chips, else the processor, chosen automatically. **Resources** shows processor, memory, graphics card and disk use live, plus the evidence that nothing leaves your computer (every open connection of the app and the engine, with the command to check it yourself). If colibri is missing it is downloaded for you (no git needed). New versions of colibri or of this app are looked for only when you press “Check for a new version” in Settings (this contacts api.github.com, which sees your IP address); a daily check can be switched on there and is off by default.

**Your computer, analysed:** in **Resources**, the app finds your graphics cards by itself and says in plain words whether the model fits in memory and why it may be slow (swap, other programs, an unused card). It only advises; it changes no setting on its own.

**Newer tools (all tested without a real model, see the website for what is and is not verified):** a speed range under each model before you download it (from your memory, drive and the catalogue; never a measurement) and the ROUTE_TRACE recording with an analysis of what would save drive reads; auto-tune of pinned memory and threads (**Resources**); **Light models for your memory** in the Models window (11 small models, filter for documented tool calling, copy the `ollama run` command); **Check citations** and **Scanned files (LegatorOCR)** in the Documents window (the second needs the separate LegatorOCR program, Apache-2.0 licence; OCR text is not a verified transcription); and a **Usage** panel beside each answer (time, first token, tokens in and out, speed now, average and peak, context used, processor, memory, swap and graphics card of this computer; figures with ≈ are estimates). The **Bibliography** section of the Documents window converts BibTeX, RIS and CSL JSON and copies a reference list (APA, Harvard, IEEE); tested on generated entries only. The same window now has **Research tools**: search with page numbers, the citation check with real pages, provenance receipts and their check, an AI-use declaration in 8 languages and a measure of the search; the Bibliography also saves files, merges duplicates, checks DOI/ISBN/ISSN/ORCID and writes in-text citations. Search by meaning also works in the window if you start an embeddings server yourself (for example `corbul serve --encoder`); it is tested only with a stand-in server, and the citation styles now include Chicago and Vancouver. All of it is tested on small generated files, not on real theses. More in `docs/`, each file in all 27 languages (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.sq.md` and so on, one code per language). New in alpha.7: a **Citations** section in the Documents window gives every document a citation (`[@name]`) that Check citations recognises, and copies the whole list as BibTeX, RIS, CSL JSON, APA, Harvard or IEEE; windows never grow past the screen (the content scrolls and the title bar with the close button stays reachable) and Esc closes the open window even from a text box.

**Every model on your disk, and your history:** **Models** lists the models colibri did not download too (a folder with `config.json` and weights, for example Gemma, shows as “Local copy”; the app never deletes those). **Load models from a folder** remembers folders you add (by path or by dragging), lists the .gguf files in them and **Convert and use** converts and starts one. In the sidebar, **History: export / import** saves all conversations as one JSON file in an open format ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), also read by CartaColibri) or as one Markdown file per chat, and imports them back (a newer copy replaces an older one, never the reverse). Tested with simulated files only, not with a real model.

**corbul in the app (alpha.20):** in **Models**, each entry of “Recommended for the corbul engine” has a download button (needs Python 3.10 or newer): it fetches the files listed for the model from its Hugging Face repository into the models folder set in Settings (`<models folder>/<owner>__<name>`), checks free space, shows progress, can be cancelled, resumes a half-written file and checks sizes against the repository's listing. An **engine switch** (Models and Settings) chooses whether a `.gguf` runs on corbul (the default when it is installed) or on colibri (converts first). **Choose folder…** opens the system's own folder dialog, and **Load models from a folder** scans an archive folder (and the folders under it) and lists the models in it. corbul now answers on the address from Settings (`server_url`, default `http://127.0.0.1:8000`), so CartaColibri and other programs can see it; if that port is busy, corbul uses another one and the app says so. HQQ `view_as_float` files now open. Still not verified: a real desktop (folder dialog), a download from Hugging Face itself, and speed on a graphics card.

**New in alpha.28:** Ternary weights (TQ2_0) — [docs/TERNARY.md](docs/TERNARY.md)

**New in alpha.27:** Gemma 4 now reads your question in pieces of up to 256 tokens instead of one token at a time, and keeps the state of a long text on disk so the next question about it does not read it again. `corbul bench` measures reading and writing speed on your computer. Measured so far only on one matrix of a small computer, not on a real model. New in alpha.27: for a long question the app tries both the graphics card and the processor on the first pieces, keeps the faster one, and switches the card off if its answer disagrees with the processor's; `CORBUL_PREFILL_DEVICE=gpu` or `=cpu` forces one side. How much faster this is on a real computer has not been measured yet.

![corbul bench](assets/bench.svg)

*Measured, not estimated: `corbul bench` on four real models, on a small 2-core computer without a graphics card (alpha.27). One run per model; not a comparison with other programs. Details: docs/BENCHMARKS.md.*

**New in alpha.24:** a **Debug log** button in the chat sidebar (above History) opens the engine log at any time, follows it live and starts with a header (version, system, engine, model file and size, address, state); for Gemma 4 and the other models served by corbul's family server it records each question (size, waiting for the previous answer, tokens read, time to first token, speed). **Settings > Folders** shows the `.gguf` models inside each archive folder with a Load button, and dropping a `.gguf` file or a folder onto the Models window works. corbul reads the i-quants IQ1 to IQ3 and runs RoBERTa/XLM-R encoders, and its server accepts images and sound (see `docs/CORBUL.md`; the app does not start those options yet). The 27 languages are listed in the presentation and the documentation. None of the corbul additions has run on a real file, and the new windows have only been seen on a virtual screen with the demo engine.

**New in alpha.23:** the app's own windows and buttons are now in **27 languages** (the first eight plus 19 more, from Albanian to Latin, with Armenian and Yiddish; Yiddish is right to left, but only short labels are put in display order, long wrapped paragraphs are not yet shown correctly; translations were made with AI help and not checked by native speakers). corbul now has its own chat layout for Gemma 4, the thinking switch reaches corbul, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models for your memory** can be downloaded straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits your memory, and run with corbul. **Settings > Folders** lists archives of `.gguf` models. Memory no longer brings back an unrelated fragment because of one shared word. Still not verified: Gemma 4 files on a real model, a real desktop, a real Hugging Face download, and speed on a graphics card.

## How it works

The app does not include colibri. It runs colibri's JSON commands (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) and talks to its OpenAI-compatible gateway on `127.0.0.1`. It never installs system packages: if something is missing, it shows you the command to copy. Your data (settings, conversations) stays local in the user data folder; `COLIBRI_COMPANION_HOME` can change it.

## corbul: the clean-room engine (alpha)

Besides the desktop app, the repository contains an inference engine written from scratch in Rust, and `corbul`, its command line and local server (OpenAI, Ollama and Anthropic styles, with a web interface at `/`). It does not replace colibri in the app.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Honest status:** tested on tiny synthetic models and on tokenizer reference files only (12 model families, 46 of 46 cases equal to llama.cpp's reference data). Real downloaded models have so far run only on one tester's Windows computer (Gemma 4 models from GGUF files, partly on an RTX 2080; slow to load and read the question, with stalls we are still tracing); no macOS or ARM machine has run it; speeds are estimates. Dense and mixture-of-experts models are loaded; Mamba, RWKV and Jamba/Bamba run as plain continuation; DeepSeek-style attention, all the i-quants (IQ1 to IQ4) and RoBERTa/XLM-R encoders are implemented, and `corbul serve` takes pictures (`--mmproj`) and transcribes WAV sound (`--whisper`), but none of these has run on a real file; the GPU is used in `corbul` only in part (the log says how many matrices went to the card). Embeddings work, and reranking works with a BERT or RoBERTa cross-encoder via `--encoder`.

Documentation (English for now, translations in preparation): [what it is and what it does not do](docs/engine/ENGINE.md) · [quick start and every flag](docs/engine/QUICKSTART.md) · [features that are different](docs/engine/INNOVATIONS.md) · [clean-room process](docs/engine/CLEANROOM.md) · [security changes](docs/engine/CHANGES-SECURITY.md).

## Licences

- This project: Apache-2.0 (`LICENSE`, `NOTICE`), like colibri.
- Dependencies: permissive licences only, checked with `cargo deny check licenses` (`deny.toml`); full list in `THIRD_PARTY_LICENSES.md`. Fonts: Inter, JetBrains Mono and Atkinson Hyperlegible (SIL OFL 1.1, in `licenses/`).
- Models have their own licences; the app shows them and asks for confirmation before downloading.

## Platforms

Linux (x86-64, ARM64; Wayland and X11), Windows 10/11 and macOS (Intel and Apple Silicon) — one code base, OpenGL rendering (works on old graphics cards and in virtual machines). `.github/workflows/build.yml` builds and tests every variant and produces ready-to-ship archives. On Linux, `packaging/linux/install.sh` adds the app to the menu. HiDPI scaling, Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, and Esc shortcuts, and screen-reader support (AccessKit). Automated builds and tests cover all three systems; manual testing on real Windows and macOS computers is still limited, and the screen-reader labels (AccessKit) have not been tried with real screen readers.

Older Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): extra builds `linux-x86_64-glibc2.17` and `linux-aarch64-glibc2.17` are linked against glibc 2.17; CI checks the symbol baseline and loads the program in Ubuntu 16.04. The windowing and graphics libraries still come from your system.

## Languages

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — chosen in Settings, with `--lang en|ro|fr|it|es|pt|de|hu`, or by the system language on first launch. Translations live in `crates/app/src/i18n.rs` (the key is the English text); a test checks that every interface text has all translations. They were made with AI help and have not been reviewed by native speakers.

## Development

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

## Calitate și securitate

- `cargo fmt --check`: **ok**.
- Verificări locale rulate la 2026-12-18 (cargo 1.97): `cargo clippy -D warnings` și `cargo test` nu au apucat să se încheie (limită de timp depășită pe o mașină supraîncărcată) — nerulate; `cargo audit` nu este instalat — nerulat.

- Raportarea vulnerabilităților: vezi [SECURITY.md](SECURITY.md) (alexio@trom.tf).
- Dependențele sunt urmărite de Dependabot (`.github/dependabot.yml`); actualizările de versiune majoră sunt excluse automat.
- Licență: Apache-2.0.
