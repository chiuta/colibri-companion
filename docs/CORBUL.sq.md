# Ekzekutimi i skedarëve GGUF me corbul

Colibri importon vetëm familjet e modeleve që zbaton (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo dhe disa të tjera). Një GGUF i një familjeje tjetër, për shembull Gemma, dështon të importohet. Colibri Companion atëherë provon motorin e vet, **corbul**, që e lexon `.gguf` drejtpërdrejt.

- Te *My models → Load GGUF models from folder* çdo skedar ka një buton *Run with corbul* (shfaqet kur `corbul` ndodhet pranë aplikacionit ose në PATH; arkivat e botimit e përfshijnë).
- Kur një import dështon, mesazhi emërton skedarin, arkitekturën e deklaruar të tij dhe rreshtat e fundit të regjistrit, dhe corbul provohet automatikisht.
- corbul përgjigjet në adresën e caktuar te Cilësimet (`server_url`, parazgjedhja `http://127.0.0.1:8000`), ndaj CartaColibri dhe programe të tjera që shikojnë atje mund ta shohin; nëse ai port është i zënë, përdor një tjetër dhe aplikacioni e thotë. Pret gjysmë sekonde që porti të lirohet nga modeli që ekzekutohej më parë. Rafti i paketave të kontekstit është në dosjen e të dhënave të aplikacionit (shih CONTEXT-PACKS). Ndalon kur ndalon modelin, nis një tjetër ose mbyll aplikacionin. Regjistri i tij shfaqet nga *Show the log*.
- *Engine for .gguf files* (dritarja Models dhe Cilësimet): corbul (i vetë, i drejtpërdrejtë) ose colibri (nativ, konverton së pari). corbul është parazgjedhja kur është i instaluar; *Convert and use* përdor gjithmonë colibri, dhe një `.gguf` i një familjeje që corbul nuk e zbaton shkon te colibri edhe kur është zgjedhur corbul. *Run with corbul* nis edhe një dosje modeli safetensors.
- *Recommended for the corbul engine* ka një buton shkarkimi për çdo model (kërkon Python 3.10 ose më të ri): merr skedarët e listuar në depon e modelit në Hugging Face te `<models folder>/<owner>__<name>`, kontrollon hapësirën e lirë, tregon progresin, mund të anulohet, vazhdon një skedar të shkruar përgjysmë dhe kontrollon madhësitë me listën e depos. Depot e kyçura që kërkojnë hyrje raportohen, nuk anashkalohen. Provuar vetëm me një server provë lokal, jo me vetë Hugging Face.
- *Choose folder…* (pranë fushës së dosjes së arkivit, dhe *Choose…* pranë Settings > Models) hap dialogun e dosjeve të vetë sistemit (PowerShell në Windows, `osascript` në macOS, `zenity` ose `kdialog` në Linux); nëse nuk ekziston asnjë, njoftohesh, dhe ngjitja e shtegut funksionon prapë. *Load models from a folder* skanon dosjet që shton dhe ato nën to dhe liston çdo `.gguf` dhe dosje modeli. Nuk është provuar në një desktop real.
- Kufizime: corbul është më i ngadaltë se colibri në modele shumë të mëdha, nuk ka transmetim ekspertësh dhe mbështet familjet që zbaton motori i vet; nëse nuk mund ta ngarkojë skedarin, mesazhi thotë pse.

## Imazhe, zë, i-quants, RoBERTa (alpha.24)
Nisen me dorë me `corbul serve`: `--mmproj PROJEKTOR.gguf` lejon imazhe në mesazhet e bisedës (`image_url`, vetëm URI `data:`); `--whisper DOSJE` ofron `POST /v1/audio/transcriptions` (vetëm WAV); skedarët i-quant (IQ1–IQ3) ekzekutohen në procesor; dosjet RoBERTa/XLM-RoBERTa punojnë me `--encoder`. Të kontrolluara vetëm në modele sintetike të vogla dhe vektorë reference, kurrë në një skedar real.

## Leximi i shpejtë i një pyetjeje të gjatë (alpha.27)

Gemma 4 e lexon pyetjen në pjesë deri në 256 tokenë: çdo matricë peshash lexohet një herë për pjesë, jo një herë për token. Shkrimi i përgjigjes mbetet një token në herë. E re në alpha.27: për një pyetje të gjatë aplikacioni provon si kartën grafike, ashtu edhe procesorin te copat e para, mban më të shpejtin dhe e fik kartën nëse përgjigjja e saj ndryshon nga ajo e procesorit; `CORBUL_PREFILL_DEVICE=gpu` ose `=cpu` e detyron njërën anë. Sa më i shpejtë është në një kompjuter real nuk është matur ende.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mat sa shpejt lexon e shkruan një model në këtë kompjuter. Dërgoje daljen së bashku me një raport për shpejtësinë.

Pas një pyetjeje të gjatë (768 tokenë ose më shumë), corbul e ruan gjendjen e modelit në dosjen `state` të të dhënave të aplikacionit (ose te `--state-dir` / `CORBUL_STATE_DIR`; kufi 2 GB, `--state-max`). Një pyetje e re për të njëjtin tekst nis nga aty në vend që ta rilexojë tekstin, edhe pas rinisjes. Vetëm Gemma 4 e bën këtë. Skedarët i lexon vetëm pronari dhe rrjedhin nga teksti yt: fshije dosjen për t'i hequr. Një pikë kontrolli ruhet vetëm nëse leximi deri aty zgjati të paktën 5 sekonda (`--state-min-secs`), që tekstet e shpejta të mos e mbushin diskun.
