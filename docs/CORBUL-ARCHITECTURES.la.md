# Exemplaria quae corbul currit et colibri non

Companion **corbul**, machinam suam, incipit pro omni GGUF quod colibri importare non potest. Ab alpha.18 ad eam **directe** pro familiis infra recensitis it, sine prima importatione deficiente.

## Quid corbul currit
- **Gemma 4** (E2B, E4B, 26B-A4B mixtura peritorum, 31B), ex `.gguf`: attentio mixta labens et globalis, magnitudines capitum per stratum, claves ut valores in stratis globalibus usurpatae, RoPE proportionalis, K/V communes in stratis ultimis, embeddings per stratum, MLP densum iuxta peritos directos, finalis logit soft-capping.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, ex `.gguf`: LayerNorm, QKV coniunctum vel separatum, positiones discentes / rotatoriae / ALiBi, residuum parallelum. In parvis exemplaribus syntheticis tantum probata. OPT conversionem GGUF non habet.
- **DeepSeek-V2/V3 et Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (densum et MoE)**, ex `.gguf`, quodque cum exemplari proprio et GPU pro attentione, stratis densis et peritis. Ex architecturis publicatis scripta; nomina tensorum et clavium lectionem meam conversorum usitatorum sequuntur et **cum fasciculis veris non comparata sunt**.
- **`corbul scan [FOLDER…]`** exemplaria `.gguf` in disco vel plica invenit et pro quoque fasciculo imprimit quid caput dicat (architectura, magnitudo, quantisatio, contextus, periti, exemplar colloquii, vocationes instrumentorum), num corbul eum currat, num memoriae et chartae graphicae huius computatri capiatur, et celeritatem decodendi **aestimatam** in tokens/s in CPU et in GPU. Facta fasciculi sunt exacta; celeritates ex exemplari latitudinis memoriae oriuntur (latitudo CPU in loco mensuratur, chartae ex tabula per nomen) et non sunt mensurae. Eadem informatio sub quoque fasciculo in fenestra Models apparet.
- **DBRX, Phi-3.5-MoE**, ex `.gguf` (exemplar proprium, periti directi per token lecti). Phi-3.5-MoE solis factoribus rope brevibus utitur, itaque contextus ultra 4096 nondum scalantur. Probationes syntheticae tantum.
- **gpt-oss (20B, 120B)**, ex `.gguf` (periti MXFP4 inclusi): attention sinks, fenestra labens, YaRN, activatio peritorum circumscripta. In parvis exemplaribus syntheticis tantum probata. **GraniteMoE, GLM-4.5/4.6 MoE**: etiam ex `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama et Mistral, Qwen et aliae familiae mixturae peritorum quas machina iam habebat.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurrentia et hybrida).

`corbul serve MODEL` respondet ad `/health`, `/v1/models`, `/v1/chat/completions` et `/v1/completions` (etiam fluenter) cum exemplari colloquii proprio exemplaris, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` et `seed`. Colloquium quod prius continuat historiam suam non iterum legit.

## Quid pro his exemplaribus non facit
Vocationes instrumentorum, exitus structuratus, plura responsa per petitionem, embeddings, fasces contextus (Companion tum colloquio ordinario utitur), inputum imaginum, plura exemplaria simul. Gemma 4 solum ex `.gguf` legitur, non ex plicis safetensors. GGUF sine vocabulario proprio `tokenizer.json` iuxta positum uti potest.

## Quid non verificatum est
Omnia in **parvis exemplaribus syntheticis** probata sunt (invariantia eorum propria: cacheum aequale computationi iteratae, fenestrae labentes, K/V communes, directio, periti quantisati, responsa HTTP). **Nihil cum fasciculo Gemma 4 vero comparatum est.** Si responsa fasciculi veri mala videntur, `corbul serve FILE.gguf` ipse curre et exitum eius mitte; primum quod verificandum est est exemplar labens/globale et tabulae RoPE.

## Adhuc non sustentum
Nondum: attentio, softmax et directores familiarum exemplaris proprii in GPU (in CPU manent; solum matrices magnae transferuntur), celeritas in apparatu vero, et HQQ cum scalis/punctis zero quantisatis. Omnis alia architectura hic recensita ut exemplar proprium ex GGUF vel ex plica safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ) currit, cum translatione ad GPU et recidivatione ad CPU; probationes syntheticae tantum.
