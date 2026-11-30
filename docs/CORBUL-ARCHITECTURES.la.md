# Exempla quae corbul currit et colibri non

Companion **corbul**, suum motorem, pro omni GGUF quod colibri importare non potest incipit. Ab alpha.18 **directe** ad eum pro familiis infra eunt, sine importatione deficiente prius.

## Quid corbul currat
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), e `.gguf`: attentio mixta labens et globalis, magnitudines capitum per stratum, claves ut valores in stratis globalibus adhibitae, RoPE proportionalis, K/V communes in ultimis stratis, embeddings per stratum, MLP densum iuxta peritos directos, soft-capping logitorum finalis.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, e `.gguf`: LayerNorm, QKV fusum vel seorsum, positiones discitae / rotariae / ALiBi, residuum parallelum. In exemplis parvis syntheticis tantum probata. OPT conversionem GGUF non habet.
- **DeepSeek-V2/V3 et Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (densum et MoE)**, e `.gguf`, quodque cum suo exemplo et GPU pro attentione, stratis densis et peritis. Ex architecturis publicatis scripta; nomina tensorum et clavium lectionem meam conversorum solitorum sequuntur et **cum veris fasciculis non inspecta sunt**.
- **`corbul scan [FOLDER…]`** exempla `.gguf` in disco vel directorio invenit et per fasciculum imprimit quid caput dicat (architectura, magnitudo, quantisatio, contextus, periti, exemplar colloquii, vocationes instrumentorum), utrum corbul id currat, utrum memoriae et cartae graphicae huius computatri aptum sit, et celeritatem decodendi **aestimatam** in tokenis/s in CPU et GPU. Facta fasciculi exacta sunt; celeritates ex exemplo latitudinis bandae memoriae veniunt (latitudo CPU in loco mensurata, cartae ex tabula per nomen) et mensurae non sunt. Eadem informatio sub quoque fasciculo in fenestra Exemplorum apparet.
- **DBRX, Phi-3.5-MoE**, e `.gguf` (exemplum proprium, periti per tokenum lecti). Phi-3.5-MoE solum factores rope breves adhibet, itaque contextus ultra 4096 nondum scalantur. Solum probationes syntheticae.
- **gpt-oss (20B, 120B)**, e `.gguf` (periti MXFP4 inclusi): attention sinks, fenestra labens, YaRN, activatio peritorum clamped. In exemplis parvis syntheticis tantum probata. **GraniteMoE, GLM-4.5/4.6 MoE**: etiam e `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama et Mistral, Qwen et aliae familiae mixture-of-experts quas motor iam habebat.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurrentia et hybrida).

`corbul serve MODEL` respondet ad `/health`, `/v1/models`, `/v1/chat/completions` et `/v1/completions` (etiam streaming) cum exemplari colloquii proprio exempli, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` et `seed`. Colloquium quod praecedens continuat historiam suam non relegit.

## Quid pro his exemplis non faciat
Vocationes instrumentorum, output structuratum, plura responsa per petitionem, embeddings, fasciculi contextus (Companion tunc colloquio ordinario utitur), input imaginum, plura exempla simul. Gemma 4 e `.gguf` tantum legitur, non e directoriis safetensors. GGUF sine vocabulario proprio `tokenizer.json` iuxta positum adhibere potest.

## Quid non inspectum sit
Omnia in **exemplis parvis syntheticis** probata sunt (invariantes eorum: cache aequat recomputationem, fenestrae labentes, K/V communes, directio, periti quantisati, responsa HTTP). **Nihil cum vero fasciculo Gemma 4 comparatum est.** Si responsa veri fasciculi mala videntur, ipse `corbul serve FILE.gguf` curre et output eius mitte; primum inspiciendum est exemplar labens/globale et tabulae RoPE.

## Adhuc non sustentata
Nondum: attentio, softmax et directores familiarum exemplorum propriorum in GPU (in CPU manent; solum matrices magnae exoneratae), celeritas in vero ferramento, et HQQ cum scalis/punctis zero quantisatis. Omnis alia architectura hic enumerata ut exemplum proprium e GGUF vel e directorio safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ) currit, cum exonerazione GPU et receptu CPU; solum probationes syntheticae.
