# Fasciculos GGUF cum corbul currere

Colibri solum familias exemplarium quas ipse implet importat (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo et pauca alia). GGUF alterius familiae, Gemma exempli gratia, importari non potest. Colibri Companion tum machinam suam, **corbul**, temptat, quae `.gguf` directe legit.

- In *My models → Load GGUF models from folder* quisque fasciculus tesseram *Run with corbul* habet (ostenditur cum `corbul` iuxta programma vel in PATH est; archiva emissionis id continent).
- Cum importatio deficit, nuntius fasciculum, architecturam eius declaratam et lineas ultimas diarii nominat, et corbul sponte temptatur.
- corbul ad inscriptionem in Optionibus positam (`server_url`, ex defectu `http://127.0.0.1:8000`) respondet, ita ut CartaColibri et alia programmata quae ibi spectant eum videant; si ille portus occupatus est, alium utitur et programma id dicit. Dimidiam secundam exspectat ut portus ab exemplari quod prius currebat liberetur. Pluteus fascium contextus in plica datorum programmatis est (vide CONTEXT-PACKS). Desinit cum exemplar desinis, aliud incipis vel programma claudis. Diarium eius per *Show the log* ostenditur.
- *Engine for .gguf files* (fenestra Models et Settings): corbul (proprium, directum) vel colibri (nativum, prius convertit). corbul est ex defectu cum institutum est; *Convert and use* semper colibri utitur, et `.gguf` familiae quam corbul non implet ad colibri it etiam cum corbul electus est. *Run with corbul* etiam plicam exemplaris safetensors incipit.
- *Recommended for the corbul engine* tesseram depositionis per exemplar habet (Python 3.10 vel recentior requiritur): fasciculos in repositorio Hugging Face exemplaris recensitos in `<models folder>/<owner>__<name>` affert, spatium liberum verificat, progressum ostendit, cancellari potest, fasciculum semiscriptum resumit et magnitudines cum indice repositorii comparat. Repositoria clausa quae ingressum requirunt nuntiantur, non eluduntur. Solum cum servitore probationis locali probatum, non cum ipsa Hugging Face.
- *Choose folder…* (iuxta campum plicae tabularii, et *Choose…* iuxta Settings > Models) dialogum plicae ipsius systematis aperit (PowerShell in Windows, `osascript` in macOS, `zenity` vel `kdialog` in Linux); si nullus exstat, id tibi dicitur, et viam inserere adhuc operatur. *Load models from a folder* plicas quas addis et eas sub eis scandit et omnem `.gguf` et plicam exemplaris recensat. In scrinio vero non temptatum.
- Limites: corbul in exemplaribus maximis lentior est quam colibri, fluxum peritorum non habet, et familias quas machina eius ipsa implet sustinet; si fasciculum onerare non potest, nuntius cur dicit.

## Imagines, sonus, i-quants, RoBERTa (alpha.24)
Manu incipiuntur per `corbul serve`: `--mmproj PROIECTOR.gguf` imagines in nuntiis permittit (`image_url`, solum URI `data:`); `--whisper FASCICULUS` praebet `POST /v1/audio/transcriptions` (solum WAV); tabulae i-quant (IQ1–IQ3) in processore currunt; fasciculi RoBERTa/XLM-RoBERTa cum `--encoder` operantur. Probata solum in parvis exemplaribus syntheticis et vectoribus referentiae, numquam in tabula vera.

## Longae quaestionis celeris lectio (alpha.27)

Gemma 4 quaestionem in partibus usque ad CCLVI signa legit: quaeque matrix ponderum semel per partem legitur, non semel per signum. Responsi scriptio adhuc unum signum simul fit. Novum in alpha.27: in longa quaestione applicatio in primis partibus et tabulam graphicam et processorem temptat, celeriorem servat et tabulam excludit si responsum eius a responso processoris differt; `CORBUL_PREFILL_DEVICE=gpu` vel `=cpu` alterum latus cogit. Quanto celerius id in vero computatro sit, nondum mensum est.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` metitur quam celeriter exemplar in hoc computatro legat et scribat. Eventum mitte cum relatione de celeritate.

Post longam quaestionem (DCCLXVIII signa aut plura) corbul statum exemplaris in plica `state` datorum applicationis servat (aut in `--state-dir` / `CORBUL_STATE_DIR`; modus 2 GB, `--state-max`). Nova quaestio de eodem textu inde incipit pro textu iterum legendo, etiam post renovationem. Solus Gemma 4 hoc potest. Tabulas solus dominus legere potest et ex textu tuo oriuntur: plicam dele ut eas removeas. Punctum inspectionis servatur tantum si lectio usque ad id minimum 5 secunda duravit (`--state-min-secs`), ne celeres textus discum compleant.
