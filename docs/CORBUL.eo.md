# Rulado de GGUF-dosieroj per corbul

Colibri importas nur la modelfamiliojn, kiujn ĝi realigas (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo kaj kelkaj pliaj). GGUF de alia familio, ekzemple Gemma, malsukcesas en la importo. Colibri Companion tiam provas sian propran motoron, **corbul**, kiu legas la `.gguf` rekte.

- En *Miaj modeloj → Ŝargi GGUF-modelojn el dosierujo* ĉiu dosiero havas butonon *Ruli per corbul* (montrata, kiam `corbul` estas apud la aplikaĵo aŭ en la PATH; la liveraj arkivoj inkluzivas ĝin).
- Kiam importo malsukcesas, la mesaĝo nomas la dosieron, ĝian deklaritan arkitekturon kaj la lastajn liniojn de la protokolo, kaj corbul estas provata aŭtomate.
- corbul respondas ĉe la adreso starigita en Agordoj (`server_url`, implicite `http://127.0.0.1:8000`), do CartaColibri kaj aliaj programoj, kiuj rigardas tie, povas vidi ĝin; se tiu pordo estas okupata, ĝi uzas alian kaj la aplikaĵo diras tion. Ĝi atendas duonan sekundon, ke la pordo estu liberigita de la modelo, kiu rulis antaŭe. La breto de kuntekstaj pakoj estas en la datuma dosierujo de la aplikaĵo (vidu CONTEXT-PACKS). Ĝi haltas, kiam vi haltigas la modelon, startigas alian aŭ fermas la aplikaĵon. Ĝia protokolo estas montrata per *Montri la protokolon*.
- *Motoro por dosieroj .gguf* (fenestro Modeloj kaj Agordoj): corbul (propra, rekta) aŭ colibri (denaska, konvertas unue). corbul estas la implicita, kiam ĝi estas instalita; *Konverti kaj uzi* ĉiam uzas colibri, kaj `.gguf` de familio, kiun corbul ne realigas, iras al colibri eĉ kiam corbul estas elektita. *Ruli per corbul* ankaŭ startigas dosierujon de modelo safetensors.
- *Rekomendita por la motoro corbul* havas elŝutan butonon por ĉiu modelo (bezonas Python 3.10 aŭ pli novan): ĝi prenas la dosierojn listigitajn en la deponejo de la modelo en Hugging Face en `<models folder>/<owner>__<name>`, kontrolas liberan spacon, montras progreson, povas esti nuligita, daŭrigas duone skribitan dosieron kaj kontrolas grandecojn kontraŭ la listo de la deponejo. Ŝlositaj deponejoj, kiuj postulas ensaluton, estas raportataj, ne ĉirkaŭiritaj. Provita nur kontraŭ loka testa servilo, ne kontraŭ Hugging Face mem.
- *Elekti dosierujon…* (apud la kampo de arkiva dosierujo, kaj *Elekti…* apud Agordoj > Modeloj) malfermas la propran dosierujdialogon de la sistemo (PowerShell en Windows, `osascript` en macOS, `zenity` aŭ `kdialog` en Linukso); se neniu ekzistas, oni diras tion al vi, kaj algluado de la vojo ankoraŭ funkcias. *Ŝargi modelojn el dosierujo* skanas la dosierujojn, kiujn vi aldonas, kaj tiujn sub ili kaj listigas ĉiun `.gguf` kaj modelan dosierujon. Ne provita sur reala labortablo.
- Limoj: corbul estas pli malrapida ol colibri sur tre grandaj modeloj, ne havas fluigon de fakuloj, kaj subtenas la familiojn, kiujn ĝia propra motoro realigas; se ĝi ne povas ŝargi la dosieron, la mesaĝo diras kial.

## Bildoj, sono, i-quants, RoBERTa (alpha.24)
Startataj mane per `corbul serve`: `--mmproj PROJEKCIILO.gguf` permesas bildojn en mesaĝoj (`image_url`, nur `data:` URI); `--whisper DOSIERUJO` servas `POST /v1/audio/transcriptions` (nur WAV); i-quant dosieroj (IQ1–IQ3) funkcias sur la procesoro; RoBERTa/XLM-RoBERTa dosierujoj funkcias kun `--encoder`. Kontrolitaj nur per malgrandaj sintezaj modeloj kaj referencaj vektoroj, neniam per vera dosiero.

## Rapide legi longan demandon (alpha.27)

Gemma 4 legas la demandon en pecoj ĝis 256 ĵetonoj: ĉiu pezmatrico estas legata unu fojon por peco, ne unu fojon por ĵetono. La skribado de la respondo daŭre okazas unu ĵetonon post alia. Nova en alpha.27: ĉe longa demando la aplikaĵo provas sur la unuaj pecoj kaj la grafikan karton kaj la procesoron, konservas la pli rapidan kaj malŝaltas la karton se ĝia respondo diferencas de tiu de la procesoro; `CORBUL_PREFILL_DEVICE=gpu` aŭ `=cpu` altrudas unu flankon. Kiom pli rapide tio estas sur reala komputilo, ankoraŭ ne estis mezurita.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mezuras, kiel rapide modelo legas kaj skribas en ĉi tiu komputilo. Sendu ĝian eligon kun raporto pri rapideco.

Post longa demando (768 ĵetonoj aŭ pli) corbul konservas la staton de la modelo en la dosierujo `state` de la datumoj de la aplikaĵo (aŭ en `--state-dir` / `CORBUL_STATE_DIR`; limo 2 GB, `--state-max`). Nova demando pri la sama teksto komenciĝas de tie anstataŭ relegi la tekston, ankaŭ post restartigo. Nur Gemma 4 kapablas fari tion. La dosierojn povas legi nur ilia posedanto kaj ili devenas el via teksto: forigu la dosierujon por forigi ilin. Kontrolpunkto estas konservata nur se la legado ĝis ĝi daŭris almenaŭ 5 sekundojn (`--state-min-secs`), por ke rapidaj tekstoj ne plenigu la diskon.
