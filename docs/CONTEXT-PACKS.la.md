# Fasces contextus

Opus in textu factum reutere cum in alia rogatione iterum apparet (solum machina corbul; clean-room, codex originalis).

Cacheum praefixi solum feriet cum textus communis primus est. *Fascis* est cacheum KV unius textus solius computatum et in pluteo servatum (copia instantaneorum signata, LRU limitata).

`compose` fasces alium post alium ponit: lineae exscribuntur et claves earum differentia positionis rotantur (exacte), deinde initium cuiusque fascis sequentis in fenestris crescentibus iterum computatur donec mutatio linearum mensurata sub tolerantiam cadit. Quaestio semper de novo computatur.

`tolerance = 0` omnia iterum computat et plenae praefillationi aequatur. Exemplaria cum stratis fenestrae labentis, cachea eiecta vel cachea acceleratorum recusantur et ad praefillationem ordinariam recidunt.

Non exactum donec reparatum est: status cum lineis translatis `is_exact() == false` refert et numquam in discum scribitur.

Limites: machina colibri a JustVugg cachea exportare non potest, itaque hoc solum cum corbul operatur. In parvis exemplaribus syntheticis probatum; qualitas in exemplaribus veris nondum mensurata est.

## Linea imperativa

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` quemque fasciculum semel in pluteum ponit, deinde fascibus servatis quovis ordine utens respondet. `--check` etiam praefillationem plenam curret et differentiam notarum et tempus utriusque imprimit.

## Servitor

`corbul serve MODEL --packs DIR [--packs-cap 2g]` addit `POST /v1/packs/complete` cum `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Responsum habet `text`, `usage` et obiectum `packs` (qui textus iam in pluteo erant, lineae exscriptae, iterum computatae, novae et servatae, et mutatio ad quamque coniunctionem mensurata). Completio avida textus simplicis; nullum exemplar colloquii.

## In Colibri Companion

Cum documenta accensa sunt, signa *Reuse earlier work*. Quisque locus receptus fit fascis fonte suo (non gradu) inscriptus, ita ut idem locus quovis ordine reutatur. Requirit corbul cum `--packs` incepto; cum alia machina optio ignoratur et colloquium ordinarium currit. Responsum totum advenit, non verbum post verbum.
