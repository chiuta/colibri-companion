# Fasciculi contextus

Opus in textu factum iterum adhibere cum in alio prompt iterum apparet (solum motor corbul; clean-room, codex originalis).

Cache praefixi tantum feriit cum textus communis primus est. *Fasciculus* est cache KV unius textus solus computatus et in plutaeo servatus (repositorium instantaneorum signatum, LRU limitatum).

`compose` fasciculos alium post alium ponit: lineae copiantur et claves earum per differentiam positionis rotantur (exacte), deinde initium cuiusque fasciculi sequentis in fenestris crescentibus recomputatur donec mutatio linearum mensurata infra toleratiam cadat. Quaestio semper de novo computatur.

`tolerance = 0` omnia recomputat et aequat prefill plenum. Exempla cum stratis fenestrae labentis, cache eiectis vel cache acceleratorum recusantur et ad prefill ordinarium recidunt.

Non exacta donec reparata: status cum lineis immigratis `is_exact() == false` refert et numquam in discum scribitur.

Limites: motor colibri JustVugg cache exportare non potest, itaque hoc solum cum corbul operatur. In exemplis syntheticis parvis probatum; qualitas in veris exemplis nondum mensa est.

## Linea mandati

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` quemque fasciculum semel in plutaeum ponit, deinde fasciculis repositis quovis ordine utens respondet. `--check` etiam prefill plenum currit et differentiam notarum et tempus utriusque imprimit.

## Servitor

`corbul serve MODEL --packs DIR [--packs-cap 2g]` addit `POST /v1/packs/complete` cum `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Responsum habet `text`, `usage` et obiectum `packs` (qui textus iam in plutaeo erant, lineae copiatae, recomputatae, recentes et servatae, et mutatio ad quemque nexum mensa). Completio avida textus simplicis; nullum exemplar colloquii.

## In Colibri Companion

Cum documenta activata sunt, *Reuse earlier work* signa. Quisque locus repertus fasciculus fit fonte suo (non gradu) notatus, ita ut idem locus quocumque ordine iterum adhibeatur. Requirit corbul cum `--packs` incepto; cum quovis alio motore optio neglegitur et colloquium ordinarium currit. Responsum totum advenit, non verbum per verbum.
