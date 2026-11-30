# Context packs

Folosin pale e buti kerdi pe jekh lilvaro kana avel pale ande jekh aver prompt (numa le corbul motoreske; clean-room, nevo kodo).

Jekh prefix cache del rezultato numa kana o lilvaro save si jekhetane avel angluno. Jekh *pack* si o KV cache jekhe lilvareskoro kalkulimo korkoro thaj ačhado pe jekh polica (jekh signime snapshot store le LRU limitasa).

`compose` čhivel e pakete jekh palal aver: e rindura si kopiime thaj lengere keys si rotime le diferencia le poziciake (ćaćo), atunči o začetko sako maj palutne paketoskoro si kalkulimo pale ande bariarde prozora dži kana e ćhindi paruvipe le rinduronge peles tele jekh tolerancia. E puči si sagda kalkulime nevo.

`tolerance = 0` kalkulil sa pale thaj si jekh le sasto prefill. E modelura le sliding-window layer-enca, evicted cache-ura vaj accelerator cache-ura si odhivde thaj džan pale ke jekh normalo prefill.

Na si ćaćo dži kana na si ladžo: jekh state le anade rindurenca phenel `is_exact() == false` thaj ni kana na ramolpe pe disko.

Limiti: o colibri motor le JustVugg na šaj te eksportinel cache-ura, aleske kado kerel buti numa le corbul. Probime pe tikne sintetike modelura; e kvalitate pe ćaće modelura na si ćhindi dži akana.

## Komanda

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` thovel sako fișieri jekhvar pe polica, atunči del rezposta le ačhade paketenca ande sako rendo. `--check` ćelel ni jekh sasto prefill thaj ćhinel e diferencia le score-urengiri thaj o vaxt sakone.

## Serveri

`corbul serve MODEL --packs DIR [--packs-cap 2g]` thovel `POST /v1/packs/complete` le `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. E rezposta si le `text`, `usage` thaj jekh `packs` objekto (save lilvara sas dži akana pe polica, rindura kopiime, kalkulime pale, nevo thaj ačhade, thaj e paruvipe ćhindo pe sako phandlipe). Sade lilvaro greedy completion; bi chat template.

## Ande Colibri Companion

Kana e dokumenti si ćelde, markin *Reuse earlier work*. Sako kotor arakhlo avel jekh paketo le anavesa katar peskri sursa (na pala peskro than), aleske o isto kotor si folosime pale ande sako rendo. Kamel te si startime corbul le `--packs`; le sako aver motor o setingo si na dikhlo thaj ćelel o normalo chat. E rezposta avel sasti, na lav pala lav.
