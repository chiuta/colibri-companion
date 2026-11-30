# Kuntekstaj pakoj

Reuzi la laboron faritan sur teksto, kiam ĝi aperas denove en alia prompto (nur motoro corbul; sendependa realigo, originala kodo).

Prefiksa kaŝmemoro sukcesas nur kiam la komuna teksto venas unue. *Pako* estas la KV-kaŝmemoro de unu teksto kalkulita sole kaj konservita sur breto (subskribita, LRU-limigita momentkopia konservejo).

`compose` metas pakojn unu post alia: vicoj estas kopiataj kaj iliaj ŝlosiloj rotaciataj laŭ la pozicia diferenco (ekzakte), poste la komenco de ĉiu posta pako estas rekalkulata en kreskantaj fenestroj, ĝis la mezurita ŝanĝo de la vicoj falas sub toleremon. La demando ĉiam estas kalkulata denove.

`tolerance = 0` rekalkulas ĉion kaj egalas plenan antaŭplenigon (prefill). Modeloj kun tavoloj de glitfenestro, elpelitaj kaŝmemoroj aŭ kaŝmemoroj de akcelilo estas rifuzataj kaj revenas al ordinara antaŭplenigo.

Ne ekzakta ĝis riparita: stato kun enmovitaj vicoj raportas `is_exact() == false` kaj neniam estas skribata sur diskon.

Limoj: la motoro colibri de JustVugg ne povas eksporti kaŝmemorojn, do tio funkcias nur kun corbul. Provita sur etaj sintezaj modeloj; kvalito sur realaj modeloj ankoraŭ ne estas mezurita.

## Komandlinio

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` breto-konservas ĉiun dosieron unufoje, poste respondas uzante la konservitajn pakojn en iu ajn ordo. `--check` ankaŭ ruligas plenan antaŭplenigon kaj presas la poentan diferencon kaj la tempon de ĉiu.

## Servilo

`corbul serve MODEL --packs DIR [--packs-cap 2g]` aldonas `POST /v1/packs/complete` kun `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. La respondo havas `text`, `usage` kaj objekton `packs` (kiuj tekstoj jam estis breto-konservitaj, vicoj kopiitaj, rekalkulitaj, freŝaj kaj konservitaj, kaj la ŝanĝo mezurita ĉe ĉiu junto). Simpla teksta avida kompletigo; neniu babila ŝablono.

## En Colibri Companion

Kun dokumentoj ŝaltitaj, marku *Reuse earlier work*. Ĉiu reakirita trairejo fariĝas pako etikedita per sia fonto (ne per sia rango), tiel ke la sama trairejo estas reuzata kiel ajn la ordo. Ĝi bezonas corbul startitan per `--packs`; kun ĉiu alia motoro la agordo estas ignorata kaj la ordinara babilo funkcias. La respondo alvenas tuta, ne vorto post vorto.
