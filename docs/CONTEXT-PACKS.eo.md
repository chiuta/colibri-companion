# Kuntekstaj pakoj

Reuzu la laboron faritan pri teksto, kiam ĝi aperas denove en alia prompto (nur motoro corbul; clean-room, originala kodo).

Prefiksa kaŝmemoro sukcesas nur kiam la komuna teksto venas unue. *Pako* estas la KV-kaŝmemoro de unu teksto kalkulita sole kaj konservita sur breto (subskribita deponejo de momentbildoj kun LRU-limo).

`compose` metas pakojn unu post alia: vicoj estas kopiataj kaj iliaj ŝlosiloj rotaciataj laŭ la diferenco de pozicio (ĝuste), poste la komenco de ĉiu posta pako estas rekalkulata en kreskantaj fenestroj, ĝis la mezurita ŝanĝo de la vicoj falas sub toleremon. La demando ĉiam estas kalkulata denove.

`tolerance = 0` rekalkulas ĉion kaj egalas plenan prefill. Modeloj kun tavoloj de glitfenestro, elpelitaj kaŝmemoroj aŭ kaŝmemoroj de akcelilo estas rifuzataj kaj reiras al ordinara prefill.

Ne ĝusta ĝis riparo: stato kun enmovitaj vicoj raportas `is_exact() == false` kaj neniam estas skribata al disko.

Limoj: la motoro colibri de JustVugg ne povas eksporti kaŝmemorojn, do ĉi tio funkcias nur kun corbul. Provita sur malgrandaj sintezaj modeloj; kvalito sur realaj modeloj ankoraŭ ne estas mezurita.

## Komandlinio

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` metas ĉiun dosieron unufoje sur la breton, poste respondas per la konservitaj pakoj en ajna ordo. `--check` ankaŭ rulas plenan prefill kaj presas la diferencon de poentoj kaj la tempon de ĉiu.

## Servilo

`corbul serve MODEL --packs DIR [--packs-cap 2g]` aldonas `POST /v1/packs/complete` kun `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. La respondo havas `text`, `usage` kaj objekton `packs` (kiuj tekstoj jam estis surbretitaj, vicoj kopiitaj, rekalkulitaj, freŝaj kaj konservitaj, kaj la ŝanĝo mezurita ĉe ĉiu kunligo). Simpla teksta avida kompletigo; sen babila ŝablono.

## En Colibri Companion

Kun ŝaltitaj dokumentoj, marku *Reuzi pli fruan laboron*. Ĉiu retrovita pasaĵo fariĝas pako etikedita per sia fonto (ne per sia rango), do la sama pasaĵo estas reuzata en ajna ordo. Ĝi bezonas corbul startigitan per `--packs`; kun ajna alia motoro la agordo estas ignorata kaj la ordinara babilo funkcias. La respondo venas tuta, ne vorto post vorto.
