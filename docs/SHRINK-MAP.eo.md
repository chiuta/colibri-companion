# Ŝrumpigitaj pakoj kaj kaŝmemoraj mapoj

Du etendaĵoj de la kuntekstaj pakoj ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), nur motoro corbul; sendependa realigo, originala kodo).

## Ŝrumpigitaj pakoj

Kiam la tekstoj kaj la demando kune ne enkapas en la fenestron de la modelo, pakoj estas rifuzataj. Kun ŝrumpigo ili anstataŭe estas mallongigataj: `corbul packs --shrink auto` (ŝrumpigi nur tiom, kiom necesas) aŭ `--shrink R` (ĉiam konservi ĉirkaŭ la frakcion `R`, 0.1 ĝis 1 de la vicoj de ĉiu pako). Same validas por la kampo `"shrink": "auto"` (aŭ nombro) de `/v1/packs/complete`; la respondo tiam listigas, kio estis ŝrumpigita (`"shrunk"`).

Kiel: la lastaj `--shrink-window` ĵetonoj de pako (defaŭlte 16) estas relegataj kaj voĉdonas por la vicoj konservotaj (SnapKV); la unuaj vicoj ĉiam estas konservataj (tie amasiĝas atento); la restantaj valoroj estas reĝustigataj ([KV-FIT.md](KV-FIT.md); `--no-refit` malŝaltas tion). La konservitaj ŝlosiloj poste estas rotaciataj al la pozicioj de siaj novaj lokoj, tiel ke la pako fariĝas *ĝuste la kaŝmemoro de sia mallongigita teksto*: ĝi povas esti kunligita kaj riparita kiel ajna alia pako, kaj kun plena ripara la respondo egalas al simpla antaŭplenigo (prefill) de la mallongigita teksto. La unuaj `--shrink-skip` tekstoj (defaŭlte 1, normale la instrukcioj) restas tutaj. Ŝrumpigo okazas kiam la pakoj estas kunmetataj; la breto konservas la plenajn pakojn.

En Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Limoj: informo perdiĝas, kiom depende de la modelo kaj la teksto (mezuru ĝin per `corbul kvfit` aŭ per la fenestro *Measure cache shrinking…*); modeloj kun tavoloj de glitfenestro, kaŝmemoroj Q8 kaj kaŝmemoroj de akcelilo estas rifuzataj; se la tekstoj ne enkapas eĉ post forigo de ĉiu ŝrumpigebla teksto, la peto malsukcesas. Ĝis nun provita nur sur etaj hazardaj modeloj.

## Kaŝmemoraj mapoj inter malsamaj modeloj

Pako skribita de unu modelo estas senutila por alia. Se la du kunhavas tokenizilon, iliaj kaŝmemoraj vicoj por la *samaj ĵetonoj* povas esti rilatigitaj: `corbul map-fit SRC DST --text FILE --out MAP` legas la tekston per ambaŭ modeloj kaj, laŭ tavolo, alĝustigas linearan mapon (kresta malplej-kvadrata metodo, kun la meznombro) de la ŝlosilaj kaj valoraj vicoj de SRC al tiuj de DST. Ŝlosiloj estas komparataj sen sia pozicio (rotaciitaj reen al 0 kaj re-rotaciitaj dum enigo), do rotaciaj tabeloj kaj kapaj grandoj povas diferenci; tavoloj estas parigataj laŭ relativa profundo. Ĝi presas la eraron sur vicoj ekster la alĝustigo apud la eraro de diveno de la meznombro, kaj avertas, se la mapo ne estas pli bona.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dividas la tekston en du pakojn skribitajn de SRC, enportas ilin en DST tra la mapo kaj respondas tri manierojn: la propra plena antaŭplenigo de DST (la vero), la mapita kaŝmemoro kun la kutima ripara (`--tolerance`, defaŭlte 0.02) kaj la mapita kaŝmemoro sen ripara. Ĝi presas la rekalkulitajn vicojn kaj kiom malproksime ĉiu respondo estas de la vero.

Mapita vico estas nur diveno: enportitaj vicoj estas markitaj proksimumaj, kaj la ripara rekalkulas tiom, kiom necesas (ĉiujn, kun toleremo 0, kio egalas al simpla antaŭplenigo). Malbona mapo do kostas tempon, neniam ĝustecon. La biblioteka enirpunkto estas `ctxpack::compose_mapped`.

Limoj: la tokeniziloj devas doni identajn identigilojn (kontrolate, alie nenio estas alĝustigata); la mapo validas por unu paro de modeloj (fingropremoj estas kontrolataj); ĝia grando estas `kd × kd' × layers × 8` bajtoj; la alĝustigo tenas la kalibrajn vicojn en memoro (`--rows`, defaŭlte 1024). Linea mapo inter kaŝmemoroj de senrilataj modeloj povas esti malbona; ĉu ĝi utilas por via paro, eblas nur mezuri. Ĝi ankoraŭ ne estas en la servilo nek en la Companion, kaj nenio estis mezurita sur reala paro de modeloj.
