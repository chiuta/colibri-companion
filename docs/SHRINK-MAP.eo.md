# Ŝrumpigitaj pakoj kaj mapoj de kaŝmemoro

Du etendaĵoj de la kuntekstaj pakoj ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), nur motoro corbul; clean-room, originala kodo).

## Ŝrumpigitaj pakoj

Kiam la tekstoj kaj la demando kune ne enpasas en la fenestron de la modelo, pakoj estas rifuzataj. Kun ŝrumpigo ili estas anstataŭe mallongigataj: `corbul packs --shrink auto` (ŝrumpigi nur tiom, kiom necesas) aŭ `--shrink R` (ĉiam teni ĉirkaŭ la frakcion `R`, 0,1 ĝis 1 de la vicoj de ĉiu pako). Same validas por la kampo `"shrink": "auto"` (aŭ nombro) de `/v1/packs/complete`; la respondo tiam listigas, kio estis ŝrumpigita (`"shrunk"`).

Kiel: la lastaj `--shrink-window` tokens de pako (implicite 16) estas relegataj kaj voĉdonas por la vicoj tenotaj (SnapKV); la unuaj vicoj ĉiam estas tenataj (atento amasiĝas tie); la valoroj, kiuj restas, estas readaptataj ([KV-FIT.md](KV-FIT.md); `--no-refit` malŝaltas tion). La tenitaj ŝlosiloj estas poste rotaciataj al la pozicioj de iliaj novaj lokoj, do la pako fariĝas *ĝuste la kaŝmemoro de sia mallongigita teksto*: ĝi povas esti kunligita kaj riparata kiel ajna alia pako, kaj kun plena riparo la respondo egalas simplan prefill de la mallongigita teksto. La unuaj `--shrink-skip` tekstoj (implicite 1, normale la instrukcioj) restas tutaj. Ŝrumpigo okazas kiam la pakoj estas kunmetataj; la breto konservas la plenajn pakojn.

En Colibri Companion: *Dokumentoj → Kuntekstaj pakoj (corbul)* → *Ŝrumpigi tekstojn, kiuj estas tro longaj*.

Limoj: informo perdiĝas, kiom multe dependas de la modelo kaj la teksto (mezuru ĝin per `corbul kvfit` aŭ la fenestro *Mezuri ŝrumpigon de kaŝmemoro…*); modeloj kun tavoloj de glitfenestro, Q8-kaŝmemoroj kaj kaŝmemoroj de akcelilo estas rifuzataj; se la tekstoj ne enpasas eĉ kun ĉiu ŝrumpigebla teksto forigita, la peto malsukcesas. Ĝis nun provita nur sur etaj hazardaj modeloj.

## Mapoj de kaŝmemoro inter malsamaj modeloj

Pako skribita de unu modelo estas senutila por alia. Se la du havas komunan tokenigilon, iliaj kaŝmemoraj vicoj por la *samaj tokens* povas esti rilatigitaj: `corbul map-fit SRC DST --text FILE --out MAP` legas la tekston per ambaŭ modeloj kaj adaptas, po tavolo, linearan mapon (krestoj-minimumkvadrata metodo, kun la mezumo) de la ŝlosilaj kaj valoraj vicoj de SRC al tiuj de DST. Ŝlosiloj estas komparataj sen sia pozicio (rotaciitaj reen al 0 kaj rerotaciitaj dum enigo), do rotaciaj tabloj kaj grandecoj de kapoj povas malsami; tavoloj estas parigitaj laŭ relativa profundo. Ĝi presas la eraron sur vicoj ekster la adapto apud la eraro de diveno de la mezumo, kaj avertas, se la mapo ne estas pli bona.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dividas la tekston en du pakojn skribitajn de SRC, enportas ilin en DST tra la mapo kaj respondas tri manierojn: la propra plena prefill de DST (la vero), la mapita kaŝmemoro kun la kutima riparo (`--tolerance`, implicite 0.02) kaj la mapita kaŝmemoro sen riparo. Ĝi presas la rekalkulitajn vicojn kaj kiom malproksime ĉiu respondo estas de la vero.

Mapita vico estas nur diveno: enportitaj vicoj estas markitaj kiel proksimumaj, kaj la riparo rekalkulas tiom, kiom necesas (ĉiujn kun tolerance 0, kio egalas simplan prefill). Malbona mapo do kostas tempon, neniam ĝustecon. La biblioteka enirpunkto estas `ctxpack::compose_mapped`.

Limoj: la tokenigiloj devas doni identajn id (kontrolite, alie nenio estas adaptata); la mapo validas por unu paro de modeloj (fingrospuroj estas kontrolataj); ĝia grandeco estas `kd × kd' × layers × 8` bajtoj; la adapto tenas la kalibrajn vicojn en memoro (`--rows`, implicite 1024). Lineara mapo inter la kaŝmemoroj de senrilataj modeloj povas esti malbona; ĉu ĝi indas por via paro, eblas nur mezuri. Ĝi ankoraŭ ne estas en la servilo nek en Companion, kaj nenio estis mezurita sur reala paro de modeloj.
