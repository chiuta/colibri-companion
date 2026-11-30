# Fasciculi contracti et mappae cache

Duae extensiones fasciculorum contextus ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), solum motor corbul; clean-room, codex originalis).

## Fasciculi contracti

Cum textus et quaestio simul in fenestram exempli non capiuntur, fasciculi recusantur. Cum contractione potius breviantur: `corbul packs --shrink auto` (tantum quantum opus est contrahere) vel `--shrink R` (semper circiter partem `R` servare, 0.1 ad 1 linearum cuiusque fasciculi). Idem valet pro campo `"shrink": "auto"` (vel numero) in `/v1/packs/complete`; responsum tunc enumerat quid contractum sit (`"shrunk"`).

Quomodo: ultimae `--shrink-window` tokena fasciculi (praesumptum 16) relegantur et pro lineis servandis suffragantur (SnapKV); primae lineae semper servantur (attentio ibi congeritur); valores qui manent refittantur ([KV-FIT.md](KV-FIT.md); `--no-refit` hoc exstinguit). Claves servatae deinde ad positiones novorum locorum suorum rotantur, ita ut fasciculus fiat *exacte cache sui textus breviati*: inseri et reparari potest ut quivis alius fasciculus, et cum reparatione plena responsum aequat prefill simplex textus breviati. Primi `--shrink-skip` textus (praesumptum 1, plerumque instructiones) integri relinquuntur. Contractio fit cum fasciculi componuntur; pluteus fasciculos plenos servat.

In Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Limites: informatio perditur, quantum pro exemplo et textu variat (mensura per `corbul kvfit` vel fenestram *Measure cache shrinking…*); exempla cum stratis fenestrae labentis, cache Q8 et cache acceleratorum recusantur; si textus ne remotis quidem omnibus textibus contrahibilibus capiuntur, petitio deficit. Adhuc solum in exemplis parvis fortuitis probatum.

## Mappae cache inter exempla diversa

Fasciculus ab uno exemplo scriptus alteri inutilis est. Si duo tokenizerem communem habent, lineae cache eorum pro *iisdem tokenis* inter se referri possunt: `corbul map-fit SRC DST --text FILE --out MAP` textum cum ambobus exemplis legit et per stratum mappam linearem (minima quadrata ridge, cum medio) a lineis clavium et valorum SRC ad DST aptat. Claves sine positione comparantur (ad 0 retro rotatae et in ingressu iterum rotatae), ita ut tabulae rotariae et magnitudines capitum differre possint; strata per profunditatem relativam copulantur. Errorem in lineis extra aptationem retentis iuxta errorem coniecturae mediae imprimit, et monet si mappa non melior est.

`corbul map-check SRC DST --map MAP --text FILE --question Q` textum in duos fasciculos a SRC scriptos dividit, eos per mappam in DST inducit et tribus modis respondet: prefill plenum ipsius DST (veritas), cache mappatum cum reparatione solita (`--tolerance`, praesumptum 0.02) et cache mappatum sine reparatione. Lineas recomputatas imprimit et quantum quodque responsum a veritate distet.

Linea mappata tantum coniectura est: lineae importatae ut approximatae notantur, et reparatio tot recomputat quot opus est (omnes cum tolerantia 0, quod aequat prefill simplex). Mappa mala igitur tempus constat, numquam correctionem. Punctum ingressus bibliothecae est `ctxpack::compose_mapped`.

Limites: tokenizeri idem id reddere debent (inspicitur, alioquin nihil aptatur); mappa uni pari exemplorum est (digiti inspiciuntur); magnitudo eius est `kd × kd' × layers × 8` bytes; aptatio lineas calibrationis in memoria tenet (`--rows`, praesumptum 1024). Mappa linearis inter cache exemplorum non cognatorum bene mala esse potest; utrum tuo pari prosit sola mensura dici potest. Nondum in servitore nec in Companion est, et nihil in vero pari exemplorum mensum est.
