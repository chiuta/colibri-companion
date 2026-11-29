# Fasces contracti et mappae cacheorum

Duae extensiones fascium contextus ([CONTEXT-PACKS.la.md](CONTEXT-PACKS.la.md), solum machina corbul; clean-room, codex originalis).

## Fasces contracti

Cum textus et quaestio simul in fenestram exemplaris non capiuntur, fasces recusantur. Cum contractione potius breviores fiunt: `corbul packs --shrink auto` (contrahe solum quantum opus est) vel `--shrink R` (semper pars `R` retineatur, 0.1 ad 1 linearum cuiusque fascis). Idem valet pro agro `"shrink": "auto"` (vel numero) in `/v1/packs/complete`; responsum tum recenset quid contractum sit (`"shrunk"`).

Quomodo: ultimi `--shrink-window` tokens fascis (ex defectu 16) iterum leguntur et de lineis retinendis suffragantur (SnapKV); primae lineae semper retinentur (attentio ibi congregatur); valores qui manent refinguntur ([KV-FIT.la.md](KV-FIT.la.md); `--no-refit` hoc exstinguit). Claves retentae deinde ad positiones novorum locorum suorum rotantur, itaque fascis fit *exacte cacheum textus sui contracti*: inseri et reparari potest sicut quivis alius fascis, et cum reparatione plena responsum aequale est praefillationi simplici textus contracti. Primi `--shrink-skip` textus (ex defectu 1, plerumque instructiones) integri relinquuntur. Contractio fit cum fasces componuntur; pluteus fasces plenos servat.

In Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Limites: informatio amittitur, quantum ex exemplari et textu pendet (mensura cum `corbul kvfit` vel fenestra *Measure cache shrinking…*); exemplaria cum stratis fenestrae labentis, cachea Q8 et cachea acceleratorum recusantur; si textus ne cum omni textu contrahibili remoto quidem capiuntur, petitio deficit. Adhuc solum in exemplaribus fortuitis minimis probatum.

## Mappae cacheorum inter exemplaria diversa

Fascis ab uno exemplari scriptus alteri inutilis est. Si duo tokenizatorem communem habent, lineae cacheorum eorum pro *eisdem tokens* inter se referri possunt: `corbul map-fit SRC DST --text FILE --out MAP` textum cum ambobus exemplaribus legit et, per stratum, mappam linearem (minimi quadrati cum ridge, cum medio) ex lineis clavium et valorum SRC ad lineas DST aptat. Claves sine positione comparantur (ad 0 retro rotatae et in ingressu iterum rotatae), itaque tabulae rotatoriae et magnitudines capitum differre possunt; strata per profunditatem relativam copulantur. Imprimit errorem in lineis extra aptationem retentis iuxta errorem medium coniectandi, et monet si mappa non melior est.

`corbul map-check SRC DST --map MAP --text FILE --question Q` textum in duos fasces a SRC scriptos dividit, eos per mappam in DST affert et tribus modis respondet: praefillatio plena propria DST (veritas), cacheum mappatum cum reparatione usitata (`--tolerance`, ex defectu 0.02) et cacheum mappatum sine reparatione. Imprimit lineas iterum computatas et quantum quodque responsum a veritate distet.

Linea mappata est solum coniectura: lineae importatae ut approximatae notantur, et reparatio tot iterum computat quot opus est (omnes cum tolerantia 0, quod praefillationi simplici aequatur). Mappa mala igitur tempus constat, numquam correctionem. Punctum ingressus bibliothecae est `ctxpack::compose_mapped`.

Limites: tokenizatores idem id dare debent (verificatur, alioquin nihil aptatur); mappa pro uno pari exemplarium est (impressiones digitales verificantur); magnitudo eius est `kd × kd' × layers × 8` bytes; aptatio lineas calibrationis in memoria tenet (`--rows`, ex defectu 1024). Mappa linearis inter cachea exemplarium non cognatorum bene malum esse potest; num pro pari tuo prosit solum mensurari potest. Nondum in servitore neque in Companion est, et nihil in pari exemplarium vero mensuratum est.
