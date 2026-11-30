# Cache contrahere et valores refittare

`corbul kvfit MODEL --text FILE --question Q` mensurat quid constet partem tantum linearum cache textus servare (SnapKV eas eligit), cum **refittatione valorum** qui manent et sine ea.

Ultima `--window` tokena textus ut quaestiones probationis notantur. Valores linearum servatarum deinde minime moventur ut attentio super eas, in probis, aequet id quod attentio super omnes lineas dedit (ridge least-squares in forma duali, `crates/engine/src/kvfit.rs`). Aptatio numquam peior esse potest quam valores simplices *in probis*; utrum in quaestione quam nemo probavit iuvet ab exemplo et textu pendet, et solum hoc mandatum, in tuo exemplo cursum, id dicit.

Optiones: `--budget 0.25` (pars linearum servata), `--window 16`, `--ridge 0.01`, `--max-new 32`. Imprimit errorem aptationis in probis, maximam differentiam primarum notarum contra cache plenum, utrum primum tokenum congruat et quot primorum tokenorum responsi congruant.

Limites: solum valores (claves positionem ferunt et manent; pondus linearum omissarum non exemplatur), strata fenestrae labentis ut sunt relinquuntur, aptatio tempus constat proportione linearum × probarum per caput. Postea cum fasciculis contextus coniunctum: vide SHRINK-MAP.md (`--shrink`). Nihil in vero exemplo adhuc mensum.

Fasciculi contextus etiam dimidia magnitudine reponi possunt: `corbul packs --pack-kv f16` et `corbul serve --packs-kv f16` (rotundatio F16 in omni linea), et sine damno comprimi: `--pack-compress`, `--packs-compress`.

In Colibri Companion: *Documents → Context packs (corbul)* optiones F16 et compressionis habet (proxima vice qua corbul incipit applicatae) et *Measure cache shrinking…*, quod hoc mandatum in exemplo quod corbul currit exsequitur (exemplum iterum onerat).
