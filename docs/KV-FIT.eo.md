# Ŝrumpigo de la kaŝmemoro kaj reĝustigo de la valoroj

`corbul kvfit MODEL --text FILE --question Q` mezuras, kion kostas konservi nur frakcion de la kaŝmemoraj vicoj de teksto (SnapKV elektas ilin), kun kaj sen **reĝustigo de la valoroj**, kiuj restas.

La lastaj `--window` ĵetonoj de la teksto estas registritaj kiel provaj demandoj. La valoroj de la konservitaj vicoj tiam estas movataj plej malmulte tiel, ke atento super ili egalu, sur la provoj, tion, kion donis atento super ĉiuj vicoj (kresta malplej-kvadrata metodo en duala formo, `crates/engine/src/kvfit.rs`). La alĝustigo neniam povas esti pli malbona ol la simplaj valoroj *sur la provoj*; ĉu ĝi helpas ĉe demando, kiun neniu provis, dependas de la modelo kaj la teksto, kaj nur ĉi tiu komando, ruligita sur via modelo, tion diras.

Opcioj: `--budget 0.25` (frakcio de konservitaj vicoj), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ĝi presas la alĝustigan eraron sur la provoj, la plej grandan diferencon de la unuaj poentoj kontraŭ la plena kaŝmemoro, ĉu la unua ĵetono akordas kaj kiom el la unuaj ĵetonoj de la respondo akordas.

Limoj: nur valoroj (ŝlosiloj portas la pozicion kaj restas; la pezo de forĵetitaj vicoj ne estas modelata), tavoloj de glitfenestro restas kiel ili estas, la alĝustigo kostas tempon proporcie al vicoj × provoj por kapo. Ekde tiam kunigita kun kuntekstaj pakoj: vidu SHRINK-MAP.md (`--shrink`). Nenio ankoraŭ mezurita sur reala modelo.

Kuntekstaj pakoj povas ankaŭ esti breto-konservataj en duona grando: `corbul packs --pack-kv f16` kaj `corbul serve --packs-kv f16` (rondigo F16 sur ĉiu vico), kaj densigataj sen perdo: `--pack-compress`, `--packs-compress`.

En Colibri Companion: *Documents → Context packs (corbul)* havas la opciojn F16 kaj densigo (aplikataj la sekvan fojon, kiam corbul startas) kaj *Measure cache shrinking…*, kiu ruligas ĉi tiun komandon sur la modelo, kiun corbul ruligas (ĝi ŝargas la modelon duan fojon).
