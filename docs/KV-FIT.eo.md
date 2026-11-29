# Ŝrumpigo de la kaŝmemoro kaj readaptado de la valoroj

`corbul kvfit MODEL --text FILE --question Q` mezuras, kiom kostas teni nur frakcion de la vicoj de la kaŝmemoro de teksto (SnapKV elektas ilin), kun kaj sen **readaptado de la valoroj**, kiuj restas.

La lastaj `--window` tokens de la teksto estas registritaj kiel sondaj demandoj. La valoroj de la tenitaj vicoj estas poste movitaj kiel eble malplej tiel, ke atento super ili egalu, sur la sondoj, tion, kion donis atento super ĉiuj vicoj (krestoj-minimumkvadrata metodo en duobla formo, `crates/engine/src/kvfit.rs`). La adapto neniam povas esti pli malbona ol la simplaj valoroj *sur la sondoj*; ĉu ĝi helpas pri demando, kiun neniu sondis, dependas de la modelo kaj la teksto, kaj nur ĉi tiu komando, rulita sur via modelo, diras tion al vi.

Opcioj: `--budget 0.25` (frakcio de tenitaj vicoj), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ĝi presas la eraron de la adapto sur la sondoj, la plej grandan diferencon de la unuaj poentoj kontraŭ la plena kaŝmemoro, ĉu la unua token konsentas kaj kiom el la unuaj tokens de la respondo konsentas.

Limoj: nur valoroj (ŝlosiloj portas la pozicion kaj restas; la pezo de forĵetitaj vicoj ne estas modelata), tavoloj de glitfenestro restas kiaj ili estas, la adapto kostas tempon proporcie al vicoj × sondoj por kapo. Ekde tiam kunigita al kuntekstaj pakoj: vidu SHRINK-MAP.md (`--shrink`). Nenio ankoraŭ mezurita sur reala modelo.

Kuntekstaj pakoj ankaŭ povas esti surbretitaj en duona grandeco: `corbul packs --pack-kv f16` kaj `corbul serve --packs-kv f16` (F16-rondigo sur ĉiu vico), kaj densigitaj sen perdo: `--pack-compress`, `--packs-compress`.

En Colibri Companion: *Dokumentoj → Kuntekstaj pakoj (corbul)* havas la opciojn F16 kaj densigo (aplikataj la sekvan fojon, kiam corbul startas) kaj *Mezuri ŝrumpigon de kaŝmemoro…*, kiu rulas ĉi tiun komandon sur la modelo, kiun corbul rulas (ĝi ŝargas la modelon duan fojon).
