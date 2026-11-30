# Te ciknaras o cache thaj te potrivinas e valuri

`corbul kvfit MODEL --text FILE --question Q` ćhinel so kerel te ačhaves numa jekh kotor katar e cache rindura le lilvaresko (SnapKV alosarel len), le **potrivime valuri** save ačhen thaj bi lende.

E palutne `--window` tokenura le lilvaresko si ramome sar probe queries. E valuri le ačhade rinduronge si pale miškide o maj tikno so kerel te avel e attention pe lende jekh, pe probe-i, le kodoleja so dija e attention pe sa e rindura (jekh ridge least-squares ande e dual forma, `crates/engine/src/kvfit.rs`). O fit ni kana na si maj bilašo sar e sade valuri *pe e probe-i*; te del buti pe jekh puči so khonik na probinda, dependinel katar o model thaj o lilvaro, thaj numa kodo komanda, ćelo pe tiro model, phenel tuke.

Opcie: `--budget 0.25` (kotor le ačhade rinduronge), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ćhinel e greša le fit-esko pe e probe-i, e maj bari diferencia le angluneskere scorurenge katar o sasto cache, te o angluno token si jekh thaj sode katar e angluna tokenura le rezposta si jekh.

Limiti: numa valuri (e keys len e pozicia thaj ačhen; o zor le ćhidone rinduronge na si modelime), e sliding-window layer-a ačhen sar si, o fit ćhinel vaxt pala rindura × probe-i pala sako head. Phandlo le context paketenca maj palal: dikh SHRINK-MAP.md (`--shrink`). Khanči na si ćhindo pe jekh ćaćo model dži akana.

E context pakete šaj te ačhen ni ande jekh jarim baripa: `corbul packs --pack-kv f16` thaj `corbul serve --packs-kv f16` (F16 rotunjipe pe sako rindo), thaj te si stisnime bi xasaripe: `--pack-compress`, `--packs-compress`.

Ande Colibri Companion: *Documents → Context packs (corbul)* le opcie F16 thaj stisnipe (ćelen kana startinel corbul e aver vari) thaj *Measure cache shrinking…*, save ćelel kado komanda pe o model save corbul ćelel (ladinel o model dujto vari).
