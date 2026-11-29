# Tikjaripen le cache thaj pale-adaptisaripen le valorengo

`corbul kvfit MODEL --text FILE --question Q` merel so koštil te rakhes numa jekh kotor le rigengo le cache jekhe tekstosko (SnapKV alosarel len), le **pale-adaptisaripnaha le valorengo** so ačhen thaj bi leste.

E paluni `--window` tokens le tekstosko si zapisime sar probake phučipena. E valori le rigengo so ačhen si pale mišcarde o maj tikno so kerel te o attention pe lende te ovel jekh le vaš e probe, so del o attention pe sa e riga (jekh ridge least-squares ande dualo forma, `crates/engine/src/kvfit.rs`). I adaptacija khonikor ni šaj te ovel maj bišukar sar e uje valori *pe e probe*; te del butipen pe jekh phučipen so khonik ni probisardas, depandil katar o modeli thaj o teksto, thaj numa kada komanda, startisardi pe tiro modeli, phenel tut.

Opcije: `--budget 0.25` (kotor le rigengo so ačhen), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ramol o errori le adaptacijako pe e probe, i maj bari diferencija le jekhtone skorenge le pherdo cache thaj, te o jekhto token si jekh, thaj sode andar e jekhte tokens le javapiskere si jekh.

Limiturja: numa valori (e čabi len i pozicija thaj ačhen; o kilo le čhide rigengo ni si modelisardo), e layerurja le sliding window ačhen sar si, i adaptacija koštil vakti proporcionalo le rigenca × probe pe sako kopo. Phandli le pachetenca le kontekstosko katar atunči: dikh SHRINK-MAP.md (`--shrink`). Khanči ni merisardo pe jekh čačo modeli dži akana.

E pachetura le kontekstosko šaj te ovel vi thode pe raftu ande jekh paš le meriste: `corbul packs --pack-kv f16` thaj `corbul serve --packs-kv f16` (F16 zaokruženje pe sako riga), thaj kompresisarde bi našavipen: `--pack-compress`, `--packs-compress`.

Ande Colibri Companion: *Dokumentura → Pachetura le kontekstosko (corbul)* si les e opcije F16 thaj kompresija (hasnisarde kana startil corbul pale) thaj *Merin o tikjaripen le cache…*, so startil kada komanda pe o modeli so startil corbul (ladinel o modeli o dujto drom).
