# Skupljanje predmemorije i ponovno prilagođavanje vrijednosti

`corbul kvfit MODEL --text FILE --question Q` mjeri što košta zadržati samo dio redaka predmemorije teksta (biraju ih SnapKV), sa i bez **ponovnog prilagođavanja vrijednosti** koje ostaju.

Zadnjih `--window` tokena teksta bilježi se kao probni upiti. Vrijednosti zadržanih redaka zatim se pomiču najmanje što je potrebno da pažnja nad njima bude jednaka, na probama, onome što je dala pažnja nad svim recima (ridge najmanji kvadrati u dualnom obliku, `crates/engine/src/kvfit.rs`). Prilagodba nikada ne može biti lošija od običnih vrijednosti *na probama*; pomaže li na pitanju koje nitko nije probao, ovisi o modelu i tekstu, a to govori samo ova naredba pokrenuta na vašem modelu.

Opcije: `--budget 0.25` (udio zadržanih redaka), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ispisuje pogrešku prilagodbe na probama, najveću razliku prvih rezultata prema punoj predmemoriji, slaže li se prvi token i koliko se prvih tokena odgovora slaže.

Ograničenja: samo vrijednosti (ključevi nose položaj i ostaju; težina odbačenih redaka nije modelirana), slojevi s kliznim prozorom ostavljaju se kakvi jesu, prilagodba košta vrijeme razmjerno recima × probama po glavi. Od tada spojeno s paketima konteksta: vidi SHRINK-MAP.md (`--shrink`). Još ništa nije izmjereno na pravom modelu.

Paketi konteksta mogu se i odlagati upola manji: `corbul packs --pack-kv f16` i `corbul serve --packs-kv f16` (F16 zaokruživanje na svakom retku) te komprimirati bez gubitka: `--pack-compress`, `--packs-compress`.

U Colibri Companionu: *Documents → Context packs (corbul)* ima opcije F16 i kompresije (primjenjuju se pri sljedećem pokretanju corbula) te *Measure cache shrinking…*, koji ovu naredbu pokreće na modelu koji corbul izvodi (model se učitava drugi put).
