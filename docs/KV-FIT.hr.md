# Smanjivanje predmemorije i ponovno prilagođavanje vrijednosti

`corbul kvfit MODEL --text FILE --question Q` mjeri što košta zadržavanje samo dijela redaka predmemorije nekog teksta (SnapKV ih bira), sa **ponovnim prilagođavanjem vrijednosti** koje ostaju i bez njega.

Posljednjih `--window` tokena teksta bilježi se kao probni upiti. Vrijednosti zadržanih redaka zatim se pomiču najmanje što je potrebno da pažnja nad njima na probama bude jednaka onoj koju je dala pažnja nad svim recima (ridge najmanjih kvadrata u dualnom obliku, `crates/engine/src/kvfit.rs`). Prilagodba nikad ne može biti lošija od običnih vrijednosti *na probama*; hoće li pomoći na pitanju koje nitko nije probao ovisi o modelu i tekstu, a to vam kaže samo ova naredba, pokrenuta na vašem modelu.

Opcije: `--budget 0.25` (udio zadržanih redaka), `--window 16`, `--ridge 0.01`, `--max-new 32`. Ispisuje pogrešku prilagodbe na probama, najveću razliku prvih rezultata prema punoj predmemoriji, slaže li se prvi token i koliko se prvih tokena odgovora slaže.

Ograničenja: samo vrijednosti (ključevi nose položaj i ostaju; težina odbačenih redaka nije modelirana), slojevi kliznog prozora ostavljaju se kakvi jesu, prilagodba košta vrijeme razmjerno recima × probama po glavi. Od tada povezano s paketima konteksta: vidi SHRINK-MAP.md (`--shrink`). Na stvarnom modelu još ništa nije izmjereno.

Paketi konteksta mogu se i spremiti u pola veličine: `corbul packs --pack-kv f16` i `corbul serve --packs-kv f16` (F16 zaokruživanje na svakom retku), te sažeti bez gubitaka: `--pack-compress`, `--packs-compress`.

U Colibri Companionu: *Dokumenti → Paketi konteksta (corbul)* ima opcije F16 i sažimanja (primjenjuju se pri sljedećem pokretanju corbula) i *Izmjeri smanjivanje predmemorije…*, koji pokreće ovu naredbu na modelu koji corbul trenutačno pokreće (model učitava drugi put).
