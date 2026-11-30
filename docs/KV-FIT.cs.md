# Zkracování cache a znovu přizpůsobení hodnot

`corbul kvfit MODEL --text FILE --question Q` měří, kolik stojí ponechat jen zlomek řádků cache textu (vybírá je SnapKV), s **přizpůsobením hodnot**, které zůstanou, i bez něj.

Posledních `--window` tokenů textu se zaznamená jako sondovací dotazy. Hodnoty ponechaných řádků se pak posunou co nejméně tak, aby pozornost nad nimi na sondách odpovídala tomu, co dala pozornost nad všemi řádky (ridge metoda nejmenších čtverců v duální formě, `crates/engine/src/kvfit.rs`). Přizpůsobení nikdy nemůže být horší než prosté hodnoty *na sondách*; zda pomůže u otázky, kterou nikdo nesondoval, závisí na modelu a textu a řekne to jen tento příkaz spuštěný na vašem modelu.

Volby: `--budget 0.25` (zlomek ponechaných řádků), `--window 16`, `--ridge 0.01`, `--max-new 32`. Vypíše chybu přizpůsobení na sondách, největší rozdíl prvních skóre proti plné cache, zda se shoduje první token a kolik prvních tokenů odpovědi se shoduje.

Omezení: jen hodnoty (klíče nesou pozici a zůstávají; váha vyřazených řádků se nemodeluje), vrstvy s posuvným oknem se ponechají tak, jak jsou, přizpůsobení stojí čas úměrný řádky × sondy na hlavu. Od té doby napojeno na kontextové balíčky: viz SHRINK-MAP.md (`--shrink`). Na skutečném modelu zatím nic změřeno.

Kontextové balíčky lze také ukládat na polici v poloviční velikosti: `corbul packs --pack-kv f16` a `corbul serve --packs-kv f16` (zaokrouhlení F16 u každého řádku) a komprimovat bezeztrátově: `--pack-compress`, `--packs-compress`.

V Colibri Companion: *Dokumenty → Kontextové balíčky (corbul)* má volby F16 a komprese (použijí se při příštím spuštění corbulu) a *Změřit zkrácení cache…*, což spustí tento příkaz na modelu, který corbul běží (načte model podruhé).
