# Zmenšení mezipaměti a znovunastavení hodnot

`corbul kvfit MODEL --text FILE --question Q` měří, co stojí ponechat jen zlomek řádků mezipaměti textu (vybírá je SnapKV), s **opětovným dosazením hodnot**, které zůstanou, i bez něj.

Posledních `--window` tokenů textu se zaznamená jako zkušební dotazy. Hodnoty ponechaných řádků se pak posunou co nejméně tak, aby pozornost nad nimi na zkušebních dotazech odpovídala tomu, co dala pozornost nad všemi řádky (ridge nejmenší čtverce v duální podobě, `crates/engine/src/kvfit.rs`). Takové přizpůsobení nikdy nemůže být horší než prosté hodnoty *na zkušebních dotazech*; zda pomůže u otázky, kterou nikdo nezkoušel, závisí na modelu a textu a řekne to jen tento příkaz spuštěný na vašem modelu.

Volby: `--budget 0.25` (podíl ponechaných řádků), `--window 16`, `--ridge 0.01`, `--max-new 32`. Vypíše chybu přizpůsobení na zkušebních dotazech, největší rozdíl prvních skóre oproti plné mezipaměti, zda se shoduje první token a kolik prvních tokenů odpovědi se shoduje.

Omezení: jen hodnoty (klíče nesou pozici a zůstávají; váha zahozených řádků se nemodeluje), vrstvy s posuvným oknem se nechávají, jak jsou, přizpůsobení stojí čas úměrný řádky × zkušební dotazy na hlavu. Od té doby spojeno s kontextovými balíčky: viz SHRINK-MAP.md (`--shrink`). Na skutečném modelu zatím nic nebylo změřeno.

Kontextové balíčky lze také ukládat na polici v poloviční velikosti: `corbul packs --pack-kv f16` a `corbul serve --packs-kv f16` (zaokrouhlení F16 u každého řádku) a komprimovat bez ztráty: `--pack-compress`, `--packs-compress`.

V Colibri Companion: *Dokumenty → Kontextové balíčky (corbul)* má volby F16 a komprese (použijí se při příštím spuštění corbul) a *Změřit zmenšení mezipaměti…*, které spustí tento příkaz na modelu, který corbul právě provozuje (načte model podruhé).
