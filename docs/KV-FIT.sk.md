# Zmenšenie cache a nové prispôsobenie hodnôt

`corbul kvfit MODEL --text FILE --question Q` meria, koľko stojí ponechať len zlomok riadkov cache textu (vyberá ich SnapKV), s **novým prispôsobením hodnôt**, ktoré zostanú, aj bez neho.

Posledných `--window` tokenov textu sa zaznamená ako sondážne dotazy. Hodnoty ponechaných riadkov sa potom posunú o čo najmenej tak, aby pozornosť nad nimi na sondách zodpovedala tomu, čo dala pozornosť nad všetkými riadkami (ridge metóda najmenších štvorcov v duálnom tvare, `crates/engine/src/kvfit.rs`). Prispôsobenie nikdy nemôže byť horšie než obyčajné hodnoty *na sondách*; či pomôže pri otázke, ktorú nikto nesondoval, závisí od modelu a textu a povie to len tento príkaz spustený na vašom modeli.

Voľby: `--budget 0.25` (zlomok ponechaných riadkov), `--window 16`, `--ridge 0.01`, `--max-new 32`. Vypíše chybu prispôsobenia na sondách, najväčší rozdiel prvých skóre oproti úplnej cache, či sa zhoduje prvý token a koľko prvých tokenov odpovede sa zhoduje.

Obmedzenia: len hodnoty (kľúče nesú pozíciu a zostávajú; váha vynechaných riadkov sa nemodeluje), vrstvy s posuvným oknom sa ponechajú tak, ako sú, prispôsobenie stojí čas úmerný riadkom × sondám na hlavu. Odvtedy spojené s kontextovými balíkmi: pozri SHRINK-MAP.md (`--shrink`). Na skutočnom modeli zatiaľ nič nebolo zmerané.

Kontextové balíky možno uložiť aj na polici v polovičnej veľkosti: `corbul packs --pack-kv f16` a `corbul serve --packs-kv f16` (zaokrúhlenie F16 na každom riadku) a komprimovať bezstratovo: `--pack-compress`, `--packs-compress`.

V Colibri Companion: *Dokumenty → Kontextové balíky (corbul)* má voľby F16 a kompresie (použijú sa pri ďalšom spustení corbul) a *Zmerať zmenšenie cache…*, ktoré spustí tento príkaz na modeli, ktorý corbul práve používa (model sa načíta druhýkrát).
