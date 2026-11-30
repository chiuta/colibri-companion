# Zmenšovanie cache a opätovné prispôsobenie hodnôt

`corbul kvfit MODEL --text FILE --question Q` meria, koľko stojí ponechanie iba zlomku riadkov cache textu (vyberá ich SnapKV), s **opätovným prispôsobením hodnôt**, ktoré zostanú, aj bez neho.

Posledných `--window` tokenov textu sa zaznamená ako sondovacie dotazy. Hodnoty ponechaných riadkov sa potom posunú čo najmenej tak, aby pozornosť nad nimi na sondách bola rovnaká ako pozornosť nad všetkými riadkami (ridge metóda najmenších štvorcov v duálnom tvare, `crates/engine/src/kvfit.rs`). Fit nikdy nemôže byť horší ako obyčajné hodnoty *na sondách*; či pomôže pri otázke, ktorú nikto nesondoval, závisí od modelu a textu a povie to iba tento príkaz spustený na vašom modeli.

Voľby: `--budget 0.25` (podiel ponechaných riadkov), `--window 16`, `--ridge 0.01`, `--max-new 32`. Vypíše chybu fitu na sondách, najväčší rozdiel prvých skóre oproti plnej cache, či sa zhoduje prvý token a koľko prvých tokenov odpovede sa zhoduje.

Obmedzenia: iba hodnoty (kľúče nesú pozíciu a zostávajú; váha vypustených riadkov sa nemodeluje), vrstvy s posuvným oknom sa nechávajú tak, ako sú, fit stojí čas úmerný riadky × sondy na hlavu. Odvtedy prepojené s balíkmi kontextu: pozri SHRINK-MAP.md (`--shrink`). Na skutočnom modeli sa zatiaľ nič nemeralo.

Balíky kontextu sa dajú uložiť aj v polovičnej veľkosti: `corbul packs --pack-kv f16` a `corbul serve --packs-kv f16` (zaokrúhlenie F16 na každom riadku), a skomprimovať bezstratovo: `--pack-compress`, `--packs-compress`.

V Colibri Companion: *Documents → Context packs (corbul)* má voľby F16 a kompresie (uplatnia sa pri ďalšom spustení corbul) a *Measure cache shrinking…*, ktoré spustí tento príkaz na modeli, na ktorom beží corbul (model načíta druhýkrát).
