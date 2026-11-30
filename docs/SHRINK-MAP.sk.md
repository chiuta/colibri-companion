# Zmenšené balíky a mapy cache

Dve rozšírenia balíkov kontextu ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), iba engine corbul; clean-room, pôvodný kód).

## Zmenšené balíky

Keď sa texty a otázka spolu nezmestia do okna modelu, balíky sa odmietnu. So zmenšovaním sa namiesto toho skrátia: `corbul packs --shrink auto` (zmenší len toľko, koľko treba) alebo `--shrink R` (vždy ponechá približne podiel `R`, 0,1 až 1 riadkov každého balíka). To isté platí pre pole `"shrink": "auto"` (alebo číslo) v `/v1/packs/complete`; odpoveď potom uvedie, čo sa zmenšilo (`"shrunk"`).

Ako: posledných `--shrink-window` tokenov balíka (predvolene 16) sa prečíta znova a hlasujú za riadky, ktoré sa ponechajú (SnapKV); prvé riadky sa ponechávajú vždy (pozornosť sa tam hromadí); hodnoty, ktoré zostanú, sa znova prispôsobia ([KV-FIT.md](KV-FIT.md); `--no-refit` to vypne). Ponechané kľúče sa potom otočia na pozície svojich nových miest, takže balík sa stane *presne cache svojho skráteného textu*: dá sa zostavovať a opravovať ako každý iný balík a s úplnou opravou sa odpoveď rovná obyčajnému prefillu skráteného textu. Prvých `--shrink-skip` textov (predvolene 1, zvyčajne pokyny) sa ponechá celých. Zmenšovanie prebieha pri skladaní balíkov; polica uchováva úplné balíky.

V Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Obmedzenia: informácia sa stráca, koľko, závisí od modelu a textu (zmerajte to pomocou `corbul kvfit` alebo okna *Measure cache shrinking…*); modely s vrstvami posuvného okna, cache Q8 a cache akcelerátorov sa odmietnu; ak sa texty nezmestia ani po odstránení každého zmenšiteľného textu, požiadavka zlyhá. Zatiaľ testované iba na drobných náhodných modeloch.

## Mapy cache medzi rôznymi modelmi

Balík zapísaný jedným modelom je pre iný nepoužiteľný. Ak majú oba modely rovnaký tokenizér, ich riadky cache pre *rovnaké tokeny* možno vzájomne previazať: `corbul map-fit SRC DST --text FILE --out MAP` prečíta text oboma modelmi a pre každú vrstvu nafituje lineárnu mapu (ridge metóda najmenších štvorcov, so strednou hodnotou) z riadkov kľúčov a hodnôt SRC na riadky DST. Kľúče sa porovnávajú bez svojej pozície (otočené späť na 0 a pri vstupe znova otočené), takže rotačné tabuľky a veľkosti hláv sa môžu líšiť; vrstvy sa párujú podľa relatívnej hĺbky. Vypíše chybu na riadkoch ponechaných mimo fitu vedľa chyby tipovania strednej hodnoty a upozorní, ak mapa nie je lepšia.

`corbul map-check SRC DST --map MAP --text FILE --question Q` rozdelí text na dva balíky zapísané modelom SRC, prenesie ich do DST cez mapu a odpovie troma spôsobmi: vlastným úplným prefillom DST (pravda), namapovanou cache s obvyklou opravou (`--tolerance`, predvolene 0,02) a namapovanou cache bez opravy. Vypíše počet prepočítaných riadkov a to, ako ďaleko je každá odpoveď od pravdy.

Namapovaný riadok je iba odhad: importované riadky sú označené ako približné a oprava prepočíta toľko, koľko je potrebné (všetky pri tolerancii 0, čo sa rovná obyčajnému prefillu). Zlá mapa preto stojí čas, nikdy nie správnosť. Vstupný bod knižnice je `ctxpack::compose_mapped`.

Obmedzenia: tokenizéry musia dávať rovnaké id (kontroluje sa, inak sa nič nefituje); mapa platí pre jednu dvojicu modelov (odtlačky sa kontrolujú); jej veľkosť je `kd × kd' × layers × 8` bajtov; fitovanie drží kalibračné riadky v pamäti (`--rows`, predvolene 1024). Lineárna mapa medzi cache nepríbuzných modelov môže byť dobre slabá; či sa pre vašu dvojicu oplatí, možno zistiť iba meraním. Zatiaľ nie je na serveri ani v Companione a na skutočnej dvojici modelov sa nič nemeralo.
