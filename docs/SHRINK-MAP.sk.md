# Zmenšené balíky a mapy cache

Dve rozšírenia kontextových balíkov ([CONTEXT-PACKS.sk.md](CONTEXT-PACKS.sk.md), iba motor corbul; clean-room, pôvodný kód).

## Zmenšené balíky

Keď sa texty a otázka spolu nezmestia do okna modelu, balíky sa odmietnu. So zmenšovaním sa namiesto toho skrátia: `corbul packs --shrink auto` (zmenší len toľko, koľko treba) alebo `--shrink R` (vždy ponechá približne zlomok `R`, 0,1 až 1 riadkov každého balíka). To isté platí pre pole `"shrink": "auto"` (alebo číslo) v `/v1/packs/complete`; odpoveď potom uvedie, čo sa zmenšilo (`"shrunk"`).

Ako: posledných `--shrink-window` tokenov balíka (predvolene 16) sa prečíta znova a hlasuje o riadkoch, ktoré sa majú ponechať (SnapKV); prvé riadky sa ponechajú vždy (pozornosť sa tam hromadí); hodnoty, ktoré zostanú, sa prispôsobia nanovo ([KV-FIT.sk.md](KV-FIT.sk.md); `--no-refit` to vypne). Ponechané kľúče sa potom otočia na pozície ich nových miest, takže balík sa stane *presne cache svojho skráteného textu*: možno ho spájať a opravovať ako každý iný balík a s úplnou opravou sa odpoveď rovná obyčajnému prefillu skráteného textu. Prvých `--shrink-skip` textov (predvolene 1, zvyčajne pokyny) sa ponechá celých. Zmenšovanie sa deje pri skladaní balíkov; polica uchováva plné balíky.

V Colibri Companion: *Dokumenty → Kontextové balíky (corbul)* → *Zmenšiť texty, ktoré sú príliš dlhé*.

Obmedzenia: informácie sa strácajú, koľko, závisí od modelu a textu (zmerajte to pomocou `corbul kvfit` alebo okna *Zmerať zmenšenie cache…*); modely s vrstvami s posuvným oknom, cache Q8 a cache akcelerátora sa odmietnu; ak sa texty nezmestia ani po odstránení každého zmenšiteľného textu, požiadavka zlyhá. Doteraz testované len na drobných náhodných modeloch.

## Mapy cache medzi rôznymi modelmi

Balík zapísaný jedným modelom je pre iný model nepoužiteľný. Ak oba zdieľajú tokenizér, ich riadky cache pre *rovnaké tokeny* možno vzájomne previazať: `corbul map-fit SRC DST --text FILE --out MAP` prečíta text oboma modelmi a pre každú vrstvu prispôsobí lineárne zobrazenie (ridge metóda najmenších štvorcov, so strednou hodnotou) z riadkov kľúčov a hodnôt SRC do riadkov DST. Kľúče sa porovnávajú bez ich pozície (otočené späť na 0 a pri vstupe znova otočené), takže tabuľky rotácie a veľkosti hláv sa môžu líšiť; vrstvy sa párujú podľa relatívnej hĺbky. Vypíše chybu na riadkoch, ktoré boli ponechané mimo prispôsobenia, vedľa chyby hádania strednej hodnoty, a upozorní, ak mapa nie je o nič lepšia.

`corbul map-check SRC DST --map MAP --text FILE --question Q` rozdelí text na dva balíky zapísané modelom SRC, prenesie ich do DST cez mapu a odpovie tromi spôsobmi: vlastný úplný prefill DST (pravda), namapovaná cache s obvyklou opravou (`--tolerance`, predvolene 0,02) a namapovaná cache bez opravy. Vypíše prepočítané riadky a ako ďaleko je každá odpoveď od pravdy.

Namapovaný riadok je len odhad: importované riadky sú označené ako približné a oprava prepočíta toľko, koľko treba (všetky pri tolerancii 0, čo sa rovná obyčajnému prefillu). Zlá mapa teda stojí čas, nikdy správnosť. Vstupný bod knižnice je `ctxpack::compose_mapped`.

Obmedzenia: tokenizéry musia dávať rovnaké identifikátory (kontroluje sa, inak sa nič neprispôsobí); mapa platí pre jednu dvojicu modelov (kontrolujú sa odtlačky); jej veľkosť je `kd × kd' × layers × 8` bajtov; prispôsobenie drží kalibračné riadky v pamäti (`--rows`, predvolene 1024). Lineárne zobrazenie medzi cache nepríbuzných modelov môže byť dobre aj slabé; či sa pre vašu dvojicu oplatí, možno len zmerať. Zatiaľ nie je v serveri ani v Companione a na skutočnej dvojici modelov nebolo nič zmerané.
