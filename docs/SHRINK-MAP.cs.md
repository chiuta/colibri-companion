# Zkrácené balíčky a mapy cache

Dvě rozšíření kontextových balíčků ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), jen engine corbul; clean-room, původní kód).

## Zkrácené balíčky

Když se texty a otázka dohromady nevejdou do okna modelu, balíčky se odmítnou. Se zkracováním se místo toho zkrátí: `corbul packs --shrink auto` (zkrátí jen tolik, kolik je třeba) nebo `--shrink R` (vždy ponechá zhruba zlomek `R`, 0,1 až 1 řádků každého balíčku). Totéž platí pro pole `"shrink": "auto"` (nebo číslo) v `/v1/packs/complete`; odpověď pak vypíše, co bylo zkráceno (`"shrunk"`).

Jak: posledních `--shrink-window` tokenů balíčku (výchozí 16) se přečte znovu a hlasují o řádcích, které se ponechají (SnapKV); první řádky se vždy ponechají (soustřeďuje se tam pozornost); hodnoty, které zůstanou, se znovu přizpůsobí ([KV-FIT.md](KV-FIT.md); `--no-refit` to vypne). Ponechané klíče se pak otočí na pozice svých nových slotů, takže se balíček stane *přesně cache svého zkráceného textu*: lze ho spojovat a opravovat jako každý jiný balíček a s plnou opravou je odpověď stejná jako u prostého prefillu zkráceného textu. Prvních `--shrink-skip` textů (výchozí 1, obvykle pokyny) se ponechá celých. Ke zkrácení dochází při sestavování balíčků; police si uchovává balíčky celé.

V Colibri Companion: *Dokumenty → Kontextové balíčky (corbul)* → *Zkrátit příliš dlouhé texty*.

Omezení: informace se ztrácí, kolik, záleží na modelu a textu (změřte pomocí `corbul kvfit` nebo okna *Změřit zkrácení cache…*); modely s vrstvami s posuvným oknem, cache Q8 a cache akcelerátorů se odmítají; pokud se texty nevejdou ani po odstranění každého zkrátitelného textu, požadavek selže. Zatím testováno jen na drobných náhodných modelech.

## Mapy cache mezi různými modely

Balíček zapsaný jedním modelem je pro jiný nepoužitelný. Pokud oba sdílejí tokenizér, lze jejich řádky cache pro *stejné tokeny* uvést do vztahu: `corbul map-fit SRC DST --text FILE --out MAP` přečte text oběma modely a pro každou vrstvu nafituje lineární mapu (ridge metoda nejmenších čtverců, s průměrem) z řádků klíčů a hodnot SRC do řádků DST. Klíče se porovnávají bez své pozice (otočené zpět na 0 a při vstupu znovu otočené), takže rotační tabulky a velikosti hlav se mohou lišit; vrstvy se párují podle relativní hloubky. Vypíše chybu na řádcích ponechaných mimo fit vedle chyby při hádání průměru a upozorní, pokud mapa není o nic lepší.

`corbul map-check SRC DST --map MAP --text FILE --question Q` rozdělí text na dva balíčky zapsané SRC, převede je do DST přes mapu a odpoví třemi způsoby: vlastním plným prefillem DST (pravda), namapovanou cache s obvyklou opravou (`--tolerance`, výchozí 0,02) a namapovanou cache bez opravy. Vypíše přepočtené řádky a to, jak daleko je každá odpověď od pravdy.

Namapovaný řádek je jen odhad: importované řádky jsou označeny jako přibližné a oprava jich přepočítá tolik, kolik je potřeba (při toleranci 0 všechny, což odpovídá prostému prefillu). Špatná mapa tedy stojí čas, nikdy správnost. Vstupním bodem knihovny je `ctxpack::compose_mapped`.

Omezení: tokenizéry musí dávat shodná id (kontroluje se, jinak se nic nefituje); mapa platí pro jednu dvojici modelů (kontrolují se otisky); její velikost je `kd × kd' × layers × 8` bajtů; fitování drží kalibrační řádky v paměti (`--rows`, výchozí 1024). Lineární mapa mezi cache nepříbuzných modelů může být docela špatná; zda se pro vaši dvojici vyplatí, lze zjistit jen měřením. Zatím není v serveru ani v Companionu a na skutečné dvojici modelů nebylo nic změřeno.
