# Zmenšené balíčky a mapy mezipaměti

Dvě rozšíření kontextových balíčků ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), pouze engine corbul; clean-room, původní kód).

## Zmenšené balíčky

Když se texty a otázka dohromady nevejdou do okna modelu, balíčky se odmítnou. Se zmenšováním se místo toho zkrátí: `corbul packs --shrink auto` (zmenší jen tolik, kolik je třeba) nebo `--shrink R` (vždy ponechá zhruba podíl `R`, 0,1 až 1 řádků každého balíčku). Totéž platí pro pole `"shrink": "auto"` (nebo číslo) u `/v1/packs/complete`; odpověď pak uvede, co bylo zmenšeno (`"shrunk"`).

Jak: posledních `--shrink-window` tokenů balíčku (výchozí 16) se znovu přečte a hlasuje o řádcích, které se ponechají (SnapKV); první řádky se ponechávají vždy (pozornost se na nich hromadí); hodnoty, které zůstanou, se znovu přizpůsobí ([KV-FIT.md](KV-FIT.md); `--no-refit` to vypne). Ponechané klíče se pak otočí na pozice jejich nových míst, takže se balíček stane *přesně mezipamětí svého zkráceného textu*: lze ho spojovat a opravovat jako jakýkoli jiný balíček a s plnou opravou se odpověď rovná prostému prefillu zkráceného textu. Prvních `--shrink-skip` textů (výchozí 1, obvykle pokyny) se ponechá celých. Zmenšování probíhá při skládání balíčků; police uchovává plné balíčky.

V Colibri Companion: *Dokumenty → Kontextové balíčky (corbul)* → *Zmenšit příliš dlouhé texty*.

Omezení: informace se ztrácí, kolik, závisí na modelu a textu (změřte to pomocí `corbul kvfit` nebo okna *Změřit zmenšení mezipaměti…*); modely s vrstvami s posuvným oknem, mezipaměti Q8 a mezipaměti akcelerátoru se odmítnou; pokud se texty nevejdou ani po odstranění každého zmenšitelného textu, požadavek selže. Zatím vyzkoušeno jen na drobných náhodných modelech.

## Mapy mezipaměti mezi různými modely

Balíček zapsaný jedním modelem je pro jiný k ničemu. Pokud oba sdílejí tokenizer, lze jejich řádky mezipaměti pro *stejné tokeny* uvést do vztahu: `corbul map-fit SRC DST --text FILE --out MAP` přečte text oběma modely a pro každou vrstvu přizpůsobí lineární mapu (ridge nejmenší čtverce, s průměrem) z řádků klíčů a hodnot SRC na řádky DST. Klíče se porovnávají bez své pozice (otočeny zpět na 0 a při vstupu znovu otočeny), takže se rotační tabulky a velikosti hlav mohou lišit; vrstvy se párují podle relativní hloubky. Vypíše chybu na řádcích ponechaných mimo přizpůsobení vedle chyby tipování průměru a varuje, pokud mapa není o nic lepší.

`corbul map-check SRC DST --map MAP --text FILE --question Q` rozdělí text na dva balíčky zapsané modelem SRC, převede je do DST pomocí mapy a odpoví třemi způsoby: vlastním plným prefillem DST (pravda), namapovanou mezipamětí s obvyklou opravou (`--tolerance`, výchozí 0,02) a namapovanou mezipamětí bez opravy. Vypíše přepočítané řádky a jak daleko je každá odpověď od pravdy.

Namapovaný řádek je jen odhad: importované řádky jsou označeny jako přibližné a oprava přepočítá tolik, kolik je třeba (všechny při toleranci 0, což se rovná prostému prefillu). Špatná mapa tedy stojí čas, nikdy správnost. Vstupním bodem knihovny je `ctxpack::compose_mapped`.

Omezení: tokenizery musí dávat shodná id (kontroluje se, jinak se nic nepřizpůsobí); mapa platí pro jednu dvojici modelů (kontrolují se otisky); její velikost je `kd × kd' × layers × 8` bajtů; přizpůsobení drží kalibrační řádky v paměti (`--rows`, výchozí 1024). Lineární mapa mezi mezipaměťmi nepříbuzných modelů může být docela slabá; zda se u vaší dvojice vyplatí, lze zjistit jen měřením. Zatím není v serveru ani v Companion a na skutečné dvojici modelů nebylo nic změřeno.
