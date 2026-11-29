# Kontextové balíčky

Znovu využijte práci vykonanou na textu, když se objeví znovu v jiném promptu (pouze engine corbul; clean-room, původní kód).

Mezipaměť předpon zabere jen tehdy, když společný text stojí na začátku. *Balíček* je KV cache jednoho textu, vypočtená samostatně a uložená na polici (podepsané úložiště snímků s omezením LRU).

`compose` skládá balíčky za sebou: řádky se zkopírují a jejich klíče se otočí o rozdíl pozic (přesně), pak se začátek každého dalšího balíčku přepočítává v rostoucích oknech, dokud naměřená změna řádků neklesne pod toleranci. Otázka se vždy počítá nově.

`tolerance = 0` přepočítá všechno a rovná se plnému prefillu. Modely s vrstvami s posuvným oknem, vytěsněnými mezipaměťmi nebo mezipaměťmi akcelerátoru se odmítnou a vrátí se k běžnému prefillu.

Není přesné, dokud se neopraví: stav s přesunutými řádky hlásí `is_exact() == false` a nikdy se nezapisuje na disk.

Omezení: engine colibri od JustVugg nedokáže exportovat mezipaměti, takže to funguje jen s corbul. Vyzkoušeno na malých syntetických modelech; kvalita na skutečných modelech zatím nebyla změřena.

## Příkazová řádka

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` uloží každý soubor jednou na polici a pak odpoví s použitím uložených balíčků v libovolném pořadí. `--check` navíc provede plný prefill a vypíše rozdíl skóre a čas každého z nich.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` přidává `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpověď obsahuje `text`, `usage` a objekt `packs` (které texty už byly na polici, kolik řádků bylo zkopírováno, přepočítáno, nových a uložených a změnu naměřenou v každém spoji). Prosté greedy doplnění textu; žádná šablona chatu.

## V Colibri Companion

Při zapnutých dokumentech zaškrtněte *Znovu použít dřívější práci*. Každá nalezená pasáž se stane balíčkem označeným svým zdrojem (ne pořadím), takže se stejná pasáž znovu použije bez ohledu na pořadí. Vyžaduje corbul spuštěný s `--packs`; s jakýmkoli jiným enginem se nastavení ignoruje a běží běžný chat. Odpověď přijde celá, ne slovo po slovu.
