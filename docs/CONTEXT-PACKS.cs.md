# Kontextové balíčky

Znovu využijte práci vykonanou na textu, když se objeví znovu v jiném promptu (jen engine corbul; clean-room, původní kód).

Cache prefixu zasáhne jen tehdy, když sdílený text stojí na začátku. *Balíček* je KV cache jednoho textu vypočtená samostatně a uložená na polici (podepsané úložiště snímků s omezením LRU).

`compose` skládá balíčky za sebou: řádky se zkopírují a jejich klíče se otočí o rozdíl pozic (přesně), poté se začátek každého dalšího balíčku přepočítává v rostoucích oknech, dokud naměřená změna řádků neklesne pod toleranci. Otázka se vždy počítá nově.

`tolerance = 0` přepočítá vše a rovná se plnému prefillu. Modely s vrstvami s posuvným oknem, vyřazenými cache nebo cache akcelerátorů se odmítají a vrátí se k běžnému prefillu.

Dokud se neopraví, není přesné: stav s přesunutými řádky hlásí `is_exact() == false` a nikdy se nezapisuje na disk.

Omezení: engine colibri od JustVugga cache exportovat neumí, takže to funguje jen s corbulem. Testováno na malých syntetických modelech; kvalita na skutečných modelech zatím není změřena.

## Příkazová řádka

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` uloží každý soubor na polici jednou a poté odpovídá s použitím uložených balíčků v libovolném pořadí. `--check` navíc spustí plný prefill a vypíše rozdíl skóre a čas každého.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` přidává `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpověď obsahuje `text`, `usage` a objekt `packs` (které texty už byly na polici, kolik řádků bylo zkopírováno, přepočítáno, nových a uložených a změnu naměřenou u každého spoje). Prosté greedy doplnění; bez šablony chatu.

## V Colibri Companion

Se zapnutými dokumenty zaškrtněte *Znovu použít dřívější práci*. Každá nalezená pasáž se stane balíčkem označeným svým zdrojem (ne pořadím), takže se stejná pasáž znovu využije bez ohledu na pořadí. Vyžaduje corbul spuštěný s `--packs`; s jiným enginem se nastavení ignoruje a běží běžný chat. Odpověď přijde celá, ne slovo po slovu.
