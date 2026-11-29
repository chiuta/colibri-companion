# Kontextové balíky

Opätovné využitie práce vykonanej na texte, keď sa objaví znova v inom zadaní (iba motor corbul; clean-room, pôvodný kód).

Vyrovnávacia pamäť predpony zasiahne len vtedy, keď spoločný text stojí na začiatku. *Balík* je KV cache jedného textu vypočítaného samostatne a odloženého na polici (podpísané úložisko snímok s obmedzením LRU).

`compose` kladie balíky za sebou: riadky sa skopírujú a ich kľúče sa otočia o rozdiel pozícií (presne), potom sa začiatok každého neskoršieho balíka prepočítava v rastúcich oknách, kým nameraná zmena riadkov neklesne pod toleranciu. Otázka sa vždy počíta nanovo.

`tolerance = 0` prepočíta všetko a rovná sa úplnému prefillu. Modely s vrstvami s posuvným oknom, vytlačenými vyrovnávacími pamäťami alebo vyrovnávacími pamäťami akcelerátora sa odmietnu a vrátia sa k bežnému prefillu.

Nie je presné, kým sa neopraví: stav s presunutými riadkami hlási `is_exact() == false` a nikdy sa nezapisuje na disk.

Obmedzenia: motor colibri od JustVugg nevie exportovať vyrovnávacie pamäte, takže toto funguje len s corbul. Otestované na malých syntetických modeloch; kvalita na skutočných modeloch zatiaľ nie je zmeraná.

## Príkazový riadok

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` odloží každý súbor na policu raz a potom odpovedá pomocou uložených balíkov v ľubovoľnom poradí. `--check` spustí aj úplný prefill a vypíše rozdiel skóre a čas každého z nich.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` pridá `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpoveď obsahuje `text`, `usage` a objekt `packs` (ktoré texty už boli na polici, koľko riadkov sa skopírovalo, prepočítalo, bolo nových a uložených, a zmenu nameranú pri každom spoji). Greedy dokončenie obyčajného textu; bez šablóny chatu.

## V Colibri Companion

So zapnutými dokumentmi zaškrtnite *Znovu použiť skoršiu prácu*. Každá nájdená pasáž sa stane balíkom označeným podľa zdroja (nie podľa poradia), takže tá istá pasáž sa použije znova bez ohľadu na poradie. Vyžaduje corbul spustený s `--packs`; pri každom inom motore sa nastavenie ignoruje a beží bežný chat. Odpoveď príde celá, nie slovo po slove.
