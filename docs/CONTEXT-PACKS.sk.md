# Balíky kontextu

Znovu využiť prácu vykonanú na texte, keď sa objaví znova v inom prompte (iba engine corbul; clean-room, pôvodný kód).

Cache prefixu zasiahne iba vtedy, keď zdieľaný text stojí na začiatku. *Balík* (pack) je cache KV jedného textu vypočítaná samostatne a uložená na polici (podpísané úložisko snímok s limitom LRU).

`compose` kladie balíky jeden za druhým: riadky sa skopírujú a ich kľúče sa otočia o rozdiel pozícií (presne), potom sa začiatok každého ďalšieho balíka prepočíta v rastúcich oknách, kým nameraná zmena riadkov neklesne pod toleranciu. Otázka sa vždy počíta nanovo.

`tolerance = 0` prepočíta všetko a rovná sa úplnému prefillu. Modely s vrstvami posuvného okna, vytlačenými cache alebo cache akcelerátorov sa odmietnu a vrátia sa k obyčajnému prefillu.

Nie je presné, kým sa neopraví: stav s presunutými riadkami hlási `is_exact() == false` a nikdy sa nezapisuje na disk.

Obmedzenia: engine colibri od JustVugg nevie exportovať cache, takže to funguje iba s corbul. Testované na malých syntetických modeloch; kvalita na skutočných modeloch sa zatiaľ nemerala.

## Príkazový riadok

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` uloží každý súbor na policu raz a potom odpovedá pomocou uložených balíkov v ľubovoľnom poradí. `--check` spustí aj úplný prefill a vypíše rozdiel skóre a čas oboch.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` pridá `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpoveď obsahuje `text`, `usage` a objekt `packs` (ktoré texty už boli na polici, riadky skopírované, prepočítané, nové a uložené, a zmenu nameranú pri každom spoji). Obyčajné greedy dokončenie textu; bez šablóny chatu.

## V Colibri Companion

So zapnutými dokumentmi zaškrtnite *Reuse earlier work*. Každá získaná pasáž sa stane balíkom označeným podľa zdroja (nie podľa poradia), takže tá istá pasáž sa použije znova bez ohľadu na poradie. Vyžaduje corbul spustený s `--packs`; s iným enginom sa nastavenie ignoruje a beží obyčajný chat. Odpoveď príde celá, nie slovo po slove.
