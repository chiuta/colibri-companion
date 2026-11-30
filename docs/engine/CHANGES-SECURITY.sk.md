# Zmeny týkajúce sa bezpečnosti a odolnosti

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Slovenčina**

Ďalšie dokumenty: [ENGINE.md](ENGINE.sk.md) · [QUICKSTART.md](QUICKSTART.sk.md)

Táto stránka uvádza, čo odhalila útočná (adversariálna) kontrola motora a programu `corbul` a čo sa s tým urobilo, aby ste mohli posúdiť, nakoľko možno funkcii dôverovať. Je to zoznam opráv a obmedzení, nie bezpečnostná certifikácia: nič z toho nepreskúmala tretia strana.

## Server

- **Požiadavky z iných stránok.** Volania, ktoré menia stav, kontrolujú `Origin` a vyžadujú `Content-Type` typu JSON, aby webová stránka, ktorú navštívite, nemohla prinútiť váš prehliadač odosielať údaje na lokálny `corbul serve`. Prehliadače sú povolené len z pôvodov (origins), ktoré uvediete cez `--cors`.
- **Administrátorské cesty.** `/api/create`, `/api/delete`, `/models/load` a `/models/unload` vyžadujú hlavný token. Držitelia kľúčov API ich môžu používať, len ak server spustíte s `--allow-admin`.
- **Tajné údaje mimo príkazového riadka.** `--token-file`, `--key-file`, `--receipt-key-file` a premenné `CORBUL_TOKEN` a `CORBUL_MESH_KEY` udržia tajné údaje mimo zoznamu procesov. Obyčajné `--token`, `--key` a `--receipt-key` stále fungujú a sú viditeľné pre ostatných používateľov počítača.
- **Limity zdrojov.** `--max-kv` odmietne požiadavky, ktorých cache KV by bola príliš veľká (predvolene 8g); `--max-heavy` obmedzuje počet súbežných požiadaviek na tokenizáciu, šablóny a overenie (predvolene 4); limity rýchlosti z `--keys-file` pokrývajú každú cestu, ktorá spotrebúva výpočtový výkon; dekodér dátového tela po častiach (chunked) pracuje lineárne; `POST /v1/quotes/verify` má horné hranice veľkosti textu a zdrojov.
- **Záznamy.** Text promptov sa nezaznamenáva, pokiaľ nezadáte `--log-prompts`; `--no-log` záznam vypne.
- **Webové rozhranie.** Samotná stránka je verejná (neobsahuje žiadne tajné údaje); každé jej volanie vyžaduje token.
- **Obmedzenie, ktoré zostáva:** server komunikuje obyčajným HTTP. Viažte ho na `127.0.0.1` (predvolené) alebo pred neho nasaďte TLS.

## Mesh

- Obojstranné podanie ruky HMAC-SHA256 so zdieľaným kľúčom dlhým aspoň 8 znakov, MAC na každom ráme, horné hranice veľkosti podania ruky a rámcov.
- Objavovanie cez UDP je voliteľné (`--discovery`, `--discovery-port`) a odpovede nie sú väčšie než sonda, takže pracovný uzol nemožno zneužiť ako zosilňovač útoku.
- **Obmedzenie, ktoré zostáva:** prevádzka je overená, ale nie šifrovaná; kľúč zdieľajú všetci v mesh sieti; testované len na loopbacku.

## Súbory, sťahovania a zlučovanie

- Spracovanie GGUF preberá skutočnú dĺžku súboru (`parse_with_len`); tokenizátor sa stavia na trie s hornou hranicou veľkosti kúskov; skrátené a poškodené súbory vracajú v adversariálnych testoch chyby.
- Sťahovania: pripnutie na SHA commitu, stropy veľkosti, odmietnutie presmerovaní na obyčajné http, anonymná záloha cez `wget` (token sa do nej nikdy nepredáva), kontroly SHA-256.
- Zlučovanie nenasleduje symbolické odkazy a odmietne prepísať výstup, kým nezadáte `--overwrite`; tvary a rozsahy sa kontrolujú pred zápisom.
- Dekodéry obrázkov presadzujú `Limits` ešte pred alokáciou a obmedzujú rozbalenie deflate; čítač WAV má limity pre nepriateľské súbory.

## Dekódovanie a overovanie

- Dekódovanie podľa gramatiky, regulárneho výrazu a schémy JSON má pracovné rozpočty; zámok citátov je lineárny s hornými hranicami a hlási `limit_hit`, keď ho zastaví niektorá z nich.
- Potvrdenky (receipts) majú horné hranice veľkosti; snímky (snapshots) možno zapečatiť kľúčovaným HMAC; potvrdenky a snímky používajú reťazce SHA-256.
- Opravy správnosti nájdené pri kontrole: neaktuálne pravdepodobnosti po top-k/top-p (teraz sa znovu normalizujú), alias `typ_p`, desatinné čiarky pri spracovaní čísel, limity predbežného čítania (lookahead) za kontextom, skóre skupín DeepSeek-V2, presnosť kvantizovaných dávok (`exact_batch`).

## Nespravené alebo neoverené

- Žiadny audit tretej strany, žiadna fuzzingová kampaň nad rámec adversariálnych testov v repozitári, žiadny penetračný test `corbul serve`.
- `ToolStream::push` môže opakovane prehľadávať svoj buffer (kvadraticky vzhľadom na dĺžku výstupu až po `--max-tokens`).
- `GrammarCache` existuje, ale CLI ho zatiaľ nepoužíva.
- Licencie závislostí sa naposledy kontrolovali pomocou `cargo-deny` pri commite b496ba5.
- Pracovné postupy CI sa nikdy nespustili; cesty kódu pre ARM, macOS a Windows sa tu nevykonali.
