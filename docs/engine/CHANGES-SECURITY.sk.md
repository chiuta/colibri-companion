# Zmeny v oblasti bezpečnosti a odolnosti

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · **Slovenčina** · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Ďalšie dokumenty: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Táto stránka uvádza, čo sa zistilo pri adverzárnej recenzii enginu a `corbul`, a čo sa s tým urobilo, aby ste mohli posúdiť, nakoľko dôverovať danej funkcii. Je to zoznam opráv a obmedzení, nie bezpečnostná certifikácia: nič z toho neauditovala tretia strana.

## Server

- **Požiadavky z iných stránok.** Volania meniace stav kontrolujú `Origin` a vyžadujú JSON `Content-Type`, takže webová stránka, ktorú navštívite, nemôže prinútiť váš prehliadač odosielať POST na lokálny `corbul serve`. Prehliadače sú povolené iba z pôvodov, ktoré uvediete cez `--cors`.
- **Administrátorské trasy.** `/api/create`, `/api/delete`, `/models/load` a `/models/unload` vyžadujú hlavný token. Držitelia kľúčov API ich môžu používať iba vtedy, ak spustíte server s `--allow-admin`.
- **Tajomstvá mimo príkazového riadka.** `--token-file`, `--key-file`, `--receipt-key-file` a premenné `CORBUL_TOKEN` a `CORBUL_MESH_KEY` držia tajomstvá mimo zoznamu procesov. Obyčajné `--token`, `--key` a `--receipt-key` stále fungujú a sú viditeľné pre ostatných používateľov stroja.
- **Limity zdrojov.** `--max-kv` odmietne požiadavky, ktorých cache KV by bola príliš veľká (predvolene 8g); `--max-heavy` obmedzuje súbežné požiadavky na tokenizáciu, šablóny a overovanie (predvolene 4); limity rýchlosti z `--keys-file` pokrývajú každú trasu, ktorá stojí výpočet; dekodér chunked tela je lineárny; `POST /v1/quotes/verify` má stropy pre veľkosť textu a zdrojov.
- **Záznamy.** Text promptov sa nezaznamenáva, pokiaľ nie je zadané `--log-prompts`; `--no-log` záznam vypne.
- **Webové rozhranie.** Samotná stránka je verejná (neobsahuje žiadne tajomstvá); každé volanie, ktoré robí, vyžaduje token.
- **Obmedzenie, ktoré zostáva:** server hovorí obyčajným HTTP. Viažte ho na `127.0.0.1` (predvolené) alebo pred neho dajte TLS.

## Mesh

- Vzájomný handshake HMAC-SHA256 so zdieľaným kľúčom aspoň 8 znakov, MAC na každom rámci, stropy na veľkosti handshake a rámcov.
- Objavovanie cez UDP je voliteľné (`--discovery`, `--discovery-port`) a odpovede nie sú väčšie než sonda, takže worker sa nedá zneužiť ako zosilňovač.
- **Obmedzenie, ktoré zostáva:** prenos je autentifikovaný, ale nie šifrovaný; kľúč zdieľajú všetci v mesh; testované iba na loopbacku.

## Súbory, sťahovania a zlučovania

- Parsovanie GGUF berie skutočnú dĺžku súboru (`parse_with_len`); konštrukcia tokenizéra používa trie so stropom veľkosti kúska; skrátené a poškodené súbory vracajú v adverzných testoch chyby.
- Sťahovania: pripnutie na SHA commitu, stropy veľkosti, odmietnutie presmerovaní na obyčajné http, záložný anonymný `wget` (token sa mu nikdy nepredáva), kontroly SHA-256.
- Zlučovania nesledujú symbolické odkazy a odmietnu prepísať výstup, pokiaľ nie je zadané `--overwrite`; tvary a rozsahy sa kontrolujú pred zápisom.
- Dekodéry obrázkov presadzujú `Limits` pred alokáciou a obmedzujú expanziu deflate; čítačka WAV má limity pre nepriateľské súbory.

## Dekódovanie a overovanie

- Dekódovanie podľa gramatiky, regulárneho výrazu a schémy JSON má rozpočty práce; zámok citátov je lineárny so stropmi a hlási `limit_hit`, keď ho strop zastaví.
- Potvrdenky majú stropy veľkosti; snímky možno zapečatiť kľúčovaným HMAC; potvrdenky a snímky používajú reťazce SHA-256.
- Opravy správnosti nájdené pri recenzii: zastarané pravdepodobnosti po top-k/top-p (teraz renormalizované), alias `typ_p`, desatinné čiarky pri spracovaní čísel, limity lookahead za kontextom, skóre skupiny DeepSeek-V2, presnosť kvantizovanej dávky (`exact_batch`).

## Nehotové alebo neoverené

- Žiadny audit tretej strany, žiadna fuzzingová kampaň nad rámec adverzných testov repozitára, žiadny penetračný test `corbul serve`.
- `ToolStream::push` môže opakovane znova prehľadávať svoj buffer (kvadraticky v dĺžke výstupu až po `--max-tokens`).
- `GrammarCache` existuje, ale CLI ho zatiaľ nepoužíva.
- Licencie závislostí boli naposledy skontrolované pomocou `cargo-deny` pri commite b496ba5.
- Workflowy CI sa nikdy nespustili; cesty kódu pre ARM, macOS a Windows sa tu nevykonali.
