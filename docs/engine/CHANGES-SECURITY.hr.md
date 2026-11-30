# Sigurnosne izmjene i izmjene za otpornost

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Hrvatski**

Ostali dokumenti: [ENGINE.md](ENGINE.hr.md) · [QUICKSTART.md](QUICKSTART.hr.md)

Ova stranica navodi što je otkrio protivnički pregled (adversarial review) pogonskog sustava i programa `corbul` te što je poduzeto, kako biste mogli procijeniti koliko vjerovati pojedinoj značajci. To je popis ispravaka i ograničenja, a ne sigurnosni certifikat: ništa od ovoga nije revidirala treća strana.

## Poslužitelj

- **Zahtjevi s drugih web-stranica.** Pozivi koji mijenjaju stanje provjeravaju zaglavlje `Origin` i zahtijevaju JSON `Content-Type`, pa web-stranica koju posjetite ne može natjerati vaš preglednik da šalje zahtjeve lokalnom `corbul serve`. Preglednici su dopušteni samo s izvora (origin) koje navedete pomoću `--cors`.
- **Administratorske rute.** `/api/create`, `/api/delete`, `/models/load` i `/models/unload` zahtijevaju glavni token. Vlasnici API ključeva smiju ih koristiti samo ako pokrenete poslužitelj s `--allow-admin`.
- **Tajne izvan naredbenog retka.** `--token-file`, `--key-file`, `--receipt-key-file` te varijable `CORBUL_TOKEN` i `CORBUL_MESH_KEY` drže tajne izvan popisa procesa. Obični `--token`, `--key` i `--receipt-key` i dalje rade i vidljivi su drugim korisnicima računala.
- **Ograničenja resursa.** `--max-kv` odbija zahtjeve čija bi KV predmemorija bila prevelika (zadano 8g); `--max-heavy` ograničava istodobne zahtjeve za tokenizaciju, predloške i provjeru (zadano 4); ograničenja učestalosti iz `--keys-file` obuhvaćaju svaku rutu koja troši računalne resurse; dekoder dijelova tijela zahtjeva (chunked) radi u linearnom vremenu; `POST /v1/quotes/verify` ima gornje granice veličine teksta i izvora.
- **Zapisnici.** Tekst upita ne zapisuje se osim ako je zadan `--log-prompts`; `--no-log` isključuje zapisnik.
- **Web-sučelje.** Sama stranica je javna (ne sadrži tajne); svaki poziv koji upućuje zahtijeva token.
- **Ograničenje koje ostaje:** poslužitelj govori običan HTTP. Vežite ga na `127.0.0.1` (zadano) ili ispred njega postavite TLS.

## Mreža (mesh)

- Obostrano HMAC-SHA256 rukovanje (handshake) uz zajednički ključ od najmanje 8 znakova, MAC na svakom okviru, gornje granice veličine rukovanja i okvira.
- UDP otkrivanje je neobavezno (`--discovery`, `--discovery-port`), a odgovori nisu veći od upita, pa se radnik (worker) ne može iskoristiti kao pojačalo.
- **Ograničenje koje ostaje:** promet je autenticiran, ali nije šifriran; ključ dijele svi u mreži; testirano samo na loopbacku.

## Datoteke, preuzimanja i spajanja

- Čitanje GGUF-a koristi stvarnu duljinu datoteke (`parse_with_len`); izgradnja tokenizatora koristi trie sa gornjom granicom veličine dijela (piece); skraćene i oštećene datoteke u protivničkim testovima vraćaju pogreške.
- Preuzimanja: prikvačivanje na SHA commita, gornje granice veličine, odbijanje preusmjeravanja na običan http, anonimna rezervna opcija `wget` (token mu se nikad ne prosljeđuje), SHA-256 provjere.
- Spajanja ne slijede simboličke veze (symlinkove) i odbijaju prepisati izlaz osim ako je zadan `--overwrite`; oblici i rasponi provjeravaju se prije pisanja.
- Dekoderi slika provode `Limits` prije dodjele memorije i ograničavaju širenje deflatea; čitač WAV-a ima ograničenja za zlonamjerne datoteke.

## Dekodiranje i provjera

- Dekodiranje po gramatici, regularnom izrazu i JSON shemi ima proračune rada; zaključavanje citata (quote lock) je linearno s gornjim granicama i prijavljuje `limit_hit` kad ga granica zaustavi.
- Potvrde (receipts) imaju gornje granice veličine; snimke (snapshots) mogu se zapečatiti ključanim HMAC-om; potvrde i snimke koriste SHA-256 lance.
- Ispravci točnosti pronađeni u pregledu: zastarjele vjerojatnosti nakon top-k/top-p (sada se ponovno normaliziraju), alias `typ_p`, decimalni zarezi pri obradi brojeva, granice gledanja unaprijed (lookahead) izvan konteksta, grupna ocjena DeepSeek-V2, točnost kvantiziranih serija (`exact_batch`).

## Nije učinjeno ili nije provjereno

- Nema revizije treće strane, nema kampanje fuzzinga izvan protivničkih testova iz repozitorija, nema penetracijskog testa programa `corbul serve`.
- `ToolStream::push` može opetovano ponovno skenirati svoj međuspremnik (kvadratno u duljini izlaza do `--max-tokens`).
- `GrammarCache` postoji, ali ga naredbeni redak još ne koristi.
- Licencije ovisnosti zadnji su put provjerene pomoću `cargo-deny` na commitu b496ba5.
- CI tijekovi rada nikad nisu pokrenuti; putanje koda za ARM, macOS i Windows ovdje nisu izvršene.
