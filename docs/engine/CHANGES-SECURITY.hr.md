# Promjene sigurnosti i otpornosti

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · **Hrvatski** · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Ostali dokumenti: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Ova stranica navodi što je pronađeno neprijateljskim pregledom pogona i `corbul` te što je učinjeno, kako biste mogli prosuditi koliko vjerovati nekoj značajci. To je popis ispravaka i ograničenja, a ne sigurnosna certifikacija: ništa od ovoga nije revidirala treća strana.

## Poslužitelj

- **Zahtjevi među stranicama.** Pozivi koji mijenjaju stanje provjeravaju `Origin` i traže JSON `Content-Type`, pa web-stranica koju posjetite ne može natjerati vaš preglednik da šalje POST lokalnom `corbul serve`. Preglednici su dopušteni samo s izvora koje navedete s `--cors`.
- **Administratorske rute.** `/api/create`, `/api/delete`, `/models/load` i `/models/unload` trebaju glavni token. Nositelji API ključeva smiju ih koristiti samo ako poslužitelj pokrenete s `--allow-admin`.
- **Tajne izvan naredbenog retka.** `--token-file`, `--key-file`, `--receipt-key-file` te varijable `CORBUL_TOKEN` i `CORBUL_MESH_KEY` drže tajne izvan popisa procesa. Obični `--token`, `--key` i `--receipt-key` i dalje rade i vidljivi su drugim korisnicima računala.
- **Ograničenja resursa.** `--max-kv` odbija zahtjeve čija bi KV predmemorija bila prevelika (zadano 8g); `--max-heavy` ograničava istodobne zahtjeve tokenizacije, predloška i provjere (zadano 4); ograničenja brzine iz `--keys-file` pokrivaju svaku rutu koja košta računanje; dekoder chunked tijela je linearan; `POST /v1/quotes/verify` ima ograničenja veličine teksta i izvora.
- **Zapisnici.** Tekst upita se ne zapisuje osim ako je zadano `--log-prompts`; `--no-log` isključuje zapisnik.
- **Web-sučelje.** Sama stranica je javna (ne sadrži tajne); svaki poziv koji upućuje treba token.
- **Ograničenje koje ostaje:** poslužitelj govori obični HTTP. Vežite ga na `127.0.0.1` (zadano) ili ispred njega postavite TLS.

## Mreža

- Obostrano rukovanje HMAC-SHA256 sa zajedničkim ključem od najmanje 8 znakova, MAC na svakom okviru, ograničenja veličine rukovanja i okvira.
- UDP otkrivanje je opcionalno (`--discovery`, `--discovery-port`), a odgovori nisu veći od sonde, pa se radnik ne može koristiti kao pojačalo.
- **Ograničenje koje ostaje:** promet je autentificiran, ali nije šifriran; ključ dijele svi u mreži; testirano samo na loopbacku.

## Datoteke, preuzimanja i spajanja

- GGUF parsiranje uzima stvarnu duljinu datoteke (`parse_with_len`); izgradnja tokenizatora koristi trie s ograničenjem veličine dijela; skraćene i oštećene datoteke vraćaju pogreške u neprijateljskim testovima.
- Preuzimanja: prikvačivanje SHA-a commita, gornje granice veličine, odbijanje preusmjeravanja na obični http, anonimna rezerva `wget` (token mu se nikada ne prosljeđuje), provjere SHA-256.
- Spajanja ne prate simboličke veze i odbijaju prepisati izlaz osim ako je zadano `--overwrite`; oblici i rasponi provjeravaju se prije pisanja.
- Dekoderi slika provode `Limits` prije alokacije i ograničavaju širenje deflatea; čitač WAV-a ima ograničenja za zlonamjerne datoteke.

## Dekodiranje i provjera

- Dekodiranje gramatike, regularnih izraza i JSON sheme ima proračune rada; zaključavanje citata je linearno s ograničenjima i javlja `limit_hit` kada ga ograničenje zaustavi.
- Potvrde imaju ograničenja veličine; snimke se mogu zapečatiti ključanim HMAC-om; potvrde i snimke koriste SHA-256 lance.
- Ispravci točnosti pronađeni pregledom: zastarjele vjerojatnosti nakon top-k/top-p (sada renormalizirane), alias `typ_p`, decimalni zarezi u obradi brojeva, ograničenja lookaheada iza konteksta, grupni rezultat DeepSeek-V2, točnost kvantiziranih serija (`exact_batch`).

## Nije učinjeno ili nije provjereno

- Nema revizije treće strane, nema fuzzing kampanje osim neprijateljskih testova repozitorija, nema penetracijskog testa `corbul serve`.
- `ToolStream::push` može više puta ponovno skenirati svoj međuspremnik (kvadratno u duljini izlaza do `--max-tokens`).
- `GrammarCache` postoji, ali ga CLI još ne koristi.
- Licence ovisnosti zadnji su put provjerene s `cargo-deny` na commitu b496ba5.
- CI tijekovi rada nikada nisu pokrenuti; putovi kôda za ARM, macOS i Windows ovdje nisu izvršeni.
