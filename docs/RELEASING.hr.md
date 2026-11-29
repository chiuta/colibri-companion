# Izdavanje

Kako se izrađuje izdanje (za održavatelja)

1. **Inačica.** Promijenite `version` u korijenskom `Cargo.toml` i `TAG` u `index.html` na novi broj (na primjer `0.1.0-alpha.15` i `v0.1.0-alpha.15`), pokrenite `cargo update -w --offline`, dodajte `docs/releases/<tag>.md`, napravite commit i push na `main`.
2. **Izrada.** Pričekajte da pokretanja `build` i `engine-ci` na tom commitu budu zelena. Zatim ručno pokrenite tijek rada `build` (Actions, Run workflow) i upišite oznaku, na primjer `v0.1.0-alpha.15`. Gradi sve platforme i stvara **nacrt** izdanja.
3. **Objava.** Otvorite nacrt, zalijepite `docs/releases/<tag>.md` u opis, označite pre-release i pritisnite Publish. **Ne mijenjajte naziv oznake u nacrtu**: datoteke unutra izgrađene su kao inačica iz `Cargo.toml`, a drukčija oznaka čini da program javlja jednu inačicu, a izdanje kaže drugu (pa provjera ažuriranja zauvijek nudi ažuriranje). Tijek rada odbija oznaku koja već pokazuje na drugi commit.

## Ako je broj objavljen greškom

Ne koristite ga ponovno. Ručno izbrišite to izdanje i njegovu oznaku te objavite sljedeći broj.

## Nikad ne stvarajte izdanje ručno

Tijek rada `build` sam stvara nacrt, sa svim priloženim datotekama. Izdanje stvoreno ručno s istom oznakom (čak i nacrt) je prazno i uzrokuje neuspjeh tog završnog koraka. Ako se to dogodi: izbrišite prazno izdanje (oznaku zadržite) i upotrijebite **Re-run failed jobs** na pokretanju izrade.
