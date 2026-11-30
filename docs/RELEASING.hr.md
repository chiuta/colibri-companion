# Izdavanje

Kako se izdaje verzija (za održavatelja)

1. **Verzija.** Promijenite `version` u korijenskom `Cargo.toml` i `TAG` u `index.html` u novi broj (na primjer `0.1.0-alpha.15` i `v0.1.0-alpha.15`), pokrenite `cargo update -w --offline`, dodajte `docs/releases/<tag>.md`, napravite commit i push na `main`.
2. **Izgradnja.** Pričekajte da pokretanja `build` i `engine-ci` na tom commitu budu zelena. Zatim ručno pokrenite tijek rada `build` (Actions, Run workflow) i upišite oznaku, na primjer `v0.1.0-alpha.15`. On gradi sve platforme i stvara **skicu** izdanja (draft).
3. **Objava.** Otvorite skicu, zalijepite `docs/releases/<tag>.md` u opis, označite pre-release i pritisnite Publish. **Ne mijenjajte naziv oznake u skici**: datoteke unutar izgrađene su kao verzija u `Cargo.toml`, a drukčija oznaka uzrokuje da program prijavljuje jednu verziju dok izdanje navodi drugu (pa provjera ažuriranja vječno nudi ažuriranje). Tijek rada odbija oznaku koja već pokazuje na drugi commit.

## Ako je broj objavljen greškom

Nemojte ga ponovno koristiti. Ručno izbrišite to izdanje i njegovu oznaku i objavite sljedeći broj.

## Nikada ne stvarajte izdanje ručno

Tijek rada `build` sam stvara skicu, sa svim priloženim datotekama. Izdanje napravljeno ručno s istom oznakom (čak i skica) prazno je i uzrokuje neuspjeh tog završnog koraka. Ako se to dogodi: izbrišite prazno izdanje (zadržite oznaku) i upotrijebite **Re-run failed jobs** na pokretanju izgradnje.
