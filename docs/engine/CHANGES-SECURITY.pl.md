# Zmiany dotyczące bezpieczeństwa i odporności

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · **Polski** · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Inne dokumenty: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Ta strona wymienia, co znaleziono podczas przeglądu przeciwnika silnika i `corbul` oraz co z tym zrobiono, abyś mógł ocenić, na ile ufać danej funkcji. Jest to lista poprawek i ograniczeń, a nie certyfikat bezpieczeństwa: nic tutaj nie zostało zbadane przez stronę trzecią.

## Serwer

- **Żądania międzywitrynowe.** Wywołania zmieniające stan sprawdzają `Origin` i wymagają `Content-Type` JSON, więc odwiedzana strona WWW nie może sprawić, by Twoja przeglądarka wysłała dane do lokalnego `corbul serve`. Przeglądarkom wolno tylko z origin podanych w `--cors`.
- **Trasy administracyjne.** `/api/create`, `/api/delete`, `/models/load` i `/models/unload` wymagają tokenu głównego. Posiadacze kluczy API mogą z nich korzystać tylko wtedy, gdy uruchomisz serwer z `--allow-admin`.
- **Sekrety poza wierszem poleceń.** `--token-file`, `--key-file`, `--receipt-key-file` oraz zmienne `CORBUL_TOKEN` i `CORBUL_MESH_KEY` trzymają sekrety z dala od listy procesów. Zwykłe `--token`, `--key` i `--receipt-key` nadal działają i są widoczne dla innych użytkowników maszyny.
- **Limity zasobów.** `--max-kv` odrzuca żądania, których pamięć podręczna KV byłaby zbyt duża (domyślnie 8g); `--max-heavy` ogranicza liczbę równoczesnych żądań tokenizacji, szablonu i weryfikacji (domyślnie 4); limity szybkości z `--keys-file` obejmują każdą trasę, która kosztuje obliczenia; dekoder ciała dzielonego (chunked) jest liniowy; `POST /v1/quotes/verify` ma limity rozmiaru tekstu i źródeł.
- **Dzienniki.** Tekst promptów nie jest zapisywany w dzienniku, chyba że podano `--log-prompts`; `--no-log` wyłącza dziennik.
- **Interfejs WWW.** Sama strona jest publiczna (nie zawiera sekretów); każde wywołanie, które wykonuje, wymaga tokenu.
- **Ograniczenie, które pozostaje:** serwer mówi zwykłym HTTP. Powiąż go z `127.0.0.1` (domyślnie) albo postaw przed nim TLS.

## Mesh

- Wzajemne uzgadnianie HMAC-SHA256 ze współdzielonym kluczem o długości co najmniej 8 znaków, MAC w każdej ramce, limity rozmiarów uzgadniania i ramek.
- Wykrywanie UDP jest opcjonalne (`--discovery`, `--discovery-port`), a odpowiedzi nie są większe od sondy, więc worker nie może posłużyć jako wzmacniacz.
- **Ograniczenie, które pozostaje:** ruch jest uwierzytelniany, ale nie szyfrowany; klucz jest wspólny dla wszystkich w meshu; przetestowano tylko na pętli zwrotnej.

## Pliki, pobierania i łączenia

- Parsowanie GGUF bierze rzeczywistą długość pliku (`parse_with_len`); budowa tokenizatora używa trie z limitem rozmiaru fragmentu; obcięte i uszkodzone pliki zwracają błędy w testach przeciwnika.
- Pobierania: przypinanie do SHA commita, pułapy rozmiaru, odmowa przekierowań na zwykłe http, anonimowy zapasowy `wget` (token nigdy mu nie jest przekazywany), kontrole SHA-256.
- Łączenia nie podążają za dowiązaniami symbolicznymi i odmawiają nadpisania wyniku, o ile nie podano `--overwrite`; kształty i zakresy są sprawdzane przed zapisem.
- Dekodery obrazów egzekwują `Limits` przed alokacją i ograniczają ekspansję deflate; czytnik WAV ma limity dla wrogich plików.

## Dekodowanie i weryfikacja

- Dekodowanie gramatyk, wyrażeń regularnych i schematów JSON ma budżety pracy; blokada cytatów jest liniowa z limitami i zgłasza `limit_hit`, gdy limit ją zatrzyma.
- Paragony mają limity rozmiaru; migawki mogą być pieczętowane kluczowym HMAC; paragony i migawki używają łańcuchów SHA-256.
- Poprawki poprawności znalezione w przeglądzie: nieaktualne prawdopodobieństwa po top-k/top-p (teraz renormalizowane), alias `typ_p`, przecinki dziesiętne w obsłudze liczb, limity lookahead poza kontekstem, wynik grupy DeepSeek-V2, dokładność wsadu skwantowanego (`exact_batch`).

## Niewykonane lub niezweryfikowane

- Brak audytu strony trzeciej, brak kampanii fuzzingu poza testami przeciwnika w repozytorium, brak testu penetracyjnego `corbul serve`.
- `ToolStream::push` może wielokrotnie przeskanować swój bufor (kwadratowo względem długości wyjścia aż do `--max-tokens`).
- `GrammarCache` istnieje, ale CLI jeszcze go nie używa.
- Licencje zależności ostatnio sprawdzono za pomocą `cargo-deny` przy commicie b496ba5.
- Workflow CI nigdy nie działały; ścieżki kodu dla ARM, macOS i Windows nie były tu wykonywane.
