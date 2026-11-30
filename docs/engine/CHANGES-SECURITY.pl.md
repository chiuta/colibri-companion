# Zmiany dotyczące bezpieczeństwa i odporności

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Polski**

Inne dokumenty: [ENGINE.md](ENGINE.pl.md) · [QUICKSTART.md](QUICKSTART.pl.md)

Ta strona wymienia, co wykazał kontradyktoryjny przegląd silnika i `corbul` oraz co z tym zrobiono, abyś mógł ocenić, na ile ufać danej funkcji. To lista poprawek i ograniczeń, a nie certyfikat bezpieczeństwa: nic z tego nie zostało zbadane przez niezależny podmiot.

## Serwer

- **Żądania z innych witryn.** Wywołania zmieniające stan sprawdzają `Origin` i wymagają JSON-owego `Content-Type`, więc odwiedzana przez Ciebie strona internetowa nie może sprawić, by Twoja przeglądarka wysłała dane do lokalnego `corbul serve`. Przeglądarkom wolno łączyć się wyłącznie z originów, które podasz w `--cors`.
- **Trasy administracyjne.** `/api/create`, `/api/delete`, `/models/load` i `/models/unload` wymagają głównego tokenu. Posiadacze kluczy API mogą z nich korzystać tylko wtedy, gdy uruchomisz serwer z `--allow-admin`.
- **Sekrety poza wierszem poleceń.** `--token-file`, `--key-file`, `--receipt-key-file` oraz zmienne `CORBUL_TOKEN` i `CORBUL_MESH_KEY` chronią sekrety przed pojawieniem się na liście procesów. Zwykłe `--token`, `--key` i `--receipt-key` nadal działają i są widoczne dla innych użytkowników komputera.
- **Limity zasobów.** `--max-kv` odrzuca żądania, których pamięć podręczna KV byłaby zbyt duża (domyślnie 8g); `--max-heavy` ogranicza liczbę jednocześnie obsługiwanych żądań tokenizacji, szablonów i weryfikacji (domyślnie 4); limity szybkości z `--keys-file` obejmują każdą trasę, która kosztuje moc obliczeniową; dekoder ciała w kodowaniu chunked działa liniowo; `POST /v1/quotes/verify` ma górne granice rozmiaru tekstu i źródeł.
- **Dzienniki.** Tekst promptów nie jest zapisywany w dzienniku, chyba że podasz `--log-prompts`; `--no-log` wyłącza dziennik.
- **Interfejs internetowy.** Sama strona jest publiczna (nie zawiera żadnych sekretów); każde wywołanie, które wykonuje, wymaga tokenu.
- **Pozostające ograniczenie:** serwer mówi zwykłym HTTP. Powiąż go z `127.0.0.1` (domyślnie) albo postaw przed nim TLS.

## Sieć (mesh)

- Wzajemny handshake HMAC-SHA256 ze wspólnym kluczem o długości co najmniej 8 znaków, MAC w każdej ramce, górne granice rozmiarów handshake'u i ramek.
- Wykrywanie przez UDP trzeba włączyć samodzielnie (`--discovery`, `--discovery-port`), a odpowiedzi nie są większe niż zapytanie, więc węzła roboczego nie da się użyć jako wzmacniacza.
- **Pozostające ograniczenie:** ruch jest uwierzytelniany, ale nie szyfrowany; klucz jest wspólny dla wszystkich w sieci; testowano tylko na pętli zwrotnej (loopback).

## Pliki, pobieranie i scalanie

- Parsowanie GGUF uwzględnia rzeczywistą długość pliku (`parse_with_len`); tokenizer jest budowany na trie z górną granicą rozmiaru fragmentu; ucięte i uszkodzone pliki zwracają w testach kontradyktoryjnych błędy.
- Pobieranie: przypinanie do SHA commita, górne granice rozmiaru, odmowa przekierowań na zwykły http, anonimowy zapasowy `wget` (nigdy nie dostaje tokenu), sprawdzanie SHA-256.
- Scalanie nie podąża za dowiązaniami symbolicznymi i odmawia nadpisania pliku wynikowego, chyba że podasz `--overwrite`; kształty i zakresy są sprawdzane przed zapisem.
- Dekodery obrazów egzekwują `Limits` przed alokacją pamięci i ograniczają rozwinięcie deflate; czytnik WAV ma limity na wypadek wrogich plików.

## Dekodowanie i weryfikacja

- Dekodowanie według gramatyki, wyrażeń regularnych i schematu JSON ma budżety pracy; blokada cytatów działa liniowo, z górnymi granicami, i zgłasza `limit_hit`, gdy granica ją zatrzyma.
- Potwierdzenia mają górne granice rozmiaru; migawki można opieczętować kluczowanym HMAC; potwierdzenia i migawki używają łańcuchów SHA-256.
- Poprawki poprawności znalezione w przeglądzie: nieaktualne prawdopodobieństwa po top-k/top-p (teraz renormalizowane), alias `typ_p`, przecinki dziesiętne w obsłudze liczb, limity wybiegania naprzód poza kontekst, ocena grup w DeepSeek-V2, dokładność wsadu skwantyzowanego (`exact_batch`).

## Czego nie zrobiono lub nie zweryfikowano

- Brak audytu niezależnego podmiotu, brak kampanii fuzzingu poza testami kontradyktoryjnymi z repozytorium, brak testu penetracyjnego `corbul serve`.
- `ToolStream::push` może wielokrotnie przeskanowywać swój bufor (kwadratowo względem długości wyniku, do `--max-tokens`).
- `GrammarCache` istnieje, ale CLI jeszcze go nie używa.
- Licencje zależności ostatnio sprawdzono za pomocą `cargo-deny` przy commicie b496ba5.
- Przepływy pracy CI nigdy nie zostały uruchomione; ścieżki kodu dla ARM, macOS i Windows nie były tu wykonywane.
