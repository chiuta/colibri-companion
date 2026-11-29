# Wydawanie wersji

Jak powstaje wydanie (dla opiekuna projektu)

1. **Wersja.** Zmień `version` w głównym `Cargo.toml` i `TAG` w `index.html` na nowy numer (na przykład `0.1.0-alpha.15` i `v0.1.0-alpha.15`), uruchom `cargo update -w --offline`, dodaj `docs/releases/<tag>.md`, zatwierdź i wypchnij do `main`.
2. **Budowanie.** Poczekaj, aż uruchomienia `build` i `engine-ci` dla tego commita będą zielone. Następnie uruchom ręcznie workflow `build` (Actions, Run workflow) i wpisz tag, na przykład `v0.1.0-alpha.15`. Zbuduje on wszystkie platformy i utworzy **roboczą** wersję wydania (draft).
3. **Publikacja.** Otwórz wersję roboczą, wklej `docs/releases/<tag>.md` do opisu, zaznacz pre-release i naciśnij Publish. **Nie zmieniaj nazwy tagu w wersji roboczej**: pliki w środku zostały zbudowane jako wersja z `Cargo.toml`, a inny tag sprawia, że program zgłasza jedną wersję, podczas gdy wydanie podaje inną (przez co sprawdzanie aktualizacji w nieskończoność proponuje aktualizację). Workflow odrzuca tag, który już wskazuje na inny commit.

## Jeśli numer został opublikowany przez pomyłkę

Nie używaj go ponownie. Usuń ręcznie to wydanie i jego tag, a następnie opublikuj kolejny numer.

## Nigdy nie twórz wydania ręcznie

Workflow `build` sam tworzy wersję roboczą, ze wszystkimi dołączonymi plikami. Wydanie utworzone ręcznie z tym samym tagiem (nawet robocze) jest puste i powoduje niepowodzenie tego ostatniego kroku. Jeśli tak się stanie: usuń puste wydanie (zachowaj tag) i użyj **Re-run failed jobs** w uruchomieniu build.
