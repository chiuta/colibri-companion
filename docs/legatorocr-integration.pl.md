# Integracja z LegatorOCR

Stan: biblioteka w `crates/core/src/legatorocr.rs`, podłączona do okna Dokumenty przez
`crates/app/src/ocr_ui.rs` (sekcja „Zeskanowane pliki (LegatorOCR)”). Przetestowano z prawdziwym plikiem binarnym `legatorocr 0.2.0-pre.65` na jednej wygenerowanej stronie
czystego tekstu syntetycznego; nigdy na prawdziwym skanie książki.

## Co robi

LegatorOCR (github.com/chiuta/LegatorOCR, **Apache-2.0**) zamienia skany w przeszukiwalny PDF lub tekst.
Colibri Companion (Apache-2.0) nigdy nie linkuje ani nie kopiuje jego kodu; jedynie uruchamia program jako
polecenie zewnętrzne, na co pozwalają obie licencje.

1. `locate` / `locate_in`: szuka pliku wykonywalnego `legatorocr` (folder podany przez użytkownika, potem
   folder aplikacji, potem `PATH`). Tylko system plików, bez sieci.
2. `version`: uruchamia `legatorocr --version`; odpowiedź musi zaczynać się od `legatorocr`, więc
   niepowiązany plik o tej samej nazwie nie zostanie wzięty za program.
3. `collect_inputs`: jeden obraz lub PDF albo obrazy i pliki PDF znajdujące się bezpośrednio w folderze, w kolejności
   nazw (najwyżej 2000).
4. `read_scan`: uruchamia `legatorocr <pages> --ocr --lang <code> --txt <file> --format none
   --out-dir <dir>` (plus `--clean-text` dla rumuńskiego) przez `proc::run_capture` z limitem
   czasu, a następnie odczytuje tekst z powrotem (najwyżej 32 MB).
5. `ingest_scan`: dodaje ten tekst do kolekcji dokumentów (`rag::Library::add_document`) pod
   nazwą `<file or folder> (OCR)`. Lokalny model odpowiada wtedy na podstawie skanu, a fragmenty są
   cytowane pod tą nazwą jak każdy inny dokument.

Bezpieczeństwo: argumenty są przekazywane pojedynczo (bez powłoki); dane wejściowe są zamieniane na ścieżki bezwzględne, aby plik
o nazwie `-x.png` nie został odczytany jako opcja; kod języka jest sprawdzany (`clean_lang`); wyjście jest
ograniczone; uruchomienie, które się nie kończy, jest zabijane; niepowodzenia są zwracane wraz z ostatnimi wierszami
wyjścia błędów programu; nic nie startuje, dopóki nie zostanie wywołane.

## Uczciwe ograniczenia

- Tekst pochodzi z OCR. Nie jest zweryfikowaną transkrypcją, a jakość OCR (i to, które języki działają)
  zależy od LegatorOCR i zainstalowanych pakietów językowych Tesseract: `legatorocr --doctor` je wymienia
  (na maszynie testowej brakowało modeli rumuńskiego i węgierskiego).
- Numery stron są tracone: cały skan jest jednym dokumentem, więc cytat wskazuje skan, a nie stronę.
- Wyszukiwanie w bibliotece opiera się na słowach kluczowych (BM25), jak dla każdego dokumentu.
- Okno pokazuje sekcję tylko wtedy, gdy program zostanie znaleziony (szukany raz, w
  tle, przy otwarciu okna; nic nie jest pobierane ani uruchamiane samo). Bez niego pojawia się
  tylko podpowiedź z `github.com/chiuta/LegatorOCR` i przycisk „Szukaj ponownie”.
- Uruchomienie odbywa się w wątku w tle z przyciskiem Zatrzymaj; LegatorOCR nie podaje wartości postępu, więc
  okno pokazuje upłynięte sekundy, a nie procent. Zamknięcie całej aplikacji w trakcie uruchomienia nie jest
  obsługiwane w szczególny sposób.
- Lista języków to 8 języków aplikacji odwzorowanych na kody Tesseract; to, czy któryś działa, zależy
  od danych zainstalowanych dla LegatorOCR (`legatorocr --doctor`). Aplikacja nie sprawdza tego
  wcześniej: brakujący język wraca jako własny komunikat o błędzie programu.
- Upuszczone obrazy stron (nie PDF) trafiają do pola skanu, gdy program zostanie znaleziony.

## Wypróbuj

```
cargo test -p companion-core legatorocr
LEGATOROCR_BIN=/path/to/legatorocr LEGATOROCR_TEST_PAGE=/path/to/page.png \
  cargo test -p companion-core real_legatorocr -- --nocapture
```
