# Zmniejszanie pamięci podręcznej i dopasowywanie wartości

`corbul kvfit MODEL --text FILE --question Q` mierzy, ile kosztuje zachowanie tylko części wierszy pamięci podręcznej tekstu (wybiera je SnapKV), z **dopasowywaniem wartości**, które pozostają, i bez niego.

Ostatnie `--window` tokenów tekstu jest zapisywanych jako zapytania próbkujące. Wartości zachowanych wierszy są następnie przesuwane jak najmniej tak, aby uwaga nad nimi równała się, na próbkach, temu, co dała uwaga nad wszystkimi wierszami (grzbietowa metoda najmniejszych kwadratów w postaci dualnej, `crates/engine/src/kvfit.rs`). Dopasowanie nigdy nie może być gorsze niż zwykłe wartości *na próbkach*; czy pomaga przy pytaniu, którego nikt nie próbkował, zależy od modelu i tekstu, i mówi o tym tylko to polecenie uruchomione na Twoim modelu.

Opcje: `--budget 0.25` (część zachowanych wierszy), `--window 16`, `--ridge 0.01`, `--max-new 32`. Wypisuje błąd dopasowania na próbkach, największą różnicę pierwszych wyników względem pełnej pamięci podręcznej, czy pierwszy token się zgadza i ile pierwszych tokenów odpowiedzi się zgadza.

Ograniczenia: tylko wartości (klucze niosą pozycję i zostają; waga usuniętych wierszy nie jest modelowana), warstwy z oknem przesuwnym pozostają bez zmian, dopasowanie kosztuje czas proporcjonalny do liczby wierszy × liczby próbek na głowicę. Od tego czasu połączone z pakietami kontekstu: zob. SHRINK-MAP.md (`--shrink`). Na prawdziwym modelu nie zmierzono jeszcze niczego.

Pakiety kontekstu można też odkładać na półkę w połowie rozmiaru: `corbul packs --pack-kv f16` i `corbul serve --packs-kv f16` (zaokrąglenie F16 w każdym wierszu) oraz kompresować bezstratnie: `--pack-compress`, `--packs-compress`.

W Colibri Companion: *Dokumenty → Pakiety kontekstu (corbul)* zawiera opcje F16 i kompresji (stosowane przy następnym uruchomieniu corbul) oraz *Zmierz zmniejszanie pamięci podręcznej…*, które uruchamia to polecenie na modelu, który corbul aktualnie uruchamia (wczytuje model po raz drugi).
