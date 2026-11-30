# Kurczenie pamięci podręcznej i ponowne dopasowanie wartości

`corbul kvfit MODEL --text FILE --question Q` mierzy, ile kosztuje zachowanie tylko części wierszy pamięci podręcznej tekstu (wybiera je SnapKV), z **ponownym dopasowaniem wartości** pozostających wierszy i bez niego.

Ostatnie `--window` tokenów tekstu jest zapisywanych jako zapytania sondujące. Wartości zachowanych wierszy są następnie przesuwane możliwie najmniej tak, by uwaga nad nimi była równa, na sondach, uwadze nad wszystkimi wierszami (regresja grzbietowa metodą najmniejszych kwadratów w postaci dualnej, `crates/engine/src/kvfit.rs`). Dopasowanie nigdy nie może być gorsze od zwykłych wartości *na sondach*; to, czy pomaga przy pytaniu, którego nikt nie sondował, zależy od modelu i tekstu, i mówi o tym tylko to polecenie uruchomione na Twoim modelu.

Opcje: `--budget 0.25` (ułamek zachowanych wierszy), `--window 16`, `--ridge 0.01`, `--max-new 32`. Wypisuje błąd dopasowania na sondach, największą różnicę pierwszych wyników względem pełnej pamięci podręcznej, czy pierwszy token się zgadza i ile pierwszych tokenów odpowiedzi się zgadza.

Ograniczenia: tylko wartości (klucze niosą pozycję i zostają; waga odrzuconych wierszy nie jest modelowana), warstwy z oknem przesuwnym pozostają bez zmian, dopasowanie kosztuje czas proporcjonalny do wiersze × sondy na głowicę. Od tego czasu połączone z paczkami kontekstu: zob. SHRINK-MAP.md (`--shrink`). Na prawdziwym modelu niczego jeszcze nie zmierzono.

Paczki kontekstu można też odkładać na półkę w połowie rozmiaru: `corbul packs --pack-kv f16` i `corbul serve --packs-kv f16` (zaokrąglenie do F16 w każdym wierszu) oraz kompresować bezstratnie: `--pack-compress`, `--packs-compress`.

W Colibri Companion: *Dokumenty → Paczki kontekstu (corbul)* zawiera opcje F16 i kompresji (stosowane przy następnym uruchomieniu corbul) oraz *Zmierz skurczenie pamięci podręcznej…*, które uruchamia to polecenie na modelu, na którym działa corbul (wczytuje model drugi raz).
