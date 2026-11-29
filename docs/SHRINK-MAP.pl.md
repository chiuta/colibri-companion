# Skrócone pakiety i mapy pamięci podręcznej

Dwa rozszerzenia pakietów kontekstu ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), tylko silnik corbul; clean-room, oryginalny kod).

## Skrócone pakiety

Gdy teksty i pytanie razem nie mieszczą się w oknie modelu, pakiety są odrzucane. Przy skracaniu są zamiast tego skracane: `corbul packs --shrink auto` (skracaj tylko tyle, ile potrzeba) lub `--shrink R` (zawsze zachowuj około części `R`, od 0,1 do 1 wierszy każdego pakietu). To samo dotyczy pola `"shrink": "auto"` (lub liczby) w `/v1/packs/complete`; odpowiedź wymienia wtedy, co skrócono (`"shrunk"`).

Jak: ostatnie `--shrink-window` tokenów pakietu (domyślnie 16) jest czytanych ponownie i głosuje na wiersze do zachowania (SnapKV); pierwsze wiersze są zawsze zachowywane (uwaga kumuluje się tam); pozostające wartości są dopasowywane na nowo ([KV-FIT.md](KV-FIT.md); `--no-refit` to wyłącza). Zachowane klucze są następnie obracane do pozycji ich nowych miejsc, więc pakiet staje się *dokładnie pamięcią podręczną swojego skróconego tekstu*: można go łączyć i naprawiać jak każdy inny pakiet, a przy pełnej naprawie odpowiedź jest równa zwykłemu prefillowi skróconego tekstu. Pierwsze `--shrink-skip` tekstów (domyślnie 1, zwykle instrukcje) pozostaje w całości. Skracanie następuje przy składaniu pakietów; półka przechowuje pełne pakiety.

W Colibri Companion: *Dokumenty → Pakiety kontekstu (corbul)* → *Skracaj teksty, które są za długie*.

Ograniczenia: informacja jest tracona, ile — zależy od modelu i tekstu (zmierz to za pomocą `corbul kvfit` lub okna *Zmierz zmniejszanie pamięci podręcznej…*); modele z warstwami z oknem przesuwnym, pamięci podręczne Q8 i pamięci podręczne akceleratora są odrzucane; jeśli teksty nie mieszczą się nawet po usunięciu każdego tekstu, który można skrócić, żądanie kończy się niepowodzeniem. Jak dotąd testowano tylko na maleńkich losowych modelach.

## Mapy pamięci podręcznej między różnymi modelami

Pakiet zapisany przez jeden model jest bezużyteczny dla innego. Jeśli oba mają wspólny tokenizer, ich wiersze pamięci podręcznej dla *tych samych tokenów* można ze sobą powiązać: `corbul map-fit SRC DST --text FILE --out MAP` czyta tekst za pomocą obu modeli i dopasowuje, dla każdej warstwy, mapę liniową (grzbietowa metoda najmniejszych kwadratów, ze średnią) z wierszy kluczy i wartości SRC do wierszy DST. Klucze są porównywane bez swojej pozycji (obracane z powrotem do 0 i ponownie obracane przy wprowadzaniu), więc tablice rotacyjne i rozmiary głowic mogą się różnić; warstwy są parowane według względnej głębokości. Wypisuje błąd na wierszach pozostawionych poza dopasowaniem obok błędu zgadywania średniej i ostrzega, jeśli mapa nie jest lepsza.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dzieli tekst na dwa pakiety zapisane przez SRC, wprowadza je do DST przez mapę i odpowiada na trzy sposoby: pełny prefill samego DST (prawda), zmapowana pamięć podręczna ze zwykłą naprawą (`--tolerance`, domyślnie 0,02) oraz zmapowana pamięć podręczna bez naprawy. Wypisuje liczbę przeliczonych wierszy i to, jak daleko od prawdy jest każda odpowiedź.

Zmapowany wiersz jest tylko przypuszczeniem: wprowadzone wiersze są oznaczane jako przybliżone, a naprawa przelicza tyle, ile trzeba (wszystkie przy tolerancji 0, co równa się zwykłemu prefillowi). Zła mapa kosztuje więc czas, nigdy poprawność. Punktem wejścia biblioteki jest `ctxpack::compose_mapped`.

Ograniczenia: tokenizery muszą dawać identyczne identyfikatory (sprawdzane, w przeciwnym razie nic nie jest dopasowywane); mapa jest dla jednej pary modeli (odciski są sprawdzane); jej rozmiar to `kd × kd' × layers × 8` bajtów; dopasowanie trzyma wiersze kalibracyjne w pamięci (`--rows`, domyślnie 1024). Mapa liniowa między pamięciami podręcznymi niespokrewnionych modeli może być całkiem słaba; czy się opłaca dla Twojej pary, można tylko zmierzyć. Nie ma jej jeszcze w serwerze ani w Companion, a na prawdziwej parze modeli nie zmierzono niczego.
