# Skurczone paczki i mapy pamięci podręcznej

Dwa rozszerzenia paczek kontekstu ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), tylko silnik corbul; clean-room, oryginalny kod).

## Skurczone paczki

Gdy teksty i pytanie razem nie mieszczą się w oknie modelu, paczki są odrzucane. Przy skurczaniu są natomiast skracane: `corbul packs --shrink auto` (skurczenie tylko w niezbędnym stopniu) lub `--shrink R` (zawsze zachowanie około ułamka `R`, od 0,1 do 1 wierszy każdej paczki). To samo dotyczy pola `"shrink": "auto"` (lub liczby) w `/v1/packs/complete`; odpowiedź wymienia wtedy, co skurczono (`"shrunk"`).

Jak: ostatnie `--shrink-window` tokenów paczki (domyślnie 16) jest czytanych ponownie i głosuje na wiersze do zachowania (SnapKV); pierwsze wiersze są zawsze zachowywane (uwaga gromadzi się właśnie tam); pozostające wartości są dopasowywane na nowo ([KV-FIT.md](KV-FIT.md); `--no-refit` to wyłącza). Zachowane klucze są następnie obracane do pozycji ich nowych miejsc, więc paczka staje się *dokładnie pamięcią podręczną swojego skróconego tekstu*: można ją sklejać i naprawiać jak każdą inną paczkę, a przy pełnej naprawie odpowiedź jest równa zwykłemu prefillowi skróconego tekstu. Pierwsze `--shrink-skip` tekstów (domyślnie 1, zwykle instrukcje) pozostaje w całości. Skurczanie następuje przy składaniu paczek; półka zachowuje pełne paczki.

W Colibri Companion: *Dokumenty → Paczki kontekstu (corbul)* → *Skurcz zbyt długie teksty*.

Ograniczenia: informacja jest tracona, w stopniu zależnym od modelu i tekstu (zmierz to za pomocą `corbul kvfit` lub okna *Zmierz skurczenie pamięci podręcznej…*); modele z warstwami z oknem przesuwnym, pamięci podręczne Q8 i pamięci podręczne akceleratorów są odrzucane; jeśli teksty nie mieszczą się nawet po usunięciu każdego tekstu, który można skurczyć, żądanie kończy się błędem. Dotychczas przetestowano tylko na malutkich losowych modelach.

## Mapy pamięci podręcznej między różnymi modelami

Paczka zapisana przez jeden model jest bezużyteczna dla innego. Jeśli oba mają ten sam tokenizator, ich wiersze pamięci podręcznej dla *tych samych tokenów* można ze sobą powiązać: `corbul map-fit SRC DST --text FILE --out MAP` czyta tekst za pomocą obu modeli i dopasowuje, dla każdej warstwy, mapę liniową (regresja grzbietowa metodą najmniejszych kwadratów, ze średnią) od wierszy kluczy i wartości SRC do wierszy DST. Klucze są porównywane bez swojej pozycji (obracane z powrotem do 0 i ponownie obracane przy wprowadzaniu), więc tablice rotacyjne i rozmiary głowic mogą się różnić; warstwy są parowane według względnej głębokości. Wypisuje błąd na wierszach wyłączonych z dopasowania obok błędu zgadywania średniej i ostrzega, jeśli mapa nie jest lepsza.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dzieli tekst na dwie paczki zapisane przez SRC, wprowadza je do DST przez mapę i odpowiada na trzy sposoby: pełnym prefillem samego DST (wzorzec prawdy), zmapowaną pamięcią podręczną ze zwykłą naprawą (`--tolerance`, domyślnie 0,02) oraz zmapowaną pamięcią podręczną bez naprawy. Wypisuje liczbę przeliczonych wierszy i to, jak daleko każda odpowiedź jest od wzorca.

Zmapowany wiersz jest tylko przypuszczeniem: zaimportowane wiersze są oznaczane jako przybliżone, a naprawa przelicza tyle, ile trzeba (wszystkie przy tolerancji 0, co jest równe zwykłemu prefillowi). Zła mapa kosztuje więc czas, nigdy poprawność. Punktem wejścia biblioteki jest `ctxpack::compose_mapped`.

Ograniczenia: tokenizatory muszą dawać identyczne identyfikatory (sprawdzane, w przeciwnym razie nic nie jest dopasowywane); mapa jest dla jednej pary modeli (odciski są sprawdzane); jej rozmiar to `kd × kd' × layers × 8` bajtów; dopasowanie trzyma wiersze kalibracyjne w pamięci (`--rows`, domyślnie 1024). Mapa liniowa między pamięciami podręcznymi niespokrewnionych modeli może być bardzo słaba; czy opłaca się dla Twojej pary, można tylko zmierzyć. Nie ma jej jeszcze w serwerze ani w Companionie, a na prawdziwej parze modeli niczego nie zmierzono.
