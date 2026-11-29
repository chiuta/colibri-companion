# Pakiety kontekstu

Wykorzystaj ponownie pracę wykonaną nad tekstem, gdy pojawia się on ponownie w innym prompcie (tylko silnik corbul; clean-room, oryginalny kod).

Pamięć podręczna prefiksów trafia tylko wtedy, gdy wspólny tekst stoi na początku. *Pakiet* to pamięć podręczna KV jednego tekstu obliczona osobno i przechowywana na półce (podpisany magazyn migawek z limitem LRU).

`compose` układa pakiety jeden po drugim: wiersze są kopiowane, a ich klucze obracane o różnicę pozycji (dokładnie), po czym początek każdego kolejnego pakietu jest przeliczany w rosnących oknach, aż zmierzona zmiana wierszy spadnie poniżej tolerancji. Pytanie zawsze jest liczone od nowa.

`tolerance = 0` przelicza wszystko i jest równoważne pełnemu prefillowi. Modele z warstwami z oknem przesuwnym, z usuniętymi pamięciami podręcznymi lub z pamięciami podręcznymi akceleratora są odrzucane i wracają do zwykłego prefillu.

Niedokładny, dopóki nie zostanie naprawiony: stan z przeniesionymi wierszami zgłasza `is_exact() == false` i nigdy nie jest zapisywany na dysk.

Ograniczenia: silnik colibri autorstwa JustVugg nie potrafi eksportować pamięci podręcznych, więc działa to tylko z corbul. Przetestowano na małych modelach syntetycznych; jakość na prawdziwych modelach nie została jeszcze zmierzona.

## Wiersz poleceń

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` odkłada każdy plik na półkę raz, a następnie odpowiada, korzystając z zapisanych pakietów w dowolnej kolejności. `--check` uruchamia też pełny prefill i wypisuje różnicę wyników oraz czas każdego z nich.

## Serwer

`corbul serve MODEL --packs DIR [--packs-cap 2g]` dodaje `POST /v1/packs/complete` z `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpowiedź zawiera `text`, `usage` oraz obiekt `packs` (które teksty były już na półce, ile wierszy skopiowano, przeliczono, ile było nowych i zapisanych oraz zmianę zmierzoną na każdym złączeniu). Zwykłe zachłanne uzupełnianie tekstu; bez szablonu czatu.

## W Colibri Companion

Po włączeniu dokumentów zaznacz *Użyj ponownie wcześniejszej pracy*. Każdy odnaleziony fragment staje się pakietem oznaczonym swoim źródłem (a nie pozycją w rankingu), więc ten sam fragment jest wykorzystywany ponownie niezależnie od kolejności. Wymaga to uruchomienia corbul z `--packs`; z innym silnikiem to ustawienie jest ignorowane i działa zwykły czat. Odpowiedź przychodzi w całości, a nie słowo po słowie.
