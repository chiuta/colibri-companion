# Paczki kontekstu

Ponowne użycie pracy wykonanej nad tekstem, gdy pojawia się on ponownie w innym prompcie (tylko silnik corbul; clean-room, oryginalny kod).

Pamięć podręczna prefiksu trafia tylko wtedy, gdy wspólny tekst występuje na początku. *Paczka* to pamięć podręczna KV jednego tekstu obliczona osobno i przechowywana na półce (podpisany magazyn migawek z limitem LRU).

`compose` układa paczki jedna po drugiej: wiersze są kopiowane, a ich klucze obracane o różnicę pozycji (dokładnie), po czym początek każdej kolejnej paczki jest przeliczany w rosnących oknach, aż zmierzona zmiana wierszy spadnie poniżej tolerancji. Pytanie jest zawsze liczone od nowa.

`tolerance = 0` przelicza wszystko i jest równe pełnemu prefillowi. Modele z warstwami z oknem przesuwnym, wypchniętymi pamięciami podręcznymi lub pamięciami podręcznymi akceleratorów są odrzucane i wracają do zwykłego prefillu.

Niedokładne do czasu naprawy: stan z wstawionymi wierszami zgłasza `is_exact() == false` i nigdy nie jest zapisywany na dysk.

Ograniczenia: silnik colibri JustVugga nie potrafi eksportować pamięci podręcznych, więc działa to tylko z corbul. Przetestowano na małych modelach syntetycznych; jakość na prawdziwych modelach nie została jeszcze zmierzona.

## Wiersz poleceń

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` odkłada każdy plik na półkę jednokrotnie, a następnie odpowiada, używając zapisanych paczek w dowolnej kolejności. `--check` uruchamia także pełny prefill i wypisuje różnicę wyników oraz czas każdego z nich.

## Serwer

`corbul serve MODEL --packs DIR [--packs-cap 2g]` dodaje `POST /v1/packs/complete` z `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odpowiedź zawiera `text`, `usage` i obiekt `packs` (które teksty były już na półce, wiersze skopiowane, przeliczone, świeże i zapisane oraz zmianę zmierzoną przy każdym złączeniu). Zwykłe zachłanne uzupełnianie tekstu; bez szablonu czatu.

## W Colibri Companion

Przy włączonych dokumentach zaznacz *Użyj ponownie wcześniejszej pracy*. Każdy odnaleziony fragment staje się paczką oznaczoną swoim źródłem (a nie pozycją w rankingu), dzięki czemu ten sam fragment jest używany ponownie niezależnie od kolejności. Wymaga to corbul uruchomionego z `--packs`; przy każdym innym silniku ustawienie jest ignorowane i działa zwykły czat. Odpowiedź przychodzi w całości, a nie słowo po słowie.
