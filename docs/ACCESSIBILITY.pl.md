# Dostępność

Colibri Companion ma być użyteczny dla jak największej liczby osób. Wszystko, co poniżej, jest
dostępne w **Dostępność** na górnym pasku (lub pod `Ctrl+Shift+A`).

## Co jest dostępne

| Potrzeba | Co robi aplikacja |
| --- | --- |
| Słaby wzrok | Rozmiar tekstu od 80% do 300%; wygląd o wysokim kontraście; krój pisma Atkinson Hyperlegible (SIL OFL); większy odstęp między wierszami i przyciskami; gruby obrys wokół elementu, na którym jest klawiatura |
| Ślepota | Interfejs jest udostępniany czytnikom ekranu przez AccessKit; każdą odpowiedź można odczytać na głos głosem samego komputera (przycisk, `Ctrl+Shift+S` lub automatycznie) |
| Ślepota barw | Paleta niebiesko-pomarańczowa zamiast zielono-czerwonej we wszystkich trzech wyglądach |
| Ręce i ruch | Przyciski do 64 punktów wysokości; cała aplikacja działa wyłącznie z klawiatury; nigdy nie jest wymagane przeciąganie ani precyzyjny ruch Esc zamyka otwarte okno, nawet z pola tekstowego, a żadne okno nigdy nie wychodzi poza ekran. |
| Słuch | Aplikacja nigdy nie wydaje dźwięku i nigdy nie prosi o słuchanie; pasek zadań może mrugać, gdy odpowiedź jest gotowa |
| Dysleksja, uwaga, obciążenie poznawcze | Czytelny krój pisma, luźniejsze wiersze, brak animacji, proste menu oraz styl odpowiedzi *prosty język* (krótkie zdania, codzienne słowa) |

Siedem ustawień wstępnych (słaby wzrok, ślepota, trudne do kontrolowania ruchy, dysleksja, łatwiejsze
czytanie, ślepota barw, słuch) ustawia rozsądne zestawy jednym kliknięciem; każdą opcję można potem zmienić osobno.

## Jak to jest sprawdzane

* Każda para koloru tekstu i tła używana przez interfejs, we wszystkich trzech wyglądach i z paletą
  dla osób z zaburzeniami widzenia barw włączoną lub wyłączoną, musi osiągać kontrast 4,5 : 1 (WCAG AA dla zwykłego tekstu). To jest test
  jednostkowy (`theme::tests::every_look_is_readable`), więc zmiana koloru, która go łamie, powoduje niepowodzenie kompilacji.
* Kolory dobry/zły w palecie dla osób z zaburzeniami widzenia barw muszą się też różnić jasnością, aby pozostały
  rozróżnialne w skali szarości.
* Tekst przekazywany programowi mowy trafia na standardowe wejście lub w zmiennej środowiskowej, nigdy
  w wierszu poleceń, więc odpowiedź nie może zostać wzięta za opcję (przetestowane jednostkowo).

## Czego **nie** zweryfikowano

* Aplikacji nie wypróbowano z prawdziwym czytnikiem ekranu (NVDA, JAWS, Narrator, VoiceOver, Orca). Drzewo
  dostępności pochodzi z egui/AccessKit; przyciski wyłącznie z ikonami mogą być zapowiadane słabo. Zgłoszenia są mile widziane.
* Czytanie na głos używa `espeak-ng`/`espeak`/`spd-say` w Linuksie, `say` w macOS oraz System.Speech przez
  PowerShell w Windows. Przetestowano tylko budowanie polecenia; samej mowy tu nie słyszano. W macOS
  i Windows językiem głosu jest ten wybrany w systemie.
* *Wprowadzanie* mowy pozostawiono dyktowaniu systemu operacyjnego (Windows `Win+H`, macOS dwukrotnie `Fn`).
  Dyktowanie offline w aplikacji (whisper.cpp) jest zaplanowane w `ROADMAP-INTERCONNECT.md`.
* Skanowanie dla przełączników i śledzenia wzroku nie jest zaimplementowane; narzędzia systemu operacyjnego działają na bazie obsługi klawiatury.
