# Dostępność

Colibri Companion ma być użyteczny dla jak największej liczby osób. Wszystko, co opisano poniżej,
jest dostępne w sekcji **Dostępność** na górnym pasku (lub pod skrótem `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Co jest dostępne

| Potrzeba | Co robi aplikacja |
| --- | --- |
| Słaby wzrok | Rozmiar tekstu od 80% do 300%; wygląd o wysokim kontraście; krój pisma Atkinson Hyperlegible (SIL OFL); więcej miejsca między wierszami i przyciskami; gruby obrys wokół elementu, na którym znajduje się fokus klawiatury |
| Ślepota | Interfejs jest udostępniany czytnikom ekranu przez AccessKit; każdą odpowiedź można odczytać na głos głosem samego komputera (przycisk, `Ctrl+Shift+S` lub automatycznie) |
| Ślepota barw | Niebiesko-pomarańczowa paleta zamiast zielono-czerwonej we wszystkich trzech wyglądach |
| Ręce i ruch | Przyciski o wysokości do 64 punktów; cała aplikacja działa wyłącznie z klawiatury; nigdy nie jest wymagane przeciąganie ani precyzyjny ruch Esc zamyka otwarte okno, nawet z pola tekstowego, a żadne okno nie wychodzi poza ekran. |
| Słuch | Aplikacja nigdy nie wydaje dźwięku i nigdy nie prosi o słuchanie; pasek zadań może zamigać, gdy odpowiedź jest gotowa |
| Dysleksja, uwaga, obciążenie poznawcze | Czytelny krój pisma, luźniejsze wiersze, brak animacji, proste menu oraz styl odpowiedzi w *prostym języku* (krótkie zdania, codzienne słowa) |

Siedem ustawień wstępnych (słaby wzrok, ślepota, trudności z kontrolą ruchów, dysleksja, łatwiejsze czytanie, ślepota barw, słuch) ustawia rozsądne zestawy opcji jednym kliknięciem; potem każdą opcję można zmienić osobno.

## Jak to jest sprawdzane

* Każda para koloru tekstu i tła używana przez interfejs, we wszystkich trzech wyglądach i z włączoną lub wyłączoną
  paletą dla osób z zaburzeniami widzenia barw, musi osiągać kontrast 4,5 : 1 (WCAG AA dla zwykłego tekstu). To jest test
  jednostkowy (`theme::tests::every_look_is_readable`), więc zmiana koloru, która go łamie, powoduje niepowodzenie kompilacji.
* Dobre i złe kolory w palecie dla osób z zaburzeniami widzenia barw muszą się też różnić jasnością, aby
  pozostały rozróżnialne w skali szarości.
* Tekst wysyłany do programu mowy jest przekazywany przez standardowe wejście lub zmienną środowiskową, nigdy
  w wierszu polecenia, więc odpowiedź nigdy nie zostanie wzięta za opcję (przetestowane jednostkowo).

## Czego **nie** zweryfikowano

* Aplikacji nie wypróbowano z prawdziwym czytnikiem ekranu (NVDA, JAWS, Narrator, VoiceOver, Orca). Drzewo
  dostępności pochodzi z egui/AccessKit; przyciski zawierające tylko ikonę mogą być słabo odczytywane. Zgłoszenia są mile widziane.
* Czytanie na głos korzysta z `espeak-ng`/`espeak`/`spd-say` w systemie Linux, `say` w macOS oraz System.Speech przez
  PowerShell w systemie Windows. Przetestowano tylko budowanie polecenia; samej mowy tu nie słyszano. W macOS
  i Windows językiem głosu jest ten wybrany w systemie.
* *Wprowadzanie* głosowe pozostawiono dyktowaniu systemu operacyjnego (Windows `Win+H`, macOS dwukrotnie `Fn`).
  Dyktowanie offline w samej aplikacji (whisper.cpp) jest zaplanowane w `ROADMAP-INTERCONNECT.md`.
* Skanowanie dla obsługi przełącznikowej i śledzenia wzroku nie jest zaimplementowane; narzędzia systemu operacyjnego działają na bazie obsługi klawiatury.
