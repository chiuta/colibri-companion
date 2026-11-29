# Plan rozwoju integracji: od okna czatu do zdolnego asystenta

Cel: połączyć lokalny model ze wszystkim, co mnoży jego możliwości, przy czym
to człowiek pozostaje za sterami. Każdy krok zachowuje trzy zasady: **najpierw lokalnie, nic nie wychodzi bez zgody,
każde działanie można zobaczyć i cofnąć.**

## 0. Ramy bezpieczeństwa (budowane jako pierwsze, używane przez wszystko poniżej)
- **Poziomy uprawnień** (zob. `platforms.rs`): Odczyt → Wyszukiwanie → Zapis → Powiadomienie → Działanie. Połączenie
  jest tworzone na jednym poziomie i nigdy nie może go przekroczyć.
- **Karta zatwierdzenia** dla każdego zapisu, wysłania i działania: pokazuje dokładnie, co się wydarzy, z opcjami
  *Zezwól raz / Zezwól dla tej automatyzacji / Odmów*. Odczyt nie wymaga karty.
- **Treści niezaufane** (strony internetowe, zgłoszenia, e-maile, dokumenty) są odgradzane i oznaczane jako dane.
  Wywołanie narzędzia następujące po niezaufanej treści zawsze pyta ponownie. To główna obrona przed
  wstrzykiwaniem promptów.
- **Budżety i hamulce**: kroki, wywołania modelu, minuty i bajty na jedno uruchomienie; jeden klawisz *Zatrzymaj wszystko*.
- **Dziennik audytu** każdego żądania, które opuściło komputer, i każdego podjętego działania, w zwykłym pliku.
- **Sekrety**: tokeny domyślnie żyją w pamięci; ich zapisanie jest wyraźnym wyborem.

## 1. Narzędzia dla modelu (mnożnik)
Colibri udostępnia wywoływanie narzędzi w większości silników. Program oferuje modelowi mały, uczciwy zestaw narzędzi:
strona internetowa, wyszukiwanie, plik z repozytorium, przeszukiwanie folderu, kalkulator, Python w piaskownicy, zapytanie do tabeli,
wyszukiwanie notatek, zapis pliku, webhook. Model prosi, program sprawdza poziom i zatwierdzenie, uruchamia narzędzie
i zwraca wynik jako dane.

## 2. MCP: jedno gniazdo dla tysięcy narzędzi
Mówienie protokołem Model Context Protocol jako klient (przy zachowaniu `coli mcp` jako serwera). Każdy serwer MCP
(pliki, bazy danych, przeglądarki, kalendarze, narzędzia projektowe, urządzenia domowe) staje się dostępny na tych
samych zasadach zatwierdzania. To największy pojedynczy skok zasięgu przy najmniejszej ilości kodu.

## 3. Pamięć i wiedza, które rosną razem z Tobą
- Lokalny indeks (teraz BM25, później osadzenia) obejmujący foldery, notatki, zapisane czaty, kod, archiwa poczty.
- Odpowiedzi cytują fragment, z którego skorzystały; „pokaż mi gdzie” go otwiera.
- Biblioteki offline: Wikipedia przez Kiwix, migawki arXiv i Wikidata, podręczniki, ustawy.
- *Konstelacja*: wspomnienia jako połączone gwiazdy (tagi, osoby, projekty), które możesz oglądać i edytować.

## 4. Zmysły i głos (wszystko lokalnie)
- Słyszenie: whisper.cpp do dyktowania i transkrypcji spotkań.
- Mówienie: Piper lub głos systemowy, zależnie od języka interfejsu.
- Widzenie: modele przyjmujące obrazy (colibri podaje, które), a także OCR (Tesseract) dla skanów i
  zdjęć papieru, a także kamera lub zrzut ekranu na żądanie.
- Tworzenie: Qwen-Image przez colibri, ComfyUI lub Stable Diffusion dla obrazów; narzędzia audio i wideo,
  w miarę ich pojawiania się.

## 5. Wiele umysłów
- **Pojedynek**: ślepe A/B z Elo, aby się dowiedzieć, który model jest najlepszy *dla Ciebie*.
- **Rada**: kilka modeli odpowiada, model-sędzia łączy odpowiedzi i sygnalizuje niezgodności.
- **Router**: mały, szybki model do łatwych pytań, duży do trudnych, wybierany przez
  model decyzyjny (colibri dostarcza Laya, GLiNER2.5-Decide, Clef).
- **Specjaliści**: kod, tłumaczenie, wizja — każdy wybierany automatycznie, każdy wymienialny.

## 6. Dokładność: niech model sam siebie sprawdza
- Uruchamianie napisanego przez niego Pythona w piaskownicy i pokazywanie prawdziwego wyniku.
- Testy jednostkowe dla kodu, który tworzy, uruchamiane przed jego zaoferowaniem.
- Samospójność (zapytaj dwa razy, porównaj), obowiązkowe cytowania dla faktów, przełącznik „pokaż swoje źródła”
  oraz mały zestaw do oceny z przedziałami ufności (jak w LocalMind).

## 7. Agenci i automatyzacje
Zapisane łańcuchy kroków (czytaj, zapytaj, sprawdź, zapisz, powiadom) z wyzwalaczami: ręcznie, według harmonogramu,
przy zmianie folderu, po nadejściu webhooka. Szablony: poranny przegląd, szkic segregacji skrzynki odbiorczej,
obserwator repozytorium, notatki ze spotkania, krótkie opracowanie badawcze, przegląd tygodnia. Każdy krok pokazuje swój poziom.

## 8. Urządzenia i świat fizyczny (na końcu i z największą ostrożnością)
Home Assistant, MQTT, urządzenia szeregowe, drukarki 3D, kamery. Domyślnie tylko do odczytu; działania przez
listę dozwolonych; nigdy zamki, alarmy ani nic krytycznego dla bezpieczeństwa.

## 9. Kilka komputerów, jeden mózg
Udostępnianie modelu w sieci domowej (mocny komputer obsługuje, laptop korzysta), synchronizowanie promptów,
pamięci i ustawień między maszynami (szyfrowane, peer to peer, bez chmury) oraz dzielenie pracy między
GPU tam, gdzie silnik to obsługuje.

## 10. Zrób to bez wysiłku
Przewodnik pierwszego uruchomienia, który dobiera model do sprzętu, *Tryb prosty* z pięcioma przyciskami, połączenia jednym kliknięciem
z katalogu, podpowiedzi „co mogę z tym zrobić?”, widoczny panel „co model widzi w tej chwili”
oraz wszystko w ośmiu językach.

## Kolejność prac
1. Foldery i duże pliki, biblioteka promptów, style odpowiedzi (gotowe).
2. Dostęp online, GitHub/GitLab/Gitea/strony internetowe, katalog (w toku).
3. Karty zatwierdzenia, dziennik audytu, budżety (ramy bezpieczeństwa).
4. Automatyzacje z webhookami i powiadomieniami.
5. Pojedynek, rada, router.
6. Narzędzia dla modelu, potem klient MCP.
7. Indeks i pamięć, głos i OCR.
8. Urządzenia, wiele maszyn.

Czego *nie* obiecujemy: nic z tego nie zostało jeszcze przetestowane z prawdziwymi silnikami colibri z wywoływaniem narzędzi,
a każda zewnętrzna usługa z czasem zmienia swoje API; pozycje oznaczone w katalogu jako „planned”
to plany, a nie funkcje.
