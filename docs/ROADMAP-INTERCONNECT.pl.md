# Plan wzajemnych połączeń: od okna czatu do zdolnego asystenta

Cel: połączyć model lokalny ze wszystkim, co mnoży jego możliwości, przy czym człowiek
pozostaje u steru. Każdy krok trzyma się trzech zasad: **najpierw lokalnie, nic nie wychodzi bez zgody,
każde działanie można zobaczyć i cofnąć.**

## 0. Ramy bezpieczeństwa (budowane najpierw, używane przez wszystko poniżej)
- **Poziomy uprawnień** (zob. `platforms.rs`): Odczyt → Wyszukiwanie → Zapis → Powiadamianie → Działanie. Połączenie
  jest tworzone na jednym poziomie i nigdy nie może go przekroczyć.
- **Karta zatwierdzenia** dla każdego zapisu, wysłania i działania: pokazuje dokładnie, co się stanie, z
  opcjami *Zezwól raz / Zezwól dla tej automatyzacji / Odmów*. Odczyt nie wymaga karty.
- **Treść niezaufana** (strony WWW, zgłoszenia, e-maile, dokumenty) jest ogradzana i oznaczana jako dane.
  Wywołanie narzędzia następujące po treści niezaufanej zawsze pyta ponownie. To główna obrona przed
  wstrzykiwaniem promptów.
- **Budżety i hamulce**: kroki, wywołania modelu, minuty i bajty na uruchomienie; jeden klawisz *Zatrzymaj wszystko*.
- **Dziennik audytu** każdego żądania, które opuściło komputer, i każdego podjętego działania, w zwykłym pliku.
- **Sekrety**: tokeny domyślnie żyją w pamięci; zapisanie ich jest świadomym wyborem.

## 1. Narzędzia dla modelu (mnożnik)
Colibri udostępnia wywoływanie narzędzi w większości silników. Program oferuje modelowi mały, uczciwy zestaw narzędzi:
strona WWW, wyszukiwanie, plik repozytorium, przeszukiwanie folderów, kalkulator, Python w piaskownicy, zapytanie do tabeli,
wyszukiwanie notatek, zapis pliku, webhook. Model prosi, program sprawdza poziom i zatwierdzenie, uruchamia
i zwraca wynik jako dane.

## 2. MCP: jedno gniazdo dla tysięcy narzędzi
Mówić Model Context Protocol jako klient (i zachować `coli mcp` jako serwer). Każdy serwer MCP
(pliki, bazy danych, przeglądarki, kalendarze, narzędzia projektowe, urządzenia domowe) staje się dostępny na
tych samych zasadach zatwierdzania. To największy pojedynczy skok zasięgu przy najmniejszej ilości kodu.

## 3. Pamięć i wiedza, które rosną razem z Tobą
- Lokalny indeks (teraz BM25, później embeddingi) obejmujący foldery, notatki, zapisane czaty, kod, archiwa poczty.
- Odpowiedzi cytują użyty fragment; „pokaż mi, gdzie" go otwiera.
- Biblioteki offline: Wikipedia przez Kiwix, migawki arXiv i Wikidata, podręczniki, przepisy prawa.
- *Konstelacja*: wspomnienia jako połączone gwiazdy (tagi, osoby, projekty), które można zobaczyć i edytować.

## 4. Zmysły i głos (wszystko lokalnie)
- Słuch: whisper.cpp do dyktowania i transkrypcji spotkań.
- Mówienie: Piper lub głos systemowy, zależnie od języka interfejsu.
- Wzrok: modele przyjmujące obrazy (colibri wskazuje które), plus OCR (Tesseract) dla skanów i
  zdjęć papieru, plus kamera lub zrzut ekranu na żądanie.
- Tworzenie: Qwen-Image przez colibri, ComfyUI lub Stable Diffusion dla obrazów; narzędzia audio i wideo
  w miarę ich pojawiania się.

## 5. Wiele umysłów
- **Pojedynek**: ślepy test A/B z Elo, aby dowiedzieć się, który model jest najlepszy *dla Ciebie*.
- **Rada**: kilka modeli odpowiada, model sędzia łączy odpowiedzi i zaznacza niezgodności.
- **Router**: mały szybki model do łatwych pytań, duży do trudnych, wybierany przez
  model decyzyjny (colibri dostarcza Laya, GLiNER2.5-Decide, Clef).
- **Specjaliści**: kod, tłumaczenie, wizja, każdy wybierany automatycznie, każdy wymienialny.

## 6. Dokładność: niech model sam siebie sprawdza
- Uruchamiać napisany przez niego Python w piaskownicy i pokazywać prawdziwy wynik.
- Testy jednostkowe dla kodu, który tworzy, uruchamiane przed jego zaoferowaniem.
- Samospójność (zapytaj dwa razy, porównaj), wymagane cytaty dla faktów, przełącznik „pokaż źródła"
  oraz mała uprząż ewaluacyjna z przedziałami ufności (jak w LocalMind).

## 7. Agenci i automatyzacje
Zapisane łańcuchy kroków (odczyt, zapytanie, sprawdzenie, zapis, powiadomienie) z wyzwalaczami: ręcznie, według harmonogramu,
gdy zmieni się folder, gdy nadejdzie webhook. Szablony: poranny przegląd, szkic segregacji skrzynki odbiorczej,
obserwator repozytorium, notatki ze spotkań, notatka badawcza, przegląd tygodniowy. Każdy krok pokazuje swój poziom.

## 8. Urządzenia i świat fizyczny (na końcu i z największą ostrożnością)
Home Assistant, MQTT, urządzenia szeregowe, drukarki 3D, kamery. Domyślnie tylko do odczytu; działania przez
listę dozwolonych; nigdy zamki, alarmy ani nic, co jest krytyczne dla bezpieczeństwa.

## 9. Kilka komputerów, jeden mózg
Udostępnianie modelu w sieci domowej (mocny komputer serwuje, laptop korzysta), synchronizacja promptów,
pamięci i ustawień między maszynami (szyfrowana, peer to peer, bez chmury) oraz podział pracy między
GPU tam, gdzie silnik to obsługuje.

## 10. Uczynić to bezwysiłkowym
Przewodnik pierwszego uruchomienia, który dobiera model do sprzętu, *Tryb prosty* z pięcioma przyciskami, połączenia jednym kliknięciem
z katalogu, podpowiedzi „co mogę z tym zrobić?", widoczny panel „co model widzi w tej chwili"
i wszystko w ośmiu językach.

## Kolejność prac
1. Foldery i duże pliki, biblioteka promptów, style odpowiedzi (gotowe).
2. Dostęp online, GitHub/GitLab/Gitea/strony WWW, katalog (w toku).
3. Karty zatwierdzenia, dziennik audytu, budżety (ramy bezpieczeństwa).
4. Automatyzacje z webhookami i powiadomieniami.
5. Pojedynek, rada, router.
6. Narzędzia dla modelu, potem klient MCP.
7. Indeks i pamięć, głos i OCR.
8. Urządzenia, wiele maszyn.

Czego *nie* obiecujemy: nic z tego nie zostało jeszcze przetestowane na prawdziwych silnikach colibri z wywoływaniem narzędzi,
a każda usługa zewnętrzna z czasem zmienia swoje API; pozycje oznaczone w katalogu jako „planowane"
to plany, a nie funkcje.
