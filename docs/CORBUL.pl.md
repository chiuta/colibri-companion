# Uruchamianie plików GGUF za pomocą corbul

Colibri importuje tylko te rodziny modeli, które implementuje (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo i kilka innych). Plik GGUF innej rodziny, na przykład Gemma, nie daje się zaimportować. Colibri Companion próbuje wtedy własnego silnika, **corbul**, który czyta plik `.gguf` bezpośrednio.

- W *Moje modele → Wczytaj modele GGUF z folderu* każdy plik ma przycisk *Uruchom za pomocą corbul* (widoczny, gdy `corbul` znajduje się obok aplikacji lub w PATH; archiwa wydań go zawierają).
- Gdy import się nie uda, komunikat podaje nazwę pliku, zadeklarowaną architekturę i ostatnie wiersze dziennika, a corbul jest wypróbowywany automatycznie.
- corbul odpowiada pod adresem ustawionym w Ustawieniach (`server_url`, domyślnie `http://127.0.0.1:8000`), więc CartaColibri i inne programy, które tam zaglądają, mogą go zobaczyć; jeśli ten port jest zajęty, używa innego, a aplikacja o tym informuje. Czeka pół sekundy, aż port zostanie zwolniony przez model, który działał wcześniej. Półka pakietów kontekstu znajduje się w folderze danych aplikacji (zob. CONTEXT-PACKS). Zatrzymuje się, gdy zatrzymasz model, uruchomisz inny lub zamkniesz aplikację. Jego dziennik pokazuje *Pokaż dziennik*.
- *Silnik dla plików .gguf* (okno Modele i Ustawienia): corbul (własny, bezpośredni) lub colibri (natywny, najpierw konwertuje). corbul jest domyślny, gdy jest zainstalowany; *Konwertuj i użyj* zawsze korzysta z colibri, a plik `.gguf` rodziny, której corbul nie implementuje, trafia do colibri nawet wtedy, gdy wybrano corbul. *Uruchom za pomocą corbul* uruchamia także folder modelu safetensors.
- *Zalecane dla silnika corbul* ma przycisk pobierania dla każdego modelu (wymaga Pythona 3.10 lub nowszego): pobiera pliki wymienione w repozytorium Hugging Face modelu do `<models folder>/<owner>__<name>`, sprawdza wolne miejsce, pokazuje postęp, można go anulować, wznawia na wpół zapisany plik i porównuje rozmiary z wykazem w repozytorium. Repozytoria z ograniczonym dostępem, które wymagają logowania, są zgłaszane, a nie obchodzone. Przetestowane tylko z lokalnym serwerem testowym, nie z samym Hugging Face.
- *Wybierz folder…* (obok pola folderu archiwum oraz *Wybierz…* obok Ustawienia > Modele) otwiera systemowe okno wyboru folderu (PowerShell w Windows, `osascript` w macOS, `zenity` lub `kdialog` w Linuksie); jeśli żadnego nie ma, dostajesz o tym informację, a wklejenie ścieżki nadal działa. *Wczytaj modele z folderu* skanuje dodane foldery i te pod nimi oraz wyświetla każdy plik `.gguf` i folder modelu. Nie wypróbowano na prawdziwym pulpicie.
- Ograniczenia: corbul jest wolniejszy niż colibri na bardzo dużych modelach, nie ma strumieniowania ekspertów i obsługuje rodziny, które implementuje jego własny silnik; jeśli nie może wczytać pliku, komunikat podaje powód.

## Obrazy, dźwięk, i-quanty, RoBERTa (alpha.24)
Uruchamiane ręcznie poleceniem `corbul serve`: `--mmproj PROJEKTOR.gguf` pozwala na obrazy w wiadomościach (`image_url`, tylko URI `data:`); `--whisper FOLDER` udostępnia `POST /v1/audio/transcriptions` (tylko WAV); pliki i-quant (IQ1–IQ3) działają na procesorze; foldery RoBERTa/XLM-RoBERTa działają z `--encoder`. Sprawdzone tylko na małych modelach syntetycznych i wektorach odniesienia, nigdy na prawdziwym pliku.

## Szybkie czytanie długiego pytania (alpha.27)

Gemma 4 czyta pytanie we fragmentach do 256 tokenów: każda macierz wag jest czytana raz na fragment, a nie raz na token. Odpowiedź nadal powstaje token po tokenie. Nowość w alpha.27: przy długim pytaniu aplikacja na pierwszych kawałkach wypróbowuje kartę graficzną i procesor, zostawia szybszą stronę i wyłącza kartę, jeśli jej odpowiedź różni się od odpowiedzi procesora; `CORBUL_PREFILL_DEVICE=gpu` lub `=cpu` wymusza jedną stronę. O ile jest to szybsze na prawdziwym komputerze, jeszcze nie zmierzono.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mierzy, jak szybko model czyta i pisze na tym komputerze. Wynik prześlij razem ze zgłoszeniem o szybkości.

Po długim pytaniu (768 tokenów lub więcej) corbul zapisuje stan modelu w folderze `state` w danych aplikacji (albo w `--state-dir` / `CORBUL_STATE_DIR`; limit 2 GB, `--state-max`). Nowe pytanie o ten sam tekst zaczyna od tego stanu zamiast czytać tekst od nowa, także po restarcie. Potrafi to tylko Gemma 4. Pliki może czytać tylko ich właściciel i pochodzą z twojego tekstu: usuń folder, aby je skasować. Punkt kontrolny jest zachowywany tylko wtedy, gdy czytanie do niego trwało co najmniej 5 sekund (`--state-min-secs`), aby szybkie teksty nie zapełniały dysku.
