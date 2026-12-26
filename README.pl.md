# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Polski**

**Strona internetowa: https://colibri-companion.chiuta.ro** — pobieranie, filmy instruktażowe, pomoc. Ponadto: porównanie z innymi aplikacjami lokalnej SI i tryb slajdów (przycisk **Slajdy**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Przyjazna aplikacja desktopowa dla [colibri](https://github.com/JustVugg/colibri): wybierasz model dopasowany do swojego komputera, pobierasz go jednym kliknięciem, a potem rozmawiasz — model działa na Twoim komputerze; bez konta, bez usługi w chmurze.

## Uruchamianie

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Cztery kroki

(1) znajduje Pythona i colibri (a jeśli colibri brakuje, proponuje jego pobranie), (2) pozwala wybrać model (te, które nie mieszczą się w Twojej pamięci RAM, są ukryte; zalecany jest oznaczony), (3) pobiera i instaluje model, pokazując postęp oraz umożliwiając wstrzymanie i wznowienie, (4) uruchamia serwer i otwiera czat.

Czat: odpowiedzi pojawiają się na bieżąco, natychmiastowe Zatrzymaj, Markdown, zwijane rozumowanie, zapisywane rozmowy, styl (Precyzyjny / Zrównoważony / Kreatywny), kopiowanie i ponowne generowanie; wyszukiwanie w rozmowach (Ctrl/⌘+K), zmiana ich nazw (prawy przycisk myszy), edycja ostatniej wiadomości, upuszczanie plików tekstowych do wiadomości oraz zapisywanie rozmowy jako pliku .md. Motywy: jasny, ciemny, wysoki kontrast.

**Dokumenty i narzędzia:** dodaj pliki (**Więcej → Dokumenty**) i zadawaj o nie pytania: aplikacja przeszukuje je na Twoim komputerze (wyszukiwanie po słowach kluczowych, bez chmury) i pod każdą odpowiedzią pokazuje fragmenty, z których skorzystała. **Więcej → Narzędzia MCP** łączy serwery MCP, które sam dodajesz i uruchamiasz; model może poprosić o użycie narzędzia, a każde wywołanie wymaga Twojej zgody (funkcja na wczesnym etapie, zależy od tego, czy model trzyma się formatu).

Modele: trzymaj kilka na komputerze, przełączaj się między nimi lub dodawaj kolejne z jednego okna (**Modele**); najpierw proponowany jest najbardziej wydajny model, jaki Twój komputer może uruchomić (komputery z małą pamięcią RAM strumieniują ekspertów z dysku SSD). Szybkość: CUDA dla NVIDIA, Vulkan dla innych układów graficznych, w przeciwnym razie procesor — wybierane automatycznie. **Zasoby** pokazują na żywo użycie procesora, pamięci, karty graficznej i dysku, a także dowód, że nic nie opuszcza Twojego komputera (każde otwarte połączenie aplikacji i silnika wraz z poleceniem, którym możesz to sprawdzić samodzielnie). Jeśli brakuje colibri, zostanie pobrany za Ciebie (git nie jest potrzebny). Nowe wersje colibri lub tej aplikacji są wyszukiwane tylko po naciśnięciu „Sprawdź, czy jest nowa wersja” w Ustawieniach (następuje połączenie z api.github.com, który widzi Twój adres IP); można tam włączyć codzienne sprawdzanie, domyślnie wyłączone.

**Twój komputer, przeanalizowany:** w **Zasobach** aplikacja sama znajduje Twoje karty graficzne i prostymi słowami mówi, czy model mieści się w pamięci i dlaczego może działać wolno (swap, inne programy, nieużywana karta). Tylko doradza; sama nie zmienia żadnych ustawień.

**Nowsze narzędzia (wszystkie przetestowane bez prawdziwego modelu; na stronie internetowej znajdziesz, co jest, a co nie jest zweryfikowane):** zakres szybkości pod każdym modelem przed jego pobraniem (na podstawie Twojej pamięci, dysku i katalogu; nigdy nie jest to pomiar) oraz zapis ROUTE_TRACE z analizą tego, co pozwoliłoby ograniczyć odczyty z dysku; automatyczne strojenie przypiętej pamięci i wątków (**Zasoby**); **Lekkie modele dla Twojej pamięci** w oknie Modele (11 małych modeli, filtr udokumentowanego wywoływania narzędzi, kopiowanie polecenia `ollama run`); **Sprawdź cytaty** i **Zeskanowane pliki (LegatorOCR)** w oknie Dokumenty (drugie wymaga osobnego programu LegatorOCR na licencji Apache-2.0; tekst OCR nie jest zweryfikowaną transkrypcją); oraz panel **Zużycie** obok każdej odpowiedzi (czas, pierwszy token, tokeny wejściowe i wyjściowe, aktualna, średnia i szczytowa szybkość, wykorzystany kontekst, procesor, pamięć, swap i karta graficzna tego komputera; wartości ze znakiem ≈ są szacunkowe). Sekcja **Bibliografia** w oknie Dokumenty konwertuje BibTeX, RIS i CSL JSON oraz kopiuje listę referencji (APA, Harvard, IEEE); przetestowana wyłącznie na wygenerowanych wpisach. To samo okno zawiera teraz **Narzędzia badawcze**: wyszukiwanie z numerami stron, sprawdzanie cytatów z prawdziwymi stronami, potwierdzenia pochodzenia i ich weryfikację, deklarację użycia AI w 8 językach oraz miarę jakości wyszukiwania; Bibliografia zapisuje też pliki, scala duplikaty, sprawdza numery DOI/ISBN/ISSN/ORCID i zapisuje cytowania w tekście. Wyszukiwanie według znaczenia działa także w oknie, jeśli samodzielnie uruchomisz serwer osadzeń (na przykład `corbul serve --encoder`); jest przetestowane tylko z serwerem zastępczym, a style cytowania obejmują teraz Chicago i Vancouver. Całość przetestowano na małych wygenerowanych plikach, nie na prawdziwych pracach dyplomowych. Więcej w `docs/`, każdy plik w ośmiu językach (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nowość w alpha.7: sekcja **Cytowania** w oknie Dokumenty nadaje każdemu dokumentowi cytowanie (`[@name]`), które rozpoznaje Sprawdź cytaty, i kopiuje całą listę jako BibTeX, RIS, CSL JSON, APA, Harvard lub IEEE; okna nigdy nie wychodzą poza ekran (zawartość się przewija, a pasek tytułu z przyciskiem zamykania pozostaje w zasięgu), a Esc zamyka otwarte okno nawet z pola tekstowego.

**Każdy model na Twoim dysku i Twoja historia:** **Modele** wyświetlają także modele, których colibri nie pobrało (folder z `config.json` i wagami, na przykład Gemma, pojawia się jako „Kopia lokalna”; aplikacja nigdy ich nie usuwa). **Wczytaj modele z folderu** zapamiętuje dodawane foldery (przez ścieżkę lub przeciągnięcie), wyświetla znajdujące się w nich pliki .gguf, a **Konwertuj i użyj** konwertuje i uruchamia wybrany. W panelu bocznym **Historia: eksport / import** zapisuje wszystkie rozmowy jako jeden plik JSON w otwartym formacie ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), odczytywanym także przez CartaColibri) lub jako jeden plik Markdown na czat oraz importuje je z powrotem (nowsza kopia zastępuje starszą, nigdy odwrotnie). Przetestowane wyłącznie na symulowanych plikach, nie z prawdziwym modelem.

**corbul w aplikacji (alpha.20):** w **Modelach** każda pozycja „Zalecane dla silnika corbul” ma przycisk pobierania (wymaga Pythona 3.10 lub nowszego): pobiera pliki wymienione dla modelu z jego repozytorium Hugging Face do folderu modeli ustawionego w Ustawieniach (`<models folder>/<owner>__<name>`), sprawdza wolne miejsce, pokazuje postęp, można go anulować, wznawia na wpół zapisany plik i porównuje rozmiary z wykazem w repozytorium. **Przełącznik silnika** (Modele i Ustawienia) wybiera, czy plik `.gguf` działa na corbul (domyślnie, gdy jest zainstalowany), czy na colibri (najpierw konwertuje). **Wybierz folder…** otwiera systemowe okno wyboru folderu, a **Wczytaj modele z folderu** skanuje folder archiwum (oraz foldery pod nim) i wyświetla znalezione w nim modele. corbul odpowiada teraz pod adresem z Ustawień (`server_url`, domyślnie `http://127.0.0.1:8000`), więc CartaColibri i inne programy mogą go zobaczyć; jeśli ten port jest zajęty, corbul używa innego, a aplikacja o tym informuje. Pliki HQQ `view_as_float` otwierają się teraz poprawnie. Nadal niezweryfikowane: prawdziwy pulpit (okno wyboru folderu), samo pobieranie z Hugging Face oraz szybkość na karcie graficznej.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Jak to działa

Aplikacja nie zawiera colibri. Uruchamia polecenia JSON colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) i komunikuje się z jego bramą zgodną z OpenAI pod adresem `127.0.0.1`. Nigdy nie instaluje pakietów systemowych: jeśli czegoś brakuje, pokazuje polecenie do skopiowania. Twoje dane (ustawienia, rozmowy) pozostają lokalnie w folderze danych użytkownika; można go zmienić za pomocą `COLIBRI_COMPANION_HOME`.

**Nowość w alpha.28:** Wagi ternarne (TQ2_0) — [docs/TERNARY.pl.md](docs/TERNARY.pl.md)

**Nowość w alpha.27:** Gemma 4 czyta teraz pytanie we fragmentach do 256 tokenów zamiast token po tokenie i trzyma na dysku stan długiego tekstu, aby kolejne pytanie o niego nie czytało go od nowa. `corbul bench` mierzy szybkość czytania i pisania na twoim komputerze. Dotąd zmierzono tylko na jednej macierzy małego komputera, nie na prawdziwym modelu. Nowość w alpha.27: przy długim pytaniu aplikacja na pierwszych kawałkach wypróbowuje kartę graficzną i procesor, zostawia szybszą stronę i wyłącza kartę, jeśli jej odpowiedź różni się od odpowiedzi procesora; `CORBUL_PREFILL_DEVICE=gpu` lub `=cpu` wymusza jedną stronę. O ile jest to szybsze na prawdziwym komputerze, jeszcze nie zmierzono.

![corbul bench](assets/bench.svg)

*Zmierzone, nie oszacowane: `corbul bench` na czterech prawdziwych modelach, na małym komputerze z 2 rdzeniami bez karty graficznej (alpha.27). Jedno uruchomienie na model; to nie porównanie z innymi programami. Szczegóły: docs/BENCHMARKS.md.*

## corbul: silnik clean-room (alfa)

Poza aplikacją desktopową repozytorium zawiera silnik wnioskowania napisany od zera w Rust oraz `corbul` — jego wiersz poleceń i serwer lokalny (style OpenAI, Ollama i Anthropic, z interfejsem webowym pod `/`). Nie zastępuje on colibri w aplikacji.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Uczciwy stan rzeczy:** przetestowany wyłącznie na maleńkich modelach syntetycznych i na plikach referencyjnych tokenizera (12 rodzin modeli, 46 z 46 przypadków zgodnych z danymi referencyjnymi llama.cpp). Prawdziwe modele działały dotąd tylko na komputerze z Windows jednego testera (Gemma 4 z plików GGUF, częściowo na karcie graficznej), wolno i z zacięciami, których wciąż szukamy; komputer z macOS ani ARM go nie uruchomił; szybkości są szacunkami. Wczytywane są modele gęste i mixture-of-experts; Mamba, RWKV i Jamba/Bamba działają jako zwykła kontynuacja; uwaga w stylu DeepSeek, wszystkie i-quanty (IQ1–IQ4) i enkodery RoBERTa/XLM-R są zaimplementowane, a `corbul serve` przyjmuje obrazy (`--mmproj`) i transkrybuje dźwięk WAV (`--whisper`), ale nic z tego nie działało na prawdziwym pliku; GPU jest w `corbul` używane tylko częściowo. Osadzenia działają, a reranking działa z cross-encoderem BERT lub RoBERTa przez `--encoder`.

Dokumentacja (na razie po angielsku, tłumaczenia w przygotowaniu): [czym jest i czego nie robi](docs/engine/ENGINE.md) · [szybki start i każda flaga](docs/engine/QUICKSTART.md) · [cechy, które są inne](docs/engine/INNOVATIONS.md) · [proces clean-room](docs/engine/CLEANROOM.md) · [zmiany dotyczące bezpieczeństwa](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Jakość i bezpieczeństwo

- **Zgłaszanie podatności:** zob. `SECURITY.md`.
- **Aktualizacje zależności:** Dependabot jest włączony (`.github/dependabot.yml`).

Szczegóły najnowszych kontroli (formatowanie, linting, testy, audyt zależności) znajdują się w głównym README.
<!-- fff:quality:end -->

## Licencje

- Ten projekt: Apache-2.0 (`LICENSE`, `NOTICE`), tak jak colibri.
- Zależności: wyłącznie licencje permisywne, sprawdzane za pomocą `cargo deny check licenses` (`deny.toml`); pełna lista w `THIRD_PARTY_LICENSES.md`. Czcionki: Inter, JetBrains Mono i Atkinson Hyperlegible (SIL OFL 1.1, w `licenses/`).
- Modele mają własne licencje; aplikacja je pokazuje i przed pobraniem prosi o potwierdzenie.

## Platformy

Linux (x86-64, ARM64; Wayland i X11), Windows 10/11 oraz macOS (Intel i Apple Silicon) — jedna baza kodu, renderowanie OpenGL (działa na starych kartach graficznych i w maszynach wirtualnych). `.github/workflows/build.yml` buduje i testuje każdy wariant oraz tworzy gotowe do dystrybucji archiwa. W systemie Linux `packaging/linux/install.sh` dodaje aplikację do menu. Skalowanie HiDPI, skróty Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, i Esc oraz obsługa czytników ekranu (AccessKit). Zautomatyzowane kompilacje i testy obejmują wszystkie trzy systemy; ręczne testy na prawdziwych komputerach z Windows i macOS są nadal ograniczone, a etykiety dla czytników ekranu (AccessKit) nie były wypróbowane z prawdziwymi czytnikami ekranu.

Starszy Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): dodatkowe kompilacje `linux-x86_64-glibc2.17` i `linux-aarch64-glibc2.17` są zlinkowane z glibc 2.17; CI sprawdza bazowy poziom symboli i ładuje program w Ubuntu 16.04. Biblioteki okien i grafiki nadal pochodzą z Twojego systemu.

## Języki

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — wybierane w Ustawieniach, za pomocą `--lang en|ro|fr|it|es|pt|de|hu` lub według języka systemu przy pierwszym uruchomieniu. Tłumaczenia znajdują się w `crates/app/src/i18n.rs` (kluczem jest tekst angielski); test sprawdza, czy każdy tekst interfejsu ma wszystkie tłumaczenia. Powstały przy pomocy AI i nie zostały sprawdzone przez rodzimych użytkowników języków.

## Rozwój

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
