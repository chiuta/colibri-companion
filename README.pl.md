# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · **Polski** · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Strona: https://colibri-companion.chiuta.ro** — pobieranie, wideoporadniki, pomoc.

Przyjazna aplikacja desktopowa dla [colibri](https://github.com/JustVugg/colibri): wybierz model pasujący do twojego komputera, pobierz go jednym kliknięciem, a potem rozmawiaj — model działa na twoim komputerze; bez konta, bez usługi w chmurze.

## Uruchamianie

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Cztery kroki

(1) znajduje Pythona i colibri (i proponuje pobranie colibri, jeśli go brakuje), (2) pozwala wybrać model (te, które nie mieszczą się w twojej pamięci RAM, są ukryte; zalecany jest oznaczony), (3) pobiera i instaluje z paskiem postępu, wstrzymywaniem i wznawianiem, (4) uruchamia serwer i otwiera czat.

Czat: odpowiedzi w strumieniu (streaming), natychmiastowe zatrzymanie (Stop), Markdown, zwijane rozumowanie, zapisane rozmowy, styl (Precyzyjny / Zrównoważony / Kreatywny), kopiowanie i ponowne generowanie; przeszukiwanie rozmów (Ctrl/⌘+K), zmiana ich nazw (prawy przycisk myszy), edycja ostatniej wiadomości, przeciąganie plików tekstowych do wiadomości i zapisywanie rozmowy jako pliku .md. Motywy: jasny, ciemny, wysoki kontrast.

**Dokumenty i narzędzia:** dodawaj pliki (**More → Documents**) i zadawaj pytania na ich temat: aplikacja przeszukuje je na twoim komputerze (wyszukiwanie po słowach kluczowych, bez chmury) i pod każdą odpowiedzią pokazuje użyte fragmenty. **More → MCP tools** łączy serwery MCP, które sam dodajesz i uruchamiasz; model może poprosić o użycie narzędzia, a każde wywołanie wymaga twojej zgody (wczesna funkcja, zależy od tego, czy model przestrzega formatu).

Modele: trzymaj kilka na komputerze, przełączaj się między nimi lub dodawaj kolejne z jednego okna (**Models**); najpierw sugerowany jest najbardziej wydajny model, jaki twój komputer może uruchomić (komputery z małą ilością RAM strumieniują ekspertów (experts) z dysku SSD). Szybkość: CUDA dla NVIDIA, Vulkan dla innych układów graficznych, w przeciwnym razie procesor, wybierane automatycznie. **Resources** na żywo pokazuje użycie procesora, pamięci, karty graficznej i dysku oraz dowód, że nic nie opuszcza twojego komputera (każde otwarte połączenie aplikacji i silnika wraz z poleceniem, którym możesz to sam sprawdzić). Jeśli brakuje colibri, jest pobierany za ciebie (git nie jest potrzebny), a sprawdzanie raz dziennie (można je wyłączyć) informuje, kiedy colibri lub ta aplikacja ma nową wersję.

**Twój komputer, przeanalizowany:** w **Resources** aplikacja sama znajduje twoje karty graficzne i prostymi słowami mówi, czy model mieści się w pamięci i dlaczego może być wolny (swap, inne programy, niewykorzystana karta). Tylko doradza; sama nie zmienia żadnych ustawień.

**Nowsze narzędzia (wszystkie przetestowane bez prawdziwego modelu, na stronie zobacz, co jest, a co nie jest zweryfikowane):** zakres szybkości pod każdym modelem przed pobraniem (z twojej pamięci, dysku i katalogu; nigdy pomiar) oraz nagranie ROUTE_TRACE z analizą tego, co zaoszczędziłoby odczyty z dysku; automatyczne dostrajanie przypiętej pamięci i wątków (**Resources**); **Lekkie modele dla twojej pamięci** w oknie Models (11 małych modeli, filtr udokumentowanego wywoływania narzędzi, kopiowanie polecenia `ollama run`); **Check citations** i **Scanned files (LegatorOCR)** w oknie Documents (drugie wymaga osobnego programu LegatorOCR, licencja MIT; tekst OCR nie jest zweryfikowaną transkrypcją); oraz panel **Usage** obok każdej odpowiedzi (czas, pierwszy token, tokeny wejściowe i wyjściowe, aktualna szybkość, średnia i szczytowa, użyty kontekst, procesor, pamięć, swap i karta graficzna tego komputera; wartości z ≈ są szacunkami). Sekcja **Bibliography** okna Documents konwertuje BibTeX, RIS i CSL JSON oraz kopiuje listę literatury (APA, Harvard, IEEE); testowane tylko na wygenerowanych wpisach. To samo okno ma teraz **Research tools**: wyszukiwanie z numerami stron, sprawdzanie cytatów z prawdziwymi stronami, potwierdzenia pochodzenia i ich sprawdzanie, deklarację użycia AI w 8 językach oraz pomiar wyszukiwania; Bibliography zapisuje też pliki, scala duplikaty, sprawdza DOI/ISBN/ISSN/ORCID i zapisuje cytaty w tekście. Wyszukiwanie według znaczenia działa w oknie także wtedy, gdy sam uruchomisz serwer osadzeń (embeddings) (na przykład `corbul serve --encoder`); jest testowane tylko z serwerem zastępczym, a style cytowania obejmują teraz Chicago i Vancouver. Wszystko jest testowane na małych wygenerowanych plikach, nie na prawdziwych pracach doktorskich. Więcej w `docs/`, każdy plik we wszystkich ośmiu językach (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Nowość w alpha.7: sekcja **Citations** w oknie Documents nadaje każdemu dokumentowi cytat (`[@name]`), który rozpoznaje Check citations, i kopiuje całą listę jako BibTeX, RIS, CSL JSON, APA, Harvard lub IEEE; okna nigdy nie wychodzą poza ekran (zawartość się przewija, a pasek tytułu z przyciskiem zamknięcia pozostaje dostępny), a Esc zamyka otwarte okno nawet z pola tekstowego.

**Każdy model na twoim dysku i twoja historia:** **Models** wymienia także modele, których colibri nie pobrał (folder z `config.json` i wagami, na przykład Gemma, pokazuje się jako „Local copy”; aplikacja nigdy ich nie usuwa). **Load models from a folder** zapamiętuje dodawane foldery (ścieżką lub przeciągnięciem), wymienia znajdujące się w nich pliki .gguf, a **Convert and use** konwertuje i uruchamia jeden z nich. W panelu bocznym **History: export / import** zapisuje wszystkie rozmowy jako jeden plik JSON w otwartym formacie ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), czytany także przez CartaColibri) lub jako jeden plik Markdown na czat i importuje je z powrotem (nowsza kopia zastępuje starszą, nigdy odwrotnie). Testowane tylko na symulowanych plikach, nie z prawdziwym modelem.

**corbul w aplikacji (alpha.20):** w **Models** każda pozycja „Recommended for the corbul engine” ma przycisk pobierania (wymaga Pythona 3.10 lub nowszego): pobiera pliki wymienione dla modelu z jego repozytorium Hugging Face do folderu modeli ustawionego w Settings (`<models folder>/<owner>__<name>`), sprawdza wolne miejsce, pokazuje postęp, można go anulować, wznawia w pół zapisany plik i sprawdza rozmiary względem listy repozytorium. **Przełącznik silnika** (Models i Settings) wybiera, czy `.gguf` działa na corbul (domyślnie, gdy jest zainstalowany), czy na colibri (najpierw konwertuje). **Choose folder…** otwiera systemowe okno wyboru folderu, a **Load models from a folder** skanuje folder archiwum (i foldery w nim) i wymienia znajdujące się w nim modele. corbul odpowiada teraz pod adresem z Settings (`server_url`, domyślnie `http://127.0.0.1:8000`), dzięki czemu CartaColibri i inne programy mogą go zobaczyć; jeśli ten port jest zajęty, corbul używa innego, a aplikacja o tym informuje. Pliki HQQ `view_as_float` teraz się otwierają. Nadal niezweryfikowane: prawdziwy pulpit (okno wyboru folderu), pobieranie z samego Hugging Face i szybkość na karcie graficznej.

## Jak to działa

Aplikacja nie zawiera colibri. Uruchamia polecenia JSON colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) i komunikuje się z jego bramą (gateway) zgodną z OpenAI pod adresem `127.0.0.1`. Nigdy nie instaluje pakietów systemowych: jeśli czegoś brakuje, pokazuje polecenie do skopiowania. Twoje dane (ustawienia, rozmowy) pozostają lokalnie w folderze danych użytkownika; `COLIBRI_COMPANION_HOME` może go zmienić.

## corbul: silnik clean-room (alfa)

Oprócz aplikacji desktopowej repozytorium zawiera silnik wnioskowania (inference) napisany od zera w Rust oraz `corbul`, jego wiersz poleceń i lokalny serwer (w stylu OpenAI, Ollama i Anthropic, z interfejsem webowym pod `/`). Nie zastępuje colibri w aplikacji.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Uczciwy stan:** testowany tylko na malutkich modelach syntetycznych i na plikach referencyjnych tokenizera (12 rodzin modeli, 46 z 46 przypadków zgodnych z danymi referencyjnymi llama.cpp). Żaden prawdziwy pobrany model, żaden GPU ani żaden komputer z Windows, macOS czy ARM jeszcze go nie uruchomił; szybkości są szacunkami. Ładowane są modele gęste (dense) i modele mieszanki ekspertów (mixture-of-experts); Mamba, RWKV i Jamba/Bamba działają jako zwykła kontynuacja; uwaga w stylu DeepSeek, obrazy, dźwięk i GPU nie są dostępne w `corbul`; osadzenia (embeddings) działają, a ponowne rankingowanie (reranking) działa z koderem krzyżowym BERT przez `--encoder`. i-kwanty inne niż IQ4_NL i IQ4_XS oraz kodery w stylu RoBERTa nie są obsługiwane.

Dokumentacja (na razie po angielsku, tłumaczenia w przygotowaniu): [czym jest i czego nie robi](docs/engine/ENGINE.md) · [szybki start i każda flaga](docs/engine/QUICKSTART.md) · [cechy, które są inne](docs/engine/INNOVATIONS.md) · [proces clean-room](docs/engine/CLEANROOM.md) · [zmiany w zabezpieczeniach](docs/engine/CHANGES-SECURITY.md).

## Licencje

- Ten projekt: Apache-2.0 (`LICENSE`, `NOTICE`), tak jak colibri.
- Zależności: tylko licencje permisywne, sprawdzane poleceniem `cargo deny check licenses` (`deny.toml`); pełna lista w `THIRD_PARTY_LICENSES.md`. Czcionki: Inter, JetBrains Mono i Atkinson Hyperlegible (SIL OFL 1.1, w `licenses/`).
- Modele mają własne licencje; aplikacja je pokazuje i prosi o potwierdzenie przed pobraniem.

## Platformy

Linux (x86-64, ARM64; Wayland i X11), Windows 10/11 i macOS (Intel i Apple Silicon) — jedna baza kodu, renderowanie OpenGL (działa na starych kartach graficznych i w maszynach wirtualnych). `.github/workflows/build.yml` buduje i testuje każdy wariant oraz tworzy gotowe do dystrybucji archiwa. W Linuksie `packaging/linux/install.sh` dodaje aplikację do menu. Skalowanie HiDPI, skróty Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, i Esc oraz obsługa czytników ekranu (AccessKit). Zautomatyzowane kompilacje i testy obejmują wszystkie trzy systemy; ręczne testy na prawdziwych komputerach z Windows i macOS są wciąż ograniczone, a etykiety dla czytników ekranu (AccessKit) nie były sprawdzane z prawdziwymi czytnikami ekranu.

Starszy Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): dodatkowe kompilacje `linux-x86_64-glibc2.17` i `linux-aarch64-glibc2.17` są zlinkowane z glibc 2.17; CI sprawdza bazowy poziom symboli i ładuje program w Ubuntu 16.04. Biblioteki okien i grafiki nadal pochodzą z twojego systemu.

## Języki

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — wybierane w Settings, za pomocą `--lang en|ro|fr|it|es|pt|de|hu` lub według języka systemu przy pierwszym uruchomieniu. Tłumaczenia znajdują się w `crates/app/src/i18n.rs` (kluczem jest tekst angielski); test sprawdza, czy każdy tekst interfejsu ma wszystkie tłumaczenia. Powstały przy pomocy AI i nie zostały sprawdzone przez native speakerów.

## Rozwój

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
