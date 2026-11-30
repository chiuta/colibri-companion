# Czym ten silnik się wyróżnia

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Polski**

Proste objaśnienia funkcji, których większość innych lokalnych silników nie ma. Każde mówi, co robi dana funkcja, jak się do niej dostać i czego nie potrafi. Wszystkie testowano wyłącznie na modelach syntetycznych; żadna nie została przez autorów uruchomiona na prawdziwym checkpoincie. „W `corbul`” oznacza, że polecenie lub flaga istnieje już dziś (`corbul help`); „tylko biblioteka” oznacza kod w Rust bez polecenia. Zob. [ENGINE.md](ENGINE.pl.md) i [QUICKSTART.md](QUICKSTART.pl.md).

## Rzetelność, sprzęt i pamięć

### Sieć lokalna (mesh)

Moduł `mesh`. W `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model zbyt duży dla jednego komputera jest dzielony na zakresy warstw, po jednym na każdy komputer. Między nimi przesyłany jest tylko stan ukryty. Komputery dowodzą, że mają wspólny klucz (wzajemny HMAC-SHA256), każda ramka niesie MAC, rozmiary handshake'u mają górne granice, martwy węzeł roboczy jest odrzucany, a jego warstwy są rozdzielane na nowo. Gęste logity f32 są równe wynikom z jednego komputera. Wykrywanie przez UDP trzeba włączyć samodzielnie: węzeł roboczy odpowiada na sondy tylko wtedy, gdy został uruchomiony z `--discovery` lub `--discovery-port` (`--no-discovery` wyłącza je na stałe), a `--discover` koordynatora rozgłasza sondę i czeka na odpowiedzi od węzłów, które mają ten sam model. *Nie potrafi:* szyfrować (użyj zaufanej sieci lokalnej lub VPN); testowano tylko na pętli zwrotnej (loopback); szybkości w porównaniu z jednym komputerem nie mierzono.

### Strumieniowanie warstw

Moduł `stream_layers`. W `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (do oszacowań). Uruchamia gęsty model większy niż pamięć RAM, trzymając w pamięci małe okno warstw i wczytując kolejne z wyprzedzeniem w wątku w tle. Wyniki są równe wynikom modelu w pamięci RAM. *Nie potrafi:* każdy token czyta każdą warstwę, więc szybkość jest ograniczona szybkością dysku; tylko warstwy gęste (modele mixture-of-experts zamiast tego strumieniują swoich kierowanych ekspertów, z `--ram-budget`).

### Cytaty zablokowane do źródła

Moduł `quotelock`. W `corbul`: `--sources FILE` (można powtarzać), `--no-lock`, `--citations FILE`; serwer przyjmuje `sources` i oferuje `POST /v1/quotes/verify`. Podczas dekodowania tekst między « i » musi być dosłownym fragmentem źródła (z tolerancją na wielkość liter, odstępy, style cudzysłowów i rumuńskie znaki diakrytyczne); `[S3]«` ogranicza cytat do źródła 3. Następnie weryfikator klasyfikuje każdy cytat (dosłowny, złe źródło, ucięty, zmieniony, scalony, niepoparty) i ocenia zdania poza cytatami; raport mówi, gdy osiągnięto limit pracy (`limit_hit`). *Nie potrafi:* sprawić, by tekst wokół cytatów był prawdziwy; odpowiedzi strumieniowe nie zawierają bloku cytatów.

### Planista, regulator i licznik energii

Moduł `governor` (oraz `plan`, `hw`). W `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Przed wczytaniem mówi, czy model się mieści, jest strumieniowany, działa wolno, czy nie może działać, wraz z szacowaną szybkością. W trakcie działania regulator odczytuje temperaturę, pamięć i baterię (Linux) oraz doradza liczbę wątków i przerwy bez oscylacji. *Nie potrafi:* szybkości są oszacowaniami (`--calibrate` mierzy Twój komputer przez około sekundę); energia jest założeniem, chyba że da się odczytać licznik RAPL; intensywność emisji dwutlenku węgla (400 g/kWh) jest wartością zastępczą.

### Polityki pamięci podręcznej KV i migawki sesji

Moduły `kvpolicy`, `snapshot`. W `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Utrzymują długie czaty w granicach budżetu pamięci (attention sinks, heavy hitters, kompresja promptu) oraz zapisują lub wznawiają rozmowę z pliku z sumą kontrolną, wykorzystując ponownie najdłuższy zapisany przedrostek. Migawki mogą nieść kluczowany HMAC. *Nie potrafi:* usuwanie z pamięci jest z założenia stratne; `--kv-policy` i `--session` nie mogą być łączone; bardzo długie czaty mogą przekroczyć kontekst, na którym model trenowano.

### Tryb powtarzalny i potwierdzenia

Moduły `simd` (przełącznik), `receipt`. W `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potwierdzenie zapisuje model (odcisk Merkle wag), tokenizer, ustawienia próbnika, prompt i wynik w łańcuchu skrótów, opieczętowane SHA-256 i opcjonalnym kluczem HMAC; `replay` uruchamia je ponownie. Uszkodzone wagi są lokalizowane do tensora i fragmentu. *Nie potrafi:* niczego udowodnić obcej osobie bez klucza HMAC lub ponownego uruchomienia (brak podpisów z kluczem publicznym); modele MoE i przestrzeni stanów są odrzucane; ARM nietestowany; tryb powtarzalny kosztuje szybkość.

### Narzędzia językowe z priorytetem dla rumuńskiego

Moduł `lang`. W `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (nie w serwerze). Normalizuje ș/ț i ş/ţ, naprawia krzaczki (mojibake), rozpoznaje 27 języków, zabrania obcych pism podczas dekodowania (rumuński: bez ş ţ), formatuje rumuńskie liczby, kwoty i daty, przywraca brakujące znaki diakrytyczne, oznaczając każde niepewne słowo. *Nie potrafi:* przywracanie korzysta z leksykonu około 650 form i nie było mierzone na korpusie; słowa niejednoznaczne są rozstrzygane za pomocą kilku reguł kontekstu; rozpoznanie języka wymaga około pięciu słów.

### Analityka niepewności

Moduł `confidence`. Tylko biblioteka (przykład demonstracyjny `confidence_demo`). Statystyki dla pojedynczego tokenu, słowa, zdania i całej odpowiedzi do mapy cieplnej, przejrzysta heurystyka ryzyka halucynacji, miary samospójności i narzędzia kalibracji. *Nie potrafi:* ocena ryzyka jest heurystyką, a nie wykrywaczem prawdy.

## Moc obliczeniowa w czasie testu, strojenie, wyszukiwanie

### Przeszukiwanie i wyprzedzanie

Moduł `search`. W `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) oraz `--lookahead` w `generate` (`--ngram-min`, `--ngram-max`). Przeszukiwanie wiązkowe (beam search), best-of-N, głosowanie samospójności, drzewo rozmowy (biblioteka), dekodowanie spekulatywne z wyszukiwaniem w prompcie. *Nie potrafi:* wyprzedzanie pomaga tylko wtedy, gdy tekst powtarza wcześniejszy tekst; best-of-N potrzebuje dobrego oceniającego.

### Dekodowanie spekulatywne

Moduły `spec`, `selfspec`. W `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Ta sama odpowiedź zachłanna i ten sam rozkład próbkowania przy mniejszej liczbie pełnych przebiegów; wynik pojawia się na końcu. Tylko `--temperature`, `--top-k`, `--top-p`; nie z wynikiem ustrukturyzowanym, potwierdzeniami, sesjami ani mesh. *Nie potrafi:* obiecać przyspieszenia; samospekulacja wraca do zwykłych kroków przy pierścieniach okna przesuwnego, które by się zawinęły, przy skompaktowanych pamięciach podręcznych i przy warstwach odciążonych na zewnątrz.

### Automatyczna kwantyzacja mieszana i kwantyzator

Moduły `autoquant`, `quantize`. W `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) oraz `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mierzy błąd wag w każdej grupie tensorów w każdym formacie i wybiera formaty w ramach budżetu rozmiaru (dokładny problem plecakowy lub metoda zachłanna). *Nie potrafi:* szacuje błąd wag, a nie jakość odpowiedzi; zakłada, że szkody się sumują; i-kwantów nie ma.

### Wektory sterujące i soczewka logitów

Moduł `steer`. W `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Uczy się kierunku z dwóch zestawów promptów i dodaje go do strumienia rezydualnego bez zmiany wag; soczewka pokazuje, co przewidziałaby każda warstwa. *Nie potrafi:* działać z modelami przestrzeni stanów, wynikiem ustrukturyzowanym, spekulacją, potwierdzeniami ani sesjami; wektor z jednego dostrojenia jest akceptowany przez inne o tym samym kształcie.

### Wyszukiwanie lokalne

Moduł `rag`. W `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dzielenie na fragmenty z uwzględnieniem rumuńskiego, indeks HNSW w czystym Rust, BM25 ze składaniem znaków diakrytycznych, fuzja rankingów, fragmenty ponumerowane `[S1]…` zasilające cytaty zablokowane do źródła, pliki z sumą kontrolną. *Nie potrafi:* domyślny enkoder osadzeń jest enkoderem haszującym (słowa i części słów, nie znaczenie); `--embed-model` używa stanów ukrytych modelu generatywnego (słabe); CLI indeksuje na nowo przy każdym wywołaniu i czyta zwykły tekst, nie pliki PDF ani Office (biblioteka ma pomocnicze funkcje wczytywania).

### Scalanie modeli

Moduł `merge`. W `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Liniowe, SLERP, arytmetyka zadań, TIES, DARE (z ziarnem) i wycinki warstw, po jednym tensorze naraz. Kształty i zakresy są sprawdzane przed zapisem; dowiązania symboliczne nie są śledzone. *Nie potrafi:* gwarantować jakości; zapisuje tylko wagi safetensors, nigdy skwantyzowane, a `config.json` i tokenizer kopiujesz samodzielnie.

### Znak wodny w tekście

Moduł `watermark`. W `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) oraz `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Kluczowane przesunięcie „zielonej listy” i detektor oparty na wyniku z. *Nie potrafi:* dać dowodu; krótkie teksty, kod i cytaty niosą mało sygnału; parafraza go usuwa; kto ma klucz, może go sfałszować; brak znaku nie dowodzi, że autorem jest człowiek.

## Multimodalność (tylko biblioteka)

### Wizja

Moduły `vision`, `imageio`. Enkoder w stylu CLIP/SigLIP, projektor, kafelkowanie i punkt zaczepienia `Model::forward_segments` do wprowadzania osadzeń do promptu; dekodery PNG, JPEG (bazowy i progresywny), BMP i PNM napisane na podstawie specyfikacji, z limitami rozmiaru. *Nie potrafi:* być użyte z `corbul` (tylko tekst); nie uruchomiono żadnego prawdziwego checkpointu.

### Dźwięk

Moduł `audio`. Odczyt i zapis WAV, zmiana częstotliwości próbkowania, FFT, cechy log-mel, wykrywanie aktywności głosowej, program uruchamiający w układzie Whisper. *Nie potrafi:* być użyte z `corbul`; nie uruchomiono żadnego prawdziwego checkpointu Whisper.

## Przestrzeń stanów, modele hybrydowe i GPU (zob. ENGINE.md)

Moduły `ssm`, `hybrid`, `mla` oraz crate `companion-engine-gpu` są opisane wraz z ich ograniczeniami w ENGINE.md.
