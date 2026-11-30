# Czym ten silnik się różni

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · **Polski** · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Notatki prostym językiem o funkcjach, których większość innych silników lokalnych nie ma. Każda mówi, co robi, jak do niej dotrzeć i czego nie potrafi. Wszystkie przetestowano wyłącznie na modelach syntetycznych; autorzy nie uruchomili żadnej na prawdziwym punkcie kontrolnym. „W `corbul`" oznacza, że polecenie lub flaga istnieje dziś (`corbul help`); „tylko biblioteka" oznacza kod Rust bez polecenia. Zob. [ENGINE.md](ENGINE.md) i [QUICKSTART.md](QUICKSTART.md).

## Integralność, sprzęt i pamięć

### Mesh LAN

Moduł `mesh`. W `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model zbyt duży dla jednej maszyny jest cięty na zakresy warstw, po jednym na komputer. Między nimi wędruje tylko stan ukryty. Maszyny dowodzą, że mają wspólny klucz (wzajemny HMAC-SHA256), każda ramka niesie MAC, rozmiary uzgadniania są ograniczone, martwy worker jest odrzucany, a jego warstwy rozdzielane na nowo. Gęste logity f32 są równe wynikom jednej maszyny. Wykrywanie UDP jest opcjonalne: worker odpowiada na sondy tylko wtedy, gdy uruchomiono go z `--discovery` lub `--discovery-port` (`--no-discovery` wymusza wyłączenie), a `--discover` koordynatora rozsyła sondę i czeka na odpowiedzi od workerów z tym samym modelem. *Nie potrafi:* szyfrować (użyj zaufanej sieci LAN lub VPN); przetestowano tylko na pętli zwrotnej; szybkości względem jednej maszyny nie zmierzono.

### Strumieniowanie warstw

Moduł `stream_layers`. W `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (dla szacunków). Uruchamia gęsty model większy niż RAM, trzymając w pamięci małe okno warstw i wczytując z wyprzedzeniem w wątku w tle. Wyniki są równe modelowi w RAM. *Nie potrafi:* każdy token czyta każdą warstwę, więc szybkość jest ograniczona szybkością dysku; tylko warstwy gęste (modele mixture-of-experts zamiast tego strumieniują swoich kierowanych ekspertów, z `--ram-budget`).

### Cytaty zablokowane na cytat

Moduł `quotelock`. W `corbul`: `--sources FILE` (powtarzalna), `--no-lock`, `--citations FILE`; serwer przyjmuje `sources` i oferuje `POST /v1/quotes/verify`. Podczas dekodowania tekst między « a » musi być dosłownym fragmentem źródła (tolerancja wielkości liter, odstępów, stylów cudzysłowów i rumuńskich znaków diakrytycznych); `[S3]«` ogranicza cytat do źródła 3. Weryfikator następnie klasyfikuje każdy cytat (dosłowny, złe źródło, obcięty, zmieniony, scalony, niepoparty) i ocenia zdania poza cytatami; raport mówi, gdy osiągnięto limit pracy (`limit_hit`). *Nie potrafi:* uczynić tekstu wokół cytatów prawdziwym; odpowiedzi strumieniowe nie niosą bloku cytatów.

### Planista, gubernator i miernik energii

Moduł `governor` (oraz `plan`, `hw`). W `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Przed wczytaniem mówi, czy model się mieści, strumieniuje, działa wolno lub nie może działać, z szacowaną szybkością. Podczas pracy gubernator czyta temperaturę, pamięć i baterię (Linux) i doradza liczbę wątków oraz pauzy bez oscylacji. *Nie potrafi:* szybkości są szacunkami (`--calibrate` mierzy Twoją maszynę przez około sekundę); energia jest założeniem, chyba że licznik RAPL jest czytelny; intensywność węglowa (400 g/kWh) jest wartością zastępczą.

### Polityki pamięci podręcznej KV i migawki sesji

Moduły `kvpolicy`, `snapshot`. W `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Utrzymują długie czaty w budżecie pamięci (attention sinks, heavy hitters, kompresja promptu) oraz zapisują lub wznawiają rozmowę z pliku z sumą kontrolną, używając ponownie najdłuższego zapisanego prefiksu. Migawki mogą nieść kluczowy HMAC. *Nie potrafią:* wypychanie jest stratne z założenia; `--kv-policy` i `--session` nie mogą być łączone; bardzo długie czaty mogą przekroczyć kontekst, na którym model trenowano.

### Tryb odtwarzalny i paragony

Moduły `simd` (przełącznik), `receipt`. W `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Paragon zapisuje model (odcisk Merkle wag), tokenizator, ustawienia próbkowania, prompt i wynik z łańcuchem skrótów, zapieczętowany SHA-256 i opcjonalnym kluczem HMAC; `replay` uruchamia go ponownie. Uszkodzone wagi są lokalizowane do tensora i fragmentu. *Nie potrafi:* niczego udowodnić obcemu bez klucza HMAC lub ponownego uruchomienia (brak podpisów z kluczem publicznym); modele MoE i przestrzeni stanów są odrzucane; ARM nieprzetestowany; tryb odtwarzalny kosztuje szybkość.

### Narzędzia językowe z priorytetem rumuńskiego

Moduł `lang`. W `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (nie w serwerze). Normalizuje ș/ț i ş/ţ, naprawia mojibake, rozpoznaje 27 języków, zabrania obcych pism podczas dekodowania (rumuński: bez ş ţ), formatuje rumuńskie liczby, pieniądze i daty, przywraca brakujące znaki diakrytyczne z flagą przy każdym niepewnym słowie. *Nie potrafi:* przywracanie używa leksykonu około 650 form i nie zostało zmierzone na korpusie; słowa niejednoznaczne są rozstrzygane kilkoma regułami kontekstu; rozpoznanie języka wymaga około pięciu słów.

### Analityka niepewności

Moduł `confidence`. Tylko biblioteka (przykład demonstracyjny `confidence_demo`). Statystyki dla tokenu, słowa, zdania i odpowiedzi do mapy cieplnej, przejrzysta heurystyka ryzyka halucynacji, wyniki samospójności i narzędzia kalibracji. *Nie potrafi:* wynik ryzyka jest heurystyką, a nie wykrywaczem prawdy.

## Obliczenia w czasie testu, strojenie, odzyskiwanie

### Wyszukiwanie i lookahead

Moduł `search`. W `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) oraz `--lookahead` w `generate` (`--ngram-min`, `--ngram-max`). Wyszukiwanie wiązkowe, best-of-N, głosowanie samospójności, drzewo rozmowy (biblioteka), spekulatywne dekodowanie przez prompt-lookup. *Nie potrafi:* lookahead pomaga tylko wtedy, gdy tekst powtarza wcześniejszy tekst; best-of-N potrzebuje dobrego oceniającego.

### Dekodowanie spekulatywne

Moduły `spec`, `selfspec`. W `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Ta sama zachłanna odpowiedź i ten sam rozkład próbkowania przy mniejszej liczbie pełnych przebiegów; wynik pojawia się na końcu. Tylko `--temperature`, `--top-k`, `--top-p`; nie z danymi strukturalnymi, paragonami, sesjami ani meshem. *Nie potrafi:* obiecać przyspieszenia; samospekulacja wraca do zwykłych kroków dla pierścieni okna przesuwnego, które zawinęłyby się, dla skompaktowanych pamięci podręcznych i warstw odciążonych.

### Automatyczna kwantyzacja mieszana i kwantyzator

Moduły `autoquant`, `quantize`. W `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) oraz `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mierzy błąd wag dla każdej grupy tensorów w każdym formacie i wybiera formaty w ramach budżetu rozmiaru (dokładny problem plecakowy lub zachłannie). *Nie potrafi:* szacuje błąd wag, a nie jakość odpowiedzi; zakłada, że szkody się sumują; i-quanty nie istnieją.

### Wektory sterujące i soczewka logitów

Moduł `steer`. W `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Uczy się kierunku z dwóch zestawów promptów i dodaje go do strumienia rezydualnego bez zmiany wag; soczewka pokazuje, co przewidziałaby każda warstwa. *Nie potrafi:* działać z modelami przestrzeni stanów, danymi strukturalnymi, spekulacją, paragonami ani sesjami; wektor z jednego dostrojenia jest akceptowany przez inne o tym samym kształcie.

### Lokalne odzyskiwanie

Moduł `rag`. W `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dzielenie na fragmenty z uwzględnieniem rumuńskiego, indeks HNSW w czystym Rust, BM25 ze zwijaniem znaków diakrytycznych, fuzja rang, fragmenty numerowane `[S1]…` zasilające cytaty zablokowane na cytat, pliki z sumą kontrolną. *Nie potrafi:* domyślny embedder to embedder haszujący (słowa i części słów, nie znaczenie); `--embed-model` używa stanów ukrytych modelu generatywnego (słaby); CLI indeksuje na nowo przy każdym wywołaniu i czyta zwykły tekst, a nie pliki PDF czy Office (biblioteka ma pomocniki wczytywania).

### Łączenie modeli

Moduł `merge`. W `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Liniowe, SLERP, arytmetyka zadań, TIES, DARE (z ziarnem) i wycinki warstw, po jednym tensorze naraz. Kształty i zakresy są sprawdzane przed zapisem; dowiązania symboliczne nie są śledzone. *Nie potrafi:* gwarantować jakości; zapisuje tylko wagi safetensors, nigdy skwantowane, a `config.json` i tokenizator kopiujesz sam.

### Znak wodny tekstu

Moduł `watermark`. W `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) oraz `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Kluczowe obciążenie „zielonej listy" i detektor z-score. *Nie potrafi:* dać dowodu; krótkie teksty, kod i cytaty niosą mało sygnału; parafraza go usuwa; kto ma klucz, może go podrobić; brak znaku nie dowodzi ludzkiego autorstwa.

## Multimodalność (tylko biblioteka)

### Wizja

Moduły `vision`, `imageio`. Koder w stylu CLIP/SigLIP, projektor, kafelkowanie oraz haczyk `Model::forward_segments` do wprowadzania embeddingów do promptu; dekodery PNG, JPEG (bazowy i progresywny), BMP i PNM napisane według specyfikacji, z limitami rozmiaru. *Nie potrafi:* być użyty z `corbul` (tylko tekst); nie uruchomiono żadnego prawdziwego punktu kontrolnego.

### Dźwięk

Moduł `audio`. Odczyt i zapis WAV, resampling, FFT, cechy log-mel, wykrywanie aktywności głosowej, uruchamiacz w układzie Whisper. *Nie potrafi:* być użyty z `corbul`; nie uruchomiono żadnego prawdziwego punktu kontrolnego Whisper.

## Przestrzeń stanów, hybrydy i GPU (zob. ENGINE.md)

Moduły `ssm`, `hybrid`, `mla` oraz crate `companion-engine-gpu` są opisane, wraz z ich ograniczeniami, w ENGINE.md.
