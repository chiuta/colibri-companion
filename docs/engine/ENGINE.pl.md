# Silnik clean-room (`companion-engine` i `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · [Hrvatski](ENGINE.hr.md) · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · **Polski** · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Inne dokumenty: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Stan: alpha.** Wszystko poniżej przetestowano na małych syntetycznych punktach kontrolnych, na referencyjnych plikach tokenizatora i na nagranym przykładowym tekście. **Autorzy nie uruchomili w tym silniku żadnego prawdziwego modelu pobranego z Hugging Face**, żaden GPU nie wykonał niczego z tego, a ścieżki kodu dla ARM, macOS i Windows nie były tu uruchamiane. Przeczytaj „Zweryfikowane i niezweryfikowane", zanim zaufasz jakiemukolwiek twierdzeniu. `corbul capabilities` wypisuje te same ograniczenia z samego pliku binarnego.

## Czym jest

Lokalny silnik wnioskowania dla modeli językowych, napisany od zera w Rust na podstawie publicznych opisów formatów plików i opublikowanych artykułów.

| Crate | Czym jest |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formaty plików, tokenizator, kwantyzacja, przebiegi w przód, próbkowanie i dodatkowe narzędzia z INNOVATIONS.md. Zależności w czasie działania: wyłącznie `serde_json` i `memmap2`. |
| `crates/engine-cli` (`corbul`) | Wiersz poleceń i lokalny serwer zgodny z OpenAI / Ollama / Anthropic z wbudowanym interfejsem WWW. Zależy od biblioteki i `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Jądra WGSL i ich emulacja na CPU. Uruchamiacz urządzeń (`wgpu`, `pollster`) znajduje się za funkcją cargo `wgpu`, domyślnie wyłączoną. **`corbul` na nim nie działa; zbudowany z `--features gpu`, `corbul doctor` tylko wypisuje raport o możliwościach.** |

Jest oddzielny od aplikacji desktopowej Colibri Companion i jej nie zastępuje; aplikacja nadal steruje colibri JustVugga. Użycie tego silnika jako alternatywnego zaplecza aplikacji jest planowane, a nie zrobione.

## Co obsługuje

**Pliki.** GGUF v2 i v3 (nagłówek i tabela tensorów są czytane bez dotykania wag); strumieniowy zapis GGUF dla wyników większych niż RAM; safetensors, pojedyncze lub podzielone z indeksem; `config.json`, `tokenizer.json` i szablony czatu z Hugging Face; pobieracz modeli (moduł `hub`, przez `curl`, z `wget` jako anonimowym rozwiązaniem zapasowym; wznawianie, kontrole SHA-256, pobierania przypięte do commita, pułapy rozmiaru, odmowa przekierowań na zwykłe http).

**Kwantyzacja.** Dekodowane: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typów). Kodery istnieją dla tych samych typów, z ważeniem macierzą ważności i recepturami dla każdego tensora. Wagi pozostają skwantowane w pamięci; iloczyn macierz–wektor nigdy nie rozwija całej macierzy. **Nieobsługiwane:** pozostałe i-quanty (IQ1, IQ2, IQ3), których siatek wyszukiwania tu nie odtworzono, oraz każdy typ spoza listy. IQ4_NL i IQ4_XS napisano na podstawie opisu formatu i sprawdzono ręcznie zbudowanymi blokami; nie odczytano żadnego pliku wykonanego innym narzędziem.

**Architektury.**

| Rodzina | Stan w `corbul` |
|---|---|
| Dekodery gęste: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 i podobne (norma RMS lub warstwowa, GQA/MQA, RoPE ze skalowaniem liniowym, Llama-3, YaRN i LongRoPE oraz częściową rotacją, QK-norm, biasy, miękkie ograniczanie, okna przesuwne, MLP bramkowany lub zwykły) | Wczytywane i uruchamiane (szablon czatu, serve, wszystkie opcje) |
| Mixture of experts: Mixtral, Qwen-MoE, ułożone w stos eksperty GGUF, eksperci współdzieleni, kierowani eksperci strumieniowani z dysku z pamięcią podręczną LRU | Wczytywane i uruchamiane |
| Przestrzeń stanów: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (moduł `ssm`) | Uruchamiane przez `generate` i `chat` jako **kontynuacja zwykłego tekstu**: bez szablonu czatu, bez danych strukturalnych, bez `serve`. RWKV w postaci GGUF nie jest obsługiwany (tylko safetensors) |
| Hybrydy: Jamba i Bamba (moduł `hybrid`) | Tak samo jak w wierszu przestrzeni stanów. Zamba i Zamba2 nie są obsługiwane |
| Wielogłowicowa uwaga latentna (DeepSeek-V2/V3, Kimi-K2; moduł `mla`) | **Tylko biblioteka.** Blok istnieje i jest testowany pod kątem spójności wewnętrznej, ale `corbul` nie składa takiego modelu (`corbul capabilities` mówi, że nie) |
| Koder wizyjny (ViT, CLIP, SigLIP; moduł `vision`, dekodery w `imageio`) oraz front-end mowy z uruchamiaczem w układzie Whisper (moduł `audio`) | **Tylko biblioteka.** `corbul` przyjmuje wyłącznie tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modele koder-dekoder (T5…), RoBERTa/XLM-R i inne kodery spoza rodziny BERT | Nieobsługiwane; `corbul` mówi to zamiast zgadywać |
| Kodery rodziny BERT (BERT, MiniLM, bge, e5, krzyżowe kodery ms-marco; moduły `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Tylko foldery Hugging Face. Sprawdzone względem zwykłego wzorca f64, a tokenizator WordPiece względem wzorca BERT z llama.cpp (46 z 46 przypadków); nie uruchomiono żadnego prawdziwego punktu kontrolnego |
| Punkty końcowe embeddingów (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Działają: zbiorcze końcowe stany ukryte (średnia, ostatni lub pierwszy), domyślnie jednostkowej długości |
| Punkty końcowe rerankingu | Odpowiadają 501 (niezaimplementowane) |

**Tokenizator.** Modele BPE na poziomie bajtów i w stylu SentencePiece, reguły pretokenizatora dla 12 rodzin, tokeny dodane, powrót do bajtów, szablony z `tokenizer_config.json` i metadanych GGUF. WordPiece (rodzina BERT) ma własny tokenizator w module `wordpiece`: `tokenizer.json` z Hugging Face i słowniki GGUF `bert`, 46 z 46 przypadków zgodnych ze wzorcem BERT z llama.cpp.

**Próbkowanie.** Temperatura, top-k, top-p, min-p, typical-p, kary za powtórzenia / obecność / częstość, Mirostat 1 i 2, DRY, XTC, specyfikacja próbnika JSON, losowość z ziarnem; dekodowanie z ograniczeniami przez JSON, schemat JSON, wyrażenie regularne lub gramatykę GBNF (z budżetami pracy, aby wroga gramatyka nie zawiesiła procesu); obciążenie logitów i ciągi stopu przez serwer. Dekodowanie spekulatywne: model szkicujący, prompt lookup, samospekulacja (zob. INNOVATIONS.md).

**Serwer.** `corbul serve` oferuje `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` i `/v1/messages/count_tokens` (styl Anthropic), punkty końcowe Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, zarządzanie modelami `/models`, `/models/load`, `/models/unload`, a także `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` oraz interfejs WWW pod `/` i `/ui` (osiem języków). Wywoływanie narzędzi jest obsługiwane przez szablony czatu. Trasy embeddingów (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) zwracają jeden wektor na wejście ze znormalizowanych końcowych stanów ukrytych ostatniej warstwy; ciało przyjmuje `input` (ciąg, identyfikatory tokenów lub listę któregoś z nich; najwyżej 64 wejścia i 65 536 tokenów), `pooling` (`mean` domyślnie, `last`, `first`), `normalize` (domyślnie true), `dimensions`, `truncate` i `encoding_format` (`float` lub `base64`). Są przeznaczone dla modeli dekodujących, których wektory są użyteczne, ale nie są trenowane do odzyskiwania. Z `--encoder FOLDER` (folder rodziny BERT) te same trasy odpowiadają z tego kodera, gdy `model` jest nazwą jego folderu lub żaden dekoder nie jest wczytany, używając agregacji, na której go trenowano (`pooling` może być `cls` lub `mean`); `/v1/rerank` i `/rerank` oceniają wtedy `documents` względem `query` za pomocą kodera krzyżowego (`top_n`, `return_documents`). Bez `--encoder` trasy rerank odpowiadają 501; koder bez głowicy klasyfikacyjnej odpowiada 400. Odpowiedzi strumieniowe nie niosą bloku cytatów.

**Sprzęt.** Jądra CPU są wybierane w czasie działania: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon i neon+dotprod (aarch64); `ENGINE_SIMD` wymusza jedno z nich. Trwała pula wątków, wykrywanie sprzętu i NUMA oraz planista (`corbul plan`, `corbul doctor`) decydują, co zostaje w RAM. Jądra GPU nigdy nie działały na GPU (zob. niżej).

## Dokładność

- **Gęste wagi f32:** ścieżki wsadowe i pojedynczego tokenu, mesh, strumieniowanie warstw i pamięci podręczne dają logity identyczne co do bitu.
- **Wagi skwantowane:** identyczność bitowa między obliczaniem wsadowym a pojedynczego tokenu zachodzi tylko wtedy, gdy `exact_batch` jest włączone. Weryfikacja, rundy weryfikacji samospekulatywnej i wykonawca wsadów włączają je. Zwykły prefill używa szybszej ścieżki dekwantyzacji-i-kafelkowania i różni się od obliczania pojedynczego tokenu tylko szumem zaokrągleń.
- **Tryb odtwarzalny** (`--reproducible` lub `ENGINE_REPRODUCIBLE=1`): identyczne wyniki w wariantach jąder x86 i liczbach wątków, które mogliśmy przetestować. ARM nie był testowany. Kosztuje szybkość.
- Mirostat 1 używa w szacunku liczby pozostałych kandydatów, a nie rozmiaru słownika (udokumentowane odstępstwo).

## Zweryfikowane i niezweryfikowane

| Obszar | Stan |
|---|---|
| Testy jednostkowe, integracyjne, przeciwnika i fuzz na syntetycznych punktach kontrolnych (Linux x86-64). Liczby zmieniają się z każdym commitem; uruchom `cargo test --workspace`, by poznać aktualną | Przechodzą przy ostatnim pełnym uruchomieniu. Wrogie i obcięte pliki zwracają błędy. |
| Tokenizator względem plików referencyjnych llama.cpp, 12 rodzin | 46 z 46 przypadków równych (pliki referencyjne pobrane z GitHub; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Tylko tokenizator, nie całe modele. |
| Prawdziwy model z Hugging Face przez `corbul` (dowolna rodzina) | **Nie uruchomiono przez autorów.** Piaskownica budowania nie mogła sięgnąć huggingface.co. Ręczne zadanie CI uruchamia malutki GGUF llama (`stories260K`) przez CLI; jeszcze nie działało |
| Permutacja wierszy Q/K w stylu llama.cpp, warianty metadanych GGUF | Zaimplementowane na podstawie publicznych opisów; nie sprawdzono na prawdziwych plikach |
| Kwantyzatory i dekwantyzatory | Ręcznie obliczone bloki i podróże w obie strony; nie porównywano z plikami zapisanymi przez inne narzędzia |
| Wykonanie na GPU | **Nie uruchomiono.** Jądra są walidowane tylko przez `naga` i emulację w Rust; `corbul` ich nie używa |
| ARM / NEON, macOS, Windows | **Nie uruchomiono tutaj.** Sondy są testowane na nagranym przykładowym tekście. Workflow CI ma dla nich macierz, ale nigdy nie działał |
| Mamba, RWKV, Jamba/Bamba, MLA, wizja, dźwięk | Tylko testy spójności wewnętrznej; nie użyto prawdziwego punktu kontrolnego |
| Mesh | Tylko pętla zwrotna; uwierzytelniony, nieszyfrowany; bez pomiaru szybkości |
| Szybkość | **Brak wiarygodnych liczb.** Maszyna budująca miała dwa współdzielone rdzenie. Szybkości autopilota są szacunkami |
| Licencje zależności | Sprawdzone za pomocą `cargo-deny` przy commicie b496ba5; późniejszych zmian nie sprawdzono ponownie |
| Tłumaczenia dokumentów | Wspomagane maszynowo; jeszcze bez przeglądu przez native speakerów |

## Zmienne środowiskowe

| Zmienna | Działanie |
|---|---|
| `COLIBRI_THREADS` | Rozmiar globalnej puli wątków (domyślnie: dostępne rdzenie). Czytana jako pierwsza przez bibliotekę |
| `ENGINE_SIMD` | Wymusza wariant jądra według nazwy (testy wydajności, zgłoszenia błędów) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` lub `on`: tryb odtwarzalny od startu |
| `ENGINE_BACKEND` | `cpu`, `gpu` lub `auto` (nieustawione = auto). `corbul` w obu przypadkach działa na CPU |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Wybór adaptera dla crate GPU: indeks, interfejs graficzny, zezwolenie na adapter programowy. Nieużywane przez `corbul` |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Token dostępu dla repozytoriów z ograniczonym dostępem (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Lustro hosta Hugging Face |
| `CORBUL_TOKEN` | Współdzielony token bearer `corbul serve` (to samo co `--token`) |
| `CORBUL_MESH_KEY` | Klucz meshu dla `worker` i `--workers`/`--discover` (to samo co `--key`) |
| `CORBUL_CONFIG_DIR` | Gdzie przechowywane są Modelfile utworzone przez `POST /api/create` (to samo co `--config-dir`; domyślnie `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Czytane w Windows przez sondę sprzętu; nie ustawiasz ich |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Sterowanie zestawem testów: folder słownika, ograniczenie rodzin, sprawienie, by pominięty test zawiódł, sprawienie, by brak `curl`/`wget` zawiódł, regeneracja złotych skrótów, rozmiar uruchomienia przeciwnika |

## Oświadczenie clean-room

Żaden kod z colibri, llama.cpp ani żadnego innego silnika wnioskowania nie był czytany ani kopiowany podczas pisania tego silnika. Formaty i algorytmy pochodzą z publicznych specyfikacji, artykułów i układów plików. Model, który napisał kod, był trenowany na tekście publicznym, który może zawierać takie projekty; proces i jego ograniczenia opisuje [CLEANROOM.md](CLEANROOM.md).

## Jak wypada na tle innych silników lokalnych

Nie przeprowadziliśmy bezpośredniego testu porównawczego, więc nie ma tu twierdzeń o szybkości ani jakości.

- Utrwalone silniki (llama.cpp, Ollama, mistral.rs, vLLM) uruchomiono na tysiącach prawdziwych punktów kontrolnych, mają działające zaplecza GPU, obejmują więcej architektur i formatów kwantyzacji, łącznie z i-quantami, i obsługują modele wizyjne. Ten silnik nie ma jeszcze takich dowodów. Jeśli potrzebujesz czegoś, co działa już dziś na konkretnym dużym modelu, użyj jednego z nich.
- To, co ten silnik próbuje robić inaczej: wbudowane narzędzia integralności (cytaty zablokowane na cytat, tryb odtwarzalny z paragonami, analityka niepewności, planista, który mówi „to nie zadziała" zamiast się zawieszać), narzędzia językowe z priorytetem rumuńskiego, modele większe niż Twój RAM lub Twoja maszyna, mała baza kodu w Rust z dwiema zależnościami biblioteki i wyłącznie licencje permisywne.

## Mapa biblioteki

Formaty i wczytywanie: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modele: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Środowisko uruchomieniowe: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Cechy wyróżniające: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Obliczenia w czasie testu, strojenie, odzyskiwanie: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodalność: `vision`, `audio`. To, do czego z nich sięga `corbul`, wymieniono w INNOVATIONS.md; API biblioteki mogą się jeszcze zmienić.
