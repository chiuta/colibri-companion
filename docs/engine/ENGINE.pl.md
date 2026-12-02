# Silnik clean-room (`companion-engine` i `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Polski**

Inne dokumenty: [INNOVATIONS.md](INNOVATIONS.pl.md) · [QUICKSTART.md](QUICKSTART.pl.md) · [CLEANROOM.md](CLEANROOM.pl.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.pl.md)

**Stan: alfa.** Wszystko poniżej testowano na małych syntetycznych checkpointach, na plikach referencyjnych tokenizera i na nagranym przykładowym tekście. **Żaden prawdziwy model pobrany z Hugging Face nie został przez autorów uruchomiony w tym silniku**, karta graficzna uruchomiła go tylko w dzienniku jednego testera (RTX 2080: część macierzy modelu Gemma 4; dokładność względem procesora i szybkość nie były mierzone), a ścieżki kodu dla ARM, macOS i Windows nie były tu uruchamiane. Zanim zaufasz jakiemukolwiek twierdzeniu, przeczytaj „Zweryfikowane i niezweryfikowane”. `corbul capabilities` wypisuje te same ograniczenia z samego pliku binarnego.

## Czym jest

Lokalny silnik inferencji dla modeli językowych, napisany od zera w Rust na podstawie publicznych opisów formatów plików i opublikowanych artykułów naukowych.

| Crate | Czym jest |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formaty plików, tokenizer, kwantyzacja, przebiegi w przód, próbkowanie i dodatkowe narzędzia z INNOVATIONS.md. Zależności w czasie działania: wyłącznie `serde_json` i `memmap2`. |
| `crates/engine-cli` (`corbul`) | Wiersz poleceń i lokalny serwer zgodny z OpenAI / Ollama / Anthropic, z wbudowanym interfejsem internetowym. Zależy od biblioteki i `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | Kernele WGSL i ich emulacja na procesorze. Program uruchamiający na urządzeniu (`wgpu`, `pollster`) jest za funkcją cargo `wgpu`, która jest domyślnie wyłączona. **Wydane wersje `corbul` używają `--features wgpu`: modele gęste i Gemma 4 umieszczają swoje duże macierze na karcie w ramach budżetu pamięci (90 % karty, zawsze zostawiając 1,5 GB wolnego), a resztę trzymają na procesorze; bez tej funkcji `corbul doctor` tylko wypisuje raport o możliwościach.** |

Jest oddzielony od aplikacji desktopowej Colibri Companion i jej nie zastępuje; aplikacja nadal steruje colibri od JustVugg. Użycie tego silnika jako alternatywnego zaplecza aplikacji jest planowane, ale niezrobione.

## Co obsługuje

**Pliki.** GGUF v2 i v3 (nagłówek i tabela tensorów są czytane bez dotykania wag); strumieniowy zapis GGUF dla wyników większych niż pamięć RAM; safetensors, pojedyncze lub podzielone na części z indeksem; `config.json`, `tokenizer.json` i szablony czatu z Hugging Face; program do pobierania modeli (moduł `hub`, przez `curl`, z `wget` jako anonimowym rozwiązaniem zapasowym; wznawianie, sprawdzanie SHA-256, pobieranie przypięte do commita, pułapy rozmiaru, odmowa przekierowań na zwykły http).

**Kwantyzacja.** Dekodowane: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 typów). Dla tych samych typów istnieją enkodery, z ważeniem macierzą ważności i z recepturami dla poszczególnych tensorów. Wagi pozostają w pamięci skwantyzowane; iloczyn macierzy i wektora nigdy nie rozwija całej macierzy. **Nieobsługiwane:** pozostałe i-kwanty (IQ1, IQ2, IQ3), których siatki wyszukiwania nie są tu odtworzone, oraz każdy typ, którego nie ma na liście. IQ4_NL i IQ4_XS napisano na podstawie opisu formatu i sprawdzono ręcznie zbudowanymi blokami; nie odczytano żadnego pliku utworzonego innym narzędziem.

**Architektury.**

| Rodzina | Stan w `corbul` |
|---|---|
| Dekodery gęste: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 i podobne (normalizacja RMS lub warstwowa, GQA/MQA, RoPE ze skalowaniem liniowym, Llama-3, YaRN i LongRoPE oraz z częściowym obrotem, QK-norm, biasy, soft-capping, okna przesuwne, MLP bramkowane lub zwykłe) | Wczytywane i uruchamiane (szablon czatu, serve, wszystkie opcje) |
| Mixture of experts: Mixtral, Qwen-MoE, ułożone w stos eksperty GGUF, eksperci współdzieleni, eksperci kierowani strumieniowo z dysku z pamięcią podręczną LRU | Wczytywane i uruchamiane |
| Modele przestrzeni stanów: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (moduł `ssm`) | Uruchamiane przez `generate` i `chat` jako **kontynuacja zwykłego tekstu**: bez szablonu czatu, bez ustrukturyzowanego wyniku, bez `serve`. RWKV w postaci GGUF nie jest obsługiwany (tylko safetensors) |
| Hybrydowe: Jamba i Bamba (moduł `hybrid`) | Tak samo jak w wierszu o modelach przestrzeni stanów. Zamba i Zamba2 nie są obsługiwane |
| Wielogłowicowa uwaga utajona (DeepSeek-V2/V3, Kimi-K2; moduł `mla`) | **Tylko biblioteka.** Blok istnieje i jest sprawdzony pod kątem wewnętrznej spójności, ale `corbul` nie składa takiego modelu (`corbul capabilities` mówi, że nie) |
| Enkoder wizyjny (ViT, CLIP, SigLIP; moduł `vision`, dekodery w `imageio`) oraz wstępny etap mowy i program uruchamiający w układzie Whisper (moduł `audio`) | **Tylko biblioteka.** `corbul` przyjmuje wyłącznie tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modele enkoder-dekoder (T5…), RoBERTa/XLM-R i inne enkodery spoza rodziny BERT | Nieobsługiwane; `corbul` mówi o tym zamiast zgadywać |
| Enkodery z rodziny BERT (BERT, MiniLM, bge, e5, krzyżowe enkodery ms-marco; moduły `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Tylko foldery Hugging Face. Sprawdzone względem prostego wzorca f64, a tokenizer WordPiece względem wzorca BERT z llama.cpp (46 z 46 przypadków); żaden prawdziwy checkpoint nie został uruchomiony |
| Punkty końcowe osadzeń (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Działają: zagregowane końcowe stany ukryte (średnia, ostatni lub pierwszy), domyślnie o jednostkowej długości |
| Punkty końcowe rerankingu | Odpowiadają 501 (niezaimplementowane) |

**Tokenizer.** Modele BPE na poziomie bajtów i w stylu SentencePiece, reguły pretokenizera dla 12 rodzin, tokeny dodane, awaryjne kodowanie bajtowe, szablony z `tokenizer_config.json` i metadanych GGUF. WordPiece (rodzina BERT) ma własny tokenizer w module `wordpiece`: `tokenizer.json` z Hugging Face i słowniki GGUF `bert`, 46 z 46 przypadków zgodnych ze wzorcem BERT z llama.cpp.

**Próbkowanie.** Temperatura, top-k, top-p, min-p, typical-p, kary za powtórzenia / obecność / częstotliwość, Mirostat 1 i 2, DRY, XTC, specyfikacja próbnika w JSON, losowość z ziarnem; dekodowanie z ograniczeniami według JSON, schematu JSON, wyrażenia regularnego lub gramatyki GBNF (z budżetami pracy, aby wroga gramatyka nie mogła zawiesić procesu); bias logitów i ciągi zatrzymujące przez serwer. Dekodowanie spekulatywne: model szkicowy, wyszukiwanie w prompcie, samospekulacja (zob. INNOVATIONS.md).

**Serwer.** `corbul serve` oferuje `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` i `/v1/messages/count_tokens` (w stylu Anthropic), punkty końcowe Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, zarządzanie modelami `/models`, `/models/load`, `/models/unload`, a ponadto `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` oraz interfejs internetowy pod `/` i `/ui` (osiem języków). Wywoływanie narzędzi jest obsługiwane przez szablony czatu. Trasy osadzeń (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) zwracają jeden wektor na każde wejście, z końcowych, znormalizowanych stanów ukrytych ostatniej warstwy; ciało żądania przyjmuje `input` (ciąg znaków, identyfikatory tokenów lub listę któregokolwiek z nich; najwyżej 64 wejścia i 65 536 tokenów), `pooling` (`mean` domyślnie, `last`, `first`), `normalize` (domyślnie true), `dimensions`, `truncate` i `encoding_format` (`float` lub `base64`). Są przeznaczone dla modeli dekoderowych, których wektory nadają się do użycia, ale nie są trenowane do wyszukiwania. Z `--encoder FOLDER` (folderem z rodziny BERT) te same trasy odpowiadają z tego enkodera, gdy `model` jest nazwą jego folderu lub żaden dekoder nie jest wczytany, z użyciem agregacji, na której go trenowano (`pooling` może być `cls` lub `mean`); `/v1/rerank` i `/rerank` oceniają wtedy `documents` względem `query` za pomocą enkodera krzyżowego (`top_n`, `return_documents`). Bez `--encoder` trasy rerankingu odpowiadają 501; enkoder bez głowicy klasyfikacyjnej odpowiada 400. Odpowiedzi strumieniowe nie zawierają bloku cytatów.

**Sprzęt.** Kernele procesora są wybierane w czasie działania: skalarny, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon i neon+dotprod (aarch64); `ENGINE_SIMD` wymusza jeden z nich. Stała pula wątków, wykrywanie sprzętu i NUMA oraz planista (`corbul plan`, `corbul doctor`) decydują, co zostaje w pamięci RAM. Kernele GPU nigdy nie działały na karcie graficznej (zob. niżej).

## Dokładność

- **Gęste wagi f32:** ścieżki wsadowa i pojedynczego tokenu, mesh, strumieniowanie warstw i pamięci podręczne dają identyczne co do bitu logity.
- **Wagi skwantyzowane:** identyczność co do bitu między obliczaniem wsadowym a obliczaniem pojedynczego tokenu zachodzi tylko wtedy, gdy włączone jest `exact_batch`. Weryfikacja, samospekulatywne rundy weryfikacji i wykonawca wsadów włączają je. Zwykłe wstępne przetwarzanie promptu używa szybszej ścieżki „dekwantyzacja, a potem kafelki” i różni się od obliczania pojedynczego tokenu wyłącznie szumem zaokrągleń.
- **Tryb powtarzalny** (`--reproducible` lub `ENGINE_REPRODUCIBLE=1`): identyczne wyniki w wariantach kerneli x86 i przy liczbach wątków, które mogliśmy przetestować. ARM nie był testowany. Kosztuje to szybkość.
- Mirostat 1 używa w swoim oszacowaniu liczby pozostałych kandydatów, a nie rozmiaru słownika (udokumentowane odstępstwo).

## Zweryfikowane i niezweryfikowane

| Obszar | Stan |
|---|---|
| Testy jednostkowe, integracyjne, kontradyktoryjne i fuzzingowe na syntetycznych checkpointach (Linux x86-64). Liczby zmieniają się z każdym commitem; aktualną wartość da `cargo test --workspace` | Przechodzą w ostatnim pełnym uruchomieniu. Wrogie i ucięte pliki zwracają błędy. |
| Tokenizer względem plików referencyjnych llama.cpp, 12 rodzin | 46 z 46 przypadków zgodnych (pliki referencyjne pobrane z GitHuba; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Tylko tokenizer, nie całe modele. |
| Prawdziwy model z Hugging Face przez `corbul` (dowolna rodzina) | **Nie uruchomiony przez autorów.** Piaskownica budowania nie miała dostępu do huggingface.co. Ręczne zadanie CI uruchamia przez CLI maleńki GGUF llama (`stories260K`); jeszcze się nie odbyło |
| Permutacja wierszy Q/K w stylu llama.cpp, warianty metadanych GGUF | Zaimplementowane na podstawie publicznych opisów; nie sprawdzone na prawdziwych plikach |
| Kwantyzatory i dekwantyzatory | Bloki policzone ręcznie i cykle tam i z powrotem; nie porównywane z plikami zapisanymi innymi narzędziami |
| Wykonywanie na GPU | **Uruchomione częściowo.** Kernele są sprawdzane przez `naga` i emulację w Rust; `corbul` zaczyna od autotestu na karcie i dla macierzy bez kernela wraca na procesor. Dziennik jednego testera (RTX 2080) pokazuje 181 z 329 macierzy na karcie; szybkość, dokładność względem procesora i inni producenci nie zostały sprawdzone |
| ARM / NEON, macOS, Windows | **Nie uruchomione tutaj.** Sondy są testowane na nagranym przykładowym tekście. Przepływ pracy CI ma dla nich macierz, ale nigdy się nie wykonał |
| Mamba, RWKV, Jamba/Bamba, MLA, wizja, dźwięk | Tylko testy wewnętrznej spójności; nie użyto żadnego prawdziwego checkpointu |
| Mesh | Tylko pętla zwrotna; uwierzytelniany, nieszyfrowany; bez pomiaru szybkości |
| Szybkość | **Brak wiarygodnych liczb.** Maszyna budująca miała dwa współdzielone rdzenie. Szybkości z autopilota są oszacowaniami |
| Licencje zależności | Sprawdzone za pomocą `cargo-deny` przy commicie b496ba5; późniejsze zmiany nie zostały ponownie sprawdzone |
| Tłumaczenia dokumentów | Wspomagane maszynowo; jeszcze bez sprawdzenia przez rodzimych użytkowników języka |

## Zmienne środowiskowe

| Zmienna | Działanie |
|---|---|
| `COLIBRI_THREADS` | Rozmiar globalnej puli wątków (domyślnie: dostępne rdzenie). Czytana jako pierwsza przez bibliotekę |
| `ENGINE_SIMD` | Wymusza wariant kernela według nazwy (testy wydajności, zgłoszenia błędów) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` lub `on`: tryb powtarzalny od początku |
| `ENGINE_BACKEND` | `cpu`, `gpu` lub `auto` (nieustawione = auto). Czyta ją także `corbul`: `ENGINE_BACKEND=cpu` trzyma wszystko na procesorze (przydatne do porównania szybkości lub wykluczenia karty graficznej) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Wybór adaptera dla crate'a GPU: indeks, API graficzne, zgoda na adapter programowy. Czytane przez raport możliwości w `corbul doctor`; sam silnik wybiera adapter według domyślnych reguł |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Token dostępu do repozytoriów z ograniczonym dostępem (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Lustro hosta Hugging Face |
| `CORBUL_TOKEN` | Wspólny token okaziciela dla `corbul serve` (to samo co `--token`) |
| `CORBUL_MESH_KEY` | Klucz mesh dla `worker` oraz `--workers`/`--discover` (to samo co `--key`) |
| `CORBUL_CONFIG_DIR` | Gdzie przechowywane są Modelfile utworzone przez `POST /api/create` (to samo co `--config-dir`; domyślnie `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Folder z punktami kontrolnymi pytań przechowywanymi na dysku (jak `--state-dir`; aplikacja ustawia go na folder `state` w swoich danych; limit rozmiaru `--state-max`, domyślnie 2 GB). Tylko Gemma 4 zapisuje swój stan |
| `CORBUL_PREFILL_DEVICE` | `gpu` lub `cpu`: kto czyta długi prompt (domyślnie: pierwsze fragmenty są mierzone na obu i zostaje szybsza strona; dziennik mówi, która) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Czytane w Windows przez sondę sprzętu; nie ustawiasz ich |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Sterowanie zestawem testów: folder słownika, ograniczenie rodzin, sprawienie, by pominięty test zakończył się porażką, sprawienie, by brak `curl`/`wget` zakończył się porażką, regeneracja złotych skrótów, rozmiar przebiegu kontradyktoryjnego |

## Oświadczenie clean-room

Podczas pisania tego silnika nie czytano ani nie kopiowano kodu z colibri, llama.cpp ani żadnego innego silnika inferencji. Formaty i algorytmy pochodzą z publicznych specyfikacji, artykułów i układów plików. Model, który napisał kod, był trenowany na publicznych tekstach, wśród których mogą być takie projekty; proces i jego ograniczenia opisuje [CLEANROOM.md](CLEANROOM.pl.md).

## Jak wypada na tle innych lokalnych silników

Nie przeprowadziliśmy bezpośredniego porównania wydajności, więc nie ma tu twierdzeń o szybkości ani jakości.

- Ugruntowane silniki (llama.cpp, Ollama, mistral.rs, vLLM) uruchamiano na tysiącach prawdziwych checkpointów, mają działające zaplecza GPU, obejmują więcej architektur i formatów kwantyzacji, w tym i-kwanty, i obsługują modele wizyjne. Ten silnik nie ma jeszcze żadnego z tych dowodów. Jeśli potrzebujesz czegoś, co działa już dziś na konkretnym dużym modelu, użyj jednego z nich.
- Co ten silnik próbuje robić inaczej: wbudowane narzędzia rzetelności (cytaty zablokowane do źródła, tryb powtarzalny z potwierdzeniami, analityka niepewności, planista, który mówi „to się nie uruchomi”, zamiast się wywrócić), narzędzia językowe z priorytetem dla rumuńskiego, modele większe niż Twoja pamięć RAM lub Twój komputer, mała baza kodu w Rust z dwiema zależnościami bibliotecznymi i wyłącznie licencje permisywne.
- Od alpha.26 silnik czyta długie pytanie kawałkami do 256 tokenów, może powierzyć ciężkie iloczyny karcie graficznej (mierzy obie strony i zostawia szybszą; karta odpowiadająca błędnie jest wyłączana) oraz trzyma na dysku punkty kontrolne długich pytań, by powtórzone pytanie nie było czytane od nowa. Nic z tego nie zostało zmierzone w porównaniu z llama.cpp, Ollamą ani LM Studio. Ich czytanie na karcie graficznej (CUDA, Vulkan, ROCm) jest dojrzałe i na tym samym komputerze należy zakładać, że jest szybsze. Uruchom `corbul bench model.gguf`, aby zmierzyć na własnym komputerze.

## Mapa biblioteki

Formaty i wczytywanie: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modele: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Środowisko uruchomieniowe: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Cechy wyróżniające: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Moc obliczeniowa w czasie testu, strojenie, wyszukiwanie: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodalne: `vision`, `audio`. To, do których z nich dociera `corbul`, wymienia INNOVATIONS.md; API biblioteki mogą się jeszcze zmienić.
