# Proces clean-room

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Polski**

Krótka, szczera notatka o tym, jak napisano silnik w `crates/engine` i `crates/engine-cli` oraz co „clean-room” tutaj oznacza, a czego nie oznacza. To opis procesu, a nie opinia prawna.

## Zasady, których przestrzegaliśmy

1. **Źródła.** Publiczne specyfikacje i artykuły naukowe: układy plików GGUF i safetensors, pola `config.json` i `tokenizer.json` z Hugging Face, opublikowane opisy układów kwantyzacji blokowej, standardy formatów stojące za dekoderami obrazu i dźwięku (RFC 1950/1951, specyfikacja PNG, ITU T.81, opisy BMP i Netpbm, RIFF/WAVE) oraz artykuły stojące za poszczególnymi technikami (warianty uwagi, routing MoE, Mamba, RWKV, dekodowanie spekulatywne, H2O, StreamingLLM, SnapKV, TIES, DARE, znakowanie wodne typu green-list, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Bez kopiowania i bez zaglądania do kodu źródłowego.** Podczas pisania silnika nie otwierano ani nie kopiowano kodu źródłowego colibri, llama.cpp ani innych silników inferencji. Gdy układ danych był niejasny, praca kończyła się na publicznym opisie, a niepewność zapisywano w kodzie i w dokumentacji.
3. **Wzorce zamiast naśladowania.** Każdy szybki kernel jest testowany względem prostej wersji skalarnej napisanej jako pierwsza; każdy kwantyzator względem bloków policzonych ręcznie i cykli tam i z powrotem; ścieżki podzielone (mesh, strumieniowanie, pamięci podręczne) względem ścieżki na jednym komputerze, co do bitu tam, gdzie dokumentacja to obiecuje. W przypadku tokenizera porównujemy też z **plikami danych referencyjnych** (pliki słowników i oczekiwane ciągi tokenów) opublikowanymi w repozytorium llama.cpp i pobranymi jako zwykłe dane: to dane wejściowe testów i oczekiwane wyniki, a nie kod, a rezultat (46 z 46 przypadków, 12 rodzin) nic nie mówi o zachowaniu całych modeli.
4. **Wyłącznie licencje permisywne.** Biblioteka w czasie działania zależy od `serde_json` i `memmap2`. Wiersz poleceń nie dodaje niczego poza biblioteką i `serde_json`. Crate GPU dodaje `wgpu` i `pollster` za funkcją `wgpu` (domyślnie wyłączoną) oraz `naga` do testów. Licencje sprawdzono za pomocą `cargo-deny` przy commicie b496ba5; późniejsze zmiany nie zostały jeszcze ponownie sprawdzone, więc twierdzenie „tylko permisywne” jest zweryfikowane dla tego commita, a dla obecnego drzewa — oczekiwane, nie udowodnione.
5. **Wrogie dane wejściowe to norma.** Rozmiary i przesunięcia odczytane z plików są sprawdzane, zanim cokolwiek zostanie zaalokowane, względem tej granicy, która ma zastosowanie: rzeczywistej długości pliku, gdy format na to pozwala (parsowanie GGUF uwzględnia długość pliku), a w przeciwnym razie udokumentowanego pułapu (`Limits` obrazów, pułapy pobierania, budżety pracy gramatyki i blokady cytatów, górne granice fragmentów tokenizera, górne granice potwierdzeń i handshake'u). Testy w stylu fuzzingu i kontradyktoryjne podają pliki ucięte i uszkodzone i muszą dostać błąd, a nie awarię. To zmniejsza ryzyko; nie jest dowodem, że żadne dane wejściowe nie mogą wywołać paniki.

## Czego to nie twierdzi

- Clean-room to proces, a nie gwarancja. Model, który napisał kod, tak jak każdy model, był trenowany na publicznych tekstach, wśród których może być kod otwartego oprogramowania, i nie możemy wykluczyć, że widział wymienione wyżej projekty. Nie zaglądaliśmy do nich, a proces starano się uczynić widocznym, utrzymując w kodzie wzorce, testy i źródło każdego wzoru.
- Kilka wzorów (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix i dodatki GGUF, bloki wizyjne i audio) napisano na podstawie opublikowanych opisów i pamięci o nich i sprawdzono tylko pod kątem wewnętrznej spójności, ponieważ nie był dostępny żaden prawdziwy checkpoint. Mogą się różnić od wzorca w szczegółach; traktuj je jako niezweryfikowane, dopóki ktoś nie uruchomi ich na prawdziwych modelach.
- Zgodność z plikami innych silników jest celem, a nie zweryfikowanym faktem (zob. „Zweryfikowane i niezweryfikowane” w [ENGINE.md](ENGINE.pl.md)).
- Oświadczenie dotyczy kodu, a nie modeli, które uruchamiasz: modele mają własne licencje.

Jeśli znajdziesz miejsce, w którym silnik zbyt wiernie odtwarza cudzy kod, otwórz zgłoszenie (issue); przepiszemy je.
