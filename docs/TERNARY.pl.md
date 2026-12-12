# Wagi ternarne (TQ2_0)

Silnik czyta, mnoży, zapisuje i tworzy tensory ternarne: każda waga to −1, 0 lub +1 razy jeden współczynnik skali na blok 256 wag (2 bity na wagę, 66 bajtów na blok). Typ GGUF 35, nazwa `TQ2_0`.

## Co istnieje

- Dekodowanie, skwantowany iloczyn macierzowy i zapis GGUF.
- Kwantyzator, który dokładnym przeszukiwaniem znajduje najlepszą skalę każdego bloku (ważoną macierzą ważności, jeśli jest podana).
- Przepis `TQ2_0` polecenia `corbul quantize`; osadzenia i warstwa wyjściowa pozostają przy 6 bitach.
- Testy: konwersja tam i z powrotem, wrogie bajty i wartości oraz cały mały model przekonwertowany, zapisany, ponownie wczytany i uruchomiony.

## Zmierzono

Jeden wątek, macierz 1024 × 4096, dane syntetyczne, AVX-512 VNNI, maszyna wirtualna z 2 rdzeniami, 12 grudnia 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. To sam iloczyn macierzowy, a nie tokeny na sekundę modelu; na innych procesorach liczby będą inne.

## Ograniczenia

- Przepis jest przeznaczony dla modeli trenowanych z wagami ternarnymi. Zwykły model ściśnięty do trzech wartości traci większość jakości (względny błąd logitów 0,63 na modelu testowym wobec 0,15 dla Q4_0).
- Układ bitów napisano na podstawie publicznego opisu formatu i sprawdzono tylko naszym własnym koderem; nie odczytano żadnego pliku utworzonego innym narzędziem.
- Plik modelu openset-llm (`PTQ1_0`) nie jest obsługiwany: jego struktura nie jest udokumentowana na przeczytanych stronach.

## Clean room

Napisane bez czytania kodu źródłowego openset-llm, llama.cpp ani Locally Uncensored; przeczytano tylko ich publiczne strony.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
