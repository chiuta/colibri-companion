# Ternárne váhy (TQ2_0)

Engine číta, násobí, zapisuje a vytvára ternárne tenzory: každá váha je −1, 0 alebo +1 krát jeden škálovací faktor na blok 256 váh (2 bity na váhu, 66 bajtov na blok). Typ GGUF 35, názov `TQ2_0`.

## Čo existuje

- Dekódovanie, kvantizovaný maticový súčin a zápis do GGUF.
- Kvantizér, ktorý presným hľadaním nájde najlepšiu mierku každého bloku (váženú maticou dôležitosti, ak je zadaná).
- Recept `TQ2_0` príkazu `corbul quantize`; embeddingy a výstupná vrstva zostávajú na 6 bitoch.
- Testy: prevod tam a späť, nepriateľské bajty a hodnoty a celý malý model prevedený, uložený, znova načítaný a spustený.

## Zmerané

Jedno vlákno, matica 1024 × 4096, syntetické dáta, AVX-512 VNNI, virtuálny stroj s 2 jadrami, 12. decembra 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Ide len o maticový súčin, nie o tokeny za sekundu pri modeli; na iných procesoroch budú čísla iné.

## Obmedzenia

- Recept je určený pre modely trénované s ternárnymi váhami. Bežný model stlačený na tri hodnoty stratí väčšinu kvality (relatívna chyba logitov 0,63 pri testovacom modeli oproti 0,15 pri Q4_0).
- Rozloženie bitov bolo napísané podľa verejného opisu formátu a overené len naším vlastným kodérom; nebol čítaný žiadny súbor vytvorený iným nástrojom.
- Súbor modelu openset-llm (`PTQ1_0`) nie je podporovaný: jeho štruktúra nie je na prečítaných stránkach zdokumentovaná.

## Čistá miestnosť

Napísané bez čítania zdrojového kódu openset-llm, llama.cpp ani Locally Uncensored; čítané boli len ich verejné stránky.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
