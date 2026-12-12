# Ternární váhy (TQ2_0)

Engine čte, násobí, zapisuje a vytváří ternární tenzory: každá váha je −1, 0 nebo +1 krát jeden škálovací faktor na blok 256 vah (2 bity na váhu, 66 bajtů na blok). Typ GGUF 35, název `TQ2_0`.

## Co existuje

- Dekódování, kvantizovaný maticový součin a zápis do GGUF.
- Kvantizér, který přesným hledáním najde nejlepší měřítko každého bloku (vážené maticí důležitosti, je-li zadána).
- Recept `TQ2_0` příkazu `corbul quantize`; embeddingy a výstupní vrstva zůstávají na 6 bitech.
- Testy: převod tam a zpět, nepřátelské bajty a hodnoty a celý malý model převedený, uložený, znovu načtený a spuštěný.

## Změřeno

Jedno vlákno, matice 1024 × 4096, syntetická data, AVX-512 VNNI, virtuální stroj se 2 jádry, 12. prosince 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Jde jen o maticový součin, ne o tokeny za sekundu u modelu; na jiných procesorech budou čísla jiná.

## Omezení

- Recept je určen pro modely trénované s ternárními váhami. Běžný model stlačený na tři hodnoty ztratí většinu kvality (relativní chyba logitů 0,63 u testovacího modelu oproti 0,15 u Q4_0).
- Rozložení bitů bylo napsáno podle veřejného popisu formátu a ověřeno jen naším vlastním kodérem; nebyl čten žádný soubor vytvořený jiným nástrojem.
- Soubor modelu openset-llm (`PTQ1_0`) není podporován: jeho struktura není na přečtených stránkách zdokumentována.

## Čistá místnost

Napsáno bez čtení zdrojového kódu openset-llm, llama.cpp ani Locally Uncensored; čteny byly jen jejich veřejné stránky.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
