# Ternarne težine (TQ2_0)

Motor čita, množi, zapisuje i stvara ternarne tenzore: svaka težina je −1, 0 ili +1 pomnožena jednim faktorom skale po bloku od 256 težina (2 bita po težini, 66 bajtova po bloku). GGUF tip 35, naziv `TQ2_0`.

## Što postoji

- Dekodiranje, kvantizirani matrični umnožak i zapis u GGUF.
- Kvantizator koji točnim pretraživanjem nalazi najbolju skalu svakog bloka (ponderirano matricom važnosti, kada je zadana).
- Recept `TQ2_0` naredbe `corbul quantize`; ugradnje i izlazni sloj ostaju na 6 bitova.
- Testovi: pretvorba u oba smjera, neprijateljski bajtovi i vrijednosti te cijeli mali model pretvoren, spremljen, ponovno učitan i pokrenut.

## Izmjereno

Jedna dretva, matrica 1024 × 4096, sintetički podaci, AVX-512 VNNI, virtualni stroj s 2 jezgre, 12. prosinca 2026.: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. To je samo matrični umnožak, a ne tokeni u sekundi nekog modela; na drugim procesorima brojke će biti drukčije.

## Ograničenja

- Recept je namijenjen modelima treniranima s ternarnim težinama. Običan model sveden na tri vrijednosti gubi većinu kvalitete (relativna pogreška logita 0,63 na testnom modelu, prema 0,15 za Q4_0).
- Raspored bitova napisan je prema javnom opisu formata i provjeren samo našim vlastitim koderom; nije pročitana nijedna datoteka izrađena drugim alatom.
- Datoteka modela openset-llm (`PTQ1_0`) nije podržana: njezina struktura nije dokumentirana na pročitanim stranicama.

## Čista soba

Napisano bez čitanja izvornog koda openset-llm, llama.cpp ili Locally Uncensored; pročitane su samo njihove javne stranice.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
