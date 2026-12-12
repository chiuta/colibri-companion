# Triumaj pezoj (TQ2_0)

La motoro legas, multiplikas, skribas kaj produktas triumajn tensorojn: ĉiu pezo estas −1, 0 aŭ +1 oble unu skalfaktoro por bloko de 256 pezoj (2 bitoj por pezo, 66 bajtoj por bloko). GGUF-tipo 35, nomo `TQ2_0`.

## Kio ekzistas

- Malkodado, la kvantigita matrica produto kaj GGUF-skribado.
- Kvantigilo, kiu per ekzakta serĉo trovas la plej bonan skalon de ĉiu bloko (pezita per la gravec-matrico, kiam ĝi estas donita).
- La recepto `TQ2_0` de `corbul quantize`; la enkorpigoj kaj la elira tavolo restas je 6 bitoj.
- Testoj: tien-reena konverto, malamikaj bajtoj kaj valoroj, kaj tuta malgranda modelo konvertita, konservita, reŝargita kaj rulita.

## Mezurite

Unu fadeno, matrico 1024 × 4096, sintezaj datumoj, AVX-512 VNNI, virtuala maŝino kun 2 kernoj, la 12-an de decembro 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Tio estas nur la matrica produto, ne la ĵetonoj en sekundo de modelo; ĉe aliaj procesoroj la nombroj malsamos.

## Limoj

- La recepto celas modelojn trejnitajn kun triumaj pezoj. Ordinara modelo premita al tri valoroj perdas la plejparton de sia kvalito (relativa eraro de la logitoj 0,63 ĉe la testa modelo, kontraŭ 0,15 ĉe Q4_0).
- La aranĝo de la bitoj estis skribita laŭ la publika priskribo de la formato kaj kontrolita nur per nia propra kodigilo; neniu dosiero farita per alia ilo estis legita.
- La modeldosiero de openset-llm (`PTQ1_0`) ne estas subtenata: ĝia strukturo ne estas dokumentita en la legitaj paĝoj.

## Pura ĉambro

Verkita sen legi la fontkodon de openset-llm, llama.cpp aŭ Locally Uncensored; nur iliaj publikaj paĝoj estis legitaj.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
