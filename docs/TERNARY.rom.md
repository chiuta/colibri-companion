# Ternarne pharimata (TQ2_0)

O motori ginavel, butǎrel, ramol thaj kerel ternarne tenzorǎ: sako pharipen si −1, 0 vaj +1 butǎrdo jekhe faktoresa pe bloko katar 256 pharimata (2 bitǎ pe pharipen, 66 bajtǎ pe bloko). GGUF tipo 35, anav `TQ2_0`.

## So si

- O dekodiripen, o kvantizime matricako produkto thaj o ramope ano GGUF.
- Jekh kvantizatori kaj arakhel i maj lačhi skala e sakone blokoski prekal jekh čačo rodipen (pharǎrdo e matricasa e vasnimaski, kana si dini).
- O recepto `TQ2_0` katar `corbul quantize`; e embeddingurǎ thaj o avrutno strato ačhon pe 6 bitǎ.
- Testurǎ: džaipen-avipen, dušmane bajtǎ thaj valorǎ, thaj jekh sasto tikno modelo konvertime, garavdo, palem ladime thaj tradino.

## Mezime

Jekh thav, matrica 1024 × 4096, sintetikane date, AVX-512 VNNI, virtualno mašina 2 jadrenca, 12 decembro 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Kava si numaj o matricako produkto, na e tokenurǎ pe sekunda jekhe modelosko; pe aver procesorǎ e numerǎ ka aven aver.

## Limite

- O recepto si vaš modelurǎ sikavde ternarne pharimatenca. Jekh obišnuime modelo tiknǎrdo pe trin valorǎ xasarel i maj bari rig pire kalitetaki (relativno došalipen e logiturengo 0,63 po testosko modelo, mamuj 0,15 ko Q4_0).
- O thovipen e bitengo sas ramome katar o publikano deskriptipen e formatosko thaj dikhlo numaj amare koderesa; či jekh fajlo kerdo avere instrumentosa na sas gindo.
- O fajlo e modelosko katar openset-llm (`PTQ1_0`) naj ažutime: leski struktura naj dokumentime ande ginde riga.

## Užo kher

Ramome bi te ginel pes o kodo-izvoro katar openset-llm, llama.cpp vaj Locally Uncensored; sas ginde numaj lenge publikane riga.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
