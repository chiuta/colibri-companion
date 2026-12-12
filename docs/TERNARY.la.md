# Pondera ternaria (TQ2_0)

Machina tensores ternarios legit, multiplicat, scribit et gignit: quodque pondus est −1, 0 vel +1, uno factore scalae per truncum 256 ponderum multiplicatum (2 biti in pondus, 66 octeti in truncum). Typus GGUF 35, nomen `TQ2_0`.

## Quae exstant

- Decodificatio, productum matricum quantizatum et scriptio GGUF.
- Quantizator qui optimam scalam cuiusque trunci inquisitione exacta invenit (matrice momenti ponderata, si data est).
- Praeceptum `TQ2_0` mandati `corbul quantize`; insertiones et stratum exitus in 6 bitis manent.
- Probationes: conversio itus et reditus, octeti et valores hostiles, atque exemplar parvum integrum conversum, servatum, iterum oneratum et actum.

## Mensurata

Unum filum, matrix 1024 × 4096, data synthetica, AVX-512 VNNI, machina virtualis duorum nucleorum, die 12 Decembris 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Hoc est solum productum matricum, non tesserae per secundum exemplaris; in aliis processoribus numeri alii erunt.

## Fines

- Praeceptum exemplaribus ponderibus ternariis exercitatis destinatur. Exemplar commune ad tres valores redactum maximam partem qualitatis amittit (error relativus logitorum 0,63 in exemplari probationis, contra 0,15 apud Q4_0).
- Dispositio bitorum ex publica formae descriptione scripta est et solo nostro codificatore probata; nullum fasciculum ab alio instrumento factum legimus.
- Fasciculus exemplaris openset-llm (`PTQ1_0`) non sustinetur: structura eius in paginis lectis non est descripta.

## Conclave purum

Scriptum sine lectione codicis fontani openset-llm, llama.cpp vel Locally Uncensored; solae paginae eorum publicae lectae sunt.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
