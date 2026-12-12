# Ternáris súlyok (TQ2_0)

A motor ternáris tenzorokat olvas, szoroz, ír és állít elő: minden súly −1, 0 vagy +1, megszorozva egy 256 súlyos blokkonkénti skálatényezővel (súlyonként 2 bit, blokkonként 66 bájt). GGUF-típus: 35, név: `TQ2_0`.

## Ami megvan

- A dekódolás, a kvantált mátrixszorzás és a GGUF-írás.
- Kvantáló, amely pontos kereséssel találja meg minden blokk legjobb skáláját (a fontossági mátrixszal súlyozva, ha van ilyen).
- A `corbul quantize` `TQ2_0` receptje; a beágyazások és a kimeneti réteg 6 biten maradnak.
- Tesztek: oda-vissza alakítás, ellenséges bájtok és értékek, valamint egy teljes kis modell átalakítva, mentve, újratöltve és futtatva.

## Mérés

Egy szál, 1024 × 4096-os mátrix, szintetikus adatok, AVX-512 VNNI, 2 magos virtuális gép, 2026. december 12.: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Ez csak a mátrixszorzás, nem egy modell másodpercenkénti tokenszáma; más processzorokon más számok adódnak.

## Korlátok

- A recept ternáris súlyokkal tanított modellekhez való. Egy szokásos modell három értékre szorítva minőségének nagy részét elveszíti (a logitek relatív hibája a tesztmodellen 0,63, Q4_0 esetén 0,15).
- A bitkiosztás a formátum nyilvános leírása alapján készült, és csak a saját kódolónkkal ellenőriztük; más eszközzel készült fájlt nem olvastunk be.
- Az openset-llm modellfájlja (`PTQ1_0`) nem támogatott: szerkezete az elolvasott oldalakon nincs dokumentálva.

## Tiszta szoba

Az openset-llm, a llama.cpp és a Locally Uncensored forráskódjának elolvasása nélkül készült; csak a nyilvános oldalaikat olvastuk.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
