# Poids ternaires (TQ2_0)

Le moteur lit, multiplie, écrit et produit des tenseurs ternaires : chaque poids vaut −1, 0 ou +1 fois un facteur d'échelle par bloc de 256 poids (2 bits par poids, 66 octets par bloc). Type GGUF 35, nom `TQ2_0`.

## Ce qui existe

- Le décodage, le produit matriciel quantifié et l'écriture GGUF.
- Un quantificateur qui trouve la meilleure échelle de chaque bloc par recherche exacte (pondérée par la matrice d'importance, si elle est fournie).
- La recette `TQ2_0` de `corbul quantize` ; les plongements et la couche de sortie restent à 6 bits.
- Tests : aller-retour, octets et valeurs hostiles, et un petit modèle entier converti, enregistré, rechargé et exécuté.

## Mesuré

Un fil d'exécution, matrice 1024 × 4096, données synthétiques, AVX-512 VNNI, machine virtuelle à 2 cœurs, 12 décembre 2026 : TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Il s'agit du seul produit matriciel, pas des tokens par seconde d'un modèle ; d'autres processeurs donneront d'autres chiffres.

## Limites

- La recette est destinée aux modèles entraînés avec des poids ternaires. Un modèle ordinaire réduit à trois valeurs perd l'essentiel de sa qualité (erreur relative des logits 0,63 sur le modèle de test, contre 0,15 pour Q4_0).
- La disposition des bits a été écrite d'après la description publique du format et vérifiée uniquement avec notre propre encodeur ; aucun fichier produit par un autre outil n'a été lu.
- Le fichier de modèle d'openset-llm (`PTQ1_0`) n'est pas pris en charge : sa structure n'est pas documentée dans les pages lues.

## Salle blanche

Écrit sans lire le code source d'openset-llm, de llama.cpp ni de Locally Uncensored ; seules leurs pages publiques ont été lues.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
