# Vitesses mesurées (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Mesuré avec `corbul bench MODÈLE --prompt-tokens 32,128,512 --gen-tokens 24` sur un petit ordinateur : 2 threads, AVX-512, 7 Go de RAM, **sans carte graphique**. La lecture est la question qui entre (par morceaux, en lot) ; l'écriture est la réponse qui sort, un jeton à la fois. Une exécution par modèle, sur une seule machine ; pas une comparaison avec d'autres programmes.

| Modèle (GGUF) | Jetons de la question | Lecture jet./s | Écriture jet./s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

Le graphique montre la ligne de 128 jetons. Pour Gemma 4 E2B, la ligne de 32 jetons inclut le premier chargement des poids depuis le disque. Avant la lecture par lots, la lecture allait à la vitesse de l'écriture ; ici elle est environ 5 à 10 fois plus rapide.

Non mesurés : la vitesse sur carte graphique, les modèles plus grands et tout autre programme. Pour ajouter vos chiffres, lancez `corbul bench` et envoyez le résultat.
