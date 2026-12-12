# Pesos ternários (TQ2_0)

O motor lê, multiplica, escreve e produz tensores ternários: cada peso vale −1, 0 ou +1 vezes um fator de escala por bloco de 256 pesos (2 bits por peso, 66 bytes por bloco). Tipo GGUF 35, nome `TQ2_0`.

## O que existe

- A descodificação, o produto matricial quantizado e a escrita GGUF.
- Um quantizador que encontra a melhor escala de cada bloco por pesquisa exata (ponderada pela matriz de importância, quando fornecida).
- A receita `TQ2_0` de `corbul quantize`; os embeddings e a camada de saída ficam em 6 bits.
- Testes: ida e volta, bytes e valores hostis, e um pequeno modelo inteiro convertido, guardado, recarregado e executado.

## Medido

Uma thread, matriz 1024 × 4096, dados sintéticos, AVX-512 VNNI, máquina virtual de 2 núcleos, 12 de dezembro de 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. É apenas o produto matricial, não os tokens por segundo de um modelo; outros processadores darão outros números.

## Limites

- A receita destina-se a modelos treinados com pesos ternários. Um modelo comum reduzido a três valores perde a maior parte da qualidade (erro relativo dos logits 0,63 no modelo de teste, contra 0,15 com Q4_0).
- A disposição dos bits foi escrita a partir da descrição pública do formato e verificada apenas com o nosso próprio codificador; não foi lido nenhum ficheiro feito por outra ferramenta.
- O ficheiro de modelo do openset-llm (`PTQ1_0`) não é suportado: a sua estrutura não está documentada nas páginas lidas.

## Sala limpa

Escrito sem ler o código-fonte do openset-llm, do llama.cpp ou do Locally Uncensored; só foram lidas as suas páginas públicas.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
