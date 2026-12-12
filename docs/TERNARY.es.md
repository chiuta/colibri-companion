# Pesos ternarios (TQ2_0)

El motor lee, multiplica, escribe y produce tensores ternarios: cada peso vale −1, 0 o +1 por un factor de escala por bloque de 256 pesos (2 bits por peso, 66 bytes por bloque). Tipo GGUF 35, nombre `TQ2_0`.

## Qué existe

- La decodificación, el producto matricial cuantizado y la escritura GGUF.
- Un cuantizador que encuentra la mejor escala de cada bloque mediante búsqueda exacta (ponderada con la matriz de importancia, si se proporciona).
- La receta `TQ2_0` de `corbul quantize`; los embeddings y la capa de salida se mantienen en 6 bits.
- Pruebas: ida y vuelta, bytes y valores hostiles, y un modelo pequeño completo convertido, guardado, recargado y ejecutado.

## Medido

Un hilo, matriz de 1024 × 4096, datos sintéticos, AVX-512 VNNI, máquina virtual de 2 núcleos, 12 de diciembre de 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Es solo el producto matricial, no los tokens por segundo de un modelo; otros procesadores darán otras cifras.

## Límites

- La receta está pensada para modelos entrenados con pesos ternarios. Un modelo corriente reducido a tres valores pierde la mayor parte de su calidad (error relativo de los logits 0,63 en el modelo de prueba, frente a 0,15 con Q4_0).
- La disposición de los bits se escribió a partir de la descripción pública del formato y se comprobó solo con nuestro propio codificador; no se leyó ningún archivo hecho por otra herramienta.
- El archivo de modelo de openset-llm (`PTQ1_0`) no es compatible: su estructura no está documentada en las páginas leídas.

## Sala limpia

Escrito sin leer el código fuente de openset-llm, llama.cpp ni Locally Uncensored; solo se leyeron sus páginas públicas.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
