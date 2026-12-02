# Velocidades medidas (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Medido com `corbul bench MODELO --prompt-tokens 32,128,512 --gen-tokens 24` num computador pequeno: 2 threads, AVX-512, 7 GB de RAM, **sem placa gráfica**. A leitura é a pergunta que entra (em pedaços, em lote); a escrita é a resposta que sai, um token de cada vez. Uma execução por modelo, numa só máquina; não é uma comparação com outros programas.

| Modelo (GGUF) | Tokens da pergunta | Leitura tok/s | Escrita tok/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

O gráfico mostra a linha de 128 tokens. No Gemma 4 E2B a linha de 32 tokens inclui o primeiro carregamento dos pesos a partir do disco. Antes da leitura em lote, a leitura ia à velocidade da escrita; aqui é cerca de 5 a 10 vezes mais rápida.

Não medido: a velocidade em placa gráfica, os modelos maiores e qualquer outro programa. Para juntar os seus números, execute `corbul bench` e envie o resultado.
