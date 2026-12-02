# Comparação com outras aplicações de IA local (2 de dezembro de 2026)

Onde se situam o Colibri Companion e o seu motor corbul face aos programas mais usados para correr modelos de linguagem no próprio computador. Verificado a 2 de dezembro de 2026 nas páginas e notas de versão de cada projeto; as versões mudam depressa, volte a verificar antes de confiar numa linha.

## Tabela

| Função | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Licença de código aberto | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Motor de inferência próprio (não llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Aplicação de secretária para utilizadores comuns | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Aceleração por placa gráfica no uso diário | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| Servidor ao estilo OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Servidor ao estilo Anthropic | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Conversar com os seus documentos | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Citações verificadas palavra a palavra ao escrever | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Ferramentas MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Vários computadores partilham um modelo | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Entrada de imagens | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Voz para texto | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Geração de imagens | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Descodificação especulativa | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Estado de uma pergunta longa guardado em disco | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Modo reproduzível com recibos | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Aplicação em muitas línguas | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Última versão vista | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ documentado · ~ em parte ou só através de outro programa · ✗ não encontrado na documentação consultada (não prova que não exista) · ? não verificado nesta atualização · — não aplicável (usa outro motor).

## Como ler a tabela

O Colibri Companion é jovem (alfa). Ollama, LM Studio, llama.cpp e Jan têm muito mais utilizadores, correm muito mais modelos e têm suporte maduro de placa gráfica, aplicações móveis, ferramentas MCP e ecossistemas maiores; o nosso caminho pela placa gráfica é experimental e a sua velocidade em modelos reais não está medida (ver BENCHMARKS.md). O que este projeto faz de diferente é a verificação e os limites: citações verificadas palavra a palavra, execuções reproduzíveis com recibos, um planeador que diz antes de carregar se o modelo cabe, modelos maiores do que a memória de um computador, ferramentas para romeno e interface em 27 línguas. Para o suporte de modelos mais amplo hoje, use uma ferramenta baseada em llama.cpp.

## Fontes

- https://lmstudio.ai/changelog
- https://github.com/ollama/ollama/releases
- https://en.wikipedia.org/wiki/Ollama
- https://github.com/janhq/jan
- https://jan.ai/platforms
- https://realpython.com/ref/ai-coding-tools/gpt4all/
- https://docs.gpt4all.io
- https://github.com/ggml-org/llama.cpp
- https://github.com/LostRuins/koboldcpp
- https://docs.anythingllm.com/changelog/v1.20.0
- https://openwebui.com/blog
- https://localai.io/basics/news/
- https://msty.ai/resources/changelog/studio/
- https://msty.ai/studio/pricing
