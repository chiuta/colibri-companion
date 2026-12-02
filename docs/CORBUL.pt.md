# Executar ficheiros GGUF com o corbul

O colibri só importa as famílias de modelos que implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo e mais algumas). Um GGUF de outra família, por exemplo Gemma, não se importa. O Colibri Companion tenta então o motor próprio, o **corbul**, que lê o `.gguf` diretamente.

- Em *Os meus modelos → Carregar modelos GGUF de uma pasta* cada ficheiro tem o botão *Executar com o corbul* (aparece quando o `corbul` está junto à aplicação ou no PATH; os arquivos de lançamento incluem-no).
- Quando uma importação falha, a mensagem nomeia o ficheiro, a arquitetura declarada e as últimas linhas do registo, e o corbul é tentado automaticamente.
- O corbul responde no endereço definido em Definições (`server_url`, por omissão `http://127.0.0.1:8000`), pelo que o CartaColibri e outros programas que olham aí o podem ver; se essa porta estiver ocupada, usa outra e a aplicação avisa. Espera meio segundo que a porta seja libertada pelo modelo anterior. A prateleira de pacotes de contexto está na pasta de dados da aplicação (ver CONTEXT-PACKS). Pára quando paras o modelo, inicias outro ou fechas a aplicação. O registo vê-se em *Mostrar o registo*.
- *Motor para ficheiros .gguf* (janela Modelos e Definições): corbul (próprio, direto) ou colibri (nativo, converte primeiro). O corbul é o predefinido quando instalado; *Converter e usar* usa sempre o colibri, e um `.gguf` de uma família que o corbul não implementa vai para o colibri mesmo com o corbul escolhido. *Executar com o corbul* também inicia uma pasta de modelo safetensors.
- *Recomendados para o motor corbul* tem um botão de transferência por modelo (requer Python 3.10 ou posterior): obtém os ficheiros listados no repositório Hugging Face do modelo para `<pasta de modelos>/<proprietário>__<nome>`, verifica o espaço livre, mostra o progresso, pode ser cancelada, retoma um ficheiro escrito a meio e confere os tamanhos com a lista do repositório. Os repositórios restritos que exigem início de sessão são assinalados, não contornados. Testada apenas contra um servidor de teste local, não contra o próprio Hugging Face.
- *Escolher pasta…* (junto ao campo da pasta de arquivo, e *Escolher…* junto a Definições > Modelos) abre o diálogo de pastas do próprio sistema (PowerShell no Windows, `osascript` no macOS, `zenity` ou `kdialog` no Linux); se não existir nenhum, és avisado e colar o caminho continua a funcionar. *Carregar modelos de uma pasta* examina as pastas adicionadas e as que estão dentro e lista cada `.gguf` e pasta de modelo. Não experimentado num ambiente de trabalho real.
- Limites: o corbul é mais lento do que o colibri em modelos muito grandes, sem streaming de especialistas a partir do disco, e suporta as famílias do seu próprio motor; se não conseguir carregar o ficheiro, a mensagem diz porquê.

## Imagens, som, i-quants, RoBERTa (alpha.24)
Iniciados à mão com `corbul serve`: `--mmproj PROJETOR.gguf` permite imagens nas mensagens (`image_url`, só URIs `data:`); `--whisper PASTA` serve `POST /v1/audio/transcriptions` (só WAV); os ficheiros i-quant (IQ1–IQ3) correm no processador; as pastas RoBERTa/XLM-RoBERTa funcionam com `--encoder`. Verificados apenas em modelos sintéticos pequenos e vetores de referência, nunca num ficheiro real.

## Ler depressa uma pergunta longa (alpha.27)

O Gemma 4 lê a pergunta em blocos de até 256 tokens: cada matriz de pesos é lida uma vez por bloco e não uma vez por token. Escrever a resposta continua a ser um token de cada vez. Novidade da alpha.27: numa pergunta longa a aplicação experimenta a placa gráfica e o processador nos primeiros pedaços, fica com o mais rápido e desliga a placa se a resposta dela diferir da do processador; `CORBUL_PREFILL_DEVICE=gpu` ou `=cpu` força um dos lados. Quão mais rápido é num computador real ainda não foi medido.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mede a velocidade de leitura e de escrita de um modelo neste computador. Envie o resultado com um relatório sobre a velocidade.

Depois de uma pergunta longa (768 tokens ou mais), o corbul guarda o estado do modelo na pasta `state` dos dados da aplicação (ou em `--state-dir` / `CORBUL_STATE_DIR`; limite de 2 GB, `--state-max`). Uma nova pergunta sobre o mesmo texto parte daí em vez de reler o texto, mesmo após reiniciar. Só o Gemma 4 consegue fazê-lo. Os ficheiros só podem ser lidos pelo proprietário e derivam do seu texto: apague a pasta para os remover. Um ponto de controlo só é guardado se a leitura até ele demorou pelo menos 5 segundos (`--state-min-secs`), para que os textos rápidos não encham o disco.
