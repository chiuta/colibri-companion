# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · **Português** · [Deutsch](README.de.md) · [Magyar](README.hu.md)

**Site: https://colibri-companion.chiuta.ro** — transferência, tutoriais em vídeo, ajuda. Também: uma comparação com outras aplicações de IA local e um modo de diapositivos (botão **Diapositivos**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Uma aplicação de secretária simples para o [colibri](https://github.com/JustVugg/colibri): escolhe um modelo adequado ao teu computador, transfere-o com um clique e conversa — o modelo corre no teu computador, sem conta e sem serviços na nuvem.

## Execução

```bash
cargo run --release -p colibri-companion            # a aplicação real
cargo run --release -p colibri-companion -- --demo  # demonstração, sem colibri
# opções: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Os quatro passos

(1) encontra o Python e o colibri (e propõe transferir o colibri se faltar), (2) permite-te escolher um modelo (os que não cabem na RAM ficam ocultos; o recomendado está assinalado), (3) transfere e instala com progresso, pausa e retoma, (4) inicia o servidor e abre a conversa.

Conversa: respostas em fluxo, Parar instantâneo, Markdown, raciocínio recolhível, conversas guardadas, estilo (Preciso / Equilibrado / Criativo), copiar e regenerar. Temas: claro, escuro, contraste elevado.

**Todos os modelos do teu disco, e o teu histórico:** **Modelos** lista também os modelos que o colibri não descarregou (uma pasta com `config.json` e pesos, por exemplo Gemma, aparece como «Cópia local»; a aplicação nunca os apaga). **Carregar modelos de uma pasta** lembra as pastas que adicionas (por caminho ou arrastando), lista os ficheiros .gguf lá dentro e **Converter e usar** converte e arranca um. Na barra lateral, **Histórico: exportar / importar** guarda todas as conversas num só ficheiro JSON de formato aberto ([docs/CHAT-HISTORY.pt.md](docs/CHAT-HISTORY.pt.md), lido também pelo CartaColibri) ou num ficheiro Markdown por chat, e importa-as de volta (uma cópia mais recente substitui uma mais antiga, nunca o contrário). Testado só com ficheiros simulados, não com um modelo real.

**corbul na aplicação (alpha.20):** em **Modelos**, cada entrada de «Recomendados para o motor corbul» tem um botão de transferência (requer Python 3.10 ou posterior): obtém os ficheiros listados para o modelo no seu repositório Hugging Face para a pasta de modelos definida em Definições (`<pasta de modelos>/<proprietário>__<nome>`), verifica o espaço livre, mostra o progresso, pode ser cancelada, retoma um ficheiro escrito a meio e confere os tamanhos com a lista do repositório. Um **seletor de motor** (Modelos e Definições) escolhe se um `.gguf` corre no corbul (por omissão, quando instalado) ou no colibri (converte primeiro). **Escolher pasta…** abre o diálogo de pastas do sistema, e **Carregar modelos de uma pasta** examina uma pasta de arquivo (e as pastas dentro dela) e lista os modelos encontrados. O corbul passa a responder no endereço das Definições (`server_url`, por omissão `http://127.0.0.1:8000`), pelo que o CartaColibri e outros programas o podem ver; se essa porta estiver ocupada, o corbul usa outra e a aplicação avisa. Os ficheiros HQQ `view_as_float` já abrem. Ainda por verificar: um ambiente de trabalho real (diálogo de pastas), uma transferência do próprio Hugging Face e a velocidade numa placa gráfica.

**Novidade na alpha.23:** as janelas e os botões da aplicação estão agora em **27 línguas** (traduções feitas com ajuda de IA, não revistas por falantes nativos; o iídiche é da direita para a esquerda, mas só as etiquetas curtas ficam em ordem de exibição). O corbul tem o seu próprio formato de conversa para o Gemma 4, as respostas já não são cortadas aos 512 tokens e um modelo que se repete é parado. Os **modelos leves** descarregam-se diretamente do Hugging Face, sem Ollama, na melhor quantização (Q8_0, Q6_K ou Q4_K_M) que cabe na memória. **Definições > Pastas** aceita arquivos de modelos `.gguf`.

## Como funciona

A aplicação não inclui o colibri. Executa os comandos JSON do colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) e comunica com o seu gateway compatível com OpenAI em `127.0.0.1`. Nunca instala pacotes do sistema: se faltar algo, mostra-te o comando para copiar. Os teus dados (definições, conversas) ficam locais, na pasta de dados do utilizador; `COLIBRI_COMPANION_HOME` permite alterá-la.

**Novidade na alpha.28:** Pesos ternários (TQ2_0) — [docs/TERNARY.pt.md](docs/TERNARY.pt.md)

**Novidade na alpha.27:** O Gemma 4 lê agora a sua pergunta em blocos de até 256 tokens em vez de um token de cada vez e guarda em disco o estado de um texto longo, para que a pergunta seguinte sobre ele não o releia. `corbul bench` mede a velocidade de leitura e de escrita no seu computador. Medido até agora apenas numa matriz de um computador pequeno, não num modelo real. Novidade da alpha.27: numa pergunta longa a aplicação experimenta a placa gráfica e o processador nos primeiros pedaços, fica com o mais rápido e desliga a placa se a resposta dela diferir da do processador; `CORBUL_PREFILL_DEVICE=gpu` ou `=cpu` força um dos lados. Quão mais rápido é num computador real ainda não foi medido.

![corbul bench](assets/bench.svg)

*Medido, não estimado: `corbul bench` em quatro modelos reais, num computador pequeno de 2 núcleos sem placa gráfica (alpha.27). Uma execução por modelo; não é uma comparação com outros programas. Detalhes: docs/BENCHMARKS.md.*

## corbul: o motor clean-room (alfa)

Além da aplicação de ambiente de trabalho, o repositório contém um motor de inferência escrito de raiz em Rust, e `corbul`, a sua linha de comandos e servidor local (estilos OpenAI, Ollama e Anthropic, com uma interface web em `/`). Não substitui o colibri na aplicação.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Estado honesto:** testado apenas com modelos sintéticos minúsculos e com ficheiros de referência de tokenizadores (12 famílias de modelos, 46 de 46 casos iguais aos dados de referência do llama.cpp). Modelos reais só correram até agora no computador Windows de um testador (Gemma 4 a partir de ficheiros GGUF, em parte numa placa gráfica), devagar e com bloqueios que ainda estamos a investigar; nenhuma máquina macOS ou ARM o executou; as velocidades são estimativas. Carregam-se modelos densos e de mistura de especialistas; Mamba, RWKV e Jamba/Bamba correm como continuação de texto simples; a atenção ao estilo DeepSeek, todas as i-quants (IQ1 a IQ4) e os codificadores RoBERTa/XLM-R estão implementados, e `corbul serve` aceita imagens (`--mmproj`) e transcreve som WAV (`--whisper`), mas nada disto correu num ficheiro real; a GPU só é usada em parte no `corbul`. Os embeddings funcionam, e o reranking funciona com um cross-encoder BERT ou RoBERTa através de `--encoder`.

Documentação: [o que é e o que não faz](docs/engine/ENGINE.pt.md) · [início rápido e todas as opções](docs/engine/QUICKSTART.pt.md) · [funcionalidades diferentes](docs/engine/INNOVATIONS.pt.md) · [processo clean-room](docs/engine/CLEANROOM.pt.md) · [alterações de segurança](docs/engine/CHANGES-SECURITY.pt.md).

<!-- fff:quality:start -->
## Qualidade e segurança

- **Comunicação de vulnerabilidades:** consulte `SECURITY.md`.
- **Atualizações de dependências:** o Dependabot está ativado (`.github/dependabot.yml`).

Os detalhes das últimas verificações (formatação, linting, testes, auditoria de dependências) estão no README principal.
<!-- fff:quality:end -->

## Licenças

- Este projeto: Apache-2.0 (`LICENSE`, `NOTICE`), como o colibri.
- Dependências: apenas licenças permissivas, verificadas com `cargo deny check licenses` (`deny.toml`); lista completa em `THIRD_PARTY_LICENSES.md`. Tipos de letra: Inter e JetBrains Mono (SIL OFL 1.1, em `licenses/`).
- Os modelos têm licenças próprias; a aplicação mostra-as e pede confirmação antes da transferência.

## Plataformas

Linux (x86-64, ARM64; Wayland e X11), Windows 10/11 e macOS (Intel e Apple Silicon) — um só código-fonte, renderização OpenGL (funciona em placas gráficas antigas e em máquinas virtuais). `.github/workflows/build.yml` compila e testa todas as variantes e produz ficheiros comprimidos prontos a distribuir. No Linux, `packaging/linux/install.sh` acrescenta a aplicação ao menu. Escala HiDPI, atalhos Ctrl/⌘+N, Ctrl/⌘+, e Esc, e suporte para leitores de ecrã (AccessKit). As compilações e os testes automáticos cobrem os três sistemas; os testes manuais em computadores reais com Windows e macOS ainda são limitados, e as etiquetas para leitores de ecrã (AccessKit) ainda não foram experimentadas com leitores reais.

Linux mais antigos (Debian 8+, Ubuntu 14.04+, CentOS 7+): compilações adicionais `linux-x86_64-glibc2.17` e `linux-aarch64-glibc2.17`, ligadas à glibc 2.17; a CI verifica a base de símbolos e carrega o programa no Ubuntu 16.04. As bibliotecas de janelas e gráficos continuam a vir do teu sistema.

**Documentos e ferramentas:** adiciona ficheiros (**Mais → Documentos**) e faz perguntas: a aplicação pesquisa-os no teu computador (palavras-chave, sem nuvem) e mostra sob cada resposta os excertos usados. **Mais → Ferramentas MCP** liga servidores MCP que tu adicionas e inicias; o modelo pode pedir uma ferramenta e cada chamada precisa da tua aprovação (funcionalidade inicial, depende de o modelo seguir o formato).

Modelos: mantém vários no computador, alterna entre eles ou adiciona mais a partir de uma só janela (**Modelos**); o mais capaz que o teu computador consegue executar é sugerido primeiro (com pouca RAM, os especialistas são lidos do SSD). Velocidade: CUDA para NVIDIA, Vulkan para outros chips gráficos, senão o processador, escolhidos automaticamente. **Recursos** mostra em direto processador, memória, placa gráfica e disco, e a prova de que nada sai do teu computador (todas as ligações abertas da aplicação e do motor, com o comando para verificar por ti mesmo). Se o colibri faltar, é descarregado por ti (sem git). As versões novas do colibri ou desta aplicação só são procuradas quando carregas em «Procurar nova versão» nas Definições (isto contacta api.github.com, que vê o teu endereço IP); aí podes ligar uma verificação diária, desativada por omissão.

**O teu computador, analisado:** em **Recursos**, a aplicação encontra sozinha as placas gráficas e diz de forma simples se o modelo cabe na memória e porque pode estar lento (swap, outros programas, placa sem uso). Só aconselha; não altera nenhuma definição sozinha.

**Ferramentas mais recentes (todas testadas sem um modelo real; o site diz o que está verificado e o que não):** um intervalo de velocidade sob cada modelo antes de o transferires (a partir da tua memória, do disco e do catálogo; nunca uma medição) e a gravação ROUTE_TRACE com uma análise do que pouparia leituras de disco; o ajuste automático de memória fixada e threads (**Recursos**); **Modelos leves para a tua memória** na janela Modelos (11 modelos pequenos, filtro de chamada de ferramentas documentada, cópia do comando `ollama run`); **Verificar citações** e **Ficheiros digitalizados (LegatorOCR)** na janela Documentos (o segundo precisa do programa separado LegatorOCR, licença Apache-2.0; o texto OCR não é uma transcrição verificada); e um painel **Consumo** ao lado de cada resposta (tempo, primeiro token, tokens de entrada e saída, velocidade atual, média e máxima, contexto usado, processador, memória, swap e placa gráfica deste computador; os números com ≈ são estimativas). A secção **Bibliografia** da janela Documentos converte BibTeX, RIS e CSL JSON e copia uma lista de referências (APA, Harvard, IEEE); testada só com entradas geradas. A mesma janela tem agora **Ferramentas de investigação**: pesquisa com números de página, verificação de citações com páginas reais, recibos de proveniência e a sua verificação, declaração de uso de IA em 8 línguas e medição da pesquisa; a Bibliografia também guarda ficheiros, une duplicados, verifica DOI/ISBN/ISSN/ORCID e escreve citações no texto. A pesquisa por significado também funciona na janela se iniciares um servidor de embeddings (por exemplo `corbul serve --encoder`); está testada apenas com um servidor substituto, e os estilos de citação incluem agora Chicago e Vancouver. Tudo foi testado com ficheiros pequenos gerados, não com teses reais. Mais em `docs/`, cada ficheiro nas oito línguas (`NOME.md`, `NOME.ro.md`, `NOME.fr.md`, `NOME.it.md`, `NOME.es.md`, `NOME.pt.md`, `NOME.de.md`, `NOME.hu.md`). Novidade na alpha.7: uma secção **Citações** na janela Documentos dá a cada documento uma citação (`[@nome]`) que a verificação de citações reconhece, e copia a lista toda como BibTeX, RIS, CSL JSON, APA, Harvard ou IEEE; as janelas já não passam do ecrã (o conteúdo desloca-se e a barra de título com o botão de fechar fica sempre acessível) e Esc fecha a janela aberta, mesmo a partir de uma caixa de texto.

## Idiomas

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — escolhidos nas Definições, com `--lang en|ro|fr|it|es|pt|de|hu`, ou pelo idioma do sistema no primeiro arranque. As traduções estão em `crates/app/src/i18n.rs` (a chave é o texto em inglês); um teste verifica que cada texto da interface tem todas as traduções. Foram feitas com ajuda de uma IA e não foram revistas por falantes nativos.

## Desenvolvimento

```bash
cargo test --workspace   # inclui um teste de ponta a ponta com um `coli` falso (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Novo: pesquisa nas conversas (Ctrl/⌘+K), mudar o nome (clique direito), editar a última mensagem, ficheiros de texto arrastados para a mensagem e guardar como .md.
