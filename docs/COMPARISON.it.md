# Confronto con altre applicazioni di IA locale (2 dicembre 2026)

Come si collocano Colibri Companion e il suo motore corbul rispetto ai programmi più usati per eseguire modelli linguistici sul proprio computer. Verificato il 2 dicembre 2026 sulle pagine e note di rilascio di ciascun progetto; le versioni cambiano in fretta, ricontrolla prima di fidarti di una riga.

## Tabella

| Funzione | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Licenza open source | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Motore di inferenza proprio (non llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| App desktop per utenti comuni | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Accelerazione su scheda video nell'uso quotidiano | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| Server in stile OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Server in stile Anthropic | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Chat con i propri documenti | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Citazioni verificate parola per parola in scrittura | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Strumenti MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Più computer condividono un modello | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Immagini in ingresso | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Voce in testo | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Generazione di immagini | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Decodifica speculativa | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Stato di una domanda lunga salvato su disco | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Modalità riproducibile con ricevute | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| App in molte lingue | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Ultima versione vista | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ documentato · ~ in parte o solo tramite un altro programma · ✗ non trovato nella documentazione consultata (non prova che manchi) · ? non verificato in questo aggiornamento · — non applicabile (usa un altro motore).

## Come leggere la tabella

Colibri Companion è giovane (alfa). Ollama, LM Studio, llama.cpp e Jan hanno molti più utenti, girano su molti più modelli e hanno un supporto maturo per la scheda video, app mobili, strumenti MCP ed ecosistemi più grandi; il nostro percorso su scheda video è sperimentale e la sua velocità su modelli reali non è misurata (vedi BENCHMARKS.md). Ciò che questo progetto fa in modo diverso riguarda verifica e limiti: citazioni verificate parola per parola, esecuzioni riproducibili con ricevute, un pianificatore che dice prima del caricamento se il modello ci sta, modelli più grandi della memoria di un computer, strumenti per il rumeno e un'interfaccia in 27 lingue. Per il più ampio supporto di modelli oggi, usa uno strumento basato su llama.cpp.

## Fonti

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
