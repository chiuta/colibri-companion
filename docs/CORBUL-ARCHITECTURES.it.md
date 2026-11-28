# Modelli che corbul esegue e colibri no

Companion avvia **corbul**, il motore proprio, per ogni GGUF che colibri non può importare. Da alpha.18 per le famiglie qui sotto va **direttamente** lì, senza un'importazione fallita prima.

## Cosa esegue corbul
- **Gemma 4** (E2B, E4B, 26B-A4B con esperti, 31B), da un `.gguf`: attenzione mista scorrevole e globale, dimensioni della testa per strato, chiavi usate come valori sugli strati globali, RoPE proporzionale, K/V condiviso negli ultimi strati, embedding per strato, l'MLP denso accanto agli esperti instradati, limite dei logit finali.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, da un `.gguf`: LayerNorm, QKV fuso o separato, posizioni apprese / rotative / ALiBi, residuo parallelo. Provati solo su piccoli modelli sintetici. OPT non ha conversione GGUF.
- **DeepSeek-V2/V3 e Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (denso e MoE)**, da un `.gguf`, ciascuno con il proprio modello e la GPU per attenzione, strati densi ed esperti. Scritti dalle architetture pubblicate; i nomi di tensori e chiavi seguono la mia lettura dei convertitori usuali e **non sono verificati su file reali**.
- **`corbul scan [CARTELLA…]`** trova i modelli `.gguf` di un disco o cartella e stampa, per ogni file, cosa dice l'intestazione (architettura, dimensione, quantizzazione, contesto, esperti, modello di chat, chiamate a strumenti), se corbul lo esegue, se sta nella memoria e nella scheda video di questo computer e una velocità di decodifica **stimata** in token/s su CPU e GPU. I dati del file sono esatti; le velocità vengono da un modello di banda di memoria (quella della CPU è misurata sul momento, quella della scheda da una tabella per nome) e non sono misure. Le stesse informazioni compaiono sotto ogni file nella finestra Modelli.
- **DBRX, Phi-3.5-MoE**, da un `.gguf` (modello proprio, esperti letti per token). Phi-3.5-MoE usa solo i fattori rope corti, quindi i contesti oltre 4096 non sono ancora scalati. Solo test sintetici.
- **gpt-oss (20B, 120B)**, da un `.gguf` (esperti MXFP4 inclusi): attention sink, finestra scorrevole, YaRN, attivazione dell'esperto limitata. Provato solo su piccoli modelli sintetici. **GraniteMoE, GLM-4.5/4.6 MoE**: anch'essi da `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama e Mistral, Qwen e le altre famiglie con esperti che il motore aveva già.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (ricorrenti e ibridi).

`corbul serve MODELLO` risponde a `/health`, `/v1/models`, `/v1/chat/completions` e `/v1/completions` (anche in flusso) con il modello di chat del modello, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` e `seed`. Una conversazione che continua la precedente non rilegge la sua cronologia.

## Cosa non fa per questi modelli
Chiamate a strumenti, output strutturato, più risposte per richiesta, embedding, pacchetti di contesto (Companion usa allora la chat normale), immagini in ingresso, più modelli insieme. Gemma 4 si legge solo da `.gguf`, non da cartelle safetensors. Un GGUF senza vocabolario proprio può usare un `tokenizer.json` messo accanto.

## Cosa non è verificato
Tutto è provato su **piccoli modelli sintetici** (invarianti proprie: cache uguale al ricalcolo, finestre scorrevoli, K/V condiviso, instradamento, esperti quantizzati, le risposte HTTP). **Nulla è stato confrontato con un vero file Gemma 4.** Se le risposte di un file reale sembrano sbagliate, esegui tu stesso `corbul serve FILE.gguf` e invia l'output; si controllano prima lo schema scorrevole/globale e le tabelle RoPE.

## Ancora non supportati
Non ancora: attenzione, softmax e router delle famiglie con modello proprio sulla GPU (restano sulla CPU; si spostano solo le matrici grandi), velocità su hardware reale e HQQ con scale/zero quantizzati o `view_as_float`. Tutte le altre architetture elencate girano come modello proprio da GGUF o da una cartella safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), con GPU e ripiego su CPU; solo test sintetici.
