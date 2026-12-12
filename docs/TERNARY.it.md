# Pesi ternari (TQ2_0)

Il motore legge, moltiplica, scrive e produce tensori ternari: ogni peso vale −1, 0 o +1 per un fattore di scala per blocco di 256 pesi (2 bit per peso, 66 byte per blocco). Tipo GGUF 35, nome `TQ2_0`.

## Che cosa esiste

- La decodifica, il prodotto matriciale quantizzato e la scrittura GGUF.
- Un quantizzatore che trova la scala migliore di ogni blocco con una ricerca esatta (pesata con la matrice di importanza, se fornita).
- La ricetta `TQ2_0` di `corbul quantize`; gli embedding e lo strato di uscita restano a 6 bit.
- Test: andata e ritorno, byte e valori ostili, e un piccolo modello intero convertito, salvato, ricaricato ed eseguito.

## Misurato

Un thread, matrice 1024 × 4096, dati sintetici, AVX-512 VNNI, macchina virtuale a 2 core, 12 dicembre 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. È il solo prodotto matriciale, non i token al secondo di un modello; altri processori daranno cifre diverse.

## Limiti

- La ricetta è pensata per modelli addestrati con pesi ternari. Un modello comune ridotto a tre valori perde gran parte della qualità (errore relativo dei logit 0,63 sul modello di prova, contro 0,15 per Q4_0).
- La disposizione dei bit è stata scritta dalla descrizione pubblica del formato e verificata solo con il nostro codificatore; non è stato letto alcun file prodotto da un altro strumento.
- Il file di modello di openset-llm (`PTQ1_0`) non è supportato: la sua struttura non è documentata nelle pagine lette.

## Clean room

Scritto senza leggere il codice sorgente di openset-llm, llama.cpp o Locally Uncensored; sono state lette solo le loro pagine pubbliche.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
