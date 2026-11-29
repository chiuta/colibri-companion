# Modely, ktoré corbul spúšťa a colibri nie

Companion spúšťa **corbul**, svoj vlastný motor, pre každý GGUF, ktorý colibri nevie importovať. Od alpha.18 sa k nemu pri nižšie uvedených rodinách dostane **priamo**, bez predchádzajúceho neúspešného importu.

## Čo corbul spúšťa
- **Gemma 4** (E2B, E4B, 26B-A4B zmes expertov, 31B), z `.gguf`: zmiešaná posuvná a globálna pozornosť, veľkosti hláv podľa vrstiev, kľúče použité ako hodnoty na globálnych vrstvách, proporcionálne RoPE, zdieľané K/V v posledných vrstvách, embeddingy podľa vrstiev, hustý MLP vedľa smerovaných expertov, záverečné ohraničenie logitov (soft-capping).
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, z `.gguf`: LayerNorm, spojené alebo oddelené QKV, naučené / rotačné / ALiBi pozície, paralelné reziduum. Otestované len na malých syntetických modeloch. OPT nemá konverziu do GGUF.
- **DeepSeek-V2/V3 a Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (husté aj MoE)**, z `.gguf`, každý s vlastným modelom a GPU pre pozornosť, husté vrstvy a expertov. Napísané podľa zverejnených architektúr; názvy tenzorov a kľúčov vychádzajú z môjho čítania bežných konvertorov a **nie sú overené na skutočných súboroch**.
- **`corbul scan [FOLDER…]`** nájde modely `.gguf` na disku alebo v priečinku a pre každý súbor vypíše, čo hovorí hlavička (architektúra, veľkosť, kvantizácia, kontext, experti, šablóna chatu, volania nástrojov), či ho corbul spustí, či sa zmestí do pamäte a grafickej karty tohto počítača, a **odhadovanú** rýchlosť dekódovania v tokenoch/s na CPU a na GPU. Údaje o súbore sú presné; rýchlosti vychádzajú z modelu priepustnosti pamäte (priepustnosť CPU sa meria na mieste, priepustnosť karty sa berie z tabuľky podľa názvu) a nie sú meraniami. Tie isté informácie sa zobrazujú pod každým súborom v okne Modely.
- **DBRX, Phi-3.5-MoE**, z `.gguf` (vlastný model, smerovaní experti čítaní pre každý token). Phi-3.5-MoE používa iba krátke faktory rope, takže kontexty nad 4096 zatiaľ nie sú škálované. Iba syntetické testy.
- **gpt-oss (20B, 120B)**, z `.gguf` (vrátane expertov MXFP4): attention sinks, posuvné okno, YaRN, ohraničená aktivácia expertov. Otestované len na malých syntetických modeloch. **GraniteMoE, GLM-4.5/4.6 MoE**: tiež z `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama a Mistral, Qwen a ďalšie rodiny typu zmes expertov, ktoré motor už mal.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentné a hybridné).

`corbul serve MODEL` odpovedá na `/health`, `/v1/models`, `/v1/chat/completions` a `/v1/completions` (aj po častiach) so šablónou chatu samotného modelu, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` a `seed`. Rozhovor, ktorý nadväzuje na predchádzajúci, svoju históriu nečíta znova.

## Čo pre tieto modely nerobí
Volania nástrojov, štruktúrovaný výstup, viac odpovedí na jednu požiadavku, embeddingy, kontextové balíky (Companion potom použije bežný chat), vstup obrázkov, viac modelov naraz. Gemma 4 sa číta iba z `.gguf`, nie z priečinkov safetensors. GGUF bez vlastnej slovnej zásoby môže použiť `tokenizer.json` umiestnený vedľa neho.

## Čo nie je overené
Všetko je otestované na **malých syntetických modeloch** (ich vlastné invarianty: cache sa rovná prepočítaniu, posuvné okná, zdieľané K/V, smerovanie, kvantizovaní experti, odpovede HTTP). **Nič nebolo porovnané so skutočným súborom Gemma 4.** Ak odpovede zo skutočného súboru vyzerajú nesprávne, spustite si `corbul serve FILE.gguf` sami a pošlite jeho výstup; prvé, čo treba skontrolovať, je vzor posuvných/globálnych vrstiev a tabuľky RoPE.

## Stále nepodporované
Zatiaľ nie: pozornosť, softmax a smerovače rodín s vlastným modelom na GPU (zostávajú na CPU; odľahčujú sa len veľké matice), rýchlosť na skutočnom hardvéri a HQQ s kvantizovanými mierkami/nulovými bodmi. Každá iná tu uvedená architektúra beží ako vlastný model z GGUF alebo z priečinka safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), s odľahčením na GPU a návratom na CPU; iba syntetické testy.
