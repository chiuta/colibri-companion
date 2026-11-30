# Modely, ktoré corbul spúšťa a colibri nie

Companion spúšťa **corbul**, svoj vlastný engine, pre každý GGUF, ktorý colibri nevie importovať. Od alpha.18 ide pre nižšie uvedené rodiny **priamo** k nemu, bez predchádzajúceho neúspešného importu.

## Čo corbul spúšťa
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), z `.gguf`: zmiešaná posuvná a globálna pozornosť, veľkosti hláv po vrstvách, kľúče použité ako hodnoty na globálnych vrstvách, proporcionálne RoPE, zdieľané K/V v posledných vrstvách, embeddingy po vrstvách, hustý MLP popri smerovaných expertoch, záverečné soft-capping logitov.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, z `.gguf`: LayerNorm, zlúčené alebo oddelené QKV, naučené / rotačné / ALiBi pozície, paralelné rezíduum. Testované iba na malých syntetických modeloch. OPT nemá konverziu do GGUF.
- **DeepSeek-V2/V3 a Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (husté aj MoE)**, z `.gguf`, každý s vlastným modelom a GPU pre pozornosť, husté vrstvy a expertov. Napísané podľa zverejnených architektúr; názvy tenzorov a kľúčov vychádzajú z môjho čítania obvyklých konvertorov a **neboli overené voči skutočným súborom**.
- **`corbul scan [FOLDER…]`** nájde modely `.gguf` na disku alebo v priečinku a pre každý súbor vypíše, čo hovorí hlavička (architektúra, veľkosť, kvantizácia, kontext, experti, šablóna chatu, volania nástrojov), či ho corbul spúšťa, či sa zmestí do pamäte a grafickej karty tohto počítača, a **odhadovanú** rýchlosť dekódovania v tokenoch/s na CPU a na GPU. Fakty o súbore sú presné; rýchlosti pochádzajú z modelu priepustnosti pamäte (priepustnosť CPU sa meria na mieste, karty z tabuľky podľa názvu) a nie sú meraniami. Rovnaké informácie sa zobrazujú pod každým súborom v okne Models.
- **DBRX, Phi-3.5-MoE**, z `.gguf` (vlastný model, smerovaní experti sa čítajú pre každý token). Phi-3.5-MoE používa iba krátke faktory rope, takže kontexty nad 4096 sa zatiaľ neškálujú. Iba syntetické testy.
- **gpt-oss (20B, 120B)**, z `.gguf` (vrátane expertov MXFP4): attention sinks, posuvné okno, YaRN, orezaná aktivácia expertov. Testované iba na malých syntetických modeloch. **GraniteMoE, GLM-4.5/4.6 MoE**: tiež z `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama a Mistral, Qwen a ďalšie rodiny mixture-of-experts, ktoré engine už mal.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentné a hybridné).

`corbul serve MODEL` odpovedá na `/health`, `/v1/models`, `/v1/chat/completions` a `/v1/completions` (aj streamovane) so šablónou chatu samotného modelu, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` a `seed`. Konverzácia, ktorá pokračuje v predchádzajúcej, svoju históriu nečíta znova.

## Čo pre tieto modely nerobí
Volania nástrojov, štruktúrovaný výstup, viac odpovedí na jednu požiadavku, embeddingy, balíky kontextu (Companion potom použije obyčajný chat), vstup obrázkov, viac modelov naraz. Gemma 4 sa číta iba z `.gguf`, nie z priečinkov safetensors. GGUF bez vlastného slovníka môže použiť `tokenizer.json` umiestnený vedľa neho.

## Čo nie je overené
Všetko je testované na **malých syntetických modeloch** (ich vlastné invarianty: cache sa rovná prepočtu, posuvné okná, zdieľané K/V, smerovanie, kvantizovaní experti, odpovede HTTP). **Nič sa neporovnávalo so skutočným súborom Gemma 4.** Ak sa odpovede skutočného súboru zdajú nesprávne, spustite `corbul serve FILE.gguf` sami a pošlite jeho výstup; prvé, čo treba skontrolovať, je vzor posuvných/globálnych vrstiev a tabuľky RoPE.

## Stále nepodporované
Zatiaľ nie: pozornosť, softmax a smerovače rodín s vlastným modelom na GPU (zostávajú na CPU; odľahčujú sa iba veľké matice), rýchlosť na skutočnom hardvéri a HQQ s kvantizovanými mierkami/nulovými bodmi. Každá ďalšia tu uvedená architektúra beží ako vlastný model z GGUF alebo z priečinka safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), s odľahčením na GPU a návratom na CPU; iba syntetické testy.
