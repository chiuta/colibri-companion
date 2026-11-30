# Modely, které corbul spouští a colibri ne

Companion spouští **corbul**, svůj vlastní engine, pro každý GGUF, který colibri nedokáže importovat. Od verze alpha.18 k němu u níže uvedených rodin jde **přímo**, bez předchozího neúspěšného importu.

## Co corbul spouští
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), z `.gguf`: smíšená posuvná a globální pozornost, velikosti hlav po vrstvách, klíče použité jako hodnoty ve globálních vrstvách, proporcionální RoPE, sdílené K/V v posledních vrstvách, embeddingy po vrstvách, husté MLP vedle směrovaných expertů, závěrečné měkké omezení logitů.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, z `.gguf`: LayerNorm, spojené nebo oddělené QKV, naučené / rotační / ALiBi pozice, paralelní reziduum. Testováno jen na malých syntetických modelech. OPT nemá konverzi do GGUF.
- **DeepSeek-V2/V3 a Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (husté i MoE)**, z `.gguf`, každý s vlastním modelem a GPU pro pozornost, husté vrstvy a experty. Napsáno podle publikovaných architektur; názvy tenzorů a klíčů vycházejí z mého čtení obvyklých konvertorů a **nejsou ověřeny na skutečných souborech**.
- **`corbul scan [FOLDER…]`** najde modely `.gguf` na disku nebo ve složce a pro každý soubor vypíše, co říká hlavička (architektura, velikost, kvantizace, kontext, experti, šablona chatu, volání nástrojů), zda ho corbul spouští, zda se vejde do paměti a grafické karty tohoto počítače, a **odhadnutou** rychlost dekódování v tokenech/s na CPU a na GPU. Údaje o souboru jsou přesné; rychlosti pocházejí z modelu šířky pásma paměti (šířka pásma CPU se změří na místě, karty z tabulky podle jména) a nejsou to měření. Stejné informace se objeví pod každým souborem v okně Modely.
- **DBRX, Phi-3.5-MoE**, z `.gguf` (vlastní model, směrovaní experti čtení pro každý token). Phi-3.5-MoE používá jen krátké faktory rope, takže kontexty nad 4096 se zatím neškálují. Jen syntetické testy.
- **gpt-oss (20B, 120B)**, z `.gguf` (včetně expertů MXFP4): attention sinks, posuvné okno, YaRN, omezená aktivace expertů. Testováno jen na malých syntetických modelech. **GraniteMoE, GLM-4.5/4.6 MoE**: také z `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama a Mistral, Qwen a další rodiny mixture-of-experts, které engine už měl.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentní a hybridní).

`corbul serve MODEL` odpovídá na `/health`, `/v1/models`, `/v1/chat/completions` a `/v1/completions` (i streamovaně) s vlastní šablonou chatu modelu, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` a `seed`. Konverzace, která navazuje na předchozí, její historii nečte znovu.

## Co u těchto modelů nedělá
Volání nástrojů, strukturovaný výstup, několik odpovědí na požadavek, embeddingy, kontextové balíčky (Companion pak použije běžný chat), obrazový vstup, několik modelů najednou. Gemma 4 se čte jen z `.gguf`, ne ze složek safetensors. GGUF bez vlastní slovní zásoby může použít `tokenizer.json` umístěný vedle něj.

## Co není ověřeno
Vše je testováno na **malých syntetických modelech** (jejich vlastní invarianty: cache se rovná přepočtu, posuvná okna, sdílené K/V, směrování, kvantizovaní experti, odpovědi HTTP). **Nic nebylo porovnáno se skutečným souborem Gemma 4.** Pokud odpovědi skutečného souboru vypadají špatně, spusťte `corbul serve FILE.gguf` sami a pošlete jeho výstup; první, co zkontrolovat, je vzor posuvných/globálních vrstev a tabulky RoPE.

## Stále nepodporováno
Zatím ne: pozornost, softmax a směrovače rodin s vlastním modelem na GPU (zůstávají na CPU; přesouvají se jen velké matice), rychlost na skutečném hardwaru a HQQ s kvantizovanými škálami/nulami. Každá další zde uvedená architektura běží jako vlastní model z GGUF nebo ze složky safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), s přesunem na GPU a záložním během na CPU; jen syntetické testy.
