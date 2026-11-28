# Modele pe care corbul le rulează și colibri nu

Companion pornește **corbul**, motorul propriu, pentru orice GGUF pe care colibri nu-l poate importa. Din alpha.18 merge **direct** acolo pentru familiile de mai jos, fără un import eșuat înainte.

## Ce rulează corbul
- **Gemma 4** (E2B, E4B, 26B-A4B cu experți, 31B), dintr-un `.gguf`: atenție mixtă glisantă și globală, dimensiuni de cap pe strat, chei folosite ca valori pe straturile globale, RoPE proporțional, K/V partajat în ultimele straturi, embeddinguri pe strat, MLP-ul dens lângă experții rutați, limitarea logiturilor finale.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, dintr-un `.gguf`: LayerNorm, QKV fuzionat sau separat, poziții învățate / rotative / ALiBi, rezidual paralel. Testate doar pe modele sintetice mici. OPT nu are conversie GGUF.
- **DeepSeek-V2/V3 și Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (dens și MoE)**, dintr-un `.gguf`, fiecare cu modelul propriu și GPU pentru atenție, straturi dense și experți. Scrise după arhitecturile publicate; numele tensorilor și cheilor urmează modul în care înțeleg convertoarele uzuale și **nu sunt verificate pe fișiere reale**.
- **`corbul scan [FOLDER…]`** găsește modelele `.gguf` dintr-un disc sau folder și afișează, pentru fiecare, ce spune antetul (arhitectură, mărime, cuantizare, context, experți, șablon de chat, apeluri de unelte), dacă îl rulează corbul, dacă încape în memoria și placa video a acestui calculator și o viteză de decodare **estimată** în tokeni/s pe CPU și pe GPU. Datele despre fișier sunt exacte; vitezele vin dintr-un model bazat pe lățimea de bandă a memoriei (cea a procesorului se măsoară pe loc, cea a plăcii se ia dintr-un tabel după nume) și nu sunt măsurători. Aceleași informații apar sub fiecare fișier în fereastra Modele.
- **DBRX, Phi-3.5-MoE**, dintr-un `.gguf` (model propriu, experți citiți per token). Phi-3.5-MoE folosește doar factorii rope scurți, deci contextele peste 4096 nu sunt încă scalate. Doar teste sintetice.
- **gpt-oss (20B, 120B)**, dintr-un `.gguf` (inclusiv experți MXFP4): sink-uri de atenție, fereastră glisantă, YaRN, activare de expert limitată. Testat doar pe modele sintetice mici. **GraniteMoE, GLM-4.5/4.6 MoE**: tot din `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama și Mistral, Qwen și celelalte familii cu experți pe care motorul le avea deja.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurente și hibride).

`corbul serve MODEL` răspunde la `/health`, `/v1/models`, `/v1/chat/completions` și `/v1/completions` (și în flux), cu șablonul de chat al modelului, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` și `seed`. O conversație care o continuă pe precedenta nu își recitește istoricul.

## Ce nu face pentru aceste modele
Apeluri de unelte, ieșire structurată, mai multe răspunsuri per cerere, embeddinguri, pachete de context (Companion folosește atunci chatul obișnuit), imagini la intrare, mai multe modele deodată. Gemma 4 se citește doar din `.gguf`, nu din foldere safetensors. Un GGUF fără vocabular propriu poate folosi un `tokenizer.json` pus lângă el.

## Ce nu este verificat
Totul e testat pe **modele sintetice mici** (invariante proprii: cache egal cu recalculare, ferestre glisante, K/V partajat, rutare, experți cuantizați, răspunsurile HTTP). **Nimic nu a fost comparat cu un fișier Gemma 4 real.** Dacă răspunsurile unui fișier real par greșite, rulează singur `corbul serve FIȘIER.gguf` și trimite ieșirea; primul lucru de verificat sunt tiparul glisant/global și tabelele RoPE.

## Încă nesuportate
Încă nu: checkpointuri safetensors FP8 / MXFP4 (se convertesc mai întâi în GGUF), DBRX / Phi-MoE / Gemma 4 din safetensors, UMT5, greutățile MiniMax originale în FP8. Restul, din lista de aici, rulează ca model propriu din GGUF sau dintr-un folder safetensors BF16/F16/F32 (T5/mT5, BART/mBART/Marian/Pegasus, OPT, MiniMax-M2/M1/Text-01, Zamba și Zamba2, DeepSeek, Llama 4, gpt-oss, Hunyuan, Ernie, Grok), cu GPU și revenire pe CPU; doar teste sintetice.
