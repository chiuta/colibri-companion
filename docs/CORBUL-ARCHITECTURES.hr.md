# Modeli koje corbul pokreće, a colibri ne

Companion pokreće **corbul**, vlastiti pogon, za svaki GGUF koji colibri ne može uvesti. Od alpha.18 za obitelji navedene niže ide **izravno** tamo, bez prethodnog neuspjelog uvoza.

## Što corbul pokreće
- **Gemma 4** (E2B, E4B, 26B-A4B mixture-of-experts, 31B), iz `.gguf`: miješana klizna i globalna pažnja, veličine glava po sloju, ključevi korišteni kao vrijednosti na globalnim slojevima, proporcionalni RoPE, zajednički K/V u zadnjim slojevima, ugradnje po sloju, gusti MLP uz usmjerene stručnjake, konačno meko ograničavanje logita.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, iz `.gguf`: LayerNorm, spojeni ili odvojeni QKV, naučeni / rotacijski / ALiBi položaji, paralelni rezidual. Testirano samo na malim sintetičkim modelima. OPT nema GGUF pretvorbe.
- **DeepSeek-V2/V3 i Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (gusti i MoE)**, iz `.gguf`, svaki s vlastitim modelom i GPU-om za pažnju, guste slojeve i stručnjake. Napisano prema objavljenim arhitekturama; nazivi tenzora i ključeva prate moje čitanje uobičajenih pretvarača i **nisu provjereni na pravim datotekama**.
- **`corbul scan [FOLDER…]`** pronalazi `.gguf` modele na disku ili u mapi i ispisuje, po datoteci, što kaže zaglavlje (arhitektura, veličina, kvantizacija, kontekst, stručnjaci, predložak razgovora, pozivi alata), pokreće li ga corbul, uklapa li se u memoriju i grafičku karticu ovog računala te **procijenjenu** brzinu dekodiranja u tokenima/s na CPU-u i na GPU-u. Činjenice o datoteci su točne; brzine dolaze iz modela propusnosti memorije (propusnost CPU-a mjeri se na licu mjesta, ona kartice iz tablice po nazivu) i nisu mjerenja. Iste se informacije pojavljuju pod svakom datotekom u prozoru Models.
- **DBRX, Phi-3.5-MoE**, iz `.gguf` (vlastiti model, usmjereni stručnjaci čitaju se po tokenu). Phi-3.5-MoE koristi samo kratke rope faktore, pa se konteksti iznad 4096 još ne skaliraju. Samo sintetički testovi.
- **gpt-oss (20B, 120B)**, iz `.gguf` (uključujući MXFP4 stručnjake): attention sinks, klizni prozor, YaRN, ograničena aktivacija stručnjaka. Testirano samo na malim sintetičkim modelima. **GraniteMoE, GLM-4.5/4.6 MoE**: također iz `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama i Mistral, Qwen i druge mixture-of-experts obitelji koje je pogon već imao.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentni i hibridni).

`corbul serve MODEL` odgovara na `/health`, `/v1/models`, `/v1/chat/completions` i `/v1/completions` (također strujanjem) s modelovim vlastitim predloškom razgovora, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` i `seed`. Razgovor koji nastavlja prethodni ne čita ponovno svoju povijest.

## Što ne radi za ove modele
Pozive alata, strukturirani izlaz, više odgovora po zahtjevu, ugradnje, pakete konteksta (Companion tada koristi običan razgovor), unos slika, više modela istodobno. Gemma 4 čita se samo iz `.gguf`, ne iz mapa safetensors. GGUF bez vlastitog vokabulara može koristiti `tokenizer.json` postavljen uz njega.

## Što nije provjereno
Sve je testirano na **malim sintetičkim modelima** (njihove vlastite invarijante: predmemoriranje jednako ponovnom izračunu, klizni prozori, zajednički K/V, usmjeravanje, kvantizirani stručnjaci, HTTP odgovori). **Ništa nije uspoređeno s pravom datotekom Gemme 4.** Ako odgovori prave datoteke izgledaju pogrešno, sami pokrenite `corbul serve FILE.gguf` i pošaljite njegov izlaz; prvo što treba provjeriti je obrazac klizno/globalno i RoPE tablice.

## Još nije podržano
Još ne: pažnja, softmax i usmjernici obitelji vlastitih modela na GPU-u (ostaju na CPU-u; samo se velike matrice prebacuju), brzina na pravom hardveru i HQQ s kvantiziranim skalama/nultim točkama. Svaka druga ovdje navedena arhitektura radi kao vlastiti model iz GGUF-a ili iz mape safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), s prebacivanjem na GPU i povratkom na CPU; samo sintetički testovi.
