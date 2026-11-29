# Modeli koje corbul pokreće, a colibri ne

Companion pokreće **corbul**, vlastiti pogonski sustav, za svaki GGUF koji colibri ne može uvesti. Od alpha.18 za obitelji navedene u nastavku ide tamo **izravno**, bez prethodnog neuspjelog uvoza.

## Što corbul pokreće
- **Gemma 4** (E2B, E4B, 26B-A4B mješavina stručnjaka, 31B), iz `.gguf`: mješovita klizna i globalna pažnja, veličine glava po sloju, ključevi korišteni kao vrijednosti na globalnim slojevima, proporcionalni RoPE, zajednički K/V u posljednjim slojevima, ugradnje po sloju, gusti MLP uz usmjeravane stručnjake, završno ograničavanje logita (soft-capping).
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, iz `.gguf`: LayerNorm, spojeni ili odvojeni QKV, naučeni / rotacijski / ALiBi položaji, paralelni rezidual. Testirano samo na malim sintetičkim modelima. OPT nema GGUF pretvorbu.
- **DeepSeek-V2/V3 i Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (gusti i MoE)**, iz `.gguf`, svaki s vlastitim modelom i GPU-om za pažnju, guste slojeve i stručnjake. Napisano prema objavljenim arhitekturama; nazivi tenzora i ključeva slijede moje čitanje uobičajenih pretvarača i **nisu provjereni prema stvarnim datotekama**.
- **`corbul scan [FOLDER…]`** pronalazi `.gguf` modele na disku ili u mapi i ispisuje, po datoteci, što kaže zaglavlje (arhitektura, veličina, kvantizacija, kontekst, stručnjaci, predložak razgovora, pozivi alata), pokreće li ga corbul, stane li u memoriju i grafičku karticu ovog računala te **procijenjenu** brzinu dekodiranja u tokenima/s na CPU-u i na GPU-u. Činjenice o datoteci su točne; brzine dolaze iz modela memorijske propusnosti (propusnost CPU-a mjeri se na licu mjesta, ona kartice uzima se iz tablice prema imenu) i nisu mjerenja. Iste se informacije pojavljuju ispod svake datoteke u prozoru Modeli.
- **DBRX, Phi-3.5-MoE**, iz `.gguf` (vlastiti model, usmjeravani stručnjaci čitaju se po tokenu). Phi-3.5-MoE koristi samo kratke rope faktore, pa se konteksti iznad 4096 još ne skaliraju. Samo sintetički testovi.
- **gpt-oss (20B, 120B)**, iz `.gguf` (uključujući MXFP4 stručnjake): attention sinks, klizni prozor, YaRN, ograničena aktivacija stručnjaka. Testirano samo na malim sintetičkim modelima. **GraniteMoE, GLM-4.5/4.6 MoE**: također iz `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama i Mistral, Qwen i ostale obitelji mješavine stručnjaka koje je pogonski sustav već imao.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (rekurentni i hibridni).

`corbul serve MODEL` odgovara na `/health`, `/v1/models`, `/v1/chat/completions` i `/v1/completions` (također uživo, streaming) s vlastitim predloškom razgovora modela, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` i `seed`. Razgovor koji nastavlja prethodni ne čita ponovno njegovu povijest.

## Što ne radi za ove modele
Pozivi alata, strukturirani izlaz, više odgovora po zahtjevu, ugradnje (embeddings), paketi konteksta (Companion tada koristi običan razgovor), unos slika, više modela istodobno. Gemma 4 čita se samo iz `.gguf`, ne iz mapa safetensors. GGUF bez vlastitog rječnika može koristiti `tokenizer.json` smješten uz njega.

## Što nije provjereno
Sve je testirano na **malim sintetičkim modelima** (njihove vlastite invarijante: predmemoriranje jednako je ponovnom računanju, klizni prozori, zajednički K/V, usmjeravanje, kvantizirani stručnjaci, HTTP odgovori). **Ništa nije uspoređeno sa stvarnom datotekom Gemma 4.** Ako odgovori stvarne datoteke izgledaju pogrešno, sami pokrenite `corbul serve FILE.gguf` i pošaljite njegov ispis; prvo što valja provjeriti je obrazac klizno/globalno i tablice RoPE.

## Još nije podržano
Još ne: pažnja, softmax i usmjerivači obitelji vlastitih modela na GPU-u (ostaju na CPU-u; samo se velike matrice prebacuju), brzina na stvarnom hardveru i HQQ s kvantiziranim skalama/nulama. Svaka druga ovdje navedena arhitektura radi kao vlastiti model iz GGUF-a ili iz mape safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), uz prebacivanje na GPU i povratak na CPU; samo sintetički testovi.
