# Rularea fișierelor GGUF cu corbul

Colibri importă doar familiile de modele pe care le implementează (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo și câteva altele). Un GGUF din altă familie, de exemplu Gemma, nu se importă. Colibri Companion încearcă atunci motorul propriu, **corbul**, care citește direct fișierul `.gguf`.

- În *Modelele mele → Încarcă modele GGUF dintr-un dosar* fiecare fișier are butonul *Rulează cu corbul* (apare când `corbul` e lângă aplicație sau în PATH; arhivele de lansare îl conțin).
- Când un import eșuează, mesajul numește fișierul, arhitectura declarată și ultimele linii din jurnal, iar corbul e încercat automat.
- corbul răspunde la adresa din Setări (`server_url`, implicit `http://127.0.0.1:8000`), deci CartaColibri și alte programe care se uită acolo îl pot vedea; dacă portul e ocupat, folosește altul și aplicația spune asta. Așteaptă o jumătate de secundă ca portul să fie eliberat de modelul rulat înainte. Raftul de pachete de context e în dosarul de date al aplicației (vezi CONTEXT-PACKS). Se oprește când oprești modelul, pornești altul sau închizi aplicația. Jurnalul apare la *Arată jurnalul*.
- *Motor pentru fișiere .gguf* (fereastra Modele și Setări): corbul (propriu, direct) sau colibri (nativ, convertește mai întâi). corbul e implicit când e instalat; *Convertește și folosește* folosește mereu colibri, iar un `.gguf` dintr-o familie pe care corbul nu o implementează merge la colibri chiar dacă e ales corbul. *Rulează cu corbul* pornește și un dosar de model safetensors.
- *Recomandate pentru motorul corbul* are un buton de descărcare pentru fiecare model (necesită Python 3.10 sau mai nou): aduce fișierele listate în depozitul Hugging Face al modelului în `<dosar modele>/<proprietar>__<nume>`, verifică spațiul liber, arată progresul, poate fi anulată, reia un fișier scris pe jumătate și verifică dimensiunile după lista depozitului. Depozitele cu acces restricționat, care cer autentificare, sunt semnalate, nu ocolite. Testată doar cu un server local de probă, nu cu Hugging Face însuși.
- *Alege folderul…* (lângă câmpul dosarului de arhivă, și *Alege…* lângă Setări > Modele) deschide dialogul de foldere al sistemului (PowerShell pe Windows, `osascript` pe macOS, `zenity` sau `kdialog` pe Linux); dacă nu există niciunul, ești anunțat, iar lipirea căii merge în continuare. *Încarcă modele dintr-un dosar* scanează dosarele adăugate și pe cele de sub ele și listează fiecare `.gguf` și dosar de model. Neîncercat pe un desktop real.
- Limite: corbul e mai lent decât colibri pe modelele foarte mari, nu transmite experți de pe disc și suportă familiile implementate de motorul propriu; dacă nu poate încărca fișierul, mesajul spune de ce.

## Imagini, sunet, i-quants, RoBERTa (alpha.24)
Pornite manual cu `corbul serve`: `--mmproj PROIECTOR.gguf` permite imagini în mesajele de chat (`image_url`, doar URI-uri `data:`); `--whisper FOLDER` oferă `POST /v1/audio/transcriptions` (doar WAV); fișierele i-quant (IQ1–IQ3) rulează pe procesor; folderele RoBERTa/XLM-RoBERTa merg cu `--encoder`. Verificate doar pe modele sintetice mici și pe vectori de referință, niciodată pe un fișier real.

## Citirea rapidă a unei întrebări lungi (alpha.27)

Gemma 4 citește întrebarea în bucăți de până la 256 de tokeni: fiecare matrice de ponderi e citită o dată pe bucată, nu o dată pe token. Scrierea răspunsului rămâne un token pe rând. Nou în alpha.27: la o întrebare lungă aplicația încearcă atât placa video, cât și procesorul pe primele bucăți, o păstrează pe cea mai rapidă și oprește placa dacă răspunsul ei diferă de al procesorului; `CORBUL_PREFILL_DEVICE=gpu` sau `=cpu` forțează una dintre ele. Cu cât este mai rapid pe un calculator real nu s-a măsurat încă.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` măsoară cât de repede citește și scrie un model pe acest calculator. Trimite rezultatul odată cu un raport despre viteză.

După o întrebare lungă (768 de tokeni sau mai mult), corbul păstrează starea modelului în folderul `state` din datele aplicației (sau în `--state-dir` / `CORBUL_STATE_DIR`; limită 2 GB, `--state-max`). O întrebare nouă despre același text pornește de aici, fără să recitească textul, chiar și după o repornire. Doar Gemma 4 poate face asta. Fișierele pot fi citite doar de proprietar și provin din textul tău: șterge folderul ca să le elimini. Un checkpoint se păstrează doar dacă citirea până la el a durat cel puțin 5 secunde (`--state-min-secs`), ca textele rapide să nu umple discul.
