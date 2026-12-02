# GGUF fayllarını corbul ile çalıştırmaq

Colibri yalñız öz amelge keçirgen model ailelerini (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo ve bir qaçı daa) ithal ete. Başqa aileniñ GGUF’ı, mesele Gemma, ithal olmay. Colibri Companion o vaqıt öz motorı **corbul**’nı sına, o `.gguf`’nı doğrudan oquy.

- *My models → Load GGUF models from folder* içinde er faylda *Run with corbul* düymesi bar (`corbul` programma yanında yaki PATH’te olğanda körüne; release arhivlerinde bar).
- İthal muvafaqiyetsiz olğanda, haber faylnıñ adını, bildirilgen arhitekturasını ve soñki log satırlarını ata, ve corbul avtomatik sınala.
- corbul Settings’te sazlanğan adreste (`server_url`, kendi ayarı `http://127.0.0.1:8000`) cevap bere, şuña CartaColibri ve oña baqqan başqa programmalar onı kören; o port meşğul olsa, başqasını qullana ve programma bunı ayta. Evelki çalışqan model portnı bosatmaq içün yarım saniye bekley. Kontekst paketleri rafı programmanıñ malümat papkasında (CONTEXT-PACKS’qa baqıñız). Modelni toqtatqanıñızda, başqasını başlatqanıñızda yaki programmanı qapatqanıñızda toqtay. Logu *Show the log* köstere.
- *Engine for .gguf files* (Models penceresi ve Settings): corbul (öz, doğrudan) yaki colibri (yerli, evel çevire). Qurulğanda kendi ayarı corbul; *Convert and use* daima colibri’ni qullana, ve corbul’nıñ amelge keçirmegen aileniñ `.gguf`’ı corbul saylanğanda da colibri’ge bara. *Run with corbul* safetensors model papkasını da başlata.
- *Recommended for the corbul engine* er model içün endirüv düymesi bar (Python 3.10 yaki yañısı kerek): modelniñ Hugging Face repozitoriyasında listelengen fayllarnı `<models folder>/<owner>__<name>` içine ala, boş yerni teşkere, cereyannı köstere, bekitilebile, yarım yazılğan faylğa devam ete ve ölçülerni repozitoriya listesine köre teşkere. Kirmek kerek olğan qapalı repozitoriyalar haber berile, aylanıp keçilmey. Yalñız yerli sınaq serveri ile sınaldı, Hugging Face’niñ özü ile degil.
- *Choose folder…* (arhiv papkası alanı yanında, ve Settings > Models yanında *Choose…*) sistemanıñ öz papka penceresini aça (Windows’ta PowerShell, macOS’ta `osascript`, Linux’ta `zenity` yaki `kdialog`); yoq olsa size haber berile, ve yolnı yapıştırmaq yine de çalışa. *Load models from a folder* qoşqan papkalarıñıznı ve olarnıñ altındakilerni tara ve er `.gguf`’nı ve model papkasını listeley. Real masaüstünde sınalmadı.
- Sıñırlar: corbul pek büyük modellerde colibri’den yavaş, uzman aqıtuvı yoq, ve yalñız öz motorınıñ amelge keçirgen ailelerini destekley; fayl yüklenmese, haber sebebini ayta.

## Resimler, ses, i-quant'lar, RoBERTa (alpha.24)
`corbul serve` bilen elden başlatıla: `--mmproj PROYEKTOR.gguf` mesajlarda resimlerge izin bere (`image_url`, yalnız `data:` URI); `--whisper PAPKA` `POST /v1/audio/transcriptions` hızmet etá (yalnız WAV); i-quant dosyaları (IQ1–IQ3) işlemcide çalışa; RoBERTa/XLM-RoBERTa papkaları `--encoder` ile çalışa. Yalnız küçük sintetik modellerde ve referans vektörlerde teşkerildi, hiç bir kereden de originel dosyada degil.

## Uzun bir suálni tez oqumaq (alpha.27)

Gemma 4 suálni 256 tokenge qadar parçalar ile oquy: er bir añırlıq matritsası parça başına bir kere oqula, token başına degil. Cevapnı yazmaq evelkisi kibi bir-bir token ile olıp qala. alpha.27'de yañılıq: uzun sualde ilova ilk parçalarda video kartasını da, protsessorını da sınap, tezini saqlay ve kartanıñ cevabı protsessornikinden ayrılsa kartanı ögüşley; `CORBUL_PREFILL_DEVICE=gpu` yaki `=cpu` bir tarafnı mejbur ete. Bunıñ cerçek kompyuterde ne qadar tez olğanı daa ölçülmedi.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` bu kompyuterde modelniñ ne qadar tez oqup-yazğanını ölçe. Neticesini sür'at aqqında bildirim ile beraber yollañız.

Uzun bir suáldan soñ (768 token yaki daa çoq) corbul modelniñ alını ilovanıñ malümatındaki `state` papkasında (yaki `--state-dir` / `CORBUL_STATE_DIR` içinde; ğad 2 GB, `--state-max`) saqlay. Şu metin aqqındaki yañı suál metinni tekrar oqumaz, oradan başlay; yañıdan açqannen soñ da. Bunı yalıñız Gemma 4 yapa bile. Fayllarnı yalıñız saipleri oqup ola ve olar metniñizden keleler: olarnı çetleştirmek içün papkanı silip taşlañız. Kontrol noqtası yalıñız oña qadar oqumaq eñ az 5 saniye alğan olsa saqlana (`--state-min-secs`), tez metinler diskni toldurmasın dep.
