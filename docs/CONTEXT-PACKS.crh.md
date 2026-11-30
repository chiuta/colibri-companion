# Context paketleri

Bir metin başqa promptta tekrar çıqqanda, onda yapılğan işni tekrar qullan (yalıñız corbul motorı; clean-room, özgün kod).

Prefiks cache'i yalıñız ortaq metin evel kelgende tabıla. *Paket* bir metinniñ yalıñız özü esaplanğan ve rafta saqlanğan (imzalanğan, LRU çeklengen anlıq depo) KV cache'idir.

`compose` paketlerni bir-birniñ ardından qoya: satırlar köçürile ve açarları mevqe farqı qadar aylandırıla (doğru), soñra er soñraki paketniñ başı satırlarnıñ ölçülgen deñişikligi tolerantlıqtan aşağı tüşkence büyüyüvçi pencerelerde tekrar esaplana. Sual daima yañıdan esaplana.

`tolerance = 0` er şeyni tekrar esaplay ve tam prefill'ge teñ. Sürüşken pencereli qatlamlı modeller, çıqarılğan cache'ler yaki tezletici cache'leri reddetile ve adiy prefill'ge qaytıla.

Tüzetilgence doğru degil: köçürilgen satırlı vaziyet `is_exact() == false` bildire ve aslâ diskke yazılmay.

Çeklemeler: JustVugg'nıñ colibri motorı cache'ni çıqara bilmey, şuña köre bu yalıñız corbul ile çalışa. Kiçik sintetik modellerde sınalğan; aqiqiy modellerde keyfiyet daa ölçülmegen.

## Komanda satırı

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` er dosyeni bir kere rafqa qoya, soñra saqlanğan paketlerni er hangi sıra ile qullanıp cevap bere. `--check` tam prefill'ni de çalıştıra ve skor farqını ve er birinıñ vaqıtını bastıra.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}` ile `POST /v1/packs/complete`'ni qoşa. Cevapta `text`, `usage` ve bir `packs` obyekti bar (qaysı metinler evelden raflanğan edi, köçürilgen, tekrar esaplanğan, yañı ve saqlanğan satırlar, ve er birleşuvde ölçülgen deñişiklik). Adiy metin, açgöz tamamlama; chat şablonı yoq.

## Colibri Companion içinde

Hüjjetler açıq olğanda *Reuse earlier work*'nı işaretle. Er tapılğan parça öz çeşmesi ile (sırası ile degil) etiketlengen pakete ayanlaşa, şuña köre aynı parça sıra qaysı olsa da tekrar qullanıla. O corbul'nıñ `--packs` ile başlatılmasını talap ete; başqa er motor ile ayar es etilmey ve adiy chat çalışa. Cevap söz-söz degil, bütün olaraq kele.
