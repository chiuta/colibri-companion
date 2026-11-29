# Kontekst paketleri

Bir metin başqa bir promptnıñ içinde yañıdan peyda olğanda, onda yapılğan işni qayta qullanıñız (yalñız corbul motorı; temiz-oda, original kod).

Prefiks keşi yalñız ortaq metin evel kelgende tüşe. *Pack* — bir metinniñ yalñız özü ile esaplanğan ve rafta saqlanğan KV keşi (imzalanğan, LRU ile sıñırlanğan snapshot saqlağıçı).

`compose` paketlerni birine-birine qoya: satırlar köçürile ve açarları mevqe farqına köre aynaladırıla (tam), soñra er soñraki paketniñ başı, satırlarnıñ ölçülgen deñişikligi toleranstan aşağıya tüşkenge qadar, büyüyen penceredelerde yañıdan esaplana. Sual daima yañıdan esaplana.

`tolerance = 0` er şeyni yañıdan esaplay ve tam prefill’ge eş. Sürüşken pencereli qatlı modeller, çıqarılğan keşler yaki accelerator keşleri red etile ve adiy prefill’ge qayta.

Tüzetilgenge qadar tam degil: köçürilgen satırlı vaziyet `is_exact() == false` haber bere ve asla diske yazılmay.

Sıñırlar: JustVugg’nıñ colibri motorı keşlerni ihraç etalmay, şuña köre bu yalñız corbul ile çalışa. Kiçik sintetik modellerde sınaldı; real modellerde sıfat alâ ölçülmedi.

## Komanda satırı

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` er faylnı bir kere rafqa qoya, soñra saqlanğan paketlerni qullanıp, er sırada cevap bere. `--check` tam prefill’ni de çalıştıra ve skor farqını ve er birinıñ vaqıtını bastıra.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` `POST /v1/packs/complete` qoşa; kirişi `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Cevapta `text`, `usage` ve `packs` obyekti bar (qaysı metinler evelden rafta edi, qaç satır köçürildi, yañıdan esaplandı, yañı ve saqlandı, ve er qoşulmada ölçülgen deñişiklik). Adiy metin greedy tamamlav; chat şablonı yoq.

## Colibri Companion’da

Hüjjetler açıq olğanda *Reuse earlier work*’nı belgileñiz. Tapılğan er parça menbasına köre (sırasına köre degil) atlandırılğan pack’qa ögüre, şuña köre aynı parça sıra qaysı olsa da qayta qullanıla. Bu corbul’nıñ `--packs` ile başlatılğanını talap eter; başqa er motor ile ayar ğayrıetibar etile ve adiy sohbet çalışa. Cevap söz-söz degil, tam kele.
