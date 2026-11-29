# Qısqartılğan paketler ve keş haritaları

Kontekst paketleriniñ eki kenişletüvi ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), yalñız corbul motorı; temiz-oda, original kod).

## Qısqartılğan paketler

Metinler ve sual birge modelniñ penceresine sığmağanda paketler red etile. Qısqartüv ile olar onıñ yerine qısqartıla: `corbul packs --shrink auto` (yalñız kerek qadar qısqart) yaki `--shrink R` (daima er paketniñ satırlarınıñ `R` payını, 0.1’den 1’ge qadar, saqla). Aynısı `/v1/packs/complete`’niñ `"shrink": "auto"` (yaki bir san) alanı içün de; cevap soñra neniñ qısqartılğanını listeley (`"shrunk"`).

Nasıl: paketniñ soñki `--shrink-window` tokeni (kendi ayarı 16) yañıdan oqula ve saqlanacaq satırlar içün ses bere (SnapKV); ilk satırlar daima saqlana (diqqat onda toplana); qalğan qıymetler yañıdan sığıştırıla ([KV-FIT.md](KV-FIT.md); `--no-refit` onı sönderey). Saqlanğan açarlar soñra yañı yerleriniñ mevqelerine aynaladırıla, şuña köre paket *qısqartılğan metniniñ keşi* olaraq tam ola: o er başqa paket kibi qoşula ve tüzetile bile, ve tam tüzetüv ile cevap qısqartılğan metinniñ adiy prefill’ine eş ola. İlk `--shrink-skip` metin (kendi ayarı 1, adette talimatlar) bütün qala. Qısqartüv paketler birleştirilgende ola; raf tam paketlerni saqlay.

Colibri Companion’da: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Sıñırlar: malümat yoq ola, qaçı olğanı model ve metinden asılı (onı `corbul kvfit` yaki *Measure cache shrinking…* penceresi ile ölçiñiz); sürüşken pencereli qatlı modeller, Q8 keşler ve accelerator keşleri red etile; qısqartılabilgen er metin çıqarılğanda da metinler sığmasa, istek muvafaqiyetsiz. Şimdiğe qadar yalñız pek kiçik tesadüfiy modellerde sınaldı.

## Farqlı modeller arasında keş haritaları

Bir model yazğan paket başqası içün faydasız. İkisi bir tokenizer paylaşsa, *aynı tokenler* içün olarnıñ keş satırlarını bağlamaq mümkün: `corbul map-fit SRC DST --text FILE --out MAP` metinni eki model ile oqıy ve er qat içün SRC’niñ açar ve qıymet satırlarından DST’nikine lineer xarita (ortacası ile ridge eñ az kvadratlar) sığıştıra. Açarlar mevqesiz qıyaslana (0’ğa keri aynaladırıla ve kirgende yañıdan aynaladırıla), şuña köre rotary tablaları ve baş ölçüleri farqlı ola bile; qatlar nisbiy çuqurlıq ile eşleştirile. Sığıştırmağa kirmegen satırlarda xatanı, ortacanı tahmin etüv xatası ile yanaşıq bastıra ve xarita daa yahşı olmasa, ihtar bere.

`corbul map-check SRC DST --map MAP --text FILE --question Q` metinni SRC yazğan eki pakete böle, olarnı xarita arqalı DST’ge kirgize ve üç türlü cevap bere: DST’niñ öz tam prefill’i (aqiqat), adiy tüzetüv ile xaritalanğan keş (`--tolerance`, kendi ayarı 0.02) ve tüzetüvsiz xaritalanğan keş. Yañıdan esaplanğan satırlarnı ve er cevapnıñ aqiqattan qaç uzaq olğanını bastıra.

Xaritalanğan satır yalñız bir tahmin: kirgizilgen satırlar yaqın olaraq işaretlene, ve tüzetüv kerek qadar çoqnı yañıdan esaplay (tolerance 0 ile er birini, o adiy prefill’ge eş). Yaman xarita şuña köre vaqıtqa tüşe, asla doğrulıqqa degil. Kitaphane kirişi: `ctxpack::compose_mapped`.

Sıñırlar: tokenizerler eş id’ler bermek kerek (teşkerile, aksi halda hiç bir şey sığıştırılmay); xarita bir model çifti içün (barmaq izleri teşkerile); ölçüsi `kd × kd' × layers × 8` bayt; sığıştırma kalibrovka satırlarını bellekte tuta (`--rows`, kendi ayarı 1024). Alâqası olmağan modellerniñ keşleri arasındaki lineer xarita yaman ola bile; çiftiñiz içün fayda berirmi, yalñız ölçüv ayta. Alâ serverde ve Companion’da yoq, ve real model çiftinde hiç bir şey ölçülmedi.
