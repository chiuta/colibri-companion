# Qısqartılğan paketler ve cache haritaları

Context paketleriniñ eki kenişletilüvi ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), yalıñız corbul motorı; clean-room, özgün kod).

## Qısqartılğan paketler

Metinler ve sual birlikte modelniñ penceresine sığmağanda, paketler reddetile. Qısqartuv ile olar onıñ yerine qısqartıla: `corbul packs --shrink auto` (yalıñız kerek qadar qısqart) yaki `--shrink R` (er paketniñ satırlarınıñ taqriben `R` qısmını, 0.1 ilâ 1, daima sağla). Aynı şey `/v1/packs/complete`'niñ `"shrink": "auto"` (yaki bir san) saası içün de keçerli; o vaqıt cevap neniñ qısqartılğanını sanalay (`"shrunk"`).

Nasıl: paketniñ soñki `--shrink-window` token'ı (kelişken 16) tekrar oqula ve saqlanacaq satırlar içün ses bere (SnapKV); ilk satırlar daima saqlana (diqqat oraya yığıla); qalğan degerler tekrar uyğunlaştırıla ([KV-FIT.md](KV-FIT.md); `--no-refit` onı ketkaza). Saqlanğan açarlar soñra yañı yuvalarınıñ mevqelerine aylandırıla, şuña köre paket *qısqartılğan metiniñ cache'ınıñ özü* ola: o başqa er paket kibi qoşula ve tüzetile bile, ve tam tüzetüv ile cevap qısqartılğan metinniñ adiy prefill'ine teñ ola. İlk `--shrink-skip` metin (kelişken 1, adetince talimatlar) bütün qala. Qısqartuv paketler biriktirilgende ola; raf tam paketlerni saqlay.

Colibri Companion içinde: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Çeklemeler: malümat kete, qaçı ketkeni modelge ve metinge bağlı (onı `corbul kvfit` yaki *Measure cache shrinking…* penceresi ile ölç); sürüşken pencereli qatlamlı modeller, Q8 cache'ler ve tezletici cache'leri reddetile; er qısqartıla bilgen metin çıqarılğanda da metinler sığmasa, talap muvafaqiyetsiz ola. Şimdiye qadar yalıñız kiçik tesadüfiy modellerde sınalğan.

## Farqlı modeller arasında cache haritaları

Bir model tarafından yazılğan paket başqasına yaramay. Eki model bir tokenizer'ni paylaşsa, olarnıñ *aynı token'lar* içün cache satırlarını bir-birine bağlamaq mümkün: `corbul map-fit SRC DST --text FILE --out MAP` metinni eki model ile oquy ve er qatlam içün SRC'niñ açar ve deger satırlarından DST'niñkine bir lineyniy harita (ortalama ile ridge eñ kiçik kvadratlar) uyğunlaştıra. Açarlar mevqeleri olmadan qıyaslana (0'ğa qaytarıla ve kirgende tekrar aylandırıla), şuña köre rotatsiya cedvelleri ve baş büyüklikleri farqlı ola bile; qatlamlar nisbiy derinlik boyunca çiftlene. Ol uyğunlaştırmadan tışarıda qaldırılğan satırlardaki hatanı ortalamanı tahmin etüv hatası ile yanaşa basa, ve harita daa yahşı degil ise ihtar bere.

`corbul map-check SRC DST --map MAP --text FILE --question Q` metinni SRC tarafından yazılğan eki pakete böle, olarnı harita vasıtasınen DST'ge keçire ve üç türlü cevap bere: DST'niñ öz tam prefill'i (aqiqat), adiy tüzetüvli haritalanğan cache (`--tolerance`, kelişken 0.02) ve tüzetüvsiz haritalanğan cache. O tekrar esaplanğan satırlarnı ve er cevapnıñ aqiqattan qaçı uzaq olğanını bastıra.

Haritalanğan satır yalıñız bir tahmin: alınğan satırlar taqribiy olaraq işaretlene, ve tüzetüv kerek qadar çoq satırnı tekrar esaplay (tolerance 0 ile barısını, o adiy prefill'ge teñ). Şuña köre fena harita vaqıtqa mal ola, aslâ doğrulıqqa degil. Kütüphane kirüv noqtası `ctxpack::compose_mapped`.

Çeklemeler: tokenizer'ler aynı id'lerni bermeli (tekşerile, aksi alde eç bir şey uyğunlaştırılmay); harita bir model çifti içün (parmaq izleri tekşerile); onıñ büyüklügi `kd × kd' × layers × 8` baytqa teñ; uyğunlaştıruv kalibrovka satırlarını hafızada tuta (`--rows`, kelişken 1024). Bağlantısız modellerniñ cache'leri arasında lineyniy harita pek yahşı olmağan bolabilir; bir çiftiñiz içün fayda berip bermegenini yalıñız ölçmek mümkün. O daa server'de ve Companion'da yoq, ve hqiqiy bir model çiftinde eç bir şey ölçülmegen.
