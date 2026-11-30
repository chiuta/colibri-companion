# Cache'ni qısqartmaq ve degerlerni tekrar uyğunlaştırmaq

`corbul kvfit MODEL --text FILE --question Q` metinniñ cache satırlarınıñ yalıñız bir qısmını saqlamaqnıñ (SnapKV olarnı saylay) neye mal olğanını, qalğan **degerlerni tekrar uyğunlaştırıp** ve uyğunlaştırmadan ölçey.

Metinniñ soñki `--window` token'ı sınav sorğuları olaraq yazıla. Saqlanğan satırlarnıñ degerleri soñra sınavlarda olarnıñ üzerinde diqqat bütün satırlar üzerinde diqqatnıñ bergenine teñ olğan eñ az yerge ketirile (çift şekilde ridge eñ kiçik kvadratlar, `crates/engine/src/kvfit.rs`). Uyğunlaştıruv *sınavlarda* adiy degerlerden aslâ yamanraq ola bilmey; kimse sınamağan sualde yardım etkeni modelge ve metinge bağlı, ve bunı yalıñız modeliñizde çalıştırılğan bu komanda ayta.

Saylavlar: `--budget 0.25` (saqlanğan satırlar qısmı), `--window 16`, `--ridge 0.01`, `--max-new 32`. O sınavlardaki uyğunlaştıruv hatasını, ilk baxışlarnıñ tam cache'ke qarşı eñ büyük farqını, ilk token'nıñ uyğun kelgenini ve cevapnıñ ilk token'larından qaçınıñ uyğun kelgenini bastıra.

Çeklemeler: yalıñız degerler (açarlar mevqeni taşıy ve qala; taşlanğan satırlarnıñ ağırlığı modellenmey), sürüşken pencereli qatlamlar olğanı kibi qaldırıla, uyğunlaştıruv her baş içün satırlar × sınavlarğa nisbetli vaqıt aldıra. Soñradan context paketlerine bağlanğan: SHRINK-MAP.md'ge baq (`--shrink`). Aqiqiy modelde şimdiye qadar eç bir şey ölçülmegen.

Context paketleri yarı büyüklikte de raflanabile: `corbul packs --pack-kv f16` ve `corbul serve --packs-kv f16` (er satırda F16 yuvarlaqlav), ve ziyansız sıqıştırılabile: `--pack-compress`, `--packs-compress`.

Colibri Companion içinde: *Documents → Context packs (corbul)* F16 ve sıqıştıruv saylavlarını (corbul bir soñraki başlağanda qullanıla) ve corbul çalıştırğan modelde bu komandanı çalıştıra bilgen *Measure cache shrinking…*'ni ofere (o modelni ikinci kere yükley).
