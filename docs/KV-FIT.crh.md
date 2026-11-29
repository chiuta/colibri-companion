# Keşni qısqartmaq ve qıymetlerni yañıdan sığıştırmaq

`corbul kvfit MODEL --text FILE --question Q` bir metin keşiniñ satırlarınıñ yalñız bir qısmını saqlamaq (SnapKV olarnı saylay) neğa çıqarğanını ölçe, qalğan **qıymetlerni yañıdan sığıştırmaq** ile ve onsız.

Metinniñ soñki `--window` tokeni zond suali olaraq yazıla. Saqlanğan satırlarnıñ qıymetleri soñra zondlarda olarğa diqqat bütün satırlarğa diqqatnıñ bergenine eş olğan eñ az qadar yıldırıla (ikilik formada ridge eñ az kvadratlar, `crates/engine/src/kvfit.rs`). Sığıştırma *zondlarda* adiy qıymetlerden asla yamanraq ola almay; zond olmağan bir sualde yardım etkenini model ve metin belgiley, ve onı yalñız bu komanda, modeliñizde çalıştırılğanda, ayta.

Ihtiyarlar: `--budget 0.25` (saqlanğan satırlar payı), `--window 16`, `--ridge 0.01`, `--max-new 32`. Zondlarda sığıştırma xatasını, ilk skorlarnıñ tam keşke qarşı eñ büyük farqını, ilk token uyğunmı ve cevapnıñ ilk tokenlerinden qaçı uyğun — bastıra.

Sıñırlar: yalñız qıymetler (açarlar mevqeni taşıy ve qala; taşlanğan satırlarnıñ ağırlığı modellenmey), sürüşken pencereli qatlar oldığı kibi qala, sığıştırma vaqıtı er baş içün satırlar × zondlarğa deñ. Soñra kontekst paketlerine qoşuldı: SHRINK-MAP.md’ge baqıñız (`--shrink`). Alâ real modelde hiç bir şey ölçülmedi.

Kontekst paketleri yarı ölçüde de rafqa qoyula bile: `corbul packs --pack-kv f16` ve `corbul serve --packs-kv f16` (er satırda F16 yuvarlama), ve zayiatsız sıqıştırıla bile: `--pack-compress`, `--packs-compress`.

Colibri Companion’da: *Documents → Context packs (corbul)* içinde F16 ve sıqıştırma ihtiyarları bar (corbul soñraki başlağanda qullanıla) ve *Measure cache shrinking…* — o bu komandanı corbul’nıñ çalıştırğan modelinde çalıştıra (modelni ekinci kere yükley).
