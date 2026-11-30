# Önbelleği küçültme ve değerleri yeniden uydurma

`corbul kvfit MODEL --text FILE --question Q`, bir metnin önbellek satırlarının yalnızca bir kesrini (SnapKV seçer) tutmanın, kalan **değerleri yeniden uydurarak** ve uydurmadan neye mal olduğunu ölçer.

Metnin son `--window` belirteci yoklama sorguları olarak kaydedilir. Tutulan satırların değerleri daha sonra, bunlar üzerindeki dikkati yoklamalarda tüm satırlar üzerindeki dikkatin verdiğine eşit kılacak en az miktarda kaydırılır (ikil biçimde ridge en küçük kareler, `crates/engine/src/kvfit.rs`). Uydurma, *yoklamalarda* düz değerlerden asla daha kötü olamaz; kimsenin yoklamadığı bir soruda işe yarayıp yaramadığı modele ve metne bağlıdır ve bunu yalnızca bu komut, kendi modelinizde çalıştırıldığında söyler.

Seçenekler: `--budget 0.25` (tutulan satırların kesri), `--window 16`, `--ridge 0.01`, `--max-new 32`. Yoklamalardaki uydurma hatasını, ilk skorların tam önbelleğe göre en büyük farkını, ilk belirtecin uyuşup uyuşmadığını ve yanıtın ilk belirteçlerinden kaçının uyuştuğunu yazdırır.

Sınırlar: yalnızca değerler (anahtarlar konumu taşır ve kalır; atılan satırların ağırlığı modellenmez), kayan pencereli katmanlar olduğu gibi bırakılır, uydurmanın maliyeti kafa başına satır × yoklama ile orantılıdır. O zamandan beri bağlam paketlerine eklendi: bkz. SHRINK-MAP.md (`--shrink`). Henüz gerçek bir modelde hiçbir şey ölçülmedi.

Bağlam paketleri ayrıca yarı boyutta rafa konabilir: `corbul packs --pack-kv f16` ve `corbul serve --packs-kv f16` (her satırda F16 yuvarlaması), ve kayıpsız sıkıştırılabilir: `--pack-compress`, `--packs-compress`.

Colibri Companion'da: *Documents → Context packs (corbul)* bölümünde F16 ve sıkıştırma seçenekleri (corbul'un bir sonraki başlatılışında uygulanır) ve bu komutu corbul'un çalıştırdığı model üzerinde çalıştıran *Measure cache shrinking…* vardır (modeli ikinci kez yükler).
