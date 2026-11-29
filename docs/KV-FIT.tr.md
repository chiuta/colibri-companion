# Önbelleği küçültme ve değerleri yeniden uydurma

`corbul kvfit MODEL --text FILE --question Q`, bir metnin önbellek satırlarının yalnızca bir kesrini tutmanın (SnapKV bunları seçer) maliyetini, kalan **değerleri yeniden uydurarak** ve uydurmadan ölçer.

Metnin son `--window` token'ı sonda sorguları olarak kaydedilir. Kalan satırların değerleri sonra, onlar üzerindeki dikkatin sondalarda tüm satırların verdiğine eşit olmasını sağlayan en küçük miktarda kaydırılır (ikil biçimde bir sırt (ridge) en küçük kareler, `crates/engine/src/kvfit.rs`). Uydurma *sondalarda* düz değerlerden asla kötü olamaz; kimsenin yoklamadığı bir soruda işe yarayıp yaramadığı modele ve metne bağlıdır ve bunu yalnızca bu komut, kendi modelinizde çalıştırıldığında söyler.

Seçenekler: `--budget 0.25` (tutulan satırların kesri), `--window 16`, `--ridge 0.01`, `--max-new 32`. Sondalardaki uydurma hatasını, ilk skorların tam önbelleğe göre en büyük farkını, ilk token'ın uyuşup uyuşmadığını ve yanıtın ilk token'larından kaçının uyuştuğunu yazdırır.

Sınırlar: yalnızca değerler (anahtarlar konumu taşır ve kalır; atılan satırların ağırlığı modellenmez), kayan pencereli katmanlar olduğu gibi bırakılır, uydurma kafa başına satır × sonda sayısıyla orantılı zaman harcar. Sonradan bağlam paketlerine eklendi: bkz. SHRINK-MAP.md (`--shrink`). Gerçek bir modelde henüz hiçbir şey ölçülmedi.

Bağlam paketleri ayrıca yarı boyutta rafa konabilir: `corbul packs --pack-kv f16` ve `corbul serve --packs-kv f16` (her satırda F16 yuvarlaması) ve kayıpsız sıkıştırılabilir: `--pack-compress`, `--packs-compress`.

Colibri Companion'da: *Belgeler → Bağlam paketleri (corbul)*, F16 ve sıkıştırma seçeneklerine (corbul'un bir sonraki başlatılışında uygulanır) ve bu komutu corbul'un çalıştırdığı modelde çalıştıran *Önbellek küçültmeyi ölç…* seçeneğine sahiptir (modeli ikinci kez yükler).
