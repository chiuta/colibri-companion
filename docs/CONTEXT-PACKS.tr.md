# Bağlam paketleri

Bir metin üzerinde yapılan işi, o metin farklı bir istemin içinde yeniden göründüğünde yeniden kullanın (yalnızca corbul motoru; temiz oda, özgün kod).

Bir önek önbelleği yalnızca ortak metin başta geldiğinde işe yarar. Bir *paket*, tek başına hesaplanmış ve bir rafta tutulan (imzalı, LRU sınırlı anlık görüntü deposu) tek bir metnin KV önbelleğidir.

`compose`, paketleri art arda koyar: satırlar kopyalanır ve anahtarları konum farkı kadar döndürülür (tam), sonra her sonraki paketin başlangıcı, satırların ölçülen değişimi bir toleransın altına düşene dek büyüyen pencerelerle yeniden hesaplanır. Soru her zaman yeniden hesaplanır.

`tolerance = 0` her şeyi yeniden hesaplar ve tam bir ön doldurmaya (prefill) eşittir. Kayan pencereli katmanları olan modeller, tahliye edilmiş önbellekler veya hızlandırıcı önbellekleri reddedilir ve sıradan bir ön doldurmaya geri dönülür.

Onarılana dek tam değildir: içeri taşınmış satırları olan bir durum `is_exact() == false` bildirir ve asla diske yazılmaz.

Sınırlar: JustVugg'un colibri motoru önbellekleri dışa aktaramaz; bu yüzden bu yalnızca corbul ile çalışır. Küçük sentetik modellerde denendi; gerçek modellerde kalite henüz ölçülmedi.

## Komut satırı

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` her dosyayı bir kez rafa koyar, sonra saklanan paketleri herhangi bir sırayla kullanarak yanıt verir. `--check` ayrıca tam bir ön doldurma çalıştırır ve puan farkını ile her birinin süresini yazdırır.

## Sunucu

`corbul serve MODEL --packs DIR [--packs-cap 2g]`, `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}` ile `POST /v1/packs/complete` ekler. Yanıtta `text`, `usage` ve bir `packs` nesnesi bulunur (hangi metinlerin zaten rafta olduğu, kopyalanan, yeniden hesaplanan, yeni ve kaydedilen satırlar ve her birleşim noktasında ölçülen değişim). Düz metin, açgözlü (greedy) tamamlama; sohbet şablonu yok.

## Colibri Companion'da

Belgeler açıkken *Önceki işi yeniden kullan* seçeneğini işaretleyin. Getirilen her bölüm, sırasına göre değil kaynağına göre etiketlenen bir paket olur; böylece aynı bölüm sıra ne olursa olsun yeniden kullanılır. corbul'un `--packs` ile başlatılmış olması gerekir; başka bir motorla ayar yok sayılır ve sıradan sohbet çalışır. Yanıt sözcük sözcük değil, bütün olarak gelir.
