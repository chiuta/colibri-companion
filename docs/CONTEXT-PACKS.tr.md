# Bağlam paketleri

Bir metin farklı bir istemin içinde yeniden göründüğünde, onun üzerinde yapılan işi yeniden kullanın (yalnızca corbul motoru; sıfırdan yazılmış, özgün kod).

Bir önek önbelleği yalnızca ortak metin başta geldiğinde isabet eder. Bir *paket*, tek başına hesaplanmış ve bir rafta tutulan (imzalı, LRU sınırlı anlık görüntü deposu) tek bir metnin KV önbelleğidir.

`compose` paketleri art arda koyar: satırlar kopyalanır ve anahtarları konum farkı kadar döndürülür (kesin), ardından sonraki her paketin başı, satırların ölçülen değişimi bir toleransın altına düşene kadar büyüyen pencerelerle yeniden hesaplanır. Soru her zaman yeniden hesaplanır.

`tolerance = 0` her şeyi yeniden hesaplar ve tam bir ön doldurmaya eşittir. Kayan pencereli katmanları olan modeller, çıkarılmış önbellekler ya da hızlandırıcı önbellekleri reddedilir ve olağan bir ön doldurmaya döner.

Onarılana kadar kesin değildir: içeri taşınmış satırları olan bir durum `is_exact() == false` bildirir ve asla diske yazılmaz.

Sınırlar: JustVugg'ın colibri motoru önbellekleri dışa aktaramaz, bu yüzden bu yalnızca corbul ile çalışır. Küçük sentetik modellerde denenmiştir; gerçek modellerde kalite henüz ölçülmedi.

## Komut satırı

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` her dosyayı bir kez rafa koyar, sonra saklanan paketleri herhangi bir sırada kullanarak yanıtlar. `--check` ayrıca tam bir ön doldurma çalıştırır ve skor farkını ve her birinin süresini yazdırır.

## Sunucu

`corbul serve MODEL --packs DIR [--packs-cap 2g]`, `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}` ile `POST /v1/packs/complete` ekler. Yanıtta `text`, `usage` ve bir `packs` nesnesi bulunur (hangi metinlerin zaten rafta olduğu, kopyalanan, yeniden hesaplanan, yeni ve kaydedilen satırlar ve her eklemede ölçülen değişim). Düz metin açgözlü tamamlama; sohbet şablonu yok.

## Colibri Companion'da

Belgeler açıkken *Reuse earlier work* kutusunu işaretleyin. Getirilen her pasaj, kaynağıyla (sırasıyla değil) etiketlenmiş bir paket olur; böylece aynı pasaj sıradan bağımsız olarak yeniden kullanılır. corbul'un `--packs` ile başlatılmasını gerektirir; başka bir motorla ayar yok sayılır ve olağan sohbet çalışır. Yanıt sözcük sözcük değil, bütün olarak gelir.
