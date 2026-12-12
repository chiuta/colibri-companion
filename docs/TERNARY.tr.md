# Üçlü ağırlıklar (TQ2_0)

Motor üçlü tensörleri okur, çarpar, yazar ve üretir: her ağırlık −1, 0 veya +1 olup 256 ağırlıklık blok başına bir ölçek katsayısıyla çarpılır (ağırlık başına 2 bit, blok başına 66 bayt). GGUF türü 35, adı `TQ2_0`.

## Neler var

- Kod çözme, nicemlenmiş matris çarpımı ve GGUF yazımı.
- Her bloğun en iyi ölçeğini tam aramayla bulan bir nicemleyici (verilmişse önem matrisiyle ağırlıklandırılır).
- `corbul quantize` komutunun `TQ2_0` tarifi; gömmeler ve çıkış katmanı 6 bitte kalır.
- Testler: gidiş-dönüş dönüşümü, düşmanca baytlar ve değerler ile dönüştürülen, kaydedilen, yeniden yüklenen ve çalıştırılan bütün bir küçük model.

## Ölçüm

Tek iş parçacığı, 1024 × 4096 matris, sentetik veri, AVX-512 VNNI, 2 çekirdekli sanal makine, 12 Aralık 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Bu yalnızca matris çarpımıdır, bir modelin saniyedeki token sayısı değildir; başka işlemcilerde rakamlar farklı olur.

## Sınırlar

- Tarif, üçlü ağırlıklarla eğitilmiş modeller içindir. Üç değere sıkıştırılan sıradan bir model kalitesinin çoğunu yitirir (test modelinde göreli logit hatası 0,63; Q4_0 için 0,15).
- Bit düzeni, biçimin herkese açık tanımından yazıldı ve yalnızca kendi kodlayıcımızla denetlendi; başka bir araçla üretilmiş hiçbir dosya okunmadı.
- openset-llm model dosyası (`PTQ1_0`) desteklenmiyor: yapısı okunan sayfalarda belgelenmemiş.

## Temiz oda

openset-llm, llama.cpp veya Locally Uncensored kaynak kodu okunmadan yazıldı; yalnızca herkese açık sayfaları okundu.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
