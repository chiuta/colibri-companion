# Erişilebilirlik

Colibri Companion mümkün olduğunca çok kişi tarafından kullanılabilir olacak şekilde tasarlanmıştır. Aşağıdakilerin hepsine üst çubuktaki **Accessibility** üzerinden (ya da `Ctrl+Shift+A` ile) ulaşılır.

## Neler var

| İhtiyaç | Uygulamanın yaptığı |
| --- | --- |
| Az görme | %80'den %300'e kadar metin boyutu; yüksek karşıtlıklı bir görünüm; Atkinson Hyperlegible yazı tipi (SIL OFL); satırlar ve düğmeler arasında daha fazla boşluk; klavyenin üzerinde bulunduğu öğenin çevresinde kalın bir çerçeve |
| Körlük | Arayüz AccessKit aracılığıyla ekran okuyuculara sunulur; her yanıt bilgisayarın kendi sesiyle sesli okunabilir (düğme, `Ctrl+Shift+S` ya da otomatik olarak) |
| Renk körlüğü | Üç görünümün hepsinde yeşil/kırmızı yerine mavi/turuncu bir palet |
| Eller ve hareket | 64 noktaya kadar yüksek düğmeler; uygulamanın tamamı yalnızca klavyeyle çalışır; sürükleme ya da ince hareket asla gerekmez Esc açık pencereyi kapatır, bir metin kutusundayken bile, ve hiçbir pencere ekranı aşacak kadar büyümez. |
| İşitme | Uygulama hiçbir zaman ses çıkarmaz ve sizden dinlemenizi istemez; bir yanıt hazır olduğunda görev çubuğu yanıp sönebilir |
| Disleksi, dikkat, bilişsel yük | Okunaklı yazı tipi, daha geniş satırlar, animasyon yok, basit menüler ve bir *plain language* yanıt tarzı (kısa cümleler, gündelik sözcükler) |

Yedi hazır ayar (az görme, körlük, zor denetlenen hareketler, disleksi, kolay okuma, renk körlüğü, işitme) tek tıkla makul ayar demetlerini uygular; ardından her seçenek tek tek değiştirilebilir.

## Nasıl denetlenir

* Arayüzde kullanılan her metin ve arka plan rengi çifti, üç görünümde ve renk körlüğü paleti açıkken de kapalıyken de 4,5 : 1 karşıtlığa ulaşmalıdır (normal metin için WCAG AA). Bu bir birim testidir (`theme::tests::every_look_is_readable`); dolayısıyla bunu bozan bir renk değişikliği derlemeyi başarısız kılar.
* Renk körlüğü paletindeki iyi/kötü renkler parlaklık bakımından da farklı olmalıdır, böylece gri tonlamada ayırt edilebilir kalırlar.
* Konuşma programına gönderilen metin standart girdi ya da bir ortam değişkeni üzerinden iletilir, asla komut satırının içinde değil; böylece bir yanıt hiçbir zaman bir seçenek sanılamaz (birim testiyle sınanmıştır).

## **Doğrulanmamış** olanlar

* Uygulama gerçek bir ekran okuyucuyla (NVDA, JAWS, Narrator, VoiceOver, Orca) denenmemiştir. Erişilebilirlik ağacı egui/AccessKit'ten gelir; yalnızca simge içeren düğmeler kötü anons edilebilir. Geri bildirimlere açığız.
* Sesli okuma Linux'ta `espeak-ng`/`espeak`/`spd-say`, macOS'ta `say`, Windows'ta PowerShell üzerinden System.Speech kullanır. Yalnızca komutun oluşturulması sınanmıştır; konuşmanın kendisi burada dinlenmemiştir. macOS ve Windows'ta ses dili, sistemde seçilen dildir.
* Konuşma *girdisi* işletim sisteminin dikte özelliğine bırakılmıştır (Windows'ta `Win+H`, macOS'ta `Fn` iki kez). Uygulama içinde çevrimdışı dikte (whisper.cpp) `ROADMAP-INTERCONNECT.md` içinde planlanmıştır.
* Anahtarla erişim ve göz izleme taraması uygulanmamıştır; işletim sistemi araçları klavye desteğinin üzerinde çalışır.
