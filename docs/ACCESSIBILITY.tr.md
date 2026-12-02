# Erişilebilirlik

Colibri Companion, olabildiğince çok kişi tarafından kullanılabilir olması için tasarlanmıştır. Aşağıdakilerin hepsine üst çubuktaki **Erişilebilirlik**'ten (veya `Ctrl+Shift+A` ile) ulaşılır.

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Neler var

| İhtiyaç | Uygulama ne yapar |
| --- | --- |
| Az görme | %80'den %300'e kadar yazı boyutu; yüksek karşıtlıklı bir görünüm; Atkinson Hyperlegible yazı tipi (SIL OFL); satırlar ve düğmeler arasında daha fazla boşluk; klavyenin üzerinde durduğu öğenin etrafında kalın bir çerçeve |
| Körlük | Arayüz, AccessKit aracılığıyla ekran okuyuculara sunulur; her yanıt bilgisayarın kendi sesiyle yüksek sesle okunabilir (düğme, `Ctrl+Shift+S` veya otomatik olarak) |
| Renk körlüğü | Üç görünümün hepsinde yeşil/kırmızı yerine mavi/turuncu bir palet |
| Eller ve hareket | 64 noktaya kadar yüksekliğinde düğmeler; uygulamanın tamamı yalnızca klavyeyle çalışır; sürükleme veya ince hareket asla gerekmez. Esc, bir metin kutusundan bile olsa açık pencereyi kapatır ve hiçbir pencere ekranı aşmaz. |
| İşitme | Uygulama asla ses çıkarmaz ve sizden asla dinlemenizi istemez; bir yanıt hazır olduğunda görev çubuğu yanıp sönebilir |
| Disleksi, dikkat, bilişsel yük | Okunaklı yazı tipi, daha gevşek satırlar, animasyon yok, basit menüler ve bir *sade dil* yanıt biçemi (kısa cümleler, gündelik sözcükler) |

Yedi ön ayar (az görme, körlük, zor denetlenen hareketler, disleksi, kolay okuma, renk körlüğü, işitme) tek tıkla makul ayar paketleri belirler; sonra her seçenek tek başına değiştirilebilir.

## Nasıl denetlenir

* Arayüzün kullandığı her yazı ve arka plan rengi çifti, üç görünümün hepsinde ve renk körü paleti açıkken de kapalıyken de, 4,5 : 1 karşıtlığa ulaşmalıdır (normal metin için WCAG AA). Bu bir birim sınamasıdır (`theme::tests::every_look_is_readable`); bu yüzden bunu bozan bir renk değişikliği derlemeyi başarısız kılar.
* Renk körü paletindeki iyi/kötü renkler parlaklık bakımından da farklı olmalıdır; böylece gri tonlamada da ayırt edilebilir kalırlar.
* Konuşma programına gönderilen metin standart girdi veya bir ortam değişkeni üzerinden gider, asla komut satırının içinden değil; böylece bir yanıt asla bir seçenek sanılamaz (birim sınamasıyla denendi).

## **Doğrulanmamış** olanlar

* Uygulama gerçek bir ekran okuyucuyla (NVDA, JAWS, Narrator, VoiceOver, Orca) denenmedi. Erişilebilirlik ağacı egui/AccessKit'ten gelir; yalnızca simge içeren düğmeler kötü anons edilebilir. Geri bildirimler memnuniyetle karşılanır.
* Sesli okuma, Linux'ta `espeak-ng`/`espeak`/`spd-say`, macOS'ta `say` ve Windows'ta PowerShell üzerinden System.Speech kullanır. Yalnızca komutun oluşturulması denendi; konuşmanın kendisi burada duyulmadı. macOS ve Windows'ta ses dili, sistemde seçilen dildir.
* Konuşma *girdisi* işletim sisteminin dikte özelliğine bırakılmıştır (Windows `Win+H`, macOS `Fn` iki kez). Uygulama içinde çevrimdışı dikte (whisper.cpp) `ROADMAP-INTERCONNECT.md` içinde planlanmıştır.
* Anahtarla erişim ve göz izlemeyle tarama uygulanmamıştır; işletim sistemi araçları klavye desteğinin üzerinde çalışır.
