# Birbirine bağlama yol haritası: bir sohbet penceresinden yetenekli bir yardımcıya

Hedef: yerel modeli, yapabildiklerini katlayan her şeye bağlamak; kişi ise denetimi elinde tutar.
Her adım üç kuralı korur: **önce yerel, evet denmeden hiçbir şey dışarı çıkmaz,
her eylem görülebilir ve geri alınabilir.**

## 0. Güvenlik çerçevesi (ilk kurulur, aşağıdaki her şey tarafından kullanılır)
- **Yetenek düzeyleri** (bkz. `platforms.rs`): Read → Search → Write → Notify → Act. Bir bağlantı
  tek bir düzeyde oluşturulur ve onu asla aşamaz.
- Her yazma, gönderme ve eylem için **onay kartı**: tam olarak ne olacağını gösterir,
  *Allow once / Allow for this automation / Refuse* seçenekleriyle. Okuma için kart gerekmez.
- **Güvenilmeyen içerik** (web sayfaları, sorunlar, e-postalar, belgeler) çitlenir ve veri olarak etiketlenir.
  Güvenilmeyen içeriğin ardından gelen bir araç çağrısı her zaman yeniden sorar. Bu, istem
  enjeksiyonuna karşı ana savunmadır.
- **Bütçeler ve frenler**: çalıştırma başına adım, model çağrısı, dakika ve bayt; tek bir *Stop everything* tuşu.
- Bilgisayardan çıkan her istek ve yapılan her eylemin düz bir dosyada **denetim günlüğü**.
- **Gizli bilgiler**: belirteçler varsayılan olarak bellekte durur; kaydetmek açık bir seçimdir.

## 1. Model için araçlar (çarpan)
Colibri çoğu motorda araç çağırmayı sunar. Program modele küçük, dürüst bir araç kutusu sunar:
web sayfası, arama, depo dosyası, klasör araması, hesap makinesi, korumalı alanda Python, tablo sorgusu,
not arama, dosya kaydetme, webhook. Model ister, program düzeyi ve onayı denetler, çalıştırır
ve sonucu veri olarak geri verir.

## 2. MCP: binlerce araç için tek fiş
Model Context Protocol'ü istemci olarak konuşun (ve `coli mcp`'yi sunucu olarak koruyun). Herhangi bir MCP sunucusu
(dosyalar, veritabanları, tarayıcılar, takvimler, tasarım araçları, ev aygıtları) aynı
onay kuralları altında kullanılabilir olur. Bu, en az kodla erişimde en büyük tek sıçramadır.

## 3. Sizinle birlikte büyüyen bellek ve bilgi
- Klasörler, notlar, kayıtlı sohbetler, kod, posta arşivleri üzerinde yerel dizin (şimdilik BM25, sonra gömmeler).
- Yanıtlar kullandıkları pasajı alıntılar; "bana nerede olduğunu göster" onu açar.
- Çevrimdışı kütüphaneler: Kiwix ile Wikipedia, arXiv ve Wikidata anlık görüntüleri, kılavuzlar, yasalar.
- *Takımyıldız*: bağlantılı yıldızlar olarak anılar (etiketler, kişiler, projeler); görebilir ve düzenleyebilirsiniz.

## 4. Duyular ve ses (hepsi yerel)
- İşitme: dikte ve toplantı dökümleri için whisper.cpp.
- Konuşma: arayüzün her dili için Piper ya da sistem sesi.
- Görme: resim alan modeller (colibri hangilerini listeler), ayrıca taramalar ve
  kâğıt fotoğrafları için OCR (Tesseract), ayrıca istenince kamera ya da ekran görüntüsü.
- Üretme: görüntüler için colibri aracılığıyla Qwen-Image, ComfyUI ya da Stable Diffusion; ses ve video araçları
  ortaya çıktıkça.

## 5. Birçok zihin
- **Düello**: hangi modelin *sizin için* en iyi olduğunu öğrenmek için Elo'lu kör A/B.
- **Konsey**: birkaç model yanıtlar, bir hakem model birleştirir ve anlaşmazlığı işaretler.
- **Yönlendirici**: kolay sorular için küçük hızlı bir model, zorlar için büyük olan; bir
  karar modeli seçer (colibri Laya, GLiNER2.5-Decide, Clef ile gelir).
- **Uzmanlar**: kod, çeviri, görü; her biri otomatik seçilir, her biri değiştirilebilir.

## 6. Kesinlik: modelin kendini denetlemesine izin verin
- Yazdığı Python'u korumalı alanda çalıştırın ve gerçek çıktıyı gösterin.
- Ürettiği kod için birim testleri, sunulmadan önce çalıştırılır.
- Öz tutarlılık (iki kez sor, karşılaştır), olgular için zorunlu alıntılar, bir "kaynaklarını göster"
  anahtarı ve güven aralıklı küçük bir değerlendirme düzeneği (LocalMind'ın yaptığı gibi).

## 7. Ajanlar ve otomasyonlar
Tetikleyicili kayıtlı adım zincirleri (oku, sor, denetle, kaydet, bildir): elle, bir zaman çizelgesine göre,
bir klasör değiştiğinde, bir webhook geldiğinde. Şablonlar: sabah özeti, gelen kutusu ayıklama taslağı,
depo gözcüsü, toplantı notları, araştırma özeti, haftalık gözden geçirme. Her adım düzeyini gösterir.

## 8. Aygıtlar ve fiziksel dünya (en son ve en dikkatli)
Home Assistant, MQTT, seri aygıtlar, 3B yazıcılar, kameralar. Varsayılan olarak salt okunur; eylemler izin
listesi üzerinden; kilitler, alarmlar ya da güvenlikle ilgili hiçbir şey asla.

## 9. Birçok bilgisayar, tek beyin
Bir modeli ev ağında paylaşın (güçlü bir PC sunar, bir dizüstü kullanır), istemleri,
belleği ve ayarları makineler arasında eşitleyin (şifreli, eşler arası, bulutsuz) ve işi
motorun desteklediği yerde GPU'lar arasında bölün.

## 10. Zahmetsiz yapın
Donanıma göre model seçen ilk çalıştırma rehberi, beş düğmeli bir *Simple mode*, katalogdan tek tıkla
bağlantılar, "bununla ne yapabilirim?" önerileri, görünür bir "modelin şu an
neyi görebildiği" paneli ve her şey sekiz dilde.

## Çalışma sırası
1. Klasörler ve büyük dosyalar, istem kütüphanesi, yanıt tarzları (tamam).
2. Çevrimiçi erişim, GitHub/GitLab/Gitea/web sayfaları, katalog (sürüyor).
3. Onay kartları, denetim günlüğü, bütçeler (güvenlik çerçevesi).
4. Webhook'lu ve bildirimli otomasyonlar.
5. Düello, konsey, yönlendirici.
6. Model için araçlar, sonra MCP istemcisi.
7. Dizin ve bellek, ses ve OCR.
8. Aygıtlar, çoklu makine.

Söz *verilmeyen* şey: buradaki hiçbir şey araç çağırmalı gerçek colibri motorlarına karşı henüz
denenmedi ve her dış hizmet zamanla API'sini değiştirir; katalogda "planned" olarak işaretlenen girdiler
plandır, özellik değil.
