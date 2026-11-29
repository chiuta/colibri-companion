# Birbirine bağlanma yol haritası: bir sohbet penceresinden yetkin bir yardımcıya

Amaç: yerel modeli, yapabildiklerini katlayan her şeye bağlamak; bu sırada denetim kişide kalır. Her adım üç kurala uyar: **önce yerel, onay olmadan hiçbir şey dışarı çıkmaz, her eylem görülebilir ve geri alınabilir.**

## 0. Güvenlik çerçevesi (ilk kurulur, aşağıdaki her şey onu kullanır)
- **Yetenek düzeyleri** (bkz. `platforms.rs`): Okuma → Arama → Yazma → Bildirim → Eylem. Bir bağlantı tek bir düzeyde oluşturulur ve onu asla aşamaz.
- Her yazma, gönderme ve eylem için **onay kartı**: tam olarak ne olacağını gösterir; *Bir kez izin ver / Bu otomasyon için izin ver / Reddet* seçenekleriyle. Okuma için kart gerekmez.
- **Güvenilmeyen içerik** (web sayfaları, sorun kayıtları, e-postalar, belgeler) çevrelenir ve veri olarak etiketlenir. Güvenilmeyen içeriği izleyen bir araç çağrısı her zaman yeniden sorar. Bu, istem enjeksiyonuna karşı ana savunmadır.
- **Bütçeler ve frenler**: çalıştırma başına adım, model çağrısı, dakika ve bayt; tek bir *Her şeyi durdur* tuşu.
- Bilgisayardan çıkan her istek ve yapılan her eylem için düz bir dosyada **denetim günlüğü**.
- **Gizli bilgiler**: belirteçler (token) varsayılan olarak bellekte durur; kaydetmek açık bir tercihtir.

## 1. Model için araçlar (çarpan)
colibri araç çağırmayı çoğu motorda sunar. Program modele küçük, dürüst bir araç kutusu sunar: web sayfası, arama, depo dosyası, klasör araması, hesap makinesi, korumalı alanda Python, tablo sorgusu, not araması, dosya kaydetme, webhook. Model ister, program düzeyi ve onayı denetler, çalıştırır ve sonucu veri olarak döndürür.

## 2. MCP: binlerce araç için tek bir fiş
Model Context Protocol'ü bir istemci olarak konuşun (ve `coli mcp`'yi sunucu olarak tutun). Her MCP sunucusu (dosyalar, veritabanları, tarayıcılar, takvimler, tasarım araçları, ev aygıtları) aynı onay kuralları altında kullanılabilir olur. Bu, en az kodla erişimdeki en büyük sıçramadır.

## 3. Sizinle birlikte büyüyen bellek ve bilgi
- Klasörler, notlar, kaydedilmiş sohbetler, kod, posta arşivleri üzerinde yerel dizin (şimdi BM25, sonra gömmeler).
- Yanıtlar kullandıkları bölümü alıntılar; “bana nerede olduğunu göster” onu açar.
- Çevrimdışı kütüphaneler: Kiwix üzerinden Wikipedia, arXiv ve Wikidata anlık görüntüleri, kılavuzlar, yasalar.
- *Takımyıldız*: görebileceğiniz ve düzenleyebileceğiniz, bağlantılı yıldızlar olarak anılar (etiketler, kişiler, projeler).

## 4. Duyular ve ses (hepsi yerel)
- İşitme: dikte ve toplantı dökümleri için whisper.cpp.
- Konuşma: arayüzün her dili için Piper veya sistem sesi.
- Görme: resim alan modeller (colibri hangilerini listeler), ayrıca taramalar ve kâğıt fotoğrafları için OCR (Tesseract), ayrıca istek üzerine kamera veya ekran görüntüsü.
- Üretme: resimler için colibri üzerinden Qwen-Image, ComfyUI veya Stable Diffusion; ses ve video araçları ortaya çıktıkça.

## 5. Birçok zihin
- **Düello**: *sizin için* hangi modelin en iyi olduğunu öğrenmek için Elo'lu kör A/B.
- **Konsey**: birkaç model yanıt verir, bir yargıç model bunları birleştirir ve anlaşmazlığı işaretler.
- **Yönlendirici**: kolay sorular için küçük hızlı bir model, zor sorular için büyük olan; bir karar modeliyle seçilir (colibri Laya, GLiNER2.5-Decide, Clef ile gelir).
- **Uzmanlar**: kod, çeviri, görüntü; her biri otomatik seçilir, her biri değiştirilebilir.

## 6. Kesinlik: modelin kendini denetlemesine izin verin
- Yazdığı Python'u korumalı alanda çalıştırın ve gerçek çıktıyı gösterin.
- Ürettiği kod için birim sınamaları, sunulmadan önce çalıştırılır.
- Öz tutarlılık (iki kez sor, karşılaştır), olgular için zorunlu alıntılar, bir “kaynaklarını göster” anahtarı ve güven aralıklı küçük bir değerlendirme düzeneği (LocalMind'ın yaptığı gibi).

## 7. Ajanlar ve otomasyonlar
Tetikleyicili, kayıtlı adım zincirleri (oku, sor, denetle, kaydet, bildir): elle, bir zaman çizelgesine göre, bir klasör değiştiğinde, bir webhook geldiğinde. Şablonlar: sabah özeti, gelen kutusu ayıklama taslağı, depo izleyicisi, toplantı notları, araştırma özeti, haftalık gözden geçirme. Her adım kendi düzeyini gösterir.

## 8. Aygıtlar ve fiziksel dünya (en son ve en dikkatli)
Home Assistant, MQTT, seri aygıtlar, 3B yazıcılar, kameralar. Varsayılan olarak salt okunur; eylemler bir izin listesi üzerinden; asla kilitler, alarmlar veya güvenlik açısından kritik herhangi bir şey değil.

## 9. Birkaç bilgisayar, tek beyin
Bir modeli ev ağında paylaşın (güçlü bir bilgisayar sunar, bir dizüstü onu kullanır), istemleri, belleği ve ayarları makineler arasında eşitleyin (şifreli, eşten eşe, bulut yok) ve motorun desteklediği yerde işi GPU'lar arasında bölün.

## 10. Zahmetsiz yapın
Donanım için bir model seçen ilk çalıştırma rehberi, beş düğmeli bir *Basit kip*, katalogdan tek tıkla bağlantılar, “bununla ne yapabilirim?” önerileri, görünür bir “model şu anda neyi görebiliyor” paneli ve her şey sekiz dilde.

## Çalışma sırası
1. Klasörler ve büyük dosyalar, istem kütüphanesi, yanıt biçemleri (yapıldı).
2. Çevrimiçi erişim, GitHub/GitLab/Gitea/web sayfaları, katalog (sürüyor).
3. Onay kartları, denetim günlüğü, bütçeler (güvenlik çerçevesi).
4. Webhook'lu ve bildirimli otomasyonlar.
5. Düello, konsey, yönlendirici.
6. Model için araçlar, sonra MCP istemcisi.
7. Dizin ve bellek, ses ve OCR.
8. Aygıtlar, çoklu makine.

Neyin vaat *edilmediği*: buradaki hiçbir şey henüz araç çağırmalı gerçek colibri motorlarında denenmedi ve her dış hizmet zamanla API'sini değiştirir; katalogda “planned” (planlandı) işaretli girdiler planlardır, özellik değildir.
