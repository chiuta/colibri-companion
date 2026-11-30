# Bağlantı yol haritası: söhbet penceresinden qabiliyetli yardımcığa

Maqsat: yerli modelni onıñ imkânlarını çoğaltqan er şeyge bağlamaq, bunıñ yanında insan
nezaretçi qala. Er adım üç qaideni saqlay: **evel yerli, rızalıqsız eç bir şey tışarı çıqmay,
er areket körüle ve keri alına bile.**

## 0. Emniyet çerçevesi (evel qurula, aşağıdaki er şey onı qullana)
- **İmkân seviyeleri** (`platforms.rs`'ke baq): Read → Search → Write → Notify → Act. Bir bağlantı
  bir seviyede yaratıla ve ondan yuqarı aslâ çıqamay.
- Er yazuv, yollav ve areket içün **tasdıq kartı**: neniñ olacağını tamamen köstere, 
  *Allow once / Allow for this automation / Refuse* saylavları ile. Oquv içün kart kerekmey.
- **Işanılmaz mündericeler** (web saifeleri, issue'ler, e-postalar, hüjjetler) çerçevelene ve malümat olaraq
  işaretlene. Işanılmaz mündericeden soñ kelgen alet çağırışı daima tekrar soray. Bu, prompt injection'ğa
  qarşı baş qorçalavdır.
- **Büdcelar ve tormozlar**: er çalıştırmada adım, model çağırışı, daqqa ve bayt çeklemesi; bir *Stop everything* tuşı.
- Kompyuterden çıqqan er talapnıñ ve yapılğan er areketniñ adiy dosyede **teftiş jurnalı**.
- **Sırlar**: tokenler kelişken olaraq hafızada tutula; olarnı saqlamaq açıq bir saylavdır.

## 1. Model içün aletler (çoğaltıcı)
Colibri aletlerni çağırmanı çoq motorlarda ofere. Program modelge kiçik, dürüst bir alet qutusı teklif ete:
web saifesi, qıdıruv, depositoriy dosyesi, papka qıdıruvı, esaplağıç, qum qutusında Python, cedvel sorğusı,
not qıdıruvı, dosye saqlav, webhook. Model soray, program seviyeni ve tasdıqnı tekşere, onı çalıştıra
ve neticeni malümat olaraq qaytara.

## 2. MCP: binlerce alet içün bir ulaşuv
Model Context Protocol'nı client olaraq qullan (ve `coli mcp`'ni server olaraq saqla). Er hangi MCP server
(dosyeler, malümat bazaları, brauzerler, taqvimler, dizayn aletleri, ev cihazları) aynı
tasdıq qaideleri altında mevcut ola. Bu, eñ az kod ile erişimdeki eñ büyük sıçrayış.

## 3. Siz bilen bille büyüğen hafıza ve bilgi
- Papkalar, notlar, saqlanğan söhbetler, kod, poçta arhivleri üzerinde yerli indeks (şimdi BM25, soñra embedding'ler).
- Cevaplar qullanğan parçanı keltire; "köster, nerede" onı aça.
- Ofline kütüphaneler: Kiwix ile Vikipediya, arXiv ve Wikidata kesimleri, qullanma qılavuzları, qanunlar.
- *Yıldızlıq*: bağlı yıldızlar kibi hafızalar (etiketler, insanlar, proyektler), olarnı köre ve tüzete bilesiñiz.

## 4. His-duyğular ve ses (barısı yerli)
- Eşitüv: diktovka ve toplantı transkriptleri içün whisper.cpp.
- Soylev: interfeys tiline köre Piper yaki sistema sesi.
- Körüv: resim qabul etken modeller (colibri qaysılarını sanalay), ve qağıt skanları ile
  fotoları içün OCR (Tesseract), ve talap boyunca kamera yaki ekran körüntisi.
- Yaratuv: resimler içün colibri vasıtasınen Qwen-Image, ComfyUI yaki Stable Diffusion; audio ve video aletleri
  çıqqan sayın.

## 5. Çoq aqıl
- **Duel**: *siz içün* qaysı modelniñ eñ yahşı olğanını bilmek içün Elo ile kör A/B.
- **Şura**: bir qaç model cevap bere, hakem model olarnı birleştire ve añlaşmazlıqnı işaretley.
- **Yollayıcı**: oñay sualler içün kiçik tez model, qıyın olğanlar içün büyügi; qarar
  modeli tarafından saylana (colibri Laya, GLiNER2.5-Decide, Clef'ni ber).
- **İhtisaslılar**: kod, tercime, körüv; er biri özbaşına saylana, er biri almaştırıla bile.

## 6. Doğrulıq: modelge özüni tekşertmek
- Onıñ yazğan Python'nı qum qutusında çalıştır ve aqiqiy çıqtını köster.
- Onıñ yaratqan kodı içün birim sınavları, teklif etilmezden evel çalıştırıla.
- Öz-tutarlılıq (eki kere sora, qıyasla), aqiqatlar içün talap etilgen çeşmeler, "çeşmelerñi köster"
  almaştırğıçı ve (LocalMind'taki kibi) ışanç aralıqlı kiçik bir qıyma sistemasi.

## 7. Agentler ve avtomatizatsiyalar
Tetikleyiciler ile saqlanğan adım zincirleri (oqu, sora, tekşer, saqla, bildir): qol ile, cedvel boyunca,
papka deñişkende, webhook kelgende. Şablonlar: sabah toplamı, kelgen poçta ayırıv taslağı,
depositoriy közcisi, toplantı notları, tedqiqat qısqası, afta tenqidi. Er adım öz seviyesini köstere.

## 8. Cihazlar ve fizik dünya (soñ ve eñ diqqatlı)
Home Assistant, MQTT, ardışıq cihazlar, 3D yazdırğıçlar, kameralar. Kelişken olaraq yalıñız oquv; areketler
izin cedveli vasıtasınen; qulüpler, signalizatsiya yaki emniyet içün ehemiyetli er şey aslâ.

## 9. Bir qaç kompyuter, bir beyin
Modelni ev ağı içinde paylaş (küçlü PC hızmet ete, dizüstü onı qullana), promptlarnı, 
hafızanı ve ayarlarnı maşinalar arasında sinhronizatsiya et (şifrelengen, tenden-tenge, bulutsız),
ve motor destekley yerde işni GPU'lar arasında bölüştir.

## 10. Onı zahmetsiz yap
Aparatqa köre model saylağan ilk-çalıştırma qılavuzı, beş töşmeli *Simple mode*, katalogdan bir basuvlı
bağlantılar, "bununla ne yapabilirim?" teklifleri, körüngen "model şimdi neni köre" paneli
ve er şey sekiz tilde.

## İş tertibi
1. Papkalar ve büyük dosyeler, prompt kütüphanesi, cevap üslüpleri (bitti).
2. Onlayn erişim, GitHub/GitLab/Gitea/web saifeleri, katalog (devam ete).
3. Tasdıq kartları, teftiş jurnalı, büdcelar (emniyet çerçevesi).
4. Webhook'lar ve bildirüvlerle avtomatizatsiyalar.
5. Duel, şura, yollayıcı.
6. Model içün aletler, soñra MCP client.
7. İndeks ve hafıza, ses ve OCR.
8. Cihazlar, bir qaç maşina.

Vaad etilmegen: bu yerdeki eç bir şey alet çağırışlı aqiqiy colibri motorlarında şimdiye qadar
sınalmağan, ve er tışqı hızmet zamanında öz API'sini deñiştire; katalogda "planned" olaraq işaretlengen yazılar
plandır, imkân degil.
