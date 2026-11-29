# Bağlantı yol haritası: sohbet penceresinden qabiliyetli yardımcığa

Maqsat: yerli modelni onıñ imkânlarını çoq kere artıra bilgen er şeyge bağlamaq, insan idarede qala. Er adım üç qaideni saqlay: **evel yerli, onaysız hiç bir şey çıqmay, er areket körünüp ve keri qaytarılıp ola.**

## 0. Qorçalav çerçevesi (evel yapıla, aşağıdaki er şey qullana)
- **İmkân seviyeleri** (`platforms.rs`’qa baqıñız): Read → Search → Write → Notify → Act. Bağlantı bir seviyede yaratıla ve ondan asla aşamay.
- Er yazuv, yollav ve areket içün **onay kartası**: tam ne olacağını köstere, *Allow once / Allow for this automation / Refuse* ile. Oquv içün kart kerek degil.
- **Işanılmağan mazmun** (veb sahifeler, issue’ler, e-poçtalar, hüjjetler) çerçevelene ve malümat olaraq etiketlene. Işanılmağan mazmundan soñra kelgen vasta çağırıvı daima yañıdan soray. Bu prompt injection’ğa qarşı esas qorçalav.
- **Büdcelar ve tormozlar**: er çalıştırıv içün adımlar, model çağırıvları, daqiqalar ve baytlar; bir *Stop everything* tuşu.
- Kompüterden çıqqan er istekniñ ve yapılğan er areketniñ adiy faylda **audit jurnalı**.
- **Sırlar**: tokenler kendi ayarda bellekte yaşay; olarnı saqlamaq açıq bir saylav.

## 1. Model içün vastalar (çoqaltıcı)
Colibri vasta çağırıvını çoq motorda açıq ete. Programma modelge kiçik, dürüst bir alet qutusı teklif ete: veb sahife, izlev, repozitoriya faylı, papka izlevi, kalkulyator, sandbox’ta Python, tablo sorğusı, nota izlevi, fayl saqlav, webhook. Model soray, programma seviyeni ve onayını teşkere, çalıştıra ve netijeni malümat olaraq qaytara.

## 2. MCP: binlerce vasta içün bir fiş
Model Context Protocol’nı client olaraq söyleñiz (ve `coli mcp`’ni server olaraq saqlañız). Er MCP serveri (fayllar, malümat bazaları, brauzerler, taqvimler, dizayn vastaları, ev aygıtları) aynı onay qaideleri altında qullanışlı ola. Bu eñ az kod ile erişimde eñ büyük sıçrav.

## 3. Siz ile birge büyüyen bellek ve bilgi
- Papkalar, notalar, saqlanğan sohbetler, kod, poçta arhivleri üzerinde yerli indeks (şimdi BM25, soñra embeddings).
- Cevaplar qullanğan parçanı atıf eter; "köster nerede" onı aça.
- Oflayn kitaphaneler: Kiwix arqalı Wikipedia, arXiv ve Wikidata snapshot’ları, qullanmalar, qanunlar.
- *Yıldız topluğı*: bağlı yıldızlar (etiketler, insanlar, proyektler) olaraq körüp tüzetebilgen xatireler.

## 4. His ve ses (er şey yerli)
- İşitüv: diktovka ve toplantı transkriptleri içün whisper.cpp.
- Söylev: interfeys tiline köre Piper yaki sistema sesi.
- Körüv: resim qabul etken modeller (colibri qaysılarını köstere), ayrıca skanlar ve qağıt fotoları içün OCR (Tesseract), ve istek ile kamera yaki ekran körünişi.
- Yaratmaq: resimler içün colibri arqalı Qwen-Image, ComfyUI yaki Stable Diffusion; ses ve video vastaları peyda olğanda.

## 5. Çoq aqıl
- **Düel**: Elo ile köre A/B, qaysı model *siz içün* eñ yahşı olğanını bilmek içün.
- **Şura**: bir qaç model cevap bere, hakem model birleştire ve uyğunsızlıqnı işaretley.
- **Yönelticisi**: kolay sualler içün kiçik tez model, qıyın içün büyük model, qarar modeli ile saylanıla (colibri Laya, GLiNER2.5-Decide, Clef ile kele).
- **İhtisaslılar**: kod, tercime, körüv, er biri avtomatik saylana, er biri deñiştirile bile.

## 6. Tamlıq: model özünü teşkerisin
- Yazğan Python’nı sandbox’ta çalıştırıñız ve real çıqışnı körsetiñiz.
- Ürettigi kod içün unit sınaqlar, teklif etilmezden evel çalıştırıla.
- Öz-öziyle uyğunlıq (eki kere sor, qıyasla), faktlar içün atıflar şart, "menbalarıñıznı köster" şalteri, ve ışanç aralıqlı kiçik değerlendirme sistemı (LocalMind’deki kibi).

## 7. Agentler ve avtomatikleştirmeler
Tetikleyicilerli saqlanğan adım zincirleri (oqu, sor, teşker, saqla, haber ber): elle, cedvel ile, papka deñişkende, webhook kelgende. Şablonlar: sabaa dayjesti, poçta saralav taslağı, repozitoriya közetüvcisi, toplantı notaları, tedqiqat hulâsası, afta tenqidi. Er adım öz seviyesini köstere.

## 8. Aygıtlar ve fizik dünya (soñqı ve eñ ihtiyatlı)
Home Assistant, MQTT, serial aygıtlar, 3D yazıcılar, kameralar. Kendi ayarda yalñız oqumaq; areketler izin listesi arqalı; asla qıfıllar, signalizatsiya yaki qorqunçsızlıqnı ilgilendirgen er şey degil.

## 9. Bir qaç kompüter, bir beyin
Modelni ev tarmağında paylaşmaq (qudretli PC hızmet ete, noutbuk qullana), promptlarnı, belleknı ve sazlamalarnı maşinalar arasında senkronlamaq (şifrelengen, peer to peer, bulutsız) ve motor destekley bilgen yerde işni GPU’lar arasında bölmek.

## 10. Er şeyni yengil yapmaq
Aparatqa köre model saylağan ilk çalıştırıv rehberi, beş düymeli *Simple mode*, katalogtan bir basuv ile bağlantılar, "bu ile ne yapabilirim?" teklifleri, körüne bilgen "model şimdi ne köre" paneli, ve er şey sekiz tilde.

## İş sırası
1. Papkalar ve büyük fayllar, prompt kitaphanesi, cevap üslüpleri (yapıldı).
2. Onlayn erişim, GitHub/GitLab/Gitea/veb sahifeler, katalog (devam ete).
3. Onay kartaları, audit jurnalı, büdcelar (qorçalav çerçevesi).
4. Webhooklar ve bildirimler ile avtomatikleştirmeler.
5. Düel, şura, yönelticisi.
6. Model içün vastalar, soñra MCP client.
7. İndeks ve bellek, ses ve OCR.
8. Aygıtlar, çoq maşina.

Neler vaat etilmey: bunıñ hiç biri alâ vasta çağırıvı bar real colibri motorlarında sınalmadı, ve er tış hızmet vaqıt ile öz API’sini deñiştire; katalogta "planned" olaraq işaretlengen yazuvlar plan, imkân degil.
