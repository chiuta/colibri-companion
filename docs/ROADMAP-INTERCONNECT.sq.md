# Udhërrëfyesi i ndërlidhjes: nga një dritare bisede te një asistent i aftë

Qëllimi: ta lidhim modelin lokal me çdo gjë që shumëfishon atë që mund të bëjë, ndërsa personi mbetet në krye. Çdo hap mban tri rregulla: **së pari lokalisht, asgjë nuk del pa një po, çdo veprim mund të shihet dhe zhbëhet.**

## 0. Kuadri i sigurisë (ndërtohet i pari, përdoret nga gjithçka më poshtë)
- **Nivelet e aftësive** (shih `platforms.rs`): Lexo → Kërko → Shkruaj → Njofto → Vepro. Një lidhje krijohet në një nivel dhe nuk mund ta kalojë kurrë.
- **Kartë miratimi** për çdo shkrim, dërgim dhe veprim: tregon saktësisht çfarë do të ndodhë, me *Lejo një herë / Lejo për këtë automatizim / Refuzo*. Leximi nuk kërkon kartë.
- **Përmbajtja e pabesuar** (faqe web, çështje, e-mail-e, dokumente) rrethohet dhe etiketohet si të dhëna. Një thirrje veglash që vjen pas përmbajtjes së pabesuar pyet gjithmonë sërish. Kjo është mbrojtja kryesore kundër prompt injection.
- **Buxhete dhe frena**: hapa, thirrje modeli, minuta dhe bajte për ekzekutim; një tast *Ndalo gjithçka*.
- **Regjistër auditimi** i çdo kërkese që ka dalë nga kompjuteri dhe i çdo veprimi të ndërmarrë, në një skedar të thjeshtë.
- **Sekretet**: tokenët rrinë në memorie si parazgjedhje; ruajtja e tyre është zgjedhje e qartë.

## 1. Vegla për modelin (shumëzuesi)
Colibri ekspozon thirrjen e veglave në shumicën e motorëve. Programi i ofron modelit një kuti të vogël dhe të ndershme veglash: faqe web, kërkim, skedar depoje, kërkim në dosje, kalkulator, Python në sandbox, pyetje tabele, kërkim shënimesh, ruaj skedar, webhook. Modeli kërkon, programi kontrollon nivelin dhe miratimin, e ekzekuton dhe e kthen rezultatin si të dhëna.

## 2. MCP: një prizë për mijëra vegla
Flitet Model Context Protocol si klient (dhe `coli mcp` mbahet si server). Çdo server MCP (skedarë, baza të dhënash, shfletues, kalendarë, vegla dizajni, pajisje shtëpie) bëhet i disponueshëm nën të njëjtat rregulla miratimi. Ky është kërcimi më i madh në shtrirje me më pak kod.

## 3. Kujtesë dhe dituri që rriten me ju
- Indeks lokal (BM25 tani, embedding-e më vonë) mbi dosje, shënime, biseda të ruajtura, kod, arkiva postash.
- Përgjigjet citojnë pasazhin që kanë përdorur; "më trego ku" e hap.
- Biblioteka jashtë linje: Wikipedia përmes Kiwix, fotografi të arXiv dhe Wikidata, manuale, ligje.
- *Yjësia*: kujtesat si yje të lidhur (etiketa, njerëz, projekte) që mund t'i shihni dhe redaktoni.

## 4. Shqisat dhe zëri (të gjitha lokale)
- Dëgjimi: whisper.cpp për diktim dhe transkriptime takimesh.
- Të folurit: Piper ose zëri i sistemit, sipas gjuhës së ndërfaqes.
- Të pamurit: modele që pranojnë fotografi (colibri liston cilat), plus OCR (Tesseract) për skanime dhe fotografi të letrës, plus kamera ose një pamje ekrani sipas kërkesës.
- Të bërit: Qwen-Image përmes colibri, ComfyUI ose Stable Diffusion për imazhe; vegla audio dhe video sapo shfaqen.

## 5. Shumë mendje
- **Duel**: A/B i verbër me Elo, për të mësuar cili model është më i miri *për ju*.
- **Këshill**: disa modele përgjigjen, një model gjykatës i bashkon dhe shënon mospërputhjet.
- **Router**: një model i vogël e i shpejtë për pyetjet e lehta, i madhi për të vështirat, i zgjedhur nga një model vendimi (colibri sjell Laya, GLiNER2.5-Decide, Clef).
- **Specialistë**: kod, përkthim, shikim, secili i zgjedhur automatikisht, secili i zëvendësueshëm.

## 6. Saktësia: le ta kontrollojë vetë modeli
- Ekzekutoni Python-in që shkruan në një sandbox dhe tregoni daljen e vërtetë.
- Teste njësie për kodin që prodhon, ekzekutuar para se të ofrohet.
- Vetëpërputhshmëri (pyet dy herë, krahaso), citime të detyrueshme për faktet, një çelës "tregoji burimet" dhe një mjet i vogël vlerësimi me intervale besimi (si LocalMind).

## 7. Agjentë dhe automatizime
Zinxhirë hapash të ruajtur (lexo, pyet, kontrollo, ruaj, njofto) me shkaktarë: me dorë, sipas orari, kur ndryshon një dosje, kur mbërrin një webhook. Shabllone: përmbledhje e mëngjesit, draft renditjeje e kutisë postare, vëzhgues depoje, shënime takimi, përmbledhje kërkimi, rishikim javor. Çdo hap tregon nivelin e vet.

## 8. Pajisjet dhe bota fizike (e fundit, dhe më me kujdes)
Home Assistant, MQTT, pajisje serike, printera 3D, kamera. Vetëm lexim si parazgjedhje; veprime përmes një liste të lejuar; kurrë çelësa, alarme apo çdo gjë kritike për sigurinë.

## 9. Disa kompjutera, një tru
Ndani një model nëpër rrjetin e shtëpisë (një PC i fuqishëm shërben, një laptop e përdor), sinkronizoni prompt-e, kujtesë dhe cilësime mes makinave (të enkriptuara, peer to peer, pa re) dhe ndani punën nëpër GPU ku motori e mbështet.

## 10. Bëjeni pa mundim
Udhëzues i nisjes së parë që zgjedh një model për harduerin, një *Mënyrë e thjeshtë* me pesë butona, lidhje me një klikim nga katalogu, sugjerime "çfarë mund të bëj me këtë?", një panel i dukshëm "çfarë mund të shohë modeli tani" dhe gjithçka në tetë gjuhë.

## Rendi i punës
1. Dosje dhe skedarë të mëdhenj, biblioteka prompt-esh, stile përgjigjesh (e kryer).
2. Qasje në internet, GitHub/GitLab/Gitea/faqe web, katalogu (në vazhdim).
3. Karta miratimi, regjistër auditimi, buxhete (kuadri i sigurisë).
4. Automatizime me webhook-e dhe njoftime.
5. Duel, këshill, router.
6. Vegla për modelin, pastaj klienti MCP.
7. Indeks dhe kujtesë, zë dhe OCR.
8. Pajisje, shumë makina.

Çfarë *nuk* premtohet: asgjë këtu nuk është testuar ende kundrejt motorëve real colibri me thirrje veglash, dhe çdo shërbim i jashtëm e ndryshon API-n me kohën; hyrjet e shënuara "planned" në katalog janë plane, jo veçori.
