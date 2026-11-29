# Plani i ndërlidhjes: nga një dritare bisede te një asistent i aftë

Qëllimi: ta lidhim modelin lokal me gjithçka që shumëfishon atë që mund të bëjë, ndërsa personi mbetet në kontroll. Çdo hap ruan tri rregulla: **fillimisht lokalisht, asgjë nuk del pa një po, çdo veprim mund të shihet dhe të zhbëhet.**

## 0. Kuadri i sigurisë (ndërtohet i pari, përdoret nga gjithçka më poshtë)
- **Nivele aftësish** (shih `platforms.rs`): Read → Search → Write → Notify → Act. Një lidhje krijohet në një nivel dhe nuk mund ta kalojë kurrë.
- **Kartë miratimi** për çdo shkrim, dërgim dhe veprim: tregon saktësisht çfarë do të ndodhë, me *Allow once / Allow for this automation / Refuse*. Leximi nuk kërkon kartë.
- **Përmbajtja e pabesueshme** (faqe uebi, issues, e-mailet, dokumentet) rrethohet dhe etiketohet si e dhënë. Një thirrje mjeti që vijon pas përmbajtjes së pabesueshme pyet përsëri gjithmonë. Kjo është mbrojtja kryesore kundër prompt injection.
- **Buxhete dhe frena**: hapa, thirrje modeli, minuta dhe bajte për çdo ekzekutim; një çelës *Stop everything*.
- **Ditar auditimi** i çdo kërkese që la kompjuterin dhe i çdo veprimi të ndërmarrë, në një skedar të thjeshtë.
- **Sekretet**: tokenët jetojnë në memorie si parazgjedhje; ruajtja e tyre është një zgjedhje e qartë.

## 1. Mjete për modelin (shumëfishuesi)
Colibri ofron thirrje mjetesh në shumicën e motorëve. Programi i ofron modelit një kuti të vogël e të ndershme mjetesh: faqe uebi, kërkim, skedar depoje, kërkim në dosje, makinë llogaritëse, Python në një sandbox, pyetje tabele, kërkim shënimesh, ruajtje skedari, webhook. Modeli kërkon, programi kontrollon nivelin dhe miratimin, e ekzekuton dhe kthen rezultatin si të dhënë.

## 2. MCP: një prizë për mijëra mjete
Flit Model Context Protocol si klient (dhe mbaj `coli mcp` si server). Çdo server MCP (skedarë, baza të dhënash, shfletues, kalendarë, mjete dizajni, pajisje shtëpie) bëhet i disponueshëm nën të njëjtat rregulla miratimi. Ky është kërcimi më i madh i shtrirjes me më pak kod.

## 3. Kujtesë dhe dije që rriten me ty
- Indeks lokal (BM25 tani, embeddings më vonë) mbi dosje, shënime, biseda të ruajtura, kod, arkiva postash.
- Përgjigjet citojnë pasazhin që përdorën; „më trego ku“ e hap.
- Biblioteka offline: Wikipedia nëpërmjet Kiwix, kopje të arXiv dhe Wikidata, manuale, ligje.
- *Yjësia*: kujtime si yje të lidhur (etiketa, persona, projekte) që mund t’i shohësh dhe t’i ndryshosh.

## 4. Shqisat dhe zëri (të gjitha lokale)
- Dëgjimi: whisper.cpp për diktim dhe transkriptime takimesh.
- Të folurit: Piper ose zëri i sistemit, sipas gjuhës së ndërfaqes.
- Të parit: modele që pranojnë imazhe (colibri liston cilat), plus OCR (Tesseract) për skanime dhe foto të letrës, plus kamera ose një pamje ekrani sipas kërkesës.
- Krijimi: Qwen-Image nëpërmjet colibri, ComfyUI ose Stable Diffusion për imazhe; mjete audio dhe video sapo shfaqen.

## 5. Shumë mendje
- **Duel**: A/B pa dijeni me Elo, për të mësuar cili model është më i miri *për ty*.
- **Këshill**: disa modele përgjigjen, një model gjykatës i bashkon dhe shënon mospërputhjet.
- **Ruter**: një model i vogël e i shpejtë për pyetje të lehta, ai i madhi për të vështirat, i zgjedhur nga një model vendimi (colibri përfshin Laya, GLiNER2.5-Decide, Clef).
- **Specialistë**: kod, përkthim, shikim, secili i zgjedhur automatikisht, secili i zëvendësueshëm.

## 6. Saktësia: lëre modelin të kontrollojë veten
- Ekzekuto në një sandbox Python-in që shkruan dhe trego daljen reale.
- Teste njësie për kodin që prodhon, të ekzekutuara para se të ofrohet.
- Vetëpërputhshmëri (pyet dy herë, krahaso), citime të detyrueshme për fakte, një çelës „trego burimet“, dhe një mjet i vogël vlerësimi me intervale besimi (si LocalMind).

## 7. Agjentë dhe automatizime
Zinxhirë hapash të ruajtur (lexo, pyet, kontrollo, ruaj, njofto) me nxitës: me dorë, sipas një orari, kur ndryshon një dosje, kur mbërrin një webhook. Shabllone: përmbledhje e mëngjesit, draft renditjeje e kutisë postare, vëzhgues depoje, shënime takimi, përmbledhje kërkimi, rishikim javor. Çdo hap tregon nivelin e tij.

## 8. Pajisjet dhe bota fizike (e fundit, dhe më e kujdesshmja)
Home Assistant, MQTT, pajisje serike, printera 3D, kamera. Vetëm lexim si parazgjedhje; veprime nëpërmjet një liste të lejuar; kurrë çelësa, alarme ose çdo gjë kritike për sigurinë.

## 9. Disa kompjuterë, një tru
Ndaj një model nëpër rrjetin e shtëpisë (një PC i fuqishëm shërben, një laptop e përdor), sinkronizo kërkesat, kujtesën dhe cilësimet mes makinave (të enkriptuara, peer to peer, pa re kompjuterike), dhe ndaj punën nëpër GPU ku e mbështet motori.

## 10. Bëje pa mundim
Udhëzues për nisjen e parë që zgjedh një model për harduerin, një *Simple mode* me pesë butona, lidhje me një klik nga katalogu, sugjerime „çfarë mund të bëj me këtë?“, një panel i dukshëm „çfarë mund të shohë modeli tani“, dhe gjithçka në tetë gjuhë.

## Rendi i punës
1. Dosje dhe skedarë të mëdhenj, bibliotekë kërkesash, stile përgjigjesh (e bërë).
2. Qasje online, GitHub/GitLab/Gitea/faqe uebi, katalogu (në vazhdim).
3. Karta miratimi, ditar auditimi, buxhete (kuadri i sigurisë).
4. Automatizime me webhooks dhe njoftime.
5. Duel, këshill, ruter.
6. Mjete për modelin, pastaj klient MCP.
7. Indeks dhe kujtesë, zë dhe OCR.
8. Pajisje, shumë makina.

Çfarë *nuk* premtohet: asgjë këtu nuk është provuar ende me motorë realë colibri me thirrje mjetesh, dhe çdo shërbim i jashtëm e ndryshon API-n me kohën; hyrjet e shënuara „planned“ në katalog janë plane, jo veçori.
