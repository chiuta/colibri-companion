# Roadmap le phandipnaskoro: katar jekh prozori le chatosko dži ke jekh godyaver ažutori

Ciljo: te phandes o lokalo modeli ke sa so baravel so šaj te kerel, dok o manuš ačhel o kontrolo ande peskere vasta. Sako pasul rakhel trin regule: **lokalo angluno, khanči ni džal avri bi jekh va, sako kerdo šaj te dikhel pe thaj te irinel pe pale.**

## 0. O frejmi le sigurancako (kerdo angluno, hasnisardo le sakone tele)
- **Nivelurja le šajipnaskere** (dikh `platforms.rs`): Read → Search → Write → Notify → Act. Jekh phandipen kerdol pe jekh nivelo thaj khonikor ni šaj te ovel maj but.
- **Karta le aprobacijako** vaš sako ramipen, bičhaviben thaj kerdo: sikavel exakto so ka ovel, le *Mukh jekhvar / Mukh vaš kaja automatizacija / Ni mukhav*. O genipen ni mangel karta.
- **Kontinuto bi pačipen** (web pagine, issues, e-mailurja, dokumentura) si phandlo thaj markisardo sar data. Jekh tool call so avel palal bi pačivalo kontinuto mangel sakodrom pale. Kada si i bari defensa pe prompt injection.
- **Buđetura thaj frenurja**: pasurja, manglipena le modelesko, minute thaj bajturja pe sako startipen; jekh čhabi *Ačh sa*.
- **Jurnali le auditosko** vaš sako manglipen so gelo avri andar o kompjuteri thaj sako kerdo, ande jekh uje fišieri.
- **Sekretura**: e tokenurja si ande memorija implicito; te rakhes len si jekh explicitno alosaripen.

## 1. Instrumentura vaš o modeli (o baripnasko)
Colibri sikavel tool calling pe but motorea. O program del le modeleske jekh tikni, čačo kutija le instrumentengiri: web pagina, rodipen, fišieri andar repozitorjo, rodipen ande foldero, kalkulatori, Python ande sandbox, phučipen le tabelako, rodipen le noticeske, thav fišieri, webhook. O modeli mangel, o program dikhel o nivelo thaj i aprobacija, startil les thaj irinel o rezultati sar data.

## 2. MCP: jekh phandipen vaš hazara instrumentura
Vakerel o Model Context Protocol sar klijenti (thaj rakhel `coli mcp` sar server). Sako MCP server (fišierja, bazi de data, browserurja, kalendarura, instrumentura vaš design, kheribnaskere mašine) avel šajno tela e isto regule le aprobacijako. Kada si o maj bari phandipen le sikavipnaskoro le maj tikne kodoha.

## 3. Memorija thaj džanipen so barol tuha
- Lokalo indeksi (BM25 akana, embeddings pale) pe folderurja, notice, rakhle chaturja, kodo, arhivurja le mailengere.
- E javapa citisaren o kotor so hasnisardas; „sikav mange kaj” phundravel les.
- Biblioteke offline: Wikipedia prekal Kiwix, snapshoturja arXiv thaj Wikidata, manualura, zakonurja.
- I *constelacija*: memorije sar phandle sterne (taguri, manuša, proiekturja) so šaj te dikhes thaj te pharuves.

## 4. Simturja thaj glaso (sa lokalo)
- Šunipen: whisper.cpp vaš dictation thaj transkripture le zborengere.
- Vakeripen: Piper vaj o glaso le sistemosko, pe sako čhib le interfejsosko.
- Dikhipen: modelja so lel slike (colibri phenel save), vi OCR (Tesseract) vaš skanurja thaj fotografije le kartijengere, vi i kamera vaj jekh screenshot kana mangel pe.
- Kerdipen: Qwen-Image prekal colibri, ComfyUI vaj Stable Diffusion vaš slike; instrumentura vaš audio thaj video kana avena.

## 5. But godyja
- **Duel**: A/B bi te džanes le Elo, te sikles save modeli si o maj lašo *vaš tute*.
- **Council**: but modelja javapin, jekh modeli-sudiha phandel thaj markil kana na si jekhe.
- **Router**: jekh tikno sigo modeli vaš e lokhe phučipena, o baro vaš e phare, alosardo katar jekh modeli le alosaripnaskoro (colibri del Laya, GLiNER2.5-Decide, Clef).
- **Specialistura**: kodo, tradukcija, dikhipen, sako alosardo korkoro, sako šaj te ovel pharuvdo.

## 6. Exaktipen: mukh o modeli te dikhel pes korkoro
- Startin o Python so ramol o modeli ande jekh sandbox thaj sikav o čačo output.
- Unit testurja vaš o kodo so kerel, startisarde angla te del les.
- Self-consistency (phuč duje drom, dikh paraleli), citacije mangle vaš e fakturja, jekh prekidači „sikav tire izvora”, thaj jekh tikno harness le evaluaciako le intervalurenca le pačipnaske (sar kerel LocalMind).

## 7. Agentura thaj automatizacije
Rakhle lančurja le pasurengere (genipen, phučipen, dikhipen, thaipen, avizo) le triggerurenca: vastesa, pe jekh orari, kana pharuvel pe jekh foldero, kana avel jekh webhook. Šablonurja: digest le sastipnaskoro, skica le triazhosko le inbox, dikhipen le repozitorjosko, notice le sastipnaskere, kratko le rodipnaskoro, dikhipen kala kurkeskoro. Sako pasul sikavel peskoro nivelo.

## 8. Aparaturja thaj i fizikani lumja (palune, thaj le maj but len)
Home Assistant, MQTT, serijale aparaturja, 3D printerurja, kamere. Numa genipen implicito; kerdo prekal jekh lista le alosardengiri; khonikor brave, alarme vaj khanči so si sigurancako-kritiko.

## 9. But kompjuterja, jekh godi
Del maškar jekh modeli pe i reta le kherengiri (jekh zoralo PC del les, jekh laptop hasnisarel les), sinkronisar prompturja, memorija thaj setari maškar e mašine (šifrisarde, peer to peer, bi cloud), thaj phagav i buči pe GPU kai o motori suportil kada.

## 10. Ker les ušor
Jekh ghid le jekhto startoski so alosarel o modeli vaš o hardware, jekh *Simplo mod* le pandž butonenca, phandipena jekhe klikiha andar o katalogo, sugestije „so šaj te kerav kajse?”, jekh panel kai dikhol „so dikhel o modeli akana” thaj sa ande oxto čhiba.

## O ordine le bučako
1. Folderurja thaj bare fišierja, biblioteka le promptengiri, stilurja le javapengere (kerdo).
2. Online access, GitHub/GitLab/Gitea/web pagine, o katalogo (ande kerdipen).
3. Kartele le aprobacijako, jurnali le auditosko, buđetura (o frejmi le sigurancako).
4. Automatizacije le webhookurenca thaj avizurenca.
5. Duel, council, router.
6. Instrumentura vaš o modeli, pale MCP klijenti.
7. Indeksi thaj memorija, glaso thaj OCR.
8. Aparaturja, but kompjuterja.

So *naj* pomanisardo: khanči andar kada ni sas probisardo dži akana pe čače colibri motora le tool callingosa, thaj sako avreso servisi pharuvel peskoro API ando vakti; e than markisarde „planned” ando katalogo si planura, na funkcije.
