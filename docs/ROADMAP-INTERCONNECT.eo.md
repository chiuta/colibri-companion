# Itinero de interkonektado: de babila fenestro al kapabla asistanto

Celo: konekti la lokan modelon al ĉio, kio multobligas ĝiajn kapablojn, dum la homo
restas ĉe la stirilo. Ĉiu paŝo observas tri regulojn: **loka unue, nenio foriras sen jes,
ĉiu ago povas esti vidata kaj malfarata.**

## 0. La sekureca kadro (konstruita unue, uzata de ĉio sube)
- **Kapablaj niveloj** (vidu `platforms.rs`): Read → Search → Write → Notify → Act. Konekto
  estas kreata je unu nivelo kaj neniam povas superi ĝin.
- **Aprobkarto** por ĉiu skribo, sendo kaj ago: montras ĝuste kio okazos, kun
  *Allow once / Allow for this automation / Refuse*. Legado ne bezonas karton.
- **Nefidinda enhavo** (retpaĝoj, problemoj, retpoŝtoj, dokumentoj) estas barita kaj etikedita kiel datumoj.
  Voko de ilo, kiu sekvas nefidindan enhavon, ĉiam demandas denove. Tio estas la ĉefa defendo kontraŭ
  prompta injekto.
- **Buĝetoj kaj bremsoj**: paŝoj, modelaj vokoj, minutoj kaj bajtoj por ruligo; unu klavo *Stop everything*.
- **Revizia protokolo** de ĉiu peto, kiu forlasis la komputilon, kaj de ĉiu farita ago, en simpla dosiero.
- **Sekretoj**: ĵetonoj loĝas en memoro defaŭlte; konservi ilin estas eksplicita elekto.

## 1. Iloj por la modelo (la multobligilo)
Colibri elmontras vokon de iloj ĉe la plej multaj motoroj. La programo proponas al la modelo malgrandan, honestan ilarkeston:
retpaĝo, serĉo, deponeja dosiero, dosierujserĉo, kalkulilo, Python en sablokesto, tabela demando,
nota serĉo, konservo de dosiero, webhook. La modelo petas, la programo kontrolas nivelon kaj aprobon, ruligas ĝin
kaj redonas la rezulton kiel datumojn.

## 2. MCP: unu ŝtopilo por miloj da iloj
Paroli la Model Context Protocol kiel kliento (kaj teni `coli mcp` kiel servilon). Ĉiu MCP-servilo
(dosieroj, datumbazoj, retumiloj, kalendaroj, dezajnaj iloj, hejmaj aparatoj) fariĝas havebla sub la
samaj aprobaj reguloj. Tio estas la plej granda salto de atingo per la plej malmulta kodo.

## 3. Memoro kaj scio, kiuj kreskas kun vi
- Loka indekso (BM25 nun, enkonstruoj pli poste) super dosierujoj, notoj, konservitaj konversacioj, kodo, retpoŝtaj arĥivoj.
- Respondoj citas la trairejon, kiun ili uzis; "montru al mi kie" malfermas ĝin.
- Senretaj bibliotekoj: Vikipedio per Kiwix, momentaj kopioj de arXiv kaj Wikidata, manlibroj, leĝoj.
- La *konstelacio*: memoroj kiel ligitaj steloj (etikedoj, homoj, projektoj), kiujn vi povas vidi kaj redakti.

## 4. Sentoj kaj voĉo (ĉio loka)
- Aŭdo: whisper.cpp por diktado kaj transskriboj de kunvenoj.
- Parolo: Piper aŭ la sistema voĉo, laŭ lingvo de la interfaco.
- Vido: modeloj, kiuj akceptas bildojn (colibri listigas kiuj), plus OCR (Tesseract) por skanaĵoj kaj
  fotoj de papero, plus la fotilo aŭ ekrankopio laŭpete.
- Farado: Qwen-Image per colibri, ComfyUI aŭ Stable Diffusion por bildoj; aŭdaj kaj videaj iloj
  kiam ili aperos.

## 5. Multaj mensoj
- **Duelo**: blinda A/B kun Elo, por lerni, kiu modelo estas plej bona *por vi*.
- **Konsilantaro**: pluraj modeloj respondas, juĝa modelo kunfandas kaj signalas malakordon.
- **Direktilo**: eta rapida modelo por facilaj demandoj, la granda por malfacilaj, elektita de
  decida modelo (colibri liveras Laya, GLiNER2.5-Decide, Clef).
- **Specialistoj**: kodo, traduko, vido, ĉiu elektita aŭtomate, ĉiu anstataŭigebla.

## 6. Ekzakteco: lasi la modelon kontroli sin mem
- Ruli la Python-on, kiun ĝi skribas, en sablokesto kaj montri la realan eligon.
- Unuotestoj por kodo, kiun ĝi produktas, ruligitaj antaŭ ol ĝi estas proponata.
- Mem-konsekvenco (demandi dufoje, kompari), citaĵoj postulataj por faktoj, ŝaltilo "montru viajn fontojn",
  kaj eta taksa ilaro kun konfidaj intervaloj (kiel faras LocalMind).

## 7. Agentoj kaj aŭtomatigoj
Konservitaj ĉenoj de paŝoj (legi, demandi, kontroli, konservi, sciigi) kun ekfunkciigiloj: permane, laŭ horaro,
kiam dosierujo ŝanĝiĝas, kiam webhook alvenas. Ŝablonoj: matena resumo, malneto de enirkesta ordigo,
deponeja observanto, kunvenaj notoj, esplora resumo, semajna reviziado. Ĉiu paŝo montras sian nivelon.

## 8. Aparatoj kaj la fizika mondo (laste, kaj plej zorge)
Home Assistant, MQTT, seriaj aparatoj, 3D-presiloj, fotiloj. Nur legebla defaŭlte; agoj per
permesa listo; neniam seruroj, alarmoj aŭ io kritika por sekureco.

## 9. Pluraj komputiloj, unu cerbo
Dividi modelon tra la hejma reto (forta komputilo servas, tekokomputilo uzas ĝin), sinkronigi promptojn,
memoron kaj agordojn inter maŝinoj (ĉifrite, samranke, sen nubo), kaj disdividi laboron inter
GPU-oj kie la motoro tion subtenas.

## 10. Fari ĝin senpena
Unuafoja gvidilo, kiu elektas modelon por la aparataro, *Simple mode* kun kvin butonoj, unuklakaj
konektoj el la katalogo, sugestoj "kion mi povas fari per ĉi tio?", videbla panelo "kion la modelo
povas vidi nun", kaj ĉio en ok lingvoj.

## Ordo de laboro
1. Dosierujoj kaj grandaj dosieroj, prompta biblioteko, respondaj stiloj (farite).
2. Reta aliro, GitHub/GitLab/Gitea/retpaĝoj, la katalogo (en progreso).
3. Aprobkartoj, revizia protokolo, buĝetoj (la sekureca kadro).
4. Aŭtomatigoj kun webhooks kaj sciigoj.
5. Duelo, konsilantaro, direktilo.
6. Iloj por la modelo, poste MCP-kliento.
7. Indekso kaj memoro, voĉo kaj OCR.
8. Aparatoj, pluraj maŝinoj.

Kio **ne** estas promesita: nenio ĉi tie ankoraŭ estis provita kontraŭ realaj motoroj de colibri kun voko de iloj,
kaj ĉiu ekstera servo ŝanĝas sian API kun la tempo; eroj markitaj "planned" en la
katalogo estas planoj, ne funkcioj.
