# Interkonekta vojmapo: de babila fenestro al kapabla asistanto

Celo: konekti la lokan modelon al ĉio, kio multobligas ĝiajn kapablojn, dum la homo
restas ĉe la stirilo. Ĉiu paŝo tenas tri regulojn: **loke unue, nenio foriras sen jeso,
ĉiu ago povas esti vidata kaj malfarata.**

## 0. La sekureca kadro (konstruita unue, uzata de ĉio sube)
- **Kapablaj niveloj** (vidu `platforms.rs`): Legi → Serĉi → Skribi → Sciigi → Agi. Konekto
  estas kreita je unu nivelo kaj neniam povas superi ĝin.
- **Aprobkarto** por ĉiu skribo, sendo kaj ago: montras ĝuste kio okazos, kun
  *Permesi unufoje / Permesi por ĉi tiu aŭtomatigo / Rifuzi*. Legado ne bezonas karton.
- **Nefidinda enhavo** (TTT-paĝoj, issues, retpoŝtoj, dokumentoj) estas barita kaj etikedita kiel datumoj.
  Voko de ilo, kiu sekvas nefidindan enhavon, ĉiam demandas denove. Tio estas la ĉefa defendo kontraŭ
  prompt-injekto.
- **Buĝetoj kaj bremsoj**: paŝoj, modelaj vokoj, minutoj kaj bajtoj por rulado; unu ŝlosilo *Haltigi ĉion*.
- **Revizia protokolo** de ĉiu peto, kiu foriris de la komputilo, kaj ĉiu farita ago, en simpla dosiero.
- **Sekretoj**: ĵetonoj loĝas en memoro implicite; konservi ilin estas eksplicita elekto.

## 1. Iloj por la modelo (la multobligilo)
Colibri elmontras vokadon de iloj en la plej multaj motoroj. La programo proponas al la modelo malgrandan, honestan ilarkeston:
TTT-paĝo, serĉo, deponeja dosiero, serĉo en dosierujo, kalkulilo, Python en sablokesto, tabela demando,
serĉo en notoj, konservi dosieron, webhook. La modelo petas, la programo kontrolas nivelon kaj aprobon, rulas ĝin
kaj redonas la rezulton kiel datumojn.

## 2. MCP: unu konektilo por miloj da iloj
Paroli la Model Context Protocol kiel kliento (kaj teni `coli mcp` kiel servilo). Ĉiu MCP-servilo
(dosieroj, datumbazoj, retumiloj, kalendaroj, dezajnaj iloj, hejmaj aparatoj) fariĝas havebla sub la
samaj aprobaj reguloj. Tio estas la plej granda salto de atingo por la plej malmulte da kodo.

## 3. Memoro kaj scio, kiuj kreskas kun vi
- Loka indekso (BM25 nun, enkonstruoj poste) super dosierujoj, notoj, konservitaj babiloj, kodo, retpoŝtaj arkivoj.
- Respondoj citas la pasaĵon, kiun ili uzis; «montru al mi kie» malfermas ĝin.
- Senretaj bibliotekoj: Vikipedio per Kiwix, momentbildoj de arXiv kaj Wikidata, manlibroj, leĝoj.
- La *konstelacio*: memoroj kiel ligitaj steloj (etikedoj, homoj, projektoj), kiujn vi povas vidi kaj redakti.

## 4. Sensoj kaj voĉo (ĉio loka)
- Aŭdado: whisper.cpp por diktado kaj kunvenaj transskriboj.
- Parolado: Piper aŭ la sistema voĉo, laŭ lingvo de la interfaco.
- Vidado: modeloj, kiuj akceptas bildojn (colibri listigas kiuj), plie OCR (Tesseract) por skanaĵoj kaj
  fotoj de papero, plie la kamerao aŭ ekrankopio laŭpete.
- Farado: Qwen-Image per colibri, ComfyUI aŭ Stable Diffusion por bildoj; sonaj kaj videaj iloj
  kiam ili aperos.

## 5. Multaj mensoj
- **Duelo**: blinda A/B kun Elo, por ekscii, kiu modelo estas plej bona *por vi*.
- **Konsilantaro**: pluraj modeloj respondas, juĝa modelo kunfandas kaj signalas malkonsenton.
- **Vojigilo**: malgranda rapida modelo por facilaj demandoj, la granda por malfacilaj, elektita de
  decida modelo (colibri liveras Laya, GLiNER2.5-Decide, Clef).
- **Specialistoj**: kodo, tradukado, vidado, ĉiu elektita aŭtomate, ĉiu anstataŭigebla.

## 6. Ekzakteco: lasi la modelon kontroli sin mem
- Ruli la Python, kiun ĝi verkas, en sablokesto kaj montri la realan eligon.
- Unutestoj por kodo, kiun ĝi produktas, rulitaj antaŭ ol ĝi estas proponita.
- Mem-konsekvenco (demandi dufoje, kompari), citaĵoj postulataj por faktoj, ŝaltilo «montru viajn fontojn», kaj malgranda taksa ilaro kun konfidencaj intervaloj (kiel faras LocalMind).

## 7. Agentoj kaj aŭtomatigoj
Konservitaj ĉenoj de paŝoj (legi, demandi, kontroli, konservi, sciigi) kun ekigiloj: mane, laŭ horaro,
kiam dosierujo ŝanĝiĝas, kiam webhook alvenas. Ŝablonoj: matena resumo, malneto de enirkesta ordigo,
deponeja gardanto, kunvenaj notoj, esploraj resumoj, semajna revizio. Ĉiu paŝo montras sian nivelon.

## 8. Aparatoj kaj la fizika mondo (lasta, kaj plej singarda)
Home Assistant, MQTT, serie konektitaj aparatoj, 3D-presiloj, kameraoj. Nurlegeblaj implicite; agoj per
permesa listo; neniam seruroj, alarmoj aŭ io ajn sekureco-kritika.

## 9. Pluraj komputiloj, unu cerbo
Dividi modelon tra la hejma reto (forta PC servas, tekkomputilo uzas ĝin), sinkronigi promptojn,
memoron kaj agordojn inter maŝinoj (ĉifrite, samulo al samulo, sen nubo), kaj dividi laboron inter
GPU-oj, kie la motoro subtenas tion.

## 10. Fari ĝin senpena
Unuafoja gvidilo, kiu elektas modelon por la aparataro, *Simpla reĝimo* kun kvin butonoj, unu-alklakaj
konektoj el la katalogo, sugestoj «kion mi povas fari per ĉi tio?», videbla panelo «kion la modelo
povas vidi nun», kaj ĉio en ok lingvoj.

## Ordo de laboro
1. Dosierujoj kaj grandaj dosieroj, prompta biblioteko, respondaj stiloj (farite).
2. Reta aliro, GitHub/GitLab/Gitea/TTT-paĝoj, la katalogo (en progreso).
3. Aprobkartoj, revizia protokolo, buĝetoj (la sekureca kadro).
4. Aŭtomatigoj kun webhooks kaj sciigoj.
5. Duelo, konsilantaro, vojigilo.
6. Iloj por la modelo, poste MCP-kliento.
7. Indekso kaj memoro, voĉo kaj OCR.
8. Aparatoj, plurmaŝina uzo.

Kio *ne* estas promesita: nenio ĉi tie estis ankoraŭ provita kontraŭ realaj colibri-motoroj kun vokado de iloj,
kaj ĉiu ekstera servo ŝanĝas sian API kun la tempo; enskriboj markitaj «planned» en la
katalogo estas planoj, ne funkcioj.
