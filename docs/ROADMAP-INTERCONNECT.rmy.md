# Roadmap le phandlipeskoro: katar jekh chat prozoro dži ke jekh ašado ažutitori

Goal: te phandel o lokalo model le sa so bariarel so šaj te kerel, thaj o manuš te ačhel o kontrolo. Sako than ačhavel e trin rukhe: **o lokalo sas o angluno, khanči na džal avri bi jekh va, sako kerdo šaj te dikhelpe thaj te pale ćhelpe.**

## 0. O siguranca frame (kerdo angluno, folosime katar sa so avel tele)
- **Capability levels** (dikh `platforms.rs`): Read → Search → Write → Notify → Act. Jekh phandlipe si kerdo pe jekh level thaj ni kana na šaj te nakhel les.
- **Approval card** pala sako write, send thaj kerdo: sikavel ćaćes so ka kerelpe, le *Allow once / Allow for this automation / Refuse*-sa. O genibe na kamel card.
- **Untrusted content** (web phurde, issue-ura, e-mailura, lilvara) si phandlo andre thaj markime sar data. Jekh tool call save avel pala untrusted content sagda pučel pale. Kado si o bari arakhiben pala prompt injection.
- **Budgets thaj brakes**: stepi, model calls, minutura thaj bytes pala sako ćelipe; jekh tasta *Stop everything*.
- **Audit log** pala sako rodipe save gelo avri katar o kompjutero thaj sako kerdo, ande jekh sade fișieri.
- **Secrets**: e tokenura ačhen ando memorie kana na ginavel khanči; te thoves len si jekh ćerto alosaripe.

## 1. Instrumentura le modeleske (o multiplikatori)
Colibri sikavel tool calling pe but motori. O program del le modeleske jekh tikni, ćaći kutija instrumentongiri:
web phurd, rodipe, fișieri katar repozitorio, rodipe ande dosar, kalkulatori, Python ande sandbox, rodipe ande tabela,
rodipe ande notici, thovipe fișierosko, webhook. O model mangel, o program dikhel e level thaj e approval, ćelel les,
thaj del e rezultato sar data.

## 2. MCP: jekh phandlo pala hazaria instrumentura
Te vorbil o Model Context Protocol sar client (thaj ačhavel `coli mcp` sar serveri). Sako MCP serveri
(fișierura, databazi, browseri, kalendara, design instrumentura, kheresće devajsa) avel dikhlo pe e isti
approval rukhe. Kado si o jekh maj bari kudipe ando dosipe le maj tikne kodoske.

## 3. Memorie thaj džanipe save barjon tusa
- Lokalo index (BM25 akana, embeddings maj palal) pe dosarura, notici, thode chat-ura, kodo, mail arhivi.
- E rezpoze cițin e kotor save lelas; "sikav mange kaj" putrel les.
- Offline biblioteki: Wikipedia prin Kiwix, arXiv thaj Wikidata snapshots, manuali, zakonura.
- E *constellation*: memorii sar phandle steli (tag-ura, manuša, projekturi) save šaj te dikhes thaj te paruves.

## 4. Simtiri thaj glaso (sa lokalo)
- Šunibe: whisper.cpp pala dictation thaj transkriptia le maškarimaske.
- Vorbipe: Piper vaj o glaso le sistemoskoro, pala sako čhib le interfaseskiri.
- Dikhibe: modelura save lel fotografie (colibri phenel save), plus OCR (Tesseract) pala scan-ura thaj
  fotografie le lilvaresko, plus e kamera vaj jekh screenshot kana si mangle.
- Kerdo: Qwen-Image prin colibri, ComfyUI vaj Stable Diffusion pala fotografie; audio thaj video instrumentura
  sar avena.

## 5. But gindura
- **Duel**: blind A/B le Elo-sa, te džanes savo model si o maj lašo *pala tu*.
- **Council**: but modelura den rezposta, jekh judge model čhidel len thaj sikavel kaj na si jekh.
- **Router**: jekh tikno užo model pala e lokhe puči, o bari pala e zurale, alosardo katar jekh
  decision model (colibri anel Laya, GLiNER2.5-Decide, Clef).
- **Specialists**: kodo, prevodo, dikhibe, sako alosardo korkoro, sako šaj te paruvelpe.

## 6. Ćaćipe: mukh o model te dikhel korkoro
- Ćel e Python save ramol ande sandbox thaj sikav o ćaćo rezultato.
- Unit tests pala o kodo save kerel, ćelde angloda sar si dino.
- Self-consistency (pučes duvar, ćhines), citacie mangle pala faktura, jekh "sikav tire sursi"
  switch, thaj jekh tikno evaluation harness le confidence intervalenca (sar kerel LocalMind).

## 7. Agentura thaj automatizacie
Thode lanci le stepenge (genib, puč, dikh, thov, bičhal notificacia) le triggerenca: ando va, pala jekh programo,
kana paruvelpe jekh dosar, kana avel jekh webhook. Templaturi: dimineaćako digest, inbox triage draft,
repozitorioski dikhiben, notici katar e maškarimaske, research brief, kurkesko review. Sako step sikavel peskro level.

## 8. Lakhipa thaj e fizikani lumja (e angluni, thaj e maj ćiro ćaćipe)
Home Assistant, MQTT, serial lakhipa, 3D printeri, kameri. Numa genib kana na ginavel khanči; kerdo prin jekh allow-list;
ni kana e phandlipa, alarmi vaj khanči so si siguranca-kritiko.

## 9. But kompjutera, jekh godi
Te rodel jekh model pe e kheresći rjeta (jekh zuralo PC dol, jekh laptop folosinel), te sinhronizin promptura,
memorie thaj setingura maškar e mašini (kriptime, peer to peer, bi cloud), thaj te xalavel buti pe
GPU-ura kaj e motor kerel kodo.

## 10. Te kerel pes bi zor
Jekh angluno ćelo ghid save alosarel jekh model pala e hardware, jekh *Simple mode* le panč butonurenca, jekh klik
phandlipa katar o katalogo, sugestii "so šaj te kerav kadale?", jekh sikado panel "so dikhel o model akana", thaj sa ande oxto čhiba.

## Rendo le butjako
1. Dosarura thaj bare fișierura, biblioteka le promptengiri, stilura le rezpozengere (kerdo).
2. Online than, GitHub/GitLab/Gitea/web phurde, o katalogo (ande buti).
3. Approval cards, audit log, budgets (o siguranca frame).
4. Automatizacie le webhook-urenca thaj notificacie.
5. Duel, council, router.
6. Instrumentura le modeleske, atunči MCP client.
7. Index thaj memorie, glaso thaj OCR.
8. Lakhipa, but mašini.

So *na* si pheno: khanči adaj na si probime pe ćaće colibri motora le tool calling-esa
dži akana, thaj sako avrijal servisi paruvel peskro API maj palal; e rindura markime "planned" ando
katalogo si planuri, na funkcii.
