# Ndryshime sigurie dhe qëndrueshmërie

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Shqip**

Dokumente të tjera: [ENGINE.md](ENGINE.sq.md) · [QUICKSTART.md](QUICKSTART.sq.md)

Kjo faqe liston çfarë u gjet nga rishikimi kundërshtar i motorit dhe i `corbul`, dhe çfarë u bë për të, që të mund të gjykosh sa mund t’i besosh një veçorie. Është një listë ndreqjesh dhe kufizimesh, jo një certifikim sigurie: asgjë këtu nuk është audituar nga një palë e tretë.

## Serveri

- **Kërkesa nga faqe të tjera.** Thirrjet që ndryshojnë gjendjen kontrollojnë `Origin` dhe kërkojnë një `Content-Type` JSON, ndaj një faqe interneti që vizitoni nuk mund ta bëjë shfletuesin tuaj të dërgojë të dhëna te një `corbul serve` lokal. Shfletuesit lejohen vetëm nga origjinat që i listoni me `--cors`.
- **Rrugët e administrimit.** `/api/create`, `/api/delete`, `/models/load` dhe `/models/unload` kërkojnë tokenin kryesor. Mbajtësit e çelësave API mund t’i përdorin vetëm nëse e nisni serverin me `--allow-admin`.
- **Sekretet jashtë linjës së komandave.** `--token-file`, `--key-file`, `--receipt-key-file` dhe ndryshoret `CORBUL_TOKEN` e `CORBUL_MESH_KEY` i mbajnë sekretet jashtë listës së proceseve. `--token`, `--key` dhe `--receipt-key` të thjeshtë funksionojnë ende dhe janë të dukshëm për përdoruesit e tjerë të makinës.
- **Kufij burimesh.** `--max-kv` refuzon kërkesat që do ta bënin KV cache-in shumë të madh (parazgjedhja 8g); `--max-heavy` kufizon kërkesat e njëkohshme për tokenizim, shabllon dhe verifikim (parazgjedhja 4); kufijtë e shpeshtësisë nga `--keys-file` mbulojnë çdo rrugë që kërkon llogaritje; dekoduesi i trupit me copa është linear; `POST /v1/quotes/verify` ka kufij për madhësinë e tekstit dhe të burimeve.
- **Regjistrat.** Teksti i kërkesave nuk regjistrohet nëse nuk jepet `--log-prompts`; `--no-log` e çaktivizon regjistrin.
- **Ndërfaqja e uebit.** Vetë faqja është publike (nuk përmban sekrete); çdo thirrje që ajo bën kërkon tokenin.
- **Kufizimi që mbetet:** serveri flet HTTP të thjeshtë. Lidhe me `127.0.0.1` (parazgjedhja) ose vendos TLS përpara tij.

## Rrjeti mesh

- Shtrëngim duarsh i ndërsjellë HMAC-SHA256 me një çelës të përbashkët prej të paktën 8 karakteresh, një MAC në çdo kuadër, kufij për madhësitë e shtrëngimit të duarve dhe të kuadrove.
- Zbulimi UDP është opsional (`--discovery`, `--discovery-port`) dhe përgjigjet nuk janë më të mëdha se sonda, ndaj një punëtor nuk mund të përdoret si përforcues.
- **Kufizimi që mbetet:** trafiku është i autentikuar por jo i enkriptuar; çelësi ndahet nga të gjithë në rrjetin mesh; provuar vetëm në loopback.

## Skedarët, shkarkimet dhe bashkimet

- Analizimi i GGUF merr gjatësinë e vërtetë të skedarit (`parse_with_len`); ndërtimi i tokenizuesit përdor një trie me kufi për madhësinë e pjesëve; skedarët e cunguar dhe të dëmtuar kthejnë gabime në testet kundërshtare.
- Shkarkimet: fiksim me SHA të commit-it, tavane madhësie, refuzim i ridrejtimeve drejt http të thjeshtë, rezervë anonime me `wget` (tokeni nuk i jepet kurrë), kontrolle SHA-256.
- Bashkimet nuk ndjekin lidhje simbolike dhe refuzojnë të mbishkruajnë një dalje nëse nuk jepet `--overwrite`; format dhe intervalet kontrollohen para shkrimit.
- Dekoduesit e imazheve zbatojnë `Limits` para se të alokojnë dhe kufizojnë zgjerimin e deflate; lexuesi i WAV ka kufij për skedarë armiqësorë.

## Dekodimi dhe verifikimi

- Dekodimi me gramatikë, shprehje të rregullta dhe skemë JSON ka buxhete pune; kyçi i citimeve është linear me kufij dhe raporton `limit_hit` kur një kufi e ndalon.
- Dëftesat kanë kufij madhësie; fotografitë e gjendjes (snapshots) mund të vulosen me një HMAC me çelës; dëftesat dhe fotografitë përdorin zinxhirë SHA-256.
- Ndreqje korrektësie të gjetura në rishikim: probabilitete të vjetruara pas top-k/top-p (tani rinormalizohen), pseudonimi `typ_p`, presjet dhjetore në trajtimin e numrave, kufijtë e parashikimit përtej kontekstit, pikëzimi i grupeve në DeepSeek-V2, saktësia e batch-it të kuantizuar (`exact_batch`).

## Çfarë nuk është bërë ose verifikuar

- Pa audit nga palë e tretë, pa fushatë fuzzing përtej testeve kundërshtare të depos, pa test depërtimi të `corbul serve`.
- `ToolStream::push` mund ta skanojë buferin e vet disa herë (kuadratik në gjatësinë e daljes deri te `--max-tokens`).
- `GrammarCache` ekziston por CLI-ja nuk e përdor ende.
- Licencat e varësive u kontrolluan për herë të fundit me `cargo-deny` te commit-i b496ba5.
- Rrjedhat e punës së CI nuk kanë ekzekutuar kurrë; shtigjet e kodit për ARM, macOS dhe Windows nuk janë ekzekutuar këtu.
