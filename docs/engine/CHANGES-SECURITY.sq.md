# Ndryshime sigurie dhe qëndrueshmërie

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · **Shqip** · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Dokumente të tjera: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Kjo faqe liston çfarë u gjet nga rishikimi kundërshtar i motorit dhe `corbul`, dhe çfarë u bë për të, që të gjykoni sa t'i besoni një veçorie. Është një listë korrigjimesh dhe kufizimesh, jo certifikim sigurie: asgjë këtu nuk u audituar nga palë e tretë.

## Serveri

- **Kërkesa ndër-sajte.** Thirrjet që ndryshojnë gjendjen kontrollojnë `Origin` dhe kërkojnë `Content-Type` JSON, kështu që një faqe web që vizitoni nuk mund ta bëjë shfletuesin tuaj të bëjë post te një `corbul serve` lokal. Shfletuesit lejohen vetëm nga origjinat që listoni me `--cors`.
- **Rrugët e administrimit.** `/api/create`, `/api/delete`, `/models/load` dhe `/models/unload` kërkojnë tokenin master. Mbajtësit e çelësave API mund t'i përdorin vetëm nëse e nisni serverin me `--allow-admin`.
- **Sekretet jashtë rreshtit të komandës.** `--token-file`, `--key-file`, `--receipt-key-file` dhe ndryshoret `CORBUL_TOKEN` dhe `CORBUL_MESH_KEY` i mbajnë sekretet jashtë listës së proceseve. `--token`, `--key` dhe `--receipt-key` të thjeshtë punojnë ende dhe janë të dukshëm për përdorues të tjerë të makinës.
- **Kufij burimesh.** `--max-kv` refuzon kërkesat që cache-i i tyre KV do të ishte shumë i madh (parazgjedhja 8g); `--max-heavy` kufizon kërkesat njëkohshme tokenize, template dhe verify (parazgjedhja 4); kufijtë e shpejtësisë nga `--keys-file` mbulojnë çdo rrugë që kushton llogaritje; dekoduesi i trupit chunked është linear; `POST /v1/quotes/verify` ka kufij në madhësitë e tekstit dhe burimeve.
- **Regjistrat.** Teksti i prompt-it nuk regjistrohet nëse nuk jepet `--log-prompts`; `--no-log` e fik regjistrin.
- **Ndërfaqja web.** Vetë faqja është publike (nuk mban sekrete); çdo thirrje që bën kërkon tokenin.
- **Kufizimi që mbetet:** serveri flet HTTP të thjeshtë. Lidheni me `127.0.0.1` (parazgjedhja) ose vendosni TLS përpara.

## Rrjeta (mesh)

- Handshake i ndërsjellë HMAC-SHA256 me një çelës të përbashkët prej të paktën 8 karakteresh, një MAC në çdo kuadër, kufij në madhësitë e handshake-ut dhe kuadrove.
- Zbulimi UDP është me zgjedhje (`--discovery`, `--discovery-port`) dhe përgjigjet nuk janë më të mëdha se sonda, kështu që një punëtor nuk mund të përdoret si përforcues.
- **Kufizimi që mbetet:** trafiku është i vërtetuar por jo i enkriptuar; çelësin e ndajnë të gjithë në rrjetë; testuar vetëm në loopback.

## Skedarë, shkarkime dhe bashkime

- Analizimi GGUF merr gjatësinë reale të skedarit (`parse_with_len`); ndërtimi i tokenizuesit përdor një trie me kufi në madhësinë e pjesës; skedarët e prerë dhe të korruptuar kthejnë gabime në testet kundërshtare.
- Shkarkimet: fiksim me SHA të commit-it, tavane madhësie, refuzim i ridrejtimeve në http të thjeshtë, rezervë `wget` anonim (tokeni nuk i kalohet kurrë), kontrolle SHA-256.
- Bashkimet nuk ndjekin lidhje simbolike dhe refuzojnë të mbishkruajnë një dalje nëse nuk jepet `--overwrite`; format dhe intervalet kontrollohen para shkrimit.
- Dekoduesit e imazheve zbatojnë `Limits` para alokimit dhe kufizojnë zgjerimin deflate; lexuesi WAV ka kufij për skedarë armiqësorë.

## Dekodimi dhe verifikimi

- Dekodimi me gramatikë, shprehje të rregullta dhe skemë JSON ka buxhete pune; kyçja e citateve është lineare me kufij dhe raporton `limit_hit` kur një kufi e ndalon.
- Faturat kanë kufij madhësie; fotografitë mund të vulosen me HMAC me çelës; faturat dhe fotografitë përdorin zinxhirë SHA-256.
- Korrigjime korrektësie të gjetura në rishikim: probabilitete të vjetruara pas top-k/top-p (tani rinormalizohen), pseudonimi `typ_p`, presjet dhjetore në trajtimin e numrave, kufijtë e lookahead përtej kontekstit, pikët e grupeve të DeepSeek-V2, saktësia e batch-it të kuantizuar (`exact_batch`).

## Të pakryera ose të paverifikuara

- Pa auditim të palës së tretë, pa fushatë fuzzing përtej testeve kundërshtare të depos, pa pentest të `corbul serve`.
- `ToolStream::push` mund ta skanojë buferin e tij vazhdimisht (kuadratik në gjatësinë e daljes deri te `--max-tokens`).
- `GrammarCache` ekziston por nuk përdoret ende nga CLI.
- Licencat e varësive u kontrolluan së fundi me `cargo-deny` te commit b496ba5.
- Workflow-t e CI nuk kanë ekzekutuar kurrë; shtigjet e kodit për ARM, macOS dhe Windows nuk janë ekzekutuar këtu.
