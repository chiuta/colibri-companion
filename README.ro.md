# Colibri Companion

[English](README.md) · **Română** · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md)

**Site: https://colibri-companion.chiuta.ro** — descărcare, tutoriale video, ajutor. Plus: o comparație cu alte aplicații de IA locală și un mod slide-uri (butonul **Slide-uri**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

O aplicație desktop simplă pentru [colibri](https://github.com/JustVugg/colibri): alege un model potrivit calculatorului tău, descarcă-l cu un clic, apoi conversează — modelul rulează pe calculatorul tău, fără cont și fără serviciu cloud.

## Capturi de ecran

![Fereastra de chat cu butonul Jurnal de depanare în bara laterală și jurnalul deschis](assets/img/debug-log.webp)
![Setări: cele 27 de limbi](assets/img/languages.webp)
![Setări > Foldere: arhive de modele .gguf](assets/img/folders.webp)

*Capturi reale ale ferestrei (alpha.24), făcute pe un ecran virtual cu motorul demonstrativ `--demo`, fără model real; jurnalul arată acolo doar antetul. Textul din imagini este în engleză.*

## Pornire

```bash
cargo run --release -p colibri-companion            # aplicația reală
cargo run --release -p colibri-companion -- --demo  # demo, fără colibri
# opțiuni: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Cei patru pași

(1) găsește Python și colibri (și propune descărcarea colibri dacă lipsește), (2) îți permite să alegi un model (cele care nu încap în RAM sunt ascunse; cel recomandat este marcat), (3) descarcă și instalează cu progres, pauză și reluare, (4) pornește serverul și deschide chatul.

Chat: răspunsuri în flux, Stop instant, Markdown, raționament pliabil, conversații salvate, stil (Precis / Echilibrat / Creativ), copiere și regenerare. Teme: deschisă, închisă, contrast ridicat.

**Orice model de pe disc și istoricul tău:** **Modele** listează și modelele pe care nu le-a descărcat colibri (un folder cu `config.json` și ponderi, de exemplu Gemma, apare ca „Copie locală”; aplicația nu le șterge niciodată). **Încarcă modele dintr-un folder** reține folderele adăugate (prin cale sau prin tragere), listează fișierele .gguf din ele, iar **Convertește și folosește** convertește și pornește unul. În bara din stânga, **Istoric: export / import** salvează toate conversațiile într-un singur fișier JSON, în format deschis ([docs/CHAT-HISTORY.ro.md](docs/CHAT-HISTORY.ro.md), citit și de CartaColibri) sau câte un fișier Markdown pe chat, și le importă înapoi (o copie mai nouă o înlocuiește pe cea veche, niciodată invers). Testat doar cu fișiere simulate, nu cu un model real.

**corbul în aplicație (alpha.20):** în **Modele**, fiecare intrare din „Recomandate pentru motorul corbul” are un buton de descărcare (necesită Python 3.10 sau mai nou): aduce fișierele listate pentru model din depozitul lui Hugging Face în dosarul de modele din Setări (`<dosar modele>/<proprietar>__<nume>`), verifică spațiul liber, arată progresul, poate fi anulată, reia un fișier scris pe jumătate și verifică dimensiunile după lista depozitului. Un **comutator de motor** (Modele și Setări) alege dacă un `.gguf` rulează pe corbul (implicit, când e instalat) sau pe colibri (convertește mai întâi). **Alege folderul…** deschide dialogul de foldere al sistemului, iar **Încarcă modele dintr-un dosar** scanează un dosar de arhivă (și dosarele de sub el) și listează modelele găsite. corbul răspunde acum la adresa din Setări (`server_url`, implicit `http://127.0.0.1:8000`), deci CartaColibri și alte programe îl pot vedea; dacă portul e ocupat, corbul folosește altul și aplicația spune asta. Fișierele HQQ `view_as_float` se deschid acum. Neverificate încă: un desktop real (dialogul de foldere), o descărcare de pe Hugging Face însuși și viteza pe placa grafică.

**Nou în alpha.28:** Ponderi ternare (TQ2_0) — [docs/TERNARY.ro.md](docs/TERNARY.ro.md)

**Nou în alpha.27:** Gemma 4 citește acum întrebarea în bucăți de până la 256 de tokeni, nu un token pe rând, și păstrează pe disc starea unui text lung, ca următoarea întrebare despre el să nu-l recitească. `corbul bench` măsoară viteza de citire și de scriere pe calculatorul tău. Măsurat până acum doar pe o matrice, pe un calculator mic, nu pe un model real. Nou în alpha.27: la o întrebare lungă aplicația încearcă atât placa video, cât și procesorul pe primele bucăți, o păstrează pe cea mai rapidă și oprește placa dacă răspunsul ei diferă de al procesorului; `CORBUL_PREFILL_DEVICE=gpu` sau `=cpu` forțează una dintre ele. Cu cât este mai rapid pe un calculator real nu s-a măsurat încă.

![corbul bench](assets/bench.svg)

*Măsurat, nu estimat: `corbul bench` pe patru modele reale, pe un calculator mic cu 2 nuclee, fără placă video (alpha.27). O rulare pe model; nu este o comparație cu alte programe. Detalii: docs/BENCHMARKS.md.*

**Nou în alpha.24:** un buton **Jurnal de depanare** în bara laterală a chatului (deasupra Istoricului) deschide oricând jurnalul motorului, îl urmărește live și începe cu un antet (versiune, sistem, motor, fișierul modelului și mărimea, adresa, starea); pentru Gemma 4 și celelalte modele servite de serverul de familie al corbul, notează fiecare întrebare (mărime, așteptarea răspunsului anterior, tokeni citiți, timpul până la primul token, viteza). **Setări > Foldere** arată modelele `.gguf` din fiecare folder-arhivă, cu buton Încarcă, iar tragerea unui fișier `.gguf` sau a unui folder peste fereastra Modele funcționează. corbul citește i-cuantizările IQ1–IQ3 și rulează encodere RoBERTa/XLM-R, iar serverul lui primește imagini și sunet (vezi `docs/CORBUL.ro.md`; aplicația nu pornește încă aceste opțiuni). Cele 27 de limbi sunt trecute în prezentare și în documentație. Niciuna dintre adăugirile corbul nu a rulat pe un fișier real, iar ferestrele noi au fost văzute doar pe un ecran virtual, cu motorul demonstrativ.

**Nou în alpha.23:** ferestrele și butoanele aplicației sunt acum în **27 de limbi** (primele opt plus 19, de la albaneză la latină, cu armeană și idiș; idișul se scrie de la dreapta la stânga, dar numai etichetele scurte sunt așezate în ordinea de afișare, paragrafele lungi care se rup pe rânduri nu se văd încă corect; traducerile s-au făcut cu ajutor AI și nu au fost verificate de vorbitori nativi). corbul are acum propriul format de conversație pentru Gemma 4, comutatorul de gândire ajunge la corbul, răspunsurile nu mai sunt tăiate la 512 jetoane, iar un model care se repetă este oprit. **Modelele ușoare pentru memoria ta** se pot descărca direct de pe Hugging Face, fără Ollama, în cea mai bună cuantizare dintre Q8_0, Q6_K și Q4_K_M care încape în memorie, și rulează cu corbul. **Setări > Foldere** conține o listă de arhive de modele `.gguf`. Memoria nu mai readuce un fragment fără legătură din cauza unui singur cuvânt comun. Încă neverificate: fișiere Gemma 4 pe un model real, un desktop real, o descărcare reală de pe Hugging Face și viteza pe o placă video.

## Cum funcționează

Aplicația nu include colibri. Rulează comenzile JSON ale lui colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) și vorbește cu gateway-ul OpenAI-compatibil de pe `127.0.0.1`. Nu instalează niciodată pachete de sistem: dacă lipsește ceva, îți arată comanda de copiat. Datele (setări, conversații) stau local în folderul de date al utilizatorului; `COLIBRI_COMPANION_HOME` îl poate schimba.

## corbul: motorul clean-room (alpha)

Pe lângă aplicația desktop, depozitul conține un motor de inferență scris de la zero în Rust și `corbul`, linia lui de comandă și serverul local (în stilurile OpenAI, Ollama și Anthropic, cu interfață web la `/`). Nu înlocuiește colibri în aplicație.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Stare sinceră:** testat doar pe modele sintetice minuscule și pe fișiere de referință ale tokenizatorului (12 familii de modele, 46 din 46 de cazuri egale cu datele de referință ale llama.cpp). Modele reale descărcate au rulat până acum doar pe calculatorul Windows al unui tester (modele Gemma 4 din fișiere GGUF, parțial pe o RTX 2080; încărcare și citirea întrebării lente, cu blocaje pe care încă le urmărim); niciun calculator macOS sau ARM nu l-a rulat; vitezele sunt estimări. Modelele dense și cu amestec de experți se încarcă; Mamba, RWKV și Jamba/Bamba rulează ca simplă continuare de text; atenția în stil DeepSeek, toate i-cuantizările (IQ1–IQ4) și encoderele RoBERTa/XLM-R sunt implementate, iar `corbul serve` primește imagini (`--mmproj`) și transcrie sunet WAV (`--whisper`), dar niciuna nu a rulat pe un fișier real; GPU este folosit în `corbul` doar în parte (jurnalul spune câte matrici au ajuns pe placă). Embeddings funcționează, iar reranking-ul merge cu un cross-encoder BERT sau RoBERTa prin `--encoder`.

Documentație: [ce este și ce nu face](docs/engine/ENGINE.ro.md) · [pornire rapidă și fiecare flag](docs/engine/QUICKSTART.ro.md) · [funcții diferite](docs/engine/INNOVATIONS.ro.md) · [procesul clean-room](docs/engine/CLEANROOM.ro.md) · [modificări de securitate](docs/engine/CHANGES-SECURITY.ro.md).

<!-- fff:quality:start -->
## Calitate și securitate

- **Raportarea vulnerabilităților:** vezi `SECURITY.md`.
- **Actualizări ale dependențelor:** Dependabot este activat (`.github/dependabot.yml`).

Detaliile ultimelor verificări (formatare, linting, teste, audit al dependențelor) se găsesc în README-ul principal.
<!-- fff:quality:end -->

## Licențe

- Proiectul: Apache-2.0 (`LICENSE`, `NOTICE`), la fel ca colibri.
- Dependențe: doar licențe permisive, verificate cu `cargo deny check licenses` (`deny.toml`); lista completă în `THIRD_PARTY_LICENSES.md`. Fonturi: Inter și JetBrains Mono (SIL OFL 1.1, în `licenses/`).
- Modelele au licențe proprii; aplicația le arată și cere confirmarea înainte de descărcare.

## Platforme

Linux (x86-64, ARM64; Wayland și X11), Windows 10/11 și macOS (Intel și Apple Silicon) — un singur cod sursă, randare OpenGL (merge și pe plăci video vechi sau în mașini virtuale). `.github/workflows/build.yml` construiește și testează toate variantele și produce arhive gata de distribuit. Pe Linux, `packaging/linux/install.sh` adaugă aplicația în meniu. Scalare HiDPI, scurtături Ctrl/⌘+N, Ctrl/⌘+, și Esc, suport pentru cititoare de ecran (AccessKit). Construirile și testele automate acoperă toate cele trei sisteme; testarea manuală pe calculatoare reale cu Windows și macOS este încă limitată, iar etichetele pentru cititoarele de ecran (AccessKit) nu au fost încă încercate cu cititoare reale.

Linux mai vechi (Debian 8+, Ubuntu 14.04+, CentOS 7+): versiuni suplimentare `linux-x86_64-glibc2.17` și `linux-aarch64-glibc2.17`, legate de glibc 2.17; CI verifică baza simbolurilor și încarcă programul într-un Ubuntu 16.04. Bibliotecile de ferestre și grafică vin tot de la sistemul tău.

**Documente și unelte:** adaugă fișiere (**Mai mult → Documente**) și pune întrebări despre ele: aplicația le caută pe calculatorul tău (după cuvinte, fără cloud) și arată sub fiecare răspuns pasajele folosite. **Mai mult → Unelte MCP** conectează servere MCP adăugate și pornite de tine; modelul poate solicita o unealtă, iar fiecare apel necesită aprobarea ta (funcție timpurie, depinde de cât de bine urmează modelul formatul).

Modele: păstrează mai multe pe calculator, treci între ele sau adaugă altele dintr-o singură fereastră (**Modele**); primul sugerat este cel mai capabil model pe care îl poate rula calculatorul tău (cele cu puțină memorie citesc experții din SSD). Viteză: CUDA pentru NVIDIA, Vulkan pentru alte cipuri grafice, altfel procesorul, alese automat. **Resurse** arată în direct procesorul, memoria, placa video și discul, plus dovada că nimic nu iese din calculator (toate conexiunile deschise ale aplicației și ale motorului, cu comanda pentru verificare proprie). Dacă lipsește colibri, este descărcat pentru tine (fără git). Versiunile noi ale lui colibri sau ale acestei aplicații se caută doar când apeși „Caută versiune nouă” în Setări (se contactează api.github.com, care vede adresa ta IP); o verificare zilnică poate fi pornită tot acolo și este oprită implicit.

**Calculatorul tău, analizat:** în **Resurse**, aplicația găsește singură plăcile video și spune pe înțeles dacă modelul încape în memorie și de ce poate fi lent (swap, alte programe, o placă neutilizată). Doar sfătuiește; nu schimbă nicio setare de la sine.

**Unelte mai noi (toate testate fără un model real; pe site vezi ce e și ce nu e verificat):** un interval de viteză sub fiecare model înainte să îl descarci (din memoria ta, disc și catalog; niciodată o măsurătoare) și înregistrarea ROUTE_TRACE cu o analiză a ce ar economisi citiri de pe disc; reglarea automată a memoriei fixate și a firelor (**Resurse**); **Modele ușoare pentru memoria ta** în fereastra Modele (11 modele mici, filtru pentru apelare de unelte documentată, copiază comanda `ollama run`); **Verifică citările** și **Fișiere scanate (LegatorOCR)** în fereastra Documente (a doua are nevoie de programul separat LegatorOCR, licență Apache-2.0; textul OCR nu e o transcriere verificată); și un panou **Consum** lângă fiecare răspuns (timp, primul token, tokeni la intrare și ieșire, viteză acum, medie și maximă, context folosit, procesorul, memoria, swap-ul și placa video ale acestui calculator; cifrele cu ≈ sunt estimate). Secțiunea **Bibliografie** din fereastra Documente convertește BibTeX, RIS și CSL JSON și copiază o listă de referințe (APA, Harvard, IEEE); testată doar pe intrări generate. Aceeași fereastră are acum **Instrumente de cercetare**: căutare cu numere de pagină, verificarea citărilor cu pagini reale, chitanțe de proveniență și verificarea lor, o declarație de utilizare a AI în 8 limbi și o măsură a căutării; Bibliografia salvează acum și fișiere, unifică dublurile, verifică DOI/ISBN/ISSN/ORCID și scrie citări în text. Căutarea după sens funcționează și în fereastră dacă pornești singur un server de embeddings (de exemplu `corbul serve --encoder`); este testată doar cu un server de înlocuire, iar stilurile de citare includ acum Chicago și Vancouver. Totul e testat pe fișiere mici generate, nu pe lucrări reale. Mai multe în `docs/`, fiecare fișier în toate cele opt limbi (`NUME.md`, `NUME.ro.md`, `NUME.fr.md`, `NUME.it.md`, `NUME.es.md`, `NUME.pt.md`, `NUME.de.md`, `NUME.hu.md`). Nou în alpha.7: secțiunea **Citări** din fereastra Documente dă fiecărui document o citare (`[@nume]`) pe care Verificarea citărilor o recunoaște și copiază toată lista ca BibTeX, RIS, CSL JSON, APA, Harvard sau IEEE; ferestrele nu mai depășesc ecranul (conținutul derulează, iar bara de titlu cu butonul de închidere rămâne la îndemână), iar Esc închide fereastra deschisă chiar și dintr-o casetă de text.

## Limbi

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — alese din Setări, cu `--lang en|ro|fr|it|es|pt|de|hu` sau, la prima pornire, după limba sistemului. Traducerile sunt în `crates/app/src/i18n.rs` (cheia e textul englezesc); un test verifică faptul că fiecare text din interfață are toate traducerile. Au fost făcute cu ajutor AI și nu au fost revizuite de vorbitori nativi.

## Dezvoltare

```bash
cargo test --workspace   # include un test cap-coadă cu un `coli` fals (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Nou: căutare în conversații (Ctrl/⌘+K), redenumire (clic dreapta), editarea ultimului mesaj, fișiere text trase în mesaj și salvarea conversației ca fișier .md.
