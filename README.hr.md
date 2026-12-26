# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Hrvatski**

**Web-stranica: https://colibri-companion.chiuta.ro** — preuzimanje, videovodiči, pomoć. Također: usporedba s drugim aplikacijama lokalnog UI-ja i način slajdova (gumb **Slajdovi**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Prijateljska stolna aplikacija za [colibri](https://github.com/JustVugg/colibri): odaberite model koji odgovara vašem računalu, preuzmite ga jednim klikom, a zatim razgovarajte — model radi na vašem računalu; bez računa, bez usluge u oblaku.

## Pokretanje

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Četiri koraka

(1) pronalazi Python i colibri (i nudi preuzimanje programa colibri ako nedostaje), (2) omogućuje vam odabir modela (oni koji ne stanu u vaš RAM skriveni su; preporučeni je označen), (3) preuzima i instalira uz prikaz napretka, pauziranje i nastavak, (4) pokreće poslužitelj i otvara razgovor.

Razgovor: odgovori koji stižu uživo, trenutačni Stop, Markdown, sklopivo obrazloženje, spremljeni razgovori, stil (Precizno / Uravnoteženo / Kreativno), kopiranje i ponovno generiranje; pretraživanje razgovora (Ctrl/⌘+K), preimenovanje (desni klik), uređivanje zadnje poruke, ubacivanje tekstnih datoteka u poruku i spremanje razgovora kao .md datoteke. Teme: svijetla, tamna, visokokontrastna.

**Dokumenti i alati:** dodajte datoteke (**Više → Dokumenti**) i postavljajte pitanja o njima: aplikacija ih pretražuje na vašem računalu (pretraživanje po ključnim riječima, bez oblaka) i ispod svakog odgovora prikazuje odlomke koje je koristila. **Više → MCP alati** povezuje MCP poslužitelje koje sami dodate i pokrenete; model može zatražiti upotrebu alata, a svaki poziv traži vaše odobrenje (rana značajka, ovisi o tome slijedi li model format).

Modeli: držite više njih na računalu, prebacujte se između njih ili dodajte nove iz jednog prozora (**Modeli**), a najsposobniji model koji vaše računalo može pokrenuti predlaže se prvi (računala s malo RAM-a prenose stručnjake (experts) s SSD-a). Brzina: CUDA za NVIDIA, Vulkan za ostale grafičke čipove, inače procesor, odabrano automatski. **Resursi** prikazuju uživo uporabu procesora, memorije, grafičke kartice i diska, uz dokaz da ništa ne napušta vaše računalo (sve otvorene veze aplikacije i pogonskog sustava, s naredbom kojom to možete sami provjeriti). Ako colibri nedostaje, preuzima se za vas (git nije potreban). Nove verzije colibrija ili ove aplikacije traže se samo kad u postavkama pritisnete „Potraži novu verziju“ (time se kontaktira api.github.com, koji vidi vašu IP adresu); ondje se može uključiti dnevna provjera, koja je prema zadanim postavkama isključena.

**Vaše računalo, analizirano:** u **Resursima** aplikacija sama pronalazi vaše grafičke kartice i jednostavnim riječima kaže stane li model u memoriju i zašto bi mogao biti spor (swap, drugi programi, nekorištena kartica). Samo savjetuje; sama ne mijenja nijednu postavku.

**Novi alati (svi testirani bez stvarnog modela, na web-stranici pogledajte što je, a što nije provjereno):** raspon brzine ispod svakog modela prije preuzimanja (iz vaše memorije, pogona i kataloga; nikad mjerenje) i snimka ROUTE_TRACE s analizom onoga što bi uštedjelo čitanja s pogona; automatsko podešavanje prikvačene memorije i niti (**Resursi**); **Laki modeli za vašu memoriju** u prozoru Modeli (11 malih modela, filtar za dokumentirano pozivanje alata, kopiranje naredbe `ollama run`); **Provjera citata** i **Skenirane datoteke (LegatorOCR)** u prozoru Dokumenti (drugo traži zasebni program LegatorOCR, licencija Apache-2.0; OCR tekst nije provjeren prijepis); te ploča **Potrošnja** uz svaki odgovor (vrijeme, prvi token, tokeni unutra i van, trenutačna brzina, prosjek i vrhunac, iskorišteni kontekst, procesor, memorija, swap i grafička kartica ovog računala; vrijednosti s ≈ su procjene). Odjeljak **Bibliografija** u prozoru Dokumenti pretvara BibTeX, RIS i CSL JSON i kopira popis literature (APA, Harvard, IEEE); testirano samo na generiranim unosima. Isti prozor sada ima i **Istraživačke alate**: pretraživanje s brojevima stranica, provjeru citata sa stvarnim stranicama, potvrde o podrijetlu i njihovu provjeru, izjavu o korištenju umjetne inteligencije na 8 jezika i mjeru kvalitete pretraživanja; Bibliografija također sprema datoteke, spaja duplikate, provjerava DOI/ISBN/ISSN/ORCID i piše citate u tekstu. Pretraživanje po značenju također radi u prozoru ako sami pokrenete poslužitelj za ugradnje (embeddings) (na primjer `corbul serve --encoder`); testirano je samo sa zamjenskim poslužiteljem, a stilovi citiranja sada uključuju Chicago i Vancouver. Sve je testirano na malim generiranim datotekama, ne na stvarnim disertacijama. Više u `docs/`, svaka datoteka na svih osam jezika (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Novo u alpha.7: odjeljak **Citati** u prozoru Dokumenti daje svakom dokumentu citat (`[@name]`) koji Provjera citata prepoznaje te kopira cijeli popis kao BibTeX, RIS, CSL JSON, APA, Harvard ili IEEE; prozori više nikad ne rastu izvan zaslona (sadržaj se pomiče, a naslovna traka s gumbom za zatvaranje ostaje dostupna), a Esc zatvara otvoreni prozor čak i iz tekstnog okvira.

**Svaki model na vašem disku i vaša povijest:** **Modeli** navode i modele koje colibri nije preuzeo (mapa s `config.json` i težinama, na primjer Gemma, prikazuje se kao „Lokalna kopija“; aplikacija ih nikad ne briše). **Učitaj modele iz mape** pamti mape koje dodate (putanjom ili povlačenjem), navodi .gguf datoteke u njima, a **Pretvori i koristi** pretvara i pokreće jednu. U bočnoj traci **Povijest: izvoz / uvoz** sprema sve razgovore kao jednu JSON datoteku u otvorenom formatu ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), čita je i CartaColibri) ili kao jednu Markdown datoteku po razgovoru te ih uvozi natrag (novija kopija zamjenjuje stariju, nikad obrnuto). Testirano samo sa simuliranim datotekama, ne sa stvarnim modelom.

**corbul u aplikaciji (alpha.20):** u **Modelima** svaki unos u „Preporučeno za pogonski sustav corbul“ ima gumb za preuzimanje (potreban je Python 3.10 ili noviji): dohvaća datoteke navedene za model iz njegova Hugging Face repozitorija u mapu modela određenu u Postavkama (`<models folder>/<owner>__<name>`), provjerava slobodan prostor, prikazuje napredak, može se otkazati, nastavlja napola zapisanu datoteku i provjerava veličine prema popisu repozitorija. **Prekidač pogonskog sustava** (Modeli i Postavke) određuje hoće li se `.gguf` pokretati na corbulu (zadano kad je instaliran) ili na programu colibri (prvo pretvara). **Odaberi mapu…** otvara sistemski dijalog mape, a **Učitaj modele iz mape** skenira arhivsku mapu (i mape ispod nje) i navodi modele u njoj. corbul sada odgovara na adresi iz Postavki (`server_url`, zadano `http://127.0.0.1:8000`), pa ga CartaColibri i drugi programi mogu vidjeti; ako je taj port zauzet, corbul koristi drugi, a aplikacija to javlja. HQQ datoteke `view_as_float` sada se otvaraju. Još nije provjereno: stvarno računalo (dijalog mape), preuzimanje s samog Hugging Facea i brzina na grafičkoj kartici.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Kako radi

Aplikacija ne uključuje colibri. Pokreće JSON naredbe programa colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) i komunicira s njegovim OpenAI-kompatibilnim pristupnikom na `127.0.0.1`. Nikad ne instalira sistemske pakete: ako nešto nedostaje, prikazuje vam naredbu za kopiranje. Vaši podaci (postavke, razgovori) ostaju lokalno u korisničkoj podatkovnoj mapi; `COLIBRI_COMPANION_HOME` može je promijeniti.

**Novo u alpha.28:** Ternarne težine (TQ2_0) — [docs/TERNARY.hr.md](docs/TERNARY.hr.md)

**Novo u alpha.27:** Gemma 4 sada čita pitanje u dijelovima do 256 tokena umjesto token po token i čuva na disku stanje dugog teksta kako ga sljedeće pitanje o njemu ne bi ponovno čitalo. `corbul bench` mjeri brzinu čitanja i pisanja na vašem računalu. Do sada izmjereno samo na jednoj matrici malog računala, ne na pravom modelu. Novo u alpha.27: kod dugog pitanja aplikacija na prvim dijelovima isprobava grafičku karticu i procesor, zadržava bržu stranu i isključuje karticu ako se njezin odgovor razlikuje od procesorskog; `CORBUL_PREFILL_DEVICE=gpu` ili `=cpu` nameće jednu stranu. Koliko je to brže na stvarnom računalu još nije izmjereno.

![corbul bench](assets/bench.svg)

*Izmjereno, ne procijenjeno: `corbul bench` na četiri stvarna modela, na malom računalu s 2 jezgre bez grafičke kartice (alpha.27). Jedno pokretanje po modelu; nije usporedba s drugim programima. Pojedinosti: docs/BENCHMARKS.md.*

## corbul: pogonski sustav izrađen od nule (alfa)

Osim stolne aplikacije, repozitorij sadrži inferencijski pogonski sustav napisan od nule u Rustu i `corbul`, njegov naredbeni redak i lokalni poslužitelj (u stilu OpenAI, Ollama i Anthropic, s web-sučeljem na `/`). Ne zamjenjuje colibri u aplikaciji.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Iskren status:** testirano samo na sitnim sintetičkim modelima i referentnim datotekama tokenizatora (12 obitelji modela, 46 od 46 slučajeva jednako referentnim podacima llama.cpp). Stvarni modeli do sada su radili samo na Windows računalu jednog testera (Gemma 4 iz GGUF datoteka, djelomično na grafičkoj kartici), sporo i uz zastoje koje još tražimo; nijedno macOS ili ARM računalo ga nije pokrenulo; brzine su procjene. Gusti modeli i modeli mješavine stručnjaka se učitavaju; Mamba, RWKV i Jamba/Bamba rade kao obično nastavljanje teksta; pažnja u stilu DeepSeek, sve i-kvantizacije (IQ1–IQ4) i koderi RoBERTa/XLM-R su implementirani, a `corbul serve` prima slike (`--mmproj`) i transkribira WAV zvuk (`--whisper`), ali ništa od toga nije pokrenuto na stvarnoj datoteci; GPU se u `corbul` koristi samo djelomično. Ugradnje (embeddings) rade, a ponovno rangiranje radi s BERT ili RoBERTa unakrsnim koderom preko `--encoder`.

Dokumentacija (zasad na engleskom, prijevodi su u pripremi): [što je i što ne radi](docs/engine/ENGINE.md) · [brzi početak i svaka zastavica](docs/engine/QUICKSTART.md) · [značajke koje su drukčije](docs/engine/INNOVATIONS.md) · [clean-room postupak](docs/engine/CLEANROOM.md) · [sigurnosne promjene](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Kvaliteta i sigurnost

- **Prijava ranjivosti:** pogledajte `SECURITY.md`.
- **Ažuriranja ovisnosti:** Dependabot je uključen (`.github/dependabot.yml`).

Pojedinosti o posljednjim provjerama (formatiranje, linting, testovi, revizija ovisnosti) nalaze se u glavnom README-u.
<!-- fff:quality:end -->

## Licencije

- Ovaj projekt: Apache-2.0 (`LICENSE`, `NOTICE`), kao i colibri.
- Ovisnosti: samo permisivne licencije, provjereno pomoću `cargo deny check licenses` (`deny.toml`); puni popis u `THIRD_PARTY_LICENSES.md`. Fontovi: Inter, JetBrains Mono i Atkinson Hyperlegible (SIL OFL 1.1, u `licenses/`).
- Modeli imaju vlastite licencije; aplikacija ih prikazuje i traži potvrdu prije preuzimanja.

## Platforme

Linux (x86-64, ARM64; Wayland i X11), Windows 10/11 i macOS (Intel i Apple Silicon) — jedna baza koda, OpenGL iscrtavanje (radi na starim grafičkim karticama i u virtualnim strojevima). `.github/workflows/build.yml` gradi i testira svaku varijantu te proizvodi arhive spremne za isporuku. Na Linuxu `packaging/linux/install.sh` dodaje aplikaciju u izbornik. HiDPI skaliranje, prečaci Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, i Esc te podrška za čitače zaslona (AccessKit). Automatizirane izrade i testovi pokrivaju sva tri sustava; ručno testiranje na stvarnim Windows i macOS računalima i dalje je ograničeno, a oznake za čitače zaslona (AccessKit) nisu isprobane sa stvarnim čitačima zaslona.

Stariji Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): dodatne izrade `linux-x86_64-glibc2.17` i `linux-aarch64-glibc2.17` povezane su s glibc 2.17; CI provjerava osnovnu razinu simbola i učitava program u Ubuntu 16.04. Biblioteke za prozore i grafiku i dalje dolaze iz vašeg sustava.

## Jezici

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — odabir u Postavkama, pomoću `--lang en|ro|fr|it|es|pt|de|hu` ili prema jeziku sustava pri prvom pokretanju. Prijevodi se nalaze u `crates/app/src/i18n.rs` (ključ je engleski tekst); test provjerava da svaki tekst sučelja ima sve prijevode. Izrađeni su uz pomoć umjetne inteligencije i nisu ih pregledali izvorni govornici.

## Razvoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
