# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · **Hrvatski** · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Web-stranica: https://colibri-companion.chiuta.ro** — preuzimanje, video-vodiči, pomoć.

Prijateljska desktop aplikacija za [colibri](https://github.com/JustVugg/colibri): odaberite model koji odgovara vašem računalu, preuzmite ga jednim klikom, a zatim razgovarajte — model radi na vašem računalu; bez računa, bez oblačne usluge.

## Pokretanje

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Četiri koraka

(1) pronalazi Python i colibri (i nudi preuzimanje colibrija ako nedostaje), (2) omogućuje vam odabir modela (oni koji ne stanu u vaš RAM skriveni su; preporučeni je označen), (3) preuzima i instalira uz prikaz napretka, pauzu i nastavak, (4) pokreće poslužitelj i otvara chat.

Chat: odgovori u tijeku (streaming), trenutni Stop, Markdown, sklopivo razmišljanje, spremljeni razgovori, stil (Precizno / Uravnoteženo / Kreativno), kopiranje i ponovno generiranje; pretraživanje razgovora (Ctrl/⌘+K), preimenovanje (desni klik), uređivanje vaše posljednje poruke, ispuštanje tekstualnih datoteka u poruku i spremanje razgovora kao .md datoteke. Teme: svijetla, tamna, visoki kontrast.

**Dokumenti i alati:** dodajte datoteke (**More → Documents**) i postavljajte pitanja o njima: aplikacija ih pretražuje na vašem računalu (pretraživanje po ključnim riječima, bez oblaka) i ispod svakog odgovora prikazuje odlomke koje je upotrijebila. **More → MCP tools** povezuje MCP poslužitelje koje sami dodate i pokrenete; model može zatražiti upotrebu alata, a svaki poziv traži vaše odobrenje (rana značajka, ovisi o tome slijedi li model format).

Modeli: držite nekoliko na računalu, prebacujte se među njima ili dodajte još iz jednog prozora (**Models**), pri čemu se prvo predlaže najsposobniji model koji vaše računalo može pokrenuti (računala s malo RAM-a dohvaćaju stručnjake (experts) s SSD-a u toku). Brzina: CUDA za NVIDIA, Vulkan za ostale grafičke čipove, inače procesor, birano automatski. **Resources** uživo prikazuje korištenje procesora, memorije, grafičke kartice i diska, uz dokaz da ništa ne napušta vaše računalo (svaka otvorena veza aplikacije i motora, s naredbom kojom to možete sami provjeriti). Ako colibri nedostaje, preuzima se umjesto vas (git nije potreban), a provjera jednom dnevno (može se isključiti) javlja vam kada colibri ili ova aplikacija imaju novu verziju.

**Vaše računalo, analizirano:** u **Resources** aplikacija sama pronalazi vaše grafičke kartice i jednostavnim riječima kaže stane li model u memoriju i zašto bi mogao biti spor (swap, drugi programi, neiskorištena kartica). Samo savjetuje; ne mijenja nijednu postavku sama od sebe.

**Novi alati (svi testirani bez pravog modela, na web-stranici pogledajte što je, a što nije provjereno):** raspon brzine ispod svakog modela prije preuzimanja (iz vaše memorije, diska i kataloga; nikad mjerenje) i snimanje ROUTE_TRACE s analizom onoga što bi uštedjelo čitanja s diska; automatsko podešavanje fiksirane memorije i niti (**Resources**); **Lagani modeli za vašu memoriju** u prozoru Models (11 malih modela, filtar za dokumentirano pozivanje alata, kopiranje naredbe `ollama run`); **Check citations** i **Scanned files (LegatorOCR)** u prozoru Documents (druga zahtijeva zaseban program LegatorOCR, licencija MIT; OCR tekst nije provjeren prijepis); te ploča **Usage** pokraj svakog odgovora (vrijeme, prvi token, ulazni i izlazni tokeni, trenutna brzina, prosječna i vršna, iskorišteni kontekst, procesor, memorija, swap i grafička kartica ovog računala; vrijednosti sa ≈ su procjene). Odjeljak **Bibliography** prozora Documents pretvara BibTeX, RIS i CSL JSON te kopira popis literature (APA, Harvard, IEEE); testirano samo na generiranim zapisima. Isti prozor sada ima **Research tools**: pretraživanje s brojevima stranica, provjeru citata sa stvarnim stranicama, potvrde o podrijetlu i njihovu provjeru, izjavu o uporabi umjetne inteligencije na 8 jezika i mjerenje pretraživanja; Bibliography također sprema datoteke, spaja duplikate, provjerava DOI/ISBN/ISSN/ORCID i piše citate u tekstu. Pretraživanje po značenju također radi u prozoru ako sami pokrenete poslužitelj za ugrađivanja (embeddings) (na primjer `corbul serve --encoder`); testirano je samo s poslužiteljem-zamjenom, a stilovi citiranja sada uključuju Chicago i Vancouver. Sve je testirano na malim generiranim datotekama, a ne na pravim disertacijama. Više u `docs/`, svaka datoteka na svih osam jezika (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). Novo u alpha.7: odjeljak **Citations** u prozoru Documents daje svakom dokumentu citat (`[@name]`) koji Check citations prepoznaje i kopira cijeli popis kao BibTeX, RIS, CSL JSON, APA, Harvard ili IEEE; prozori više nikad ne prelaze zaslon (sadržaj se pomiče, a naslovna traka s gumbom za zatvaranje ostaje dostupna), a Esc zatvara otvoreni prozor čak i iz tekstnog okvira.

**Svaki model na vašem disku i vaša povijest:** **Models** navodi i modele koje colibri nije preuzeo (mapa s `config.json` i težinama, na primjer Gemma, prikazuje se kao „Local copy“; aplikacija ih nikad ne briše). **Load models from a folder** pamti mape koje dodate (putanjom ili povlačenjem), navodi .gguf datoteke u njima, a **Convert and use** pretvara i pokreće jednu. U bočnoj traci **History: export / import** sprema sve razgovore kao jednu JSON datoteku u otvorenom formatu ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), koji čita i CartaColibri) ili kao jednu Markdown datoteku po chatu te ih uvozi natrag (novija kopija zamjenjuje stariju, nikad obrnuto). Testirano samo sa simuliranim datotekama, ne s pravim modelom.

**corbul u aplikaciji (alpha.20):** u **Models** svaka stavka „Recommended for the corbul engine“ ima gumb za preuzimanje (zahtijeva Python 3.10 ili noviji): dohvaća datoteke navedene za model iz njegova Hugging Face repozitorija u mapu modela postavljenu u Settings (`<models folder>/<owner>__<name>`), provjerava slobodan prostor, prikazuje napredak, može se otkazati, nastavlja napola zapisanu datoteku i provjerava veličine prema popisu repozitorija. **Prekidač motora** (Models i Settings) bira hoće li se `.gguf` pokretati na corbulu (zadano kad je instaliran) ili na colibriju (prvo pretvara). **Choose folder…** otvara vlastiti dijalog sustava za odabir mape, a **Load models from a folder** skenira arhivsku mapu (i mape u njoj) i navodi modele u njoj. corbul sada odgovara na adresi iz Settings (`server_url`, zadano `http://127.0.0.1:8000`), pa ga CartaColibri i drugi programi mogu vidjeti; ako je taj port zauzet, corbul koristi drugi, a aplikacija to javlja. HQQ datoteke `view_as_float` sada se otvaraju. Još nije provjereno: pravo radno okruženje (dijalog mape), preuzimanje s samog Hugging Facea i brzina na grafičkoj kartici.

## Kako radi

Aplikacija ne uključuje colibri. Pokreće JSON naredbe colibrija (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) i komunicira s njegovim OpenAI-kompatibilnim pristupnikom (gateway) na `127.0.0.1`. Nikad ne instalira sistemske pakete: ako nešto nedostaje, prikazuje vam naredbu za kopiranje. Vaši podaci (postavke, razgovori) ostaju lokalno u korisničkoj mapi s podacima; `COLIBRI_COMPANION_HOME` je može promijeniti.

## corbul: motor izrađen metodom clean-room (alfa)

Osim desktop aplikacije, repozitorij sadrži motor za zaključivanje (inference) napisan od nule u Rustu te `corbul`, njegovu naredbenu liniju i lokalni poslužitelj (u stilovima OpenAI, Ollama i Anthropic, s web-sučeljem na `/`). Ne zamjenjuje colibri u aplikaciji.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Iskreno stanje:** testirano samo na sitnim sintetičkim modelima i na referentnim datotekama tokenizatora (12 obitelji modela, 46 od 46 slučajeva jednako je referentnim podacima llama.cpp-a). Nijedan pravi preuzeti model, nijedan GPU i nijedno računalo s Windowsima, macOS-om ili ARM-om još ga nisu pokrenuli; brzine su procjene. Učitavaju se gusti (dense) modeli i modeli mješavine stručnjaka (mixture-of-experts); Mamba, RWKV i Jamba/Bamba rade kao obični nastavak; pažnja u stilu DeepSeeka, slike, zvuk i GPU nisu dostupni u `corbul`; ugrađivanja (embeddings) rade, a ponovno rangiranje (reranking) radi s BERT unakrsnim koderom putem `--encoder`. i-kvanti osim IQ4_NL i IQ4_XS te koderi u stilu RoBERTa nisu podržani.

Dokumentacija (zasad na engleskom, prijevodi su u pripremi): [što je i što ne radi](docs/engine/ENGINE.md) · [brzi početak i svaka zastavica](docs/engine/QUICKSTART.md) · [značajke koje su drugačije](docs/engine/INNOVATIONS.md) · [clean-room postupak](docs/engine/CLEANROOM.md) · [sigurnosne promjene](docs/engine/CHANGES-SECURITY.md).

## Licencije

- Ovaj projekt: Apache-2.0 (`LICENSE`, `NOTICE`), kao i colibri.
- Ovisnosti: samo permisivne licencije, provjerene s `cargo deny check licenses` (`deny.toml`); puni popis u `THIRD_PARTY_LICENSES.md`. Fontovi: Inter, JetBrains Mono i Atkinson Hyperlegible (SIL OFL 1.1, u `licenses/`).
- Modeli imaju vlastite licencije; aplikacija ih prikazuje i traži potvrdu prije preuzimanja.

## Platforme

Linux (x86-64, ARM64; Wayland i X11), Windows 10/11 i macOS (Intel i Apple Silicon) — jedna baza koda, OpenGL iscrtavanje (radi na starim grafičkim karticama i u virtualnim strojevima). `.github/workflows/build.yml` gradi i testira svaku varijantu te proizvodi arhive spremne za isporuku. Na Linuxu `packaging/linux/install.sh` dodaje aplikaciju u izbornik. HiDPI skaliranje, prečaci Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, i Esc te podrška za čitače zaslona (AccessKit). Automatizirane izrade i testovi pokrivaju sva tri sustava; ručno testiranje na pravim računalima s Windowsima i macOS-om još je ograničeno, a oznake za čitače zaslona (AccessKit) nisu isprobane s pravim čitačima zaslona.

Stariji Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): dodatne izrade `linux-x86_64-glibc2.17` i `linux-aarch64-glibc2.17` povezane su s glibc 2.17; CI provjerava osnovnu razinu simbola i učitava program u Ubuntu 16.04. Biblioteke za prozore i grafiku i dalje dolaze iz vašeg sustava.

## Jezici

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — biraju se u Settings, s `--lang en|ro|fr|it|es|pt|de|hu`, ili prema jeziku sustava pri prvom pokretanju. Prijevodi se nalaze u `crates/app/src/i18n.rs` (ključ je engleski tekst); test provjerava da svaki tekst sučelja ima sve prijevode. Izrađeni su uz pomoć umjetne inteligencije i nisu ih pregledali izvorni govornici.

## Razvoj

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
