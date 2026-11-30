# Plan povezivanja: od prozora za razgovor do sposobnog asistenta

Cilj: povezati lokalni model sa svime što umnožava njegove mogućnosti, dok
osoba ostaje glavna. Svaki korak drži tri pravila: **prvo lokalno, ništa ne izlazi bez „da”,
svaka se radnja može vidjeti i poništiti.**

## 0. Sigurnosni okvir (gradi se prvi, koristi ga sve ispod)
- **Razine mogućnosti** (vidi `platforms.rs`): Read → Search → Write → Notify → Act. Veza
  se stvara na jednoj razini i nikada je ne može premašiti.
- **Kartica odobrenja** za svako pisanje, slanje i radnju: prikazuje točno što će se dogoditi,
  s *Allow once / Allow for this automation / Refuse*. Čitanje ne treba karticu.
- **Nepouzdani sadržaj** (web-stranice, zadaci, e-pošta, dokumenti) ograđen je i označen kao podaci.
  Poziv alata koji slijedi nepouzdani sadržaj uvijek ponovno pita. To je glavna obrana od
  injektiranja uputa (prompt injection).
- **Proračuni i kočnice**: koraci, pozivi modela, minute i bajtovi po pokretanju; jedna tipka *Stop everything*.
- **Revizijski zapisnik** svakog zahtjeva koji je napustio računalo i svake poduzete radnje, u običnoj datoteci.
- **Tajne**: tokeni su prema zadanim postavkama u memoriji; njihovo spremanje izričit je izbor.

## 1. Alati za model (umnažalo)
Colibri izlaže pozivanje alata na većini pogona. Program modelu nudi malu, poštenu kutiju s alatima:
web-stranica, pretraga, datoteka iz repozitorija, pretraga mape, kalkulator, Python u pješčaniku, upit nad tablicom,
pretraga bilješki, spremanje datoteke, webhook. Model traži, program provjerava razinu i odobrenje, izvršava
i vraća rezultat kao podatke.

## 2. MCP: jedan utikač za tisuće alata
Govoriti Model Context Protocol kao klijent (i zadržati `coli mcp` kao poslužitelj). Svaki MCP poslužitelj
(datoteke, baze podataka, preglednici, kalendari, alati za dizajn, kućni uređaji) postaje dostupan pod istim
pravilima odobrenja. To je najveći skok dosega uz najmanje kôda.

## 3. Pamćenje i znanje koji rastu s vama
- Lokalni indeks (BM25 sada, ugradnje kasnije) nad mapama, bilješkama, spremljenim razgovorima, kôdom, arhivama pošte.
- Odgovori navode odlomak koji su koristili; „pokaži mi gdje” ga otvara.
- Knjižnice izvan mreže: Wikipedija preko Kiwixa, snimke arXiva i Wikidata, priručnici, zakoni.
- *Zviježđe*: sjećanja kao povezane zvijezde (oznake, ljudi, projekti) koje možete vidjeti i uređivati.

## 4. Osjetila i glas (sve lokalno)
- Sluh: whisper.cpp za diktiranje i prijepise sastanaka.
- Govor: Piper ili sistemski glas, po jeziku sučelja.
- Vid: modeli koji primaju slike (colibri navodi koji), plus OCR (Tesseract) za skenove i
  fotografije papira, plus kamera ili snimka zaslona na zahtjev.
- Stvaranje: Qwen-Image preko colibrija, ComfyUI ili Stable Diffusion za slike; alati za zvuk i video
  kako se pojave.

## 5. Mnogo umova
- **Dvoboj**: slijepi A/B s Elom, da saznate koji je model najbolji *za vas*.
- **Vijeće**: nekoliko modela odgovara, model-sudac spaja odgovore i označava neslaganje.
- **Usmjernik**: mali brzi model za laka pitanja, veliki za teška, a bira ih
  model odlučivanja (colibri isporučuje Layu, GLiNER2.5-Decide, Clef).
- **Specijalisti**: kôd, prijevod, vid, svaki se bira automatski, svaki je zamjenjiv.

## 6. Točnost: neka model provjerava sam sebe
- Pokrenuti Python koji napiše u pješčaniku i prikazati stvarni izlaz.
- Jedinični testovi za kôd koji proizvede, pokrenuti prije nego što se ponudi.
- Samodosljednost (pitati dvaput, usporediti), obvezni navodi za činjenice, prekidač „prikaži izvore”
  i mali evaluacijski okvir s intervalima pouzdanosti (kao što radi LocalMind).

## 7. Agenti i automatizacije
Spremljeni lanci koraka (čitaj, pitaj, provjeri, spremi, obavijesti) s okidačima: ručno, po rasporedu,
kada se mapa promijeni, kada stigne webhook. Predlošci: jutarnji sažetak, nacrt razvrstavanja pristigle pošte,
promatrač repozitorija, bilješke sa sastanka, istraživački sažetak, tjedni pregled. Svaki korak prikazuje svoju razinu.

## 8. Uređaji i fizički svijet (zadnje i najpažljivije)
Home Assistant, MQTT, serijski uređaji, 3D pisači, kamere. Prema zadanim postavkama samo za čitanje; radnje preko
popisa dopuštenih; nikada brave, alarmi ni bilo što sigurnosno kritično.

## 9. Više računala, jedan mozak
Dijeliti model kućnom mrežom (jako računalo poslužuje, prijenosnik koristi), sinkronizirati upite,
pamćenje i postavke među strojevima (šifrirano, ravnopravno, bez oblaka) i dijeliti posao među
GPU-ovima gdje to pogon podržava.

## 10. Neka bude bez napora
Vodič pri prvom pokretanju koji bira model za hardver, *Simple mode* s pet gumba, veze jednim klikom
iz kataloga, prijedlozi „što mogu s ovim?”, vidljiva ploča „što model
trenutačno može vidjeti” i sve na osam jezika.

## Redoslijed rada
1. Mape i velike datoteke, knjižnica upita, stilovi odgovora (gotovo).
2. Pristup mreži, GitHub/GitLab/Gitea/web-stranice, katalog (u tijeku).
3. Kartice odobrenja, revizijski zapisnik, proračuni (sigurnosni okvir).
4. Automatizacije s webhookovima i obavijestima.
5. Dvoboj, vijeće, usmjernik.
6. Alati za model, zatim MCP klijent.
7. Indeks i pamćenje, glas i OCR.
8. Uređaji, više strojeva.

Što se *ne* obećava: ništa od ovoga još nije testirano na pravim colibri pogonima s pozivanjem alata,
a svaka vanjska usluga s vremenom mijenja svoj API; unosi označeni kao „planned” u
katalogu planovi su, a ne značajke.
