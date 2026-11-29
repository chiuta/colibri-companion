# Plan povezivanja: od prozora za razgovor do sposobnog asistenta

Cilj: povezati lokalni model sa svime što umnožava ono što može, dok osoba ostaje glavna.
Svaki korak poštuje tri pravila: **prvo lokalno, ništa ne izlazi bez vašeg „da“, svaka radnja
može se vidjeti i poništiti.**

## 0. Sigurnosni okvir (gradi se prvi, koristi ga sve ispod)
- **Razine sposobnosti** (vidi `platforms.rs`): Čitanje → Pretraživanje → Pisanje → Obavijest → Radnja. Veza
  se stvara na jednoj razini i nikad je ne može premašiti.
- **Kartica odobrenja** za svako pisanje, slanje i radnju: prikazuje točno što će se dogoditi, s
  *Dopusti jednom / Dopusti za ovu automatizaciju / Odbij*. Čitanje ne traži karticu.
- **Nepouzdani sadržaj** (web-stranice, issueovi, e-pošta, dokumenti) ograđen je i označen kao podatak.
  Poziv alata koji slijedi nepouzdani sadržaj uvijek ponovno pita. To je glavna obrana od
  prompt injectiona.
- **Proračuni i kočnice**: koraci, pozivi modela, minute i bajtovi po pokretanju; jedna tipka *Zaustavi sve*.
- **Revizijski zapisnik** svakog zahtjeva koji je napustio računalo i svake poduzete radnje, u običnoj datoteci.
- **Tajne**: tokeni se prema zadanim postavkama čuvaju u memoriji; njihovo spremanje je izričit izbor.

## 1. Alati za model (množitelj)
Colibri izlaže pozivanje alata na većini pogonskih sustava. Program modelu nudi mali, pošten alatni okvir:
web-stranica, pretraživanje, datoteka repozitorija, pretraživanje mape, kalkulator, Python u sandboxu, upit nad tablicom,
pretraživanje bilježaka, spremanje datoteke, webhook. Model traži, program provjerava razinu i odobrenje, izvršava,
a rezultat vraća kao podatak.

## 2. MCP: jedan utikač za tisuće alata
Govoriti Model Context Protocol kao klijent (a `coli mcp` zadržati kao poslužitelj). Svaki MCP poslužitelj
(datoteke, baze podataka, preglednici, kalendari, alati za dizajn, kućni uređaji) postaje dostupan prema
istim pravilima odobrenja. To je jedini najveći skok dosega uz najmanje koda.

## 3. Memorija i znanje koji rastu s vama
- Lokalni indeks (BM25 sada, ugradnje kasnije) nad mapama, bilješkama, spremljenim razgovorima, kodom, arhivama pošte.
- Odgovori citiraju odlomak koji su koristili; „pokaži mi gdje“ ga otvara.
- Izvanmrežne knjižnice: Wikipedia putem Kiwixa, snimke arXiva i Wikidata, priručnici, zakoni.
- *Zviježđe*: sjećanja kao povezane zvijezde (oznake, ljudi, projekti) koje možete vidjeti i uređivati.

## 4. Osjetila i glas (sve lokalno)
- Sluh: whisper.cpp za diktiranje i prijepise sastanaka.
- Govor: Piper ili glas sustava, prema jeziku sučelja.
- Vid: modeli koji primaju slike (colibri navodi koji), plus OCR (Tesseract) za skenove i
  fotografije papira, plus kamera ili snimka zaslona na zahtjev.
- Stvaranje: Qwen-Image putem programa colibri, ComfyUI ili Stable Diffusion za slike; audio i video alati
  kako se budu pojavljivali.

## 5. Mnogo umova
- **Dvoboj**: slijepi A/B s Elom, da saznate koji je model najbolji *za vas*.
- **Vijeće**: nekoliko modela odgovara, model sudac spaja odgovore i označava neslaganje.
- **Usmjerivač**: mali brzi model za laka pitanja, veliki za teška, a bira ih
  model odluke (colibri isporučuje Laya, GLiNER2.5-Decide, Clef).
- **Specijalisti**: kod, prijevod, vid, svaki se bira automatski, svaki je zamjenjiv.

## 6. Točnost: neka model sam provjerava
- Pokrenuti Python koji napiše u sandboxu i prikazati stvarni izlaz.
- Jedinični testovi za kod koji proizvede, pokrenuti prije nego što se ponudi.
- Samousklađenost (pitati dvaput, usporediti), obvezni citati za činjenice, prekidač „pokaži izvore“
  i mali sustav za evaluaciju s intervalima pouzdanosti (kao što radi LocalMind).

## 7. Agenti i automatizacije
Spremljeni lanci koraka (čitaj, pitaj, provjeri, spremi, obavijesti) s okidačima: ručno, po rasporedu,
kad se mapa promijeni, kad stigne webhook. Predlošci: jutarnji pregled, nacrt razvrstavanja pristigle pošte,
promatrač repozitorija, bilješke sa sastanka, istraživački sažetak, tjedni pregled. Svaki korak prikazuje svoju razinu.

## 8. Uređaji i fizički svijet (zadnje i s najviše opreza)
Home Assistant, MQTT, serijski uređaji, 3D pisači, kamere. Prema zadanim postavkama samo za čitanje; radnje putem
popisa dopuštenih; nikad brave, alarmi ni bilo što sigurnosno kritično.

## 9. Više računala, jedan mozak
Dijeljenje modela kućnom mrežom (jako računalo poslužuje, prijenosnik ga koristi), sinkronizacija upita,
memorije i postavki među strojevima (šifrirano, peer to peer, bez oblaka) i podjela posla među
GPU-ovima gdje to pogonski sustav podržava.

## 10. Neka bude bez napora
Vodič pri prvom pokretanju koji bira model za hardver, *Jednostavan način* s pet gumba, povezivanje jednim klikom
iz kataloga, prijedlozi „što mogu s ovim?“, vidljiva ploča „što model trenutačno
vidi“ i sve na osam jezika.

## Redoslijed rada
1. Mape i velike datoteke, knjižnica upita, stilovi odgovora (gotovo).
2. Pristup internetu, GitHub/GitLab/Gitea/web-stranice, katalog (u tijeku).
3. Kartice odobrenja, revizijski zapisnik, proračuni (sigurnosni okvir).
4. Automatizacije s webhookovima i obavijestima.
5. Dvoboj, vijeće, usmjerivač.
6. Alati za model, zatim MCP klijent.
7. Indeks i memorija, glas i OCR.
8. Uređaji, više računala.

Što *nije* obećano: ništa od ovoga još nije testirano sa stvarnim pogonskim sustavima colibri s pozivanjem alata,
a svaka vanjska usluga s vremenom mijenja svoj API; stavke označene „planirano“ u
katalogu su planovi, a ne značajke.
