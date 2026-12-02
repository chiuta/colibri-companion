# Pristupačnost

Colibri Companion treba biti upotrebljiv što većem broju ljudi. Sve navedeno u nastavku dostupno je iz **Pristupačnosti** u gornjoj traci (ili pomoću `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Što postoji

| Potreba | Što aplikacija radi |
| --- | --- |
| Slabovidnost | Veličina teksta od 80 % do 300 %; visokokontrastan izgled; font Atkinson Hyperlegible (SIL OFL); više razmaka između redaka i gumba; debeli obrub oko stavke na kojoj se nalazi tipkovnica |
| Sljepoća | Sučelje je dostupno čitačima zaslona putem AccessKita; svaki se odgovor može pročitati naglas glasom samog računala (gumb, `Ctrl+Shift+S` ili automatski) |
| Daltonizam | Plavo/narančasta paleta umjesto zeleno/crvene u sva tri izgleda |
| Ruke i pokreti | Gumbi visoki do 64 točke; cijela aplikacija radi samo uz tipkovnicu; nikad nije potrebno povlačenje ni fini pokreti. Esc zatvara otvoreni prozor, čak i iz tekstnog okvira, a nijedan prozor ne raste izvan zaslona. |
| Sluh | Aplikacija nikad ne ispušta zvuk i nikad ne traži da slušate; programska traka može zatreperiti kad je odgovor spreman |
| Disleksija, pozornost, kognitivno opterećenje | Čitljiv font, rjeđi redci, bez animacija, jednostavni izbornici i stil odgovora *jednostavnim jezikom* (kratke rečenice, svakodnevne riječi) |

Sedam predložaka (slabovidnost, sljepoća, otežano upravljanje pokretima, disleksija, lakše čitanje, daltonizam, sluh) jednim klikom postavlja razumne skupine opcija; svaka se opcija zatim može zasebno promijeniti.

## Kako se provjerava

* Svaki par boje teksta i pozadine koji sučelje koristi, u sva tri izgleda i s uključenom ili isključenom paletom za daltonizam, mora postići kontrast 4,5 : 1 (WCAG AA za običan tekst). To je jedinični test (`theme::tests::every_look_is_readable`), pa promjena boje koja ga prekrši ruši izradu.
* Dobre/loše boje u paleti za daltonizam moraju se razlikovati i po svjetlini, kako bi ostale razlučive u sivim tonovima.
* Tekst koji se šalje programu za govor putuje standardnim ulazom ili u varijabli okoline, nikad unutar naredbenog retka, pa se odgovor nikad ne može zamijeniti za opciju (jedinično testirano).

## Što **nije** provjereno

* Aplikacija nije isprobana sa stvarnim čitačem zaslona (NVDA, JAWS, Narrator, VoiceOver, Orca). Stablo pristupačnosti dolazi iz egui/AccessKita; gumbi samo s ikonom mogu biti loše najavljeni. Prijave su dobrodošle.
* Čitanje naglas koristi `espeak-ng`/`espeak`/`spd-say` na Linuxu, `say` na macOS-u i System.Speech putem PowerShella na Windowsu. Testirana je samo izgradnja naredbe; sam govor ovdje nije slušan. Na macOS-u i Windowsu jezik glasa je onaj odabran u sustavu.
* Govorni *unos* prepušten je diktiranju operacijskog sustava (Windows `Win+H`, macOS dvaput `Fn`). Diktiranje bez interneta unutar aplikacije (whisper.cpp) planirano je u `ROADMAP-INTERCONNECT.md`.
* Skeniranje prekidačem (switch access) i praćenjem očiju nije implementirano; alati operacijskog sustava rade povrh podrške za tipkovnicu.
