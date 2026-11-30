# Pristupačnost

Colibri Companion zamišljen je tako da ga može koristiti što više ljudi. Sve navedeno u nastavku
dostupno je iz **Accessibility** u gornjoj traci (ili s `Ctrl+Shift+A`).

## Što postoji

| Potreba | Što aplikacija radi |
| --- | --- |
| Slabovidnost | Veličina teksta od 80 % do 300 %; izgled visokog kontrasta; font Atkinson Hyperlegible (SIL OFL); više razmaka između redaka i gumba; debeli obrub oko stavke na kojoj je tipkovnica |
| Sljepoća | Sučelje je čitačima zaslona izloženo putem AccessKita; svaki se odgovor može pročitati naglas glasom samog računala (gumb, `Ctrl+Shift+S` ili automatski) |
| Sljepoća za boje | Plavo/narančasta paleta umjesto zeleno/crvene u sva tri izgleda |
| Ruke i pokreti | Gumbi visoki do 64 točke; cijela aplikacija radi samo tipkovnicom; nikada se ne traži povlačenje ni fini pokreti Esc zatvara otvoreni prozor, čak i iz tekstualnog okvira, a nijedan prozor nikada ne preraste zaslon. |
| Sluh | Aplikacija nikada ne proizvodi zvuk i nikada ne traži da slušate; programska traka može zatreperiti kada je odgovor spreman |
| Disleksija, pažnja, kognitivno opterećenje | Čitljiv font, rjeđi retci, bez animacija, jednostavni izbornici i stil odgovora *jednostavnim jezikom* (kratke rečenice, svakodnevne riječi) |

Sedam predložaka (slabovidnost, sljepoća, otežana kontrola pokreta, disleksija, lakše čitanje, sljepoća za
boje, sluh) jednim klikom postavlja razumne skupove opcija; zatim se svaka opcija može zasebno mijenjati.

## Kako se provjerava

* Svaki par boje teksta i boje pozadine koji sučelje koristi, u sva tri izgleda i s paletom za
  sljepoću za boje uključenom ili isključenom, mora dosegnuti kontrast 4,5 : 1 (WCAG AA za običan tekst). To je jedinični
  test (`theme::tests::every_look_is_readable`), pa promjena boje koja ga naruši ruši izgradnju.
* Dobre/loše boje u paleti za sljepoću za boje moraju se razlikovati i po svjetlini, kako bi ostale
  razlučive u sivim tonovima.
* Tekst poslan programu za govor putuje standardnim ulazom ili varijablom okoline, nikada
  unutar naredbenog retka, pa se odgovor nikada ne može zamijeniti za opciju (jedinično testirano).

## Što **nije** provjereno

* Aplikacija nije isprobana s pravim čitačem zaslona (NVDA, JAWS, Narrator, VoiceOver, Orca). Stablo
  pristupačnosti dolazi iz egui/AccessKita; gumbi samo s ikonom mogu biti loše najavljeni. Prijave su dobrodošle.
* Čitanje naglas koristi `espeak-ng`/`espeak`/`spd-say` na Linuxu, `say` na macOS-u i System.Speech preko
  PowerShella u sustavu Windows. Testirana je samo izgradnja naredbe; sam govor ovdje nije slušan. Na macOS-u
  i Windowsima jezik glasa je onaj odabran u sustavu.
* Govorni *unos* prepušten je diktiranju operacijskog sustava (Windows `Win+H`, macOS dvaput `Fn`).
  Diktiranje bez mreže unutar aplikacije (whisper.cpp) planirano je u `ROADMAP-INTERCONNECT.md`.
* Skeniranje prekidačem i praćenjem pogleda nije implementirano; alati operacijskog sustava rade povrh podrške za tipkovnicu.
