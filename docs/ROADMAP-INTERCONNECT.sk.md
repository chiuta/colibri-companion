# Plán prepojenia: od okna chatu k schopnému asistentovi

Cieľ: pripojiť lokálny model ku všetkému, čo znásobuje jeho možnosti, pričom
človek zostáva pánom situácie. Každý krok dodržiava tri pravidlá: **najprv lokálne, nič neodíde
bez súhlasu, každú akciu možno vidieť a vrátiť späť.**

## 0. Bezpečnostný rámec (budovaný ako prvý, využívaný všetkým nižšie)
- **Úrovne schopností** (pozri `platforms.rs`): Read → Search → Write → Notify → Act. Pripojenie
  sa vytvorí na jednej úrovni a nikdy ju nemôže prekročiť.
- **Schvaľovacia karta** pre každý zápis, odoslanie a akciu: presne ukáže, čo sa stane,
  s voľbami *Allow once / Allow for this automation / Refuse*. Čítanie kartu nepotrebuje.
- **Nedôveryhodný obsah** (webové stránky, issues, e-maily, dokumenty) je ohradený a označený ako dáta.
  Volanie nástroja, ktoré nasleduje po nedôveryhodnom obsahu, sa vždy pýta znova. Toto je hlavná obrana
  proti prompt injection.
- **Rozpočty a brzdy**: kroky, volania modelu, minúty a bajty na jeden beh; jeden kláves *Stop everything*.
- **Záznam auditu** každej požiadavky, ktorá opustila počítač, a každej vykonanej akcie, v obyčajnom súbore.
- **Tajomstvá**: tokeny sú predvolene v pamäti; ich uloženie je výslovná voľba.

## 1. Nástroje pre model (násobič)
Colibri sprístupňuje volanie nástrojov na väčšine enginov. Program ponúka modelu malú, úprimnú súpravu nástrojov:
webová stránka, vyhľadávanie, súbor z repozitára, hľadanie v priečinku, kalkulačka, Python v sandboxe, dopyt do tabuľky,
hľadanie v poznámkach, uloženie súboru, webhook. Model požiada, program skontroluje úroveň a schválenie, vykoná to
a vráti výsledok ako dáta.

## 2. MCP: jedna zástrčka pre tisíce nástrojov
Hovoriť Model Context Protocol ako klient (a ponechať `coli mcp` ako server). Každý server MCP
(súbory, databázy, prehliadače, kalendáre, dizajnové nástroje, domáce zariadenia) sa sprístupní pod
rovnakými pravidlami schvaľovania. Toto je najväčší skok v dosahu s najmenším množstvom kódu.

## 3. Pamäť a znalosti, ktoré rastú s vami
- Lokálny index (zatiaľ BM25, neskôr embeddingy) cez priečinky, poznámky, uložené chaty, kód, poštové archívy.
- Odpovede citujú pasáž, ktorú použili; „ukáž mi kde“ ju otvorí.
- Offline knižnice: Wikipédia cez Kiwix, snímky arXiv a Wikidata, príručky, zákony.
- *Konštelácia*: spomienky ako prepojené hviezdy (značky, ľudia, projekty), ktoré vidíte a môžete upravovať.

## 4. Zmysly a hlas (všetko lokálne)
- Sluch: whisper.cpp na diktovanie a prepisy stretnutí.
- Reč: Piper alebo systémový hlas, podľa jazyka rozhrania.
- Zrak: modely, ktoré prijímajú obrázky (colibri uvádza, ktoré), plus OCR (Tesseract) pre skeny a
  fotografie papiera, plus kamera alebo snímka obrazovky na požiadanie.
- Tvorba: Qwen-Image cez colibri, ComfyUI alebo Stable Diffusion pre obrázky; zvukové a video nástroje,
  keď sa objavia.

## 5. Mnoho myslí
- **Duel**: slepé A/B s Elo, aby ste zistili, ktorý model je najlepší *pre vás*.
- **Rada**: odpovedá viac modelov, rozhodujúci model zlúči odpovede a označí nezhody.
- **Smerovač**: malý rýchly model na ľahké otázky, veľký na ťažké, vyberaný
  rozhodovacím modelom (colibri dodáva Laya, GLiNER2.5-Decide, Clef).
- **Špecialisti**: kód, preklad, videnie, každý vybraný automaticky, každý vymeniteľný.

## 6. Presnosť: nech sa model skontroluje sám
- Spustiť Python, ktorý napíše, v sandboxe a ukázať skutočný výstup.
- Jednotkové testy pre kód, ktorý vytvorí, spustené pred jeho ponúknutím.
- Sebakonzistencia (opýtať sa dvakrát, porovnať), povinné citácie pre fakty, prepínač „ukáž svoje zdroje“
  a malý hodnotiaci rámec s intervalmi spoľahlivosti (ako to robí LocalMind).

## 7. Agenti a automatizácie
Uložené reťazce krokov (čítať, opýtať sa, skontrolovať, uložiť, oznámiť) so spúšťačmi: ručne, podľa harmonogramu,
keď sa zmení priečinok, keď príde webhook. Šablóny: ranný prehľad, návrh triedenia schránky,
sledovanie repozitára, poznámky zo stretnutia, výskumný prehľad, týždenné zhodnotenie. Každý krok ukazuje svoju úroveň.

## 8. Zariadenia a fyzický svet (posledné a najopatrnejšie)
Home Assistant, MQTT, sériové zariadenia, 3D tlačiarne, kamery. Predvolene iba na čítanie; akcie cez
zoznam povolených; nikdy zámky, alarmy ani nič kritické pre bezpečnosť.

## 9. Viac počítačov, jeden mozog
Zdieľať model v domácej sieti (silný počítač poskytuje, notebook používa), synchronizovať prompty,
pamäť a nastavenia medzi strojmi (šifrovane, peer to peer, bez cloudu) a deliť prácu medzi
GPU, kde to engine podporuje.

## 10. Urobiť to bez námahy
Sprievodca prvým spustením, ktorý vyberie model pre hardvér, *Simple mode* s piatimi tlačidlami, pripojenia
na jedno kliknutie z katalógu, návrhy „čo s tým môžem robiť?“, viditeľný panel „čo model
práve vidí“ a všetko v ôsmich jazykoch.

## Poradie práce
1. Priečinky a veľké súbory, knižnica promptov, štýly odpovedí (hotovo).
2. Online prístup, GitHub/GitLab/Gitea/webové stránky, katalóg (prebieha).
3. Schvaľovacie karty, záznam auditu, rozpočty (bezpečnostný rámec).
4. Automatizácie s webhookmi a oznámeniami.
5. Duel, rada, smerovač.
6. Nástroje pre model, potom klient MCP.
7. Index a pamäť, hlas a OCR.
8. Zariadenia, viac strojov.

Čo sa *nesľubuje*: nič z toho zatiaľ nebolo testované proti skutočným enginom colibri s volaním nástrojov
a každá externá služba časom mení svoje API; položky označené v katalógu ako „planned“
sú plány, nie funkcie.
