# Plán prepojení: od okna chatu k schopnému asistentovi

Cieľ: prepojiť lokálny model so všetkým, čo znásobuje jeho možnosti, pričom človek
zostáva pánom situácie. Každý krok dodržiava tri pravidlá: **najprv lokálne, nič neopustí počítač bez súhlasu,
každú akciu možno vidieť a vrátiť späť.**

## 0. Bezpečnostný rámec (postavený ako prvý, používa ho všetko nižšie)
- **Úrovne oprávnení** (pozri `platforms.rs`): Čítať → Hľadať → Zapisovať → Upozorniť → Konať. Pripojenie
  sa vytvorí na jednej úrovni a nikdy ju nemôže prekročiť.
- **Schvaľovacia karta** pre každý zápis, odoslanie a akciu: ukazuje presne, čo sa stane,
  s voľbami *Povoliť raz / Povoliť pre túto automatizáciu / Odmietnuť*. Čítanie kartu nepotrebuje.
- **Nedôveryhodný obsah** (webové stránky, issues, e-maily, dokumenty) je ohraničený a označený ako údaje.
  Volanie nástroja, ktoré nasleduje po nedôveryhodnom obsahu, sa vždy pýta znova. Toto je hlavná obrana
  proti prompt injection.
- **Rozpočty a brzdy**: kroky, volania modelu, minúty a bajty na jeden beh; jeden kláves *Zastaviť všetko*.
- **Auditný záznam** každej požiadavky, ktorá opustila počítač, a každej vykonanej akcie, v obyčajnom súbore.
- **Tajomstvá**: tokeny sú predvolene v pamäti; ich uloženie je výslovná voľba.

## 1. Nástroje pre model (znásobovač)
Colibri sprístupňuje volanie nástrojov na väčšine motorov. Program ponúka modelu malú, čestnú súpravu nástrojov:
webová stránka, vyhľadávanie, súbor z repozitára, hľadanie v priečinku, kalkulačka, Python v sandboxe, dotaz na tabuľku,
hľadanie v poznámkach, uloženie súboru, webhook. Model požiada, program skontroluje úroveň a schválenie, spustí nástroj
a vráti výsledok ako údaje.

## 2. MCP: jedna zástrčka pre tisíce nástrojov
Hovoriť Model Context Protocol ako klient (a ponechať `coli mcp` ako server). Každý server MCP
(súbory, databázy, prehliadače, kalendáre, dizajnérske nástroje, domáce zariadenia) sa stane dostupným podľa
rovnakých pravidiel schvaľovania. Je to najväčší skok v dosahu s najmenším množstvom kódu.

## 3. Pamäť a vedomosti, ktoré rastú s vami
- Lokálny index (zatiaľ BM25, neskôr embeddingy) nad priečinkami, poznámkami, uloženými rozhovormi, kódom, archívmi pošty.
- Odpovede citujú pasáž, ktorú použili; „ukáž mi kde“ ju otvorí.
- Offline knižnice: Wikipédia cez Kiwix, snímky arXiv a Wikidata, príručky, zákony.
- *Súhvezdie*: spomienky ako prepojené hviezdy (štítky, ľudia, projekty), ktoré môžete vidieť a upravovať.

## 4. Zmysly a hlas (všetko lokálne)
- Sluch: whisper.cpp na diktovanie a prepisy stretnutí.
- Reč: Piper alebo hlas systému, podľa jazyka rozhrania.
- Zrak: modely, ktoré prijímajú obrázky (colibri uvádza, ktoré), plus OCR (Tesseract) pre skeny a
  fotografie papiera, plus kamera alebo snímka obrazovky na požiadanie.
- Tvorba: Qwen-Image cez colibri, ComfyUI alebo Stable Diffusion pre obrázky; nástroje pre zvuk a video,
  keď sa objavia.

## 5. Mnoho myslí
- **Súboj**: slepé A/B s Elo, aby ste zistili, ktorý model je najlepší *pre vás*.
- **Rada**: odpovedá niekoľko modelov, model-sudca ich zlúči a upozorní na nezhody.
- **Smerovač**: malý rýchly model pre ľahké otázky, veľký pre ťažké, vyberaný
  rozhodovacím modelom (colibri dodáva Laya, GLiNER2.5-Decide, Clef).
- **Špecialisti**: kód, preklad, videnie, každý vyberaný automaticky, každý vymeniteľný.

## 6. Presnosť: nech sa model skontroluje sám
- Spustiť Python, ktorý napíše, v sandboxe a ukázať skutočný výstup.
- Jednotkové testy pre kód, ktorý vytvorí, spustené pred jeho ponúknutím.
- Sebakonzistencia (opýtať sa dvakrát, porovnať), povinné citácie pre fakty, prepínač „ukáž svoje zdroje“
  a malý evaluačný rámec s intervalmi spoľahlivosti (ako to robí LocalMind).

## 7. Agenti a automatizácie
Uložené reťazce krokov (čítať, pýtať sa, skontrolovať, uložiť, upozorniť) so spúšťačmi: ručne, podľa rozvrhu,
keď sa zmení priečinok, keď príde webhook. Šablóny: ranný prehľad, návrh triedenia schránky,
sledovač repozitára, poznámky zo stretnutia, výskumný prehľad, týždenné zhodnotenie. Každý krok ukazuje svoju úroveň.

## 8. Zariadenia a fyzický svet (posledné a najopatrnejšie)
Home Assistant, MQTT, sériové zariadenia, 3D tlačiarne, kamery. Predvolene len na čítanie; akcie cez zoznam povolených;
nikdy zámky, alarmy ani nič kritické pre bezpečnosť.

## 9. Viac počítačov, jeden mozog
Zdieľať model v domácej sieti (silný počítač poskytuje, notebook používa), synchronizovať zadania,
pamäť a nastavenia medzi strojmi (šifrovane, peer to peer, bez cloudu) a rozdeľovať prácu medzi
GPU tam, kde to motor podporuje.

## 10. Nech je to bez námahy
Sprievodca prvým spustením, ktorý vyberie model pre hardvér, *Jednoduchý režim* s piatimi tlačidlami, pripojenia jedným kliknutím
z katalógu, návrhy „čo s tým môžem robiť?“, viditeľný panel „čo model práve vidí“
a všetko v ôsmich jazykoch.

## Poradie prác
1. Priečinky a veľké súbory, knižnica zadaní, štýly odpovedí (hotovo).
2. Online prístup, GitHub/GitLab/Gitea/webové stránky, katalóg (prebieha).
3. Schvaľovacie karty, auditný záznam, rozpočty (bezpečnostný rámec).
4. Automatizácie s webhookmi a upozorneniami.
5. Súboj, rada, smerovač.
6. Nástroje pre model, potom klient MCP.
7. Index a pamäť, hlas a OCR.
8. Zariadenia, viac strojov.

Čo *nie je* sľúbené: nič z toho zatiaľ nebolo otestované so skutočnými motormi colibri s volaním nástrojov
a každá externá služba časom mení svoje API; položky označené „plánované“ v
katalógu sú plány, nie funkcie.
