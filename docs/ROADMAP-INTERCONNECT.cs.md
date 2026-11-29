# Plán propojení: od chatového okna ke schopnému asistentovi

Cíl: propojit lokální model se vším, co násobí jeho schopnosti, zatímco člověk
zůstává u řízení. Každý krok dodržuje tři pravidla: **nejdřív lokálně, nic neodejde
bez vašeho ano, každou akci je vidět a lze ji vrátit.**

## 0. Bezpečnostní rámec (vzniká první, používá ho vše níže)
- **Úrovně oprávnění** (viz `platforms.rs`): Číst → Hledat → Zapisovat → Upozornit → Jednat. Připojení
  se vytvoří na jedné úrovni a nikdy ji nemůže překročit.
- **Schvalovací karta** pro každý zápis, odeslání a akci: ukáže přesně, co se stane,
  s volbami *Povolit jednou / Povolit pro tuto automatizaci / Odmítnout*. Čtení kartu nepotřebuje.
- **Nedůvěryhodný obsah** (webové stránky, issues, e-maily, dokumenty) je oddělen a označen jako data.
  Volání nástroje, které následuje po nedůvěryhodném obsahu, se vždy znovu zeptá. To je hlavní obrana
  proti prompt injection.
- **Rozpočty a brzdy**: kroky, volání modelu, minuty a bajty na běh; jedna klávesa *Zastavit vše*.
- **Auditní záznam** každého požadavku, který opustil počítač, a každé provedené akce, v prostém souboru.
- **Tajemství**: tokeny žijí ve výchozím stavu v paměti; jejich uložení je výslovná volba.

## 1. Nástroje pro model (násobitel)
Colibri zpřístupňuje volání nástrojů na většině enginů. Program nabídne modelu malou, poctivou sadu nástrojů:
webová stránka, hledání, soubor z repozitáře, hledání ve složce, kalkulačka, Python v izolovaném prostředí (sandbox), dotaz do tabulky,
hledání v poznámkách, uložení souboru, webhook. Model požádá, program zkontroluje úroveň a schválení, nástroj spustí
a vrátí výsledek jako data.

## 2. MCP: jedna zástrčka pro tisíce nástrojů
Mluvit protokolem Model Context Protocol jako klient (a ponechat `coli mcp` jako server). Jakýkoli server MCP
(soubory, databáze, prohlížeče, kalendáře, designové nástroje, domácí zařízení) se stane dostupným pod
stejnými pravidly schvalování. To je největší skok v dosahu s nejmenším množstvím kódu.

## 3. Paměť a znalosti, které s vámi rostou
- Lokální index (nyní BM25, později embeddingy) nad složkami, poznámkami, uloženými chaty, kódem, poštovními archivy.
- Odpovědi citují pasáž, kterou použily; „ukaž mi kde“ ji otevře.
- Offline knihovny: Wikipedie přes Kiwix, snímky arXiv a Wikidata, příručky, zákony.
- *Konstelace*: vzpomínky jako propojené hvězdy (štítky, lidé, projekty), které vidíte a můžete upravovat.

## 4. Smysly a hlas (vše lokálně)
- Sluch: whisper.cpp pro diktování a přepisy schůzek.
- Mluvení: Piper nebo systémový hlas, podle jazyka rozhraní.
- Vidění: modely, které přijímají obrázky (colibri uvádí které), plus OCR (Tesseract) pro skeny a
  fotografie papíru, plus kamera nebo snímek obrazovky na požádání.
- Tvorba: Qwen-Image přes colibri, ComfyUI nebo Stable Diffusion pro obrázky; nástroje pro zvuk a video,
  jakmile se objeví.

## 5. Mnoho myslí
- **Souboj**: slepé A/B s Elo, abyste zjistili, který model je nejlepší *pro vás*.
- **Rada**: odpovídá několik modelů, soudcovský model je sloučí a upozorní na neshody.
- **Směrovač**: malý rychlý model pro snadné otázky, velký pro těžké, vybíraný
  rozhodovacím modelem (colibri dodává Laya, GLiNER2.5-Decide, Clef).
- **Specialisté**: kód, překlad, vidění, každý vybraný automaticky, každý vyměnitelný.

## 6. Přesnost: nechat model kontrolovat sám sebe
- Spustit Python, který napíše, v izolovaném prostředí a ukázat skutečný výstup.
- Unit testy pro kód, který vytvoří, spuštěné dříve, než je nabídnut.
- Samokonzistence (zeptat se dvakrát, porovnat), citace vyžadované u faktů, přepínač „ukaž zdroje“
  a malý hodnoticí nástroj s intervaly spolehlivosti (jako to dělá LocalMind).

## 7. Agenti a automatizace
Uložené řetězce kroků (číst, zeptat se, zkontrolovat, uložit, upozornit) se spouštěči: ručně, podle rozvrhu,
při změně složky, při příchodu webhooku. Šablony: ranní přehled, návrh třídění pošty,
hlídač repozitáře, poznámky ze schůzky, výzkumný souhrn, týdenní přehled. Každý krok ukazuje svou úroveň.

## 8. Zařízení a fyzický svět (naposled a s největší opatrností)
Home Assistant, MQTT, sériová zařízení, 3D tiskárny, kamery. Ve výchozím stavu jen pro čtení; akce přes
seznam povolených; nikdy zámky, alarmy ani cokoli kritického pro bezpečnost.

## 9. Více počítačů, jeden mozek
Sdílet model přes domácí síť (silný počítač poskytuje, notebook ho používá), synchronizovat prompty,
paměť a nastavení mezi stroji (šifrovaně, peer to peer, bez cloudu) a rozdělovat práci mezi
GPU tam, kde to engine podporuje.

## 10. Udělat to bez námahy
Průvodce prvním spuštěním, který vybere model pro daný hardware, *Jednoduchý režim* s pěti tlačítky, připojení
jedním kliknutím z katalogu, návrhy „co s tím mohu dělat?“, viditelný panel „co model právě vidí“
a všechno v osmi jazycích.

## Pořadí práce
1. Složky a velké soubory, knihovna promptů, styly odpovědí (hotovo).
2. Online přístup, GitHub/GitLab/Gitea/webové stránky, katalog (probíhá).
3. Schvalovací karty, auditní záznam, rozpočty (bezpečnostní rámec).
4. Automatizace s webhooky a upozorněními.
5. Souboj, rada, směrovač.
6. Nástroje pro model, pak klient MCP.
7. Index a paměť, hlas a OCR.
8. Zařízení, více strojů.

Co *není* slíbeno: nic z toho zatím nebylo vyzkoušeno se skutečnými enginy colibri s voláním nástrojů
a každá externí služba časem mění své API; položky označené v katalogu jako „plánováno“
jsou plány, ne funkce.
