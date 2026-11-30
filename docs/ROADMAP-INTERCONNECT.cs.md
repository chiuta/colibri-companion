# Plán propojení: od okna chatu k schopnému asistentovi

Cíl: propojit místní model se vším, co znásobuje jeho možnosti, přičemž rozhoduje stále člověk. Každý krok dodržuje tři pravidla: **nejdřív místně, nic neodejde bez souhlasu, každou akci lze vidět a vrátit zpět.**

## 0. Bezpečnostní rámec (vybudován první, používá ho vše níže)
- **Úrovně schopností** (viz `platforms.rs`): Čtení → Hledání → Zápis → Upozornění → Akce. Připojení se vytvoří na jedné úrovni a nikdy ji nemůže překročit.
- **Schvalovací karta** pro každý zápis, odeslání a akci: ukazuje přesně, co se stane, s volbami *Povolit jednou / Povolit pro tuto automatizaci / Odmítnout*. Čtení kartu nepotřebuje.
- **Nedůvěryhodný obsah** (webové stránky, issues, e-maily, dokumenty) je ohraničen a označen jako data. Volání nástroje, které následuje po nedůvěryhodném obsahu, se vždy znovu ptá. To je hlavní obrana proti prompt injection.
- **Rozpočty a brzdy**: kroky, volání modelu, minuty a bajty na běh; jedna klávesa *Zastavit vše*.
- **Auditní log** každého požadavku, který opustil počítač, a každé provedené akce, v prostém souboru.
- **Tajné údaje**: tokeny jsou ve výchozím stavu jen v paměti; jejich uložení je výslovná volba.

## 1. Nástroje pro model (násobitel)
Colibri zpřístupňuje volání nástrojů ve většině enginů. Program nabízí modelu malou, poctivou sadu nástrojů: webová stránka, hledání, soubor v repozitáři, hledání ve složce, kalkulačka, Python v sandboxu, dotaz do tabulky, hledání v poznámkách, uložení souboru, webhook. Model požádá, program zkontroluje úroveň a schválení, nástroj spustí a výsledek vrátí jako data.

## 2. MCP: jedna zásuvka pro tisíce nástrojů
Mluvit Model Context Protocolem jako klient (a ponechat `coli mcp` jako server). Každý server MCP (soubory, databáze, prohlížeče, kalendáře, designové nástroje, domácí zařízení) se stane dostupným za stejných pravidel schvalování. Je to největší skok v dosahu za nejméně kódu.

## 3. Paměť a znalosti, které s vámi rostou
- Místní index (nyní BM25, později embeddingy) nad složkami, poznámkami, uloženými chaty, kódem, poštovními archivy.
- Odpovědi citují použitou pasáž; „ukaž mi kde“ ji otevře.
- Offline knihovny: Wikipedie přes Kiwix, snímky arXiv a Wikidat, příručky, zákony.
- *Konstelace*: vzpomínky jako propojené hvězdy (štítky, lidé, projekty), které můžete vidět a upravovat.

## 4. Smysly a hlas (vše místně)
- Sluch: whisper.cpp pro diktování a přepisy schůzek.
- Řeč: Piper nebo systémový hlas, podle jazyka rozhraní.
- Zrak: modely, které berou obrázky (colibri uvádí které), plus OCR (Tesseract) pro skeny a fotografie papíru, plus kamera nebo snímek obrazovky na požádání.
- Tvorba: Qwen-Image přes colibri, ComfyUI nebo Stable Diffusion pro obrázky; nástroje pro zvuk a video, jakmile se objeví.

## 5. Mnoho myslí
- **Souboj**: slepé A/B s Elo, aby se zjistilo, který model je nejlepší *pro vás*.
- **Rada**: odpovídá několik modelů, soudcovský model je sloučí a označí neshody.
- **Směrovač**: malý rychlý model pro snadné otázky, velký pro těžké, vybíraný rozhodovacím modelem (colibri dodává Laya, GLiNER2.5-Decide, Clef).
- **Specialisté**: kód, překlad, vidění, každý vybraný automaticky, každý vyměnitelný.

## 6. Přesnost: nechat model kontrolovat sám sebe
- Spustit Python, který napíše, v sandboxu a ukázat skutečný výstup.
- Jednotkové testy k vytvořenému kódu, spuštěné před jeho nabídnutím.
- Vlastní konzistence (zeptat se dvakrát, porovnat), povinné citace u faktů, přepínač „ukaž své zdroje“ a malý testovací rámec s intervaly spolehlivosti (jako v LocalMind).

## 7. Agenti a automatizace
Uložené řetězce kroků (číst, zeptat se, zkontrolovat, uložit, upozornit) se spouštěči: ručně, podle rozvrhu, když se změní složka, když přijde webhook. Šablony: ranní přehled, návrh třídění doručené pošty, hlídač repozitáře, zápis ze schůzky, rešeršní shrnutí, týdenní přehled. Každý krok ukazuje svou úroveň.

## 8. Zařízení a fyzický svět (nakonec a nejopatrněji)
Home Assistant, MQTT, sériová zařízení, 3D tiskárny, kamery. Ve výchozím stavu jen pro čtení; akce přes seznam povolených; nikdy zámky, alarmy ani nic kritického pro bezpečnost.

## 9. Několik počítačů, jeden mozek
Sdílet model po domácí síti (silné PC poskytuje, notebook používá), synchronizovat prompty, paměť a nastavení mezi stroji (šifrovaně, peer to peer, bez cloudu) a rozdělit práci mezi GPU, kde to engine podporuje.

## 10. Udělat to bez námahy
Průvodce prvním spuštěním, který vybere model pro dané hardwarové vybavení, *Jednoduchý režim* s pěti tlačítky, připojení jedním kliknutím z katalogu, návrhy „co s tím mohu dělat?“, viditelný panel „co model právě vidí“ a vše v osmi jazycích.

## Pořadí prací
1. Složky a velké soubory, knihovna promptů, styly odpovědí (hotovo).
2. Online přístup, GitHub/GitLab/Gitea/webové stránky, katalog (probíhá).
3. Schvalovací karty, auditní log, rozpočty (bezpečnostní rámec).
4. Automatizace s webhooky a upozorněními.
5. Souboj, rada, směrovač.
6. Nástroje pro model, poté klient MCP.
7. Index a paměť, hlas a OCR.
8. Zařízení, více strojů.

Co *není* slíbeno: nic z toho dosud nebylo otestováno se skutečnými enginy colibri s voláním nástrojů a každá externí služba časem mění své API; položky označené v katalogu „planned“ jsou plány, ne funkce.
