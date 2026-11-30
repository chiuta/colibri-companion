# Přístupnost

Colibri Companion má být použitelný pro co nejvíce lidí. Vše níže je dostupné v horní liště pod **Přístupnost** (nebo zkratkou `Ctrl+Shift+A`).

## Co je k dispozici

| Potřeba | Co aplikace dělá |
| --- | --- |
| Slabý zrak | Velikost textu od 80 % do 300 %; vysoce kontrastní vzhled; písmo Atkinson Hyperlegible (SIL OFL); větší mezery mezi řádky a tlačítky; silný obrys kolem položky, na které je klávesnice |
| Slepota | Rozhraní je zpřístupněno čtečkám obrazovky přes AccessKit; každou odpověď lze přečíst nahlas hlasem samotného počítače (tlačítko, `Ctrl+Shift+S` nebo automaticky) |
| Barvoslepost | Modro-oranžová paleta místo zelené a červené ve všech třech vzhledech |
| Ruce a pohyb | Tlačítka vysoká až 64 bodů; celá aplikace funguje jen s klávesnicí; nikdy se nevyžaduje přetahování ani jemný pohyb Esc zavře otevřené okno, i z textového pole, a žádné okno nikdy nepřeroste obrazovku. |
| Sluch | Aplikace nikdy nevydává zvuk a nikdy po vás nechce, abyste poslouchali; když je odpověď hotová, může blikat hlavní panel |
| Dyslexie, pozornost, kognitivní zátěž | Čitelné písmo, volnější řádky, žádné animace, jednoduché nabídky a styl odpovědí *prostým jazykem* (krátké věty, běžná slova) |

Sedm předvoleb (slabý zrak, slepota, obtížně ovladatelné pohyby, dyslexie, snazší čtení, barvoslepost, sluch) nastaví rozumné sady voleb jedním kliknutím; každou volbu pak můžete změnit zvlášť.

## Jak se to ověřuje

* Každá dvojice barvy textu a pozadí použitá v rozhraní, ve všech třech vzhledech a se zapnutou i vypnutou paletou pro barvoslepé, musí dosáhnout kontrastu 4,5 : 1 (WCAG AA pro běžný text). Je to jednotkový test (`theme::tests::every_look_is_readable`), takže změna barev, která ho poruší, shodí sestavení.
* Dobré a špatné barvy v paletě pro barvoslepé se musí lišit také jasem, aby zůstaly rozlišitelné v odstínech šedi.
* Text předávaný hlasovému programu putuje standardním vstupem nebo proměnnou prostředí, nikdy v příkazové řádce, takže odpověď nemůže být omylem považována za volbu (otestováno jednotkovým testem).

## Co **nebylo** ověřeno

* Aplikace nebyla vyzkoušena se skutečnou čtečkou obrazovky (NVDA, JAWS, Narrator, VoiceOver, Orca). Strom přístupnosti pochází z egui/AccessKit; tlačítka jen s ikonou mohou být oznamována špatně. Hlášení uvítáme.
* Čtení nahlas používá v Linuxu `espeak-ng`/`espeak`/`spd-say`, v macOS `say` a ve Windows System.Speech přes PowerShell. Testuje se jen sestavení příkazu; samotná řeč tu slyšena nebyla. V macOS a ve Windows je jazyk hlasu ten, který je zvolen v systému.
* Hlasový *vstup* je ponechán na diktování operačního systému (Windows `Win+H`, macOS dvakrát `Fn`). Offline diktování přímo v aplikaci (whisper.cpp) je plánováno v `ROADMAP-INTERCONNECT.md`.
* Skenování pro ovládání spínačem a sledování očí není implementováno; nástroje operačního systému fungují nad podporou klávesnice.
