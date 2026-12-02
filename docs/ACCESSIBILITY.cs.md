# Přístupnost

Colibri Companion má být použitelný pro co nejvíce lidí. Vše níže uvedené najdete v **Přístupnosti**
v horní liště (nebo pomocí `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Co je k dispozici

| Potřeba | Co aplikace dělá |
| --- | --- |
| Slabý zrak | Velikost textu od 80 % do 300 %; vysoce kontrastní vzhled; písmo Atkinson Hyperlegible (SIL OFL); větší mezery mezi řádky a tlačítky; silný obrys kolem položky, na které je klávesnice |
| Slepota | Rozhraní je zpřístupněno čtečkám obrazovky prostřednictvím AccessKit; každou odpověď lze přečíst nahlas hlasem samotného počítače (tlačítko, `Ctrl+Shift+S`, nebo automaticky) |
| Barvoslepost | Modro-oranžová paleta místo zeleno-červené ve všech třech vzhledech |
| Ruce a pohyb | Tlačítka vysoká až 64 bodů; celá aplikace funguje pouze s klávesnicí; nikdy se nevyžaduje tažení ani jemný pohyb Esc zavře otevřené okno, i když jste v textovém políčku, a žádné okno nikdy nepřeroste obrazovku. |
| Sluch | Aplikace nikdy nevydává zvuk a nikdy po vás nechce, abyste poslouchali; hlavní panel může blikat, když je odpověď hotová |
| Dyslexie, pozornost, kognitivní zátěž | Čitelné písmo, volnější řádky, žádná animace, jednoduché nabídky a styl odpovědí v *jednoduchém jazyce* (krátké věty, běžná slova) |

Sedm předvoleb (slabý zrak, slepota, těžko ovladatelné pohyby, dyslexie, snazší čtení, barvoslepost,
sluch) nastaví rozumné sady voleb jedním kliknutím; každou volbu pak lze změnit samostatně.

## Jak se to kontroluje

* Každá dvojice barvy textu a pozadí používaná rozhraním, ve všech třech vzhledech a se zapnutou i vypnutou
  paletou pro barvoslepé, musí dosáhnout kontrastu 4,5 : 1 (WCAG AA pro běžný text). Je to unit
  test (`theme::tests::every_look_is_readable`), takže změna barvy, která ho poruší, shodí sestavení.
* Dobré/špatné barvy v paletě pro barvoslepé se musí lišit také jasem, aby zůstaly
  rozlišitelné i v odstínech šedi.
* Text předávaný programu pro syntézu řeči putuje standardním vstupem nebo proměnnou prostředí, nikdy
  uvnitř příkazové řádky, takže odpověď nelze nikdy zaměnit za přepínač (unit testováno).

## Co **nebylo** ověřeno

* Aplikace nebyla vyzkoušena se skutečnou čtečkou obrazovky (NVDA, JAWS, Narrator, VoiceOver, Orca). Strom
  přístupnosti pochází z egui/AccessKit; tlačítka pouze s ikonou mohou být oznamována špatně. Hlášení jsou vítána.
* Předčítání používá `espeak-ng`/`espeak`/`spd-say` na Linuxu, `say` na macOS a System.Speech přes
  PowerShell ve Windows. Testována je jen konstrukce příkazu; samotná řeč zde slyšena nebyla. Na macOS
  a ve Windows je jazyk hlasu ten, který je zvolen v systému.
* Hlasový *vstup* je ponechán na diktování operačního systému (Windows `Win+H`, macOS dvakrát `Fn`).
  Offline diktování uvnitř aplikace (whisper.cpp) je plánováno v `ROADMAP-INTERCONNECT.md`.
* Skenování pro ovládání jedním tlačítkem a sledování očí není implementováno; nástroje operačního systému fungují nad podporou klávesnice.
