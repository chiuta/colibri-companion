# Prístupnosť

Colibri Companion má byť použiteľný pre čo najviac ľudí. Všetko nižšie nájdete v časti **Prístupnosť**
v hornom paneli (alebo cez `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Čo tu je

| Potreba | Čo aplikácia robí |
| --- | --- |
| Slabý zrak | Veľkosť textu od 80 % do 300 %; vysokokontrastný vzhľad; písmo Atkinson Hyperlegible (SIL OFL); viac miesta medzi riadkami a tlačidlami; hrubý obrys okolo položky, na ktorej je klávesnica |
| Nevidiaci | Rozhranie je sprístupnené čítačkám obrazovky cez AccessKit; každú odpoveď možno nechať prečítať nahlas vlastným hlasom počítača (tlačidlo, `Ctrl+Shift+S` alebo automaticky) |
| Poruchy farebného videnia | Modro-oranžová paleta namiesto zeleno-červenej vo všetkých troch vzhľadoch |
| Ruky a pohyb | Tlačidlá vysoké až 64 bodov; celá aplikácia funguje len s klávesnicou; nikdy sa nevyžaduje ťahanie ani jemný pohyb. Esc zatvorí otvorené okno, aj z textového poľa, a žiadne okno nikdy nepresiahne obrazovku. |
| Sluch | Aplikácia nikdy nevydáva zvuk a nikdy nevyžaduje počúvanie; panel úloh môže blikať, keď je odpoveď hotová |
| Dyslexia, pozornosť, kognitívna záťaž | Čitateľné písmo, voľnejšie riadky, žiadne animácie, jednoduché ponuky a štýl odpovedí *jednoduchým jazykom* (krátke vety, bežné slová) |

Sedem predvolieb (slabý zrak, nevidiaci, ťažko ovládateľné pohyby, dyslexia, ľahšie čítanie, poruchy
farebného videnia, sluch) nastaví rozumné balíky možností jedným kliknutím; každú možnosť potom možno zmeniť samostatne.

## Ako sa to kontroluje

* Každá dvojica farby textu a pozadia, ktorú rozhranie používa, vo všetkých troch vzhľadoch a so
  zapnutou aj vypnutou paletou pre poruchy farebného videnia, musí dosiahnuť kontrast 4,5 : 1 (WCAG AA pre bežný text). Ide o jednotkový
  test (`theme::tests::every_look_is_readable`), takže zmena farby, ktorá ho poruší, zlyhá pri zostavení.
* Dobré/zlé farby v palete pre poruchy farebného videnia sa musia líšiť aj jasom, aby zostali
  rozlíšiteľné v odtieňoch sivej.
* Text odosielaný programu na reč putuje cez štandardný vstup alebo v premennej prostredia, nikdy
  v príkazovom riadku, takže odpoveď sa nikdy nemôže zamieňať s voľbou (testované jednotkovým testom).

## Čo **nebolo** overené

* Aplikácia nebola vyskúšaná so skutočnou čítačkou obrazovky (NVDA, JAWS, Narrator, VoiceOver, Orca). Strom
  prístupnosti pochádza z egui/AccessKit; tlačidlá len s ikonou sa môžu oznamovať zle. Hlásenia sú vítané.
* Čítanie nahlas používa `espeak-ng`/`espeak`/`spd-say` na Linuxe, `say` na macOS a System.Speech cez
  PowerShell vo Windows. Otestovaná je len konštrukcia príkazu; samotná reč tu nebola počuť. Na macOS
  a vo Windows je jazyk hlasu ten, ktorý je zvolený v systéme.
* Hlasový *vstup* sa necháva na diktovanie operačného systému (Windows `Win+H`, macOS dvakrát `Fn`).
  Offline diktovanie priamo v aplikácii (whisper.cpp) je plánované v `ROADMAP-INTERCONNECT.md`.
* Skenovanie pre ovládanie jedným tlačidlom a sledovaním očí nie je implementované; nástroje operačného systému fungujú nad podporou klávesnice.
