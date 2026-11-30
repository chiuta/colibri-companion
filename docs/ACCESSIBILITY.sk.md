# Prístupnosť

Colibri Companion má byť použiteľný pre čo najviac ľudí. Všetko nižšie je
dostupné cez **Accessibility** v hornej lište (alebo `Ctrl+Shift+A`).

## Čo je k dispozícii

| Potreba | Čo aplikácia robí |
| --- | --- |
| Slabý zrak | Veľkosť textu od 80 % do 300 %; vysokokontrastný vzhľad; písmo Atkinson Hyperlegible (SIL OFL); viac miesta medzi riadkami a tlačidlami; hrubý obrys okolo položky, na ktorej je klávesnica |
| Nevidiaci | Rozhranie sa sprístupňuje čítačkám obrazovky cez AccessKit; každú odpoveď možno nahlas prečítať hlasom samotného počítača (tlačidlo, `Ctrl+Shift+S`, alebo automaticky) |
| Farbosleposť | Modro-oranžová paleta namiesto zeleno-červenej vo všetkých troch vzhľadoch |
| Ruky a pohyb | Tlačidlá vysoké až 64 bodov; celá aplikácia funguje iba z klávesnice; nikdy sa nevyžaduje presúvanie ani jemný pohyb. Esc zavrie otvorené okno, aj z textového poľa, a žiadne okno nikdy nepresiahne obrazovku. |
| Sluch | Aplikácia nikdy nevydáva zvuk a nikdy nežiada, aby ste počúvali; panel úloh môže zablikať, keď je odpoveď pripravená |
| Dyslexia, pozornosť, kognitívna záťaž | Čitateľné písmo, voľnejšie riadky, žiadna animácia, jednoduché ponuky a štýl odpovedí *plain language* (krátke vety, bežné slová) |

Sedem predvolieb (slabý zrak, nevidiaci, ťažko ovládateľné pohyby, dyslexia, ľahšie čítanie, farbosleposť,
sluch) nastaví rozumné balíky možností jedným kliknutím; každú možnosť potom možno zmeniť samostatne.

## Ako sa to kontroluje

* Každá dvojica farby textu a pozadia používaná rozhraním, vo všetkých troch vzhľadoch a so zapnutou
  aj vypnutou paletou pre farbosleposť, musí dosiahnuť kontrast 4,5 : 1 (WCAG AA pre bežný text). Ide o jednotkový
  test (`theme::tests::every_look_is_readable`), takže zmena farby, ktorá ho poruší, zlyhá pri zostavení.
* Farby dobrý/zlý v palete pre farbosleposť sa musia líšiť aj jasom, aby zostali
  rozlíšiteľné v odtieňoch sivej.
* Text odoslaný rečovému programu putuje cez štandardný vstup alebo premennú prostredia, nikdy
  v príkazovom riadku, takže odpoveď sa nemôže nikdy zameniť za voľbu (otestované jednotkovým testom).

## Čo **nebolo** overené

* Aplikácia nebola vyskúšaná so skutočnou čítačkou obrazovky (NVDA, JAWS, Narrator, VoiceOver, Orca). Strom
  prístupnosti pochádza z egui/AccessKit; tlačidlá iba s ikonou sa môžu oznamovať zle. Hlásenia sú vítané.
* Hlasné čítanie používa `espeak-ng`/`espeak`/`spd-say` v Linuxe, `say` v macOS a System.Speech cez
  PowerShell vo Windows. Otestovalo sa iba zostavenie príkazu; samotná reč sa tu nepočula. V macOS
  a vo Windows je jazyk hlasu ten, ktorý je zvolený v systéme.
* Hlasový *vstup* sa necháva na diktovanie operačného systému (Windows `Win+H`, macOS dvakrát `Fn`).
  Diktovanie offline priamo v aplikácii (whisper.cpp) je naplánované v `ROADMAP-INTERCONNECT.md`.
* Skenovanie pre spínačový prístup a sledovanie očí nie je implementované; nástroje operačného systému fungujú nad podporou klávesnice.
