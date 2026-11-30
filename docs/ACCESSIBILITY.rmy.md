# Accessibility

Colibri Companion kerdilo te šaj te ćelen les sa but manuša sar šaj. Sa so avel tele arakhelpe ande **Accessibility** ando opral rindo (vaj `Ctrl+Shift+A`).

## So si odothe

| Nevoja | So kerel e aplikacia |
| --- | --- |
| Ladži dikhiben | Baripa le lilvarosko katar 80% dži ke 300%; jekh dikhiben le baro kontrasto; o typeface Atkinson Hyperlegible (SIL OFL); maj but than maškar e rindura thaj e butonura; jekh thanglo kontur pašal o than pe save si e tastatura |
| Kordipe | O interfaso si sikado le screen reader-urenge prin AccessKit; sako gendo šaj te genavel pes ando glaso le kompjuteroskoro korkoro (buton, `Ctrl+Shift+S`, vaj korkoro) |
| Kordipe le rangenge | Jekh paleta kaśni/narandži ando than le zeleno/lalo ande sa e trin dikhibena |
| Vasta thaj miškiben | Butonura dži ke 64 punktura baro; sa e aplikacia kerel buti numa le tastaturasa; ni kana na kamel te šuravel vaj te kerel kuče miškibena Esc phandel o putrado prozoro, ni katar jekh than le lilvarosko, thaj ni jekh prozoro na bariol maj but sar o ekrano. |
| Šunibe | E aplikacia ni kana na kerel zuralo thaj na mangel te šunes; e taskbar-i šaj te blicinel kana si gata jekh gendo |
| Disleksia, tikno dikhiben, kognitivo bar | Lašo typeface, maj boldo rindura, bi animacia, sasto menius, thaj jekh *plain language* stilo le gendengoro (kuče fraze, lašo lava) |

Efta preseturi (ladži dikhiben, kordipe, vasta save na astarenpe, disleksia, maj lokho genibe, kordipe le rangenge, šunibe) čhuven ando jekh klik e lašo kompleturi; paša kodo sako opcia šaj te avel paruvdi korkori.

## Sar si dikhlo

* Sako dojekh le rangenge le lilvarosko thaj le fonosko save si ande o interfaso, ande sa e trin dikhibena thaj le paleta le rangengiri kordipeske ukhardi vaj phandli, si te araćhol kontrasto 4.5 : 1 (WCAG AA ando normalo lilvaro). Kado si jekh unit test (`theme::tests::every_look_is_readable`), te jekh paruvipe le rangengoro phagel les, e build našalol.
* E lašo/nalašo rangi ande e paleta le rangengiri kordipeske si te si differite ni ando bljeso, te ačhon dikhle ni ande sivo.
* O lilvaro bičhado le programoske le glasoske džal pe standard input vaj ande jekh environment variable, ni kana ande e komanda, te jekh gendo ni kana na šaj te lelpe sar opcia (unit-testime).

## So **na** si dikhlo

* E aplikacia na si probime save jekh ćaćo screen reader (NVDA, JAWS, Narrator, VoiceOver, Orca). O accessibility tree avel katar egui/AccessKit; e butonura bi lilvaro šaj te si phende nalašes. Raportura si mangle.
* O genibe ando glaso kerel buti save `espeak-ng`/`espeak`/`spd-say` pe Linux, `say` pe macOS thaj System.Speech prin PowerShell pe Windows. Probime si numa sar kerelpe e komanda; o glaso korkoro na šundilo adaj. Pe macOS thaj Windows e čhib le glasoskiri si kodi so si alosardi ando sistemo.
* O *input* le glasoskoro ačhel le dictation-oske le operatingo sistemoske (Windows `Win+H`, macOS `Fn` duvar). Offline dictation andre ando aplikacia (whisper.cpp) si planuime ando `ROADMAP-INTERCONNECT.md`.
* Switch-access thaj eye-tracking scanning na si kerde; e instrumentura le operatingo sistemoske kerenbuti opral e tastatura.
