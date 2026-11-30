# Accessibilitas

Colibri Companion ita destinatur ut a quam plurimis hominibus adhiberi possit. Omnia infra ab **Accessibility** in vecte summo (vel per `Ctrl+Shift+A`) attingi possunt.

## Quid adsit

| Necessitas | Quid applicatio faciat |
| --- | --- |
| Visus debilis | Magnitudo textus ab 80% ad 300%; species magni contrastus; littera Atkinson Hyperlegible (SIL OFL); plus spatii inter lineas et pulsatores; crassa linea circa rem in qua tabulatum est |
| Caecitas | Interfacies lectoribus screen per AccessKit exponitur; omne responsum voce ipsius computatri legi potest (pulsator, `Ctrl+Shift+S`, vel sponte) |
| Caecitas colorum | Palette caerulea/aurantiaca loco viridis/rubri in omnibus tribus speciebus |
| Manus et motus | Pulsatores usque ad 64 puncta alti; tota applicatio solo tabulato operatur; nulla tractio nec motus subtilis umquam requiritur Esc fenestram apertam claudit, etiam ex capsa textus, et nulla fenestra umquam screen excedit. |
| Auditus | Applicatio numquam sonum edit nec te audire iubet; vectis negotiorum micare potest cum responsum paratum est |
| Dyslexia, attentio, onus cognitivum | Littera legibilis, lineae laxiores, nulla animatio, tabulae simplices, et stilus responsi *plain language* (sententiae breves, verba cotidiana) |

Septem praeconfigurationes (visus debilis, caecitas, motus difficiles ad regendum, dyslexia, lectio facilior, caecitas colorum, auditus) sarcinas sensatas uno ictu statuunt; deinde omnis optio seorsum mutari potest.

## Quomodo probetur

* Omne par coloris textus et fundi ab interfacie adhibitum, in omnibus tribus speciebus et cum palette pro caecis colorum activa vel non, contrastum 4.5 : 1 (WCAG AA pro textu normali) attingere debet. Hoc est probatio unitatis (`theme::tests::every_look_is_readable`), ut mutatio coloris quae eam frangit aedificationem deficere faciat.
* Colores boni/mali in palette pro caecis colorum etiam claritate differre debent, ut in griseo distingui possint.
* Textus ad programma vocis missus per standard input vel variabilem ambitus iter facit, numquam intra lineam mandati, ut responsum numquam pro optione haberi possit (probatum unitate).

## Quid **non** verificatum sit

* Applicatio cum vero lectore screen (NVDA, JAWS, Narrator, VoiceOver, Orca) non est probata. Arbor accessibilitatis ab egui/AccessKit venit; pulsatores solis iconibus male annuntiari possunt. Nuntii grati sunt.
* Lectio voce alta `espeak-ng`/`espeak`/`spd-say` in Linux, `say` in macOS et System.Speech per PowerShell in Windows adhibet. Solum constructio mandati probata est; ipsa vox hic non audita est. In macOS et Windows lingua vocis ea est quae in systemate electa est.
* *Input* vocalis dictationi systematis operativi relinquitur (Windows `Win+H`, macOS `Fn` bis). Dictatio offline intra applicationem (whisper.cpp) in `ROADMAP-INTERCONNECT.md` disponitur.
* Scansio per commutatorem et per oculorum vestigationem non implentur; instrumenta systematis operativi supra sustentationem tabulati operantur.
