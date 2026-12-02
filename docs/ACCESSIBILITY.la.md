# Accessibilitas

Colibri Companion ita factum est ut a quam plurimis hominibus usurpari possit. Omnia infra attingi possunt ex **Accessibility** in tabula superiore (vel `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Quid adest

| Necessitas | Quid programma faciat |
| --- | --- |
| Visus debilis | Magnitudo textus ab 80% ad 300%; species summi contrastus; littera Atkinson Hyperlegible (SIL OFL); plus spatii inter lineas et tesseras; ambitus crassus circa rem in qua clavis tabulae est |
| Caecitas | Interfacies lectoribus screni per AccessKit exponitur; omne responsum voce ipsius computatri legi potest (tessera, `Ctrl+Shift+S`, vel sponte) |
| Caecitas colorum | Palette caerulea/aurantiaca loco viridis/rubri in omnibus tribus speciebus |
| Manus et motus | Tesserae usque ad 64 puncta altae; totum programma sola tabula clavium operatur; numquam trahere vel motus subtiles requiruntur Esc fenestram apertam claudit, etiam ex capsa textus, et nulla fenestra ultra scrinium crescit. |
| Auditus | Programma numquam sonum facit nec te audire rogat; tabula munerum micare potest cum responsum paratum est |
| Dyslexia, attentio, onus cognitivum | Littera legibilis, lineae laxiores, nulla animatio, menus simplices, et stilus responsi *sermonis simplicis* (sententiae breves, verba cotidiana) |

Septem praescripta (visus debilis, caecitas, motus difficiles ad regendum, dyslexia, lectio facilior, caecitas colorum, auditus) fasciculos optionum sensatos uno clic ponunt; deinde omnis optio seorsum mutari potest.

## Quomodo verificatur

* Omnis par coloris textus et fundi ab interfacie usurpati, in omnibus tribus speciebus et cum palette pro caecitate colorum accensa vel exstincta, contrastum 4.5 : 1 attingere debet (WCAG AA pro textu normali). Haec est probatio unitaria (`theme::tests::every_look_is_readable`), itaque mutatio coloris quae eam frangit constructionem deficere facit.
* Colores boni/mali in palette pro caecitate colorum etiam claritate differre debent, ut in scala cinerea distingui possint.
* Textus ad programma loquellae missus per inputum standardum vel variabilem ambitus fertur, numquam intra lineam imperativam, ut responsum numquam pro optione sumi possit (probatione unitaria).

## Quid **non** verificatum est

* Programma cum vero lectore screni (NVDA, JAWS, Narrator, VoiceOver, Orca) non temptatum est. Arbor accessibilitatis ab egui/AccessKit venit; tesserae solis iconibus male nuntiari possunt. Nuntia gratissima sunt.
* Lectio sonora `espeak-ng`/`espeak`/`spd-say` in Linux, `say` in macOS et System.Speech per PowerShell in Windows utitur. Solum constructio mandati probata est; loquela ipsa hic audita non est. In macOS et Windows lingua vocis est ea quae in systemate electa est.
* *Inputum* vocis dictationi systematis operativi relinquitur (Windows `Win+H`, macOS `Fn` bis). Dictatio offline intra programma (whisper.cpp) in `ROADMAP-INTERCONNECT.md` designata est.
* Scansio per commutatorem et per oculorum persecutionem non perfecta est; instrumenta systematis operativi super auxilium tabulae clavium operantur.
