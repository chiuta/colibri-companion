# Alirebleco

Colibri Companion estas farita por esti uzebla de kiel eble plej multaj homoj. Ĉio sube
atingeblas el **Alirebleco** en la supra stango (aŭ per `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Kio ekzistas

| Bezono | Kion faras la aplikaĵo |
| --- | --- |
| Malbona vidkapablo | Teksta grandeco de 80% ĝis 300%; altkontrasta aspekto; la tiparo Atkinson Hyperlegible (SIL OFL); pli da spaco inter linioj kaj butonoj; dika konturo ĉirkaŭ la elemento, kie estas la klavaro |
| Blindeco | La interfaco estas elmontrata al ekranlegiloj per AccessKit; ĉiu respondo povas esti laŭtlegata per la propra voĉo de la komputilo (butono, `Ctrl+Shift+S`, aŭ aŭtomate) |
| Kolorblindeco | Blua/oranĝa paletro anstataŭ verda/ruĝa en ĉiuj tri aspektoj |
| Manoj kaj movado | Butonoj ĝis 64 punktojn altaj; la tuta aplikaĵo funkcias per la klavaro sole; neniam necesas treŝovi nek fajna movo Esc fermas la malfermitan fenestron, eĉ el tekstokesto, kaj neniu fenestro kreskas preter la ekrano. |
| Aŭdado | La aplikaĵo neniam faras sonon kaj neniam petas, ke vi aŭskultu; la taskostango povas ekbrili, kiam respondo estas preta |
| Disleksio, atento, kogna ŝarĝo | Legebla tiparo, pli libera interlinio, neniu animacio, simplaj menuoj, kaj *simpla lingvo* kiel respondstilo (mallongaj frazoj, ĉiutagaj vortoj) |

Sep antaŭagordoj (malbona vidkapablo, blindeco, malfacile regeblaj movoj, disleksio, pli facila legado, kolorblindeco,
aŭdado) starigas prudentajn kombinojn per unu alklako; ĉiu opcio poste povas esti ŝanĝita aparte.

## Kiel ĝi estas kontrolata

* Ĉiu paro de teksta kaj fona koloro uzata de la interfaco, en ĉiuj tri aspektoj kaj kun la kolorblinda
  paletro ŝaltita aŭ malŝaltita, devas atingi kontraston 4,5 : 1 (WCAG AA por normala teksto). Tio estas unutesto
  (`theme::tests::every_look_is_readable`), do kolorŝanĝo, kiu rompas ĝin, malsukcesigas la konstruon.
* Bonaj/malbonaj koloroj en la kolorblinda paletro ankaŭ devas diferenci laŭ heleco, por ke ili restu
  distingeblaj en grizskalo.
* La teksto sendata al la parolprogramo vojaĝas per norma enigo aŭ per mediovariablo, neniam
  ene de la komandlinio, do respondo neniam povas esti konfuzita kun opcio (unutestita).

## Kio **ne** estis kontrolita

* La aplikaĵo ne estis provita per reala ekranlegilo (NVDA, JAWS, Narrator, VoiceOver, Orca). La
  alirebleca arbo venas de egui/AccessKit; butonoj nur kun piktogramo povas esti anoncataj malbone. Raportoj estas bonvenaj.
* Laŭtlegado uzas `espeak-ng`/`espeak`/`spd-say` en Linukso, `say` en macOS kaj System.Speech per
  PowerShell en Windows. Nur la konstruo de la komando estas testita; la parolo mem ne estis aŭdita ĉi tie. En macOS
  kaj Windows la voĉa lingvo estas tiu elektita en la sistemo.
* Parola *enigo* estas lasita al la diktado de la operaciumo (Windows `Win+H`, macOS `Fn` dufoje).
  Senreta diktado ene de la aplikaĵo (whisper.cpp) estas planita en `ROADMAP-INTERCONNECT.md`.
* Skanado por ŝaltil-aliro kaj okul-spurado ne estas realigitaj; la iloj de la operaciumo funkcias super la klavara subteno.
