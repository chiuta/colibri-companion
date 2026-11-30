# Alirebleco

Colibri Companion estas celita esti uzebla de kiel eble plej multaj homoj. Ĉio sube estas
atingebla per **Accessibility** en la supra breto (aŭ per `Ctrl+Shift+A`).

## Kio ekzistas

| Bezono | Kion faras la aplikaĵo |
| --- | --- |
| Malforta vido | Teksta grando de 80% ĝis 300%; alta-kontrasta aspekto; la tiparo Atkinson Hyperlegible (SIL OFL); pli da spaco inter linioj kaj butonoj; dika konturo ĉirkaŭ la elemento, ĉe kiu estas la klavaro |
| Blindeco | La interfaco estas elmontrata al ekranlegiloj per AccessKit; ĉiu respondo povas esti laŭtlegata per la propra voĉo de la komputilo (butono, `Ctrl+Shift+S`, aŭ aŭtomate) |
| Kolorblindeco | Blua/oranĝa paletro anstataŭ verda/ruĝa en ĉiuj tri aspektoj |
| Manoj kaj movado | Butonoj ĝis 64 punktoj altaj; la tuta aplikaĵo funkcias per la klavaro sole; neniam necesas treni aŭ fari delikatan movon Esc fermas la malfermitan fenestron, eĉ el tekstujo, kaj neniu fenestro iam kreskas preter la ekrano. |
| Aŭdo | La aplikaĵo neniam eligas sonon kaj neniam petas vin aŭskulti; la taskobreto povas ekbrili kiam respondo estas preta |
| Disleksio, atento, kogna ŝarĝo | Legebla tiparo, pli malstrikta linispaco, neniu animacio, simplaj menuoj, kaj *plain language* responda stilo (mallongaj frazoj, ĉiutagaj vortoj) |

Sep antaŭagordoj (malforta vido, blindeco, malfacile regeblaj movoj, disleksio, pli facila legado, kolorblindeco,
aŭdo) starigas prudentajn aron da opcioj per unu klako; poste ĉiu opcio povas esti ŝanĝita aparte.

## Kiel ĝi estas kontrolata

* Ĉiu paro de teksta kaj fona koloro uzata de la interfaco, en ĉiuj tri aspektoj kaj kun la
  kolorblinda paletro ŝaltita aŭ malŝaltita, devas atingi kontraston 4.5 : 1 (WCAG AA por normala teksto). Tio estas unuotesto
  (`theme::tests::every_look_is_readable`), do kolorŝanĝo, kiu ĝin rompas, malsukcesigas la konstruon.
* Bonaj/malbonaj koloroj en la kolorblinda paletro ankaŭ devas diferenci laŭ heleco, por resti
  distingeblaj en grizskalo.
* La teksto sendata al la parolprogramo vojaĝas per norma enigo aŭ per medivariablo, neniam
  ene de la komandlinio, tiel ke respondo neniam povas esti konfuzita kun opcio (unuotestite).

## Kio **ne** estis kontrolita

* La aplikaĵo ne estis provita kun reala ekranlegilo (NVDA, JAWS, Narrator, VoiceOver, Orca). La
  alirebleca arbo venas de egui/AccessKit; butonoj kun nur piktogramo povas esti malbone anoncataj. Raportoj estas bonvenaj.
* Laŭtlegado uzas `espeak-ng`/`espeak`/`spd-say` en Linukso, `say` en macOS kaj System.Speech per
  PowerShell en Vindozo. Nur la konstruo de la komando estas testita; la parolo mem ne estis aŭdita ĉi tie. En macOS
  kaj Vindozo la voĉa lingvo estas tiu elektita en la sistemo.
* Voĉa *enigo* estas lasita al la diktado de la operaciumo (Windows `Win+H`, macOS `Fn` dufoje).
  Senreta diktado en la aplikaĵo (whisper.cpp) estas planata en `ROADMAP-INTERCONNECT.md`.
* Skanado per ŝaltila aliro kaj per okul-spurado ne estas realigita; iloj de la operaciumo funkcias super la klavara subteno.
