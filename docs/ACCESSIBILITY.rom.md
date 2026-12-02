# Akcesibilitate

Colibri Companion si kerdo te šaj te hasnisaren les sar but manuša. Sa so si tele si pašo ande **Akcesibilitate** ando opral linija (vaj le `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## So si

| Nevoja | So kerel i aplikacija |
| --- | --- |
| Slabo dikhipen | Baripen e tekstosko katar 80% dži ko 300%; jekh dikhipen le bare kontrastosa; o fonto Atkinson Hyperlegible (SIL OFL); buteder than maškar e riga thaj e butonurja; jekh gusto trujalipen pašo o than kai si i tastatura |
| Koripen (bi dikhipen) | O interfejso si sikado le čitačenca e ekranosko prekal AccessKit; sako javapi šaj te genel pe upro glaso le glasosa le kompjuterosko korkoro (buton, `Ctrl+Shift+S`, vaj korkoro) |
| Bi dikhipen e rangengo | Jekh paleta albastro/portokalo ando than e zeleno/lolo ande sa e trin dikhipena |
| Vasta thaj mišcarkipen | Butonurja dži ko 64 punkturja ucho; i sasti aplikacija kerel buči numa le tastaturaha; khonikor ni mangel te ćirdes vaj te kes nane mišcarkipen. Esc phandel o phundrado prozori, vi andar jekh kutija le tekstosko, thaj khonikor ni ovel jekh prozori maj baro sar o ekrano. |
| Šunipen | I aplikacija khonikor ni kerel jekh glaso thaj khonikor ni mangel te šunes; i linija le taskosko šaj te blinkil kana si gata o javapi |
| Disleksija, atencija, kognitivno bar | Fonto lokhes te genes, maj phare riga, bi animacija, simple meniurja, thaj jekh stilo le javapengo *ande lokhe lava* (tikne propozicije, lava sako dives) |

Efta presetura (slabo dikhipen, koripen, vasta so ni mišcaren pe lokhes, disleksija, maj lokho genipen, bi dikhipen e rangengo, šunipen) kerel e lašo grupe le setarengo jekhe klikiha; pale šaj te pharuves sako opcija korkoro.

## Sar si dikhlo

* Sako cifta le tekstosko thaj le fundoskoro ranga so hasnisarol o interfejso, ande sa e trin dikhipena thaj le paleta le bi dikhipnaske e rangengo phundrado vaj phandlo, mešarel te araćhel kontrasto 4.5 : 1 (WCAG AA vaš normalo teksto). Kada si jekh unit test (`theme::tests::every_look_is_readable`), vaš kodo jekh pharuvipen le rangengo so phagel les phagel o build.
* E lašo/nalašo ranga ande paleta le bi dikhipnaske e rangengo mešaren te si aver ande svetlipen vi, vaš kodo ačhen te dikhen pe ande o gri/sivo.
* O teksto so džal ke programa le glasosko džal pe standard input vaj ande jekh environment variable, khonikor andre ande linija de komande, vaš kodo jekh javapi khonikor ni šaj te ovel lino sar jekh opcija (unit test).

## So **ni** sas verifikisardo

* I aplikacija ni sas probime le čače čitačenca e ekranosko (NVDA, JAWS, Narrator, VoiceOver, Orca). O accessibility tree avel andar egui/AccessKit; e butonurja numa le ikonenca šaj te ovel phenle bišukar. E raportura si mangle.
* O genipen upro glaso hasnisarel `espeak-ng`/`espeak`/`spd-say` pe Linux, `say` pe macOS thaj System.Speech prekal PowerShell pe Windows. Numa i keripen le komandako si probime; o glaso korkoro ni sas šundo kate. Pe macOS thaj Windows i čhib le glasosko si kodi so si alosardi ando sistemi.
* O *input* le glasosko ačhel ke dictation le operativo sistemosko (Windows `Win+H`, macOS `Fn` dujvar). Dictation offline ande aplikacija (whisper.cpp) si planisardo ande `ROADMAP-INTERCONNECT.md`.
* O switch-access thaj o skanipen le jakhenca (eye-tracking) naj implementime; e instrumentura le operativo sistemosko keren buči upral o suporti le tastaturako.
