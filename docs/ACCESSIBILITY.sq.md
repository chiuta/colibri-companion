# Qasshmëria

Colibri Companion synon të jetë i përdorshëm nga sa më shumë njerëz. Gjithçka më poshtë arrihet nga **Accessibility** në shiritin e sipërm (ose me `Ctrl+Shift+A`).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Çfarë ka

| Nevoja | Çfarë bën aplikacioni |
| --- | --- |
| Shikim i dobët | Madhësi teksti nga 80% deri në 300%; një pamje me kontrast të lartë; shkronja Atkinson Hyperlegible (SIL OFL); më shumë hapësirë mes rreshtave dhe butonave; një kontur i trashë rreth elementit ku ndodhet tastiera |
| Verbëri | Ndërfaqja u ofrohet lexuesve të ekranit nëpërmjet AccessKit; çdo përgjigje mund të lexohet me zë nga zëri i vetë kompjuterit (buton, `Ctrl+Shift+S`, ose automatikisht) |
| Daltonizëm | Një paletë blu/portokalli në vend të jeshiles/kuqes në të tri pamjet |
| Duart dhe lëvizja | Butona deri në 64 pikë të lartë; i gjithë aplikacioni punon vetëm me tastierën; nuk kërkohet kurrë tërheqje ose lëvizje e imët. Esc mbyll dritaren e hapur, edhe nga një kuti teksti, dhe asnjë dritare nuk e kalon kurrë ekranin. |
| Dëgjimi | Aplikacioni nuk bën kurrë zë dhe nuk të kërkon kurrë të dëgjosh; shiriti i detyrave mund të pulsojë kur një përgjigje është gati |
| Disleksia, vëmendja, ngarkesa njohëse | Shkronja të lexueshme, rreshta më të rralla, pa animacion, menu të thjeshta dhe një stil përgjigjeje me *gjuhë të thjeshtë* (fjali të shkurtra, fjalë të përditshme) |

Shtatë paraprogramime (shikim i dobët, verbëri, lëvizje të vështira për t’u kontrolluar, disleksi, lexim më i lehtë, daltonizëm, dëgjim) vendosin paketa të arsyeshme me një klik; pastaj çdo opsion mund të ndryshohet më vete.

## Si kontrollohet

* Çdo çift ngjyre teksti dhe sfondi i përdorur nga ndërfaqja, në të tri pamjet dhe me paletën për daltonistët të ndezur ose të fikur, duhet të arrijë kontrast 4.5 : 1 (WCAG AA për tekst normal). Ky është një test njësie (`theme::tests::every_look_is_readable`), ndaj një ndryshim ngjyre që e prish e bën ndërtimin të dështojë.
* Ngjyrat e mira/të këqija në paletën për daltonistët duhet të ndryshojnë edhe në shkëlqim, që të mbeten të dallueshme në nuanca gri.
* Teksti që i dërgohet programit të të folurit udhëton në hyrjen standarde ose në një variabël mjedisi, kurrë brenda linjës së komandës, ndaj një përgjigje nuk mund të merret kurrë për një opsion (provuar me test njësie).

## Çfarë **nuk** është verifikuar

* Aplikacioni nuk është provuar me një lexues real të ekranit (NVDA, JAWS, Narrator, VoiceOver, Orca). Pema e qasshmërisë vjen nga egui/AccessKit; butonat vetëm me ikonë mund të njoftohen dobët. Raportimet mirëpriten.
* Leximi me zë përdor `espeak-ng`/`espeak`/`spd-say` në Linux, `say` në macOS dhe System.Speech nëpërmjet PowerShell në Windows. Është provuar vetëm ndërtimi i komandës; vetë të folurit nuk u dëgjua këtu. Në macOS dhe Windows gjuha e zërit është ajo e zgjedhur në sistem.
* *Hyrja* me të folur i lihet diktimit të sistemit operativ (Windows `Win+H`, macOS `Fn` dy herë). Diktimi pa internet brenda aplikacionit (whisper.cpp) është planifikuar te `ROADMAP-INTERCONNECT.md`.
* Skanimi me çelës (switch-access) dhe me ndjekje të syve nuk është zbatuar; mjetet e sistemit operativ punojnë mbi mbështetjen e tastierës.
