# Qasshmëria

Colibri Companion është menduar të jetë i përdorshëm për sa më shumë njerëz. Gjithçka më poshtë arrihet nga **Qasshmëria** në shiritin e sipërm (ose me `Ctrl+Shift+A`).

## Çfarë ka

| Nevoja | Çfarë bën aplikacioni |
| --- | --- |
| Shikim i dobët | Madhësia e tekstit nga 80% në 300%; pamje me kontrast të lartë; shkronjat Atkinson Hyperlegible (SIL OFL); më shumë hapësirë mes rreshtave dhe butonave; një kontur i trashë rreth elementit ku ndodhet tastiera |
| Verbëri | Ndërfaqja u ekspozohet lexuesve të ekranit përmes AccessKit; çdo përgjigje mund të lexohet me zë të lartë me zërin e vetë kompjuterit (buton, `Ctrl+Shift+S`, ose automatikisht) |
| Verbëri ngjyrash | Një paletë blu/portokalli në vend të gjelbër/kuq në të tria pamjet |
| Duart dhe lëvizja | Butona deri në 64 pikë të lartë; i gjithë aplikacioni punon vetëm me tastierë; nuk kërkohet kurrë zvarritje apo lëvizje e imët Esc mbyll dritaren e hapur, edhe nga një kuti teksti, dhe asnjë dritare nuk rritet kurrë përtej ekranit. |
| Dëgjimi | Aplikacioni nuk bën kurrë zë dhe nuk kërkon kurrë që të dëgjoni; shiriti i detyrave mund të pulsojë kur një përgjigje është gati |
| Disleksia, vëmendja, ngarkesa njohëse | Shkronja të lexueshme, rreshta më të hapur, pa animacion, menu të thjeshta dhe një stil përgjigjeje në *gjuhë të thjeshtë* (fjali të shkurtra, fjalë të përditshme) |

Shtatë paketa të gatshme (shikim i dobët, verbëri, lëvizje të vështira për t'u kontrolluar, disleksi, lexim më i lehtë, verbëri ngjyrash, dëgjim) caktojnë grupe të arsyeshme me një klikim; pastaj çdo opsion mund të ndryshohet më vete.

## Si kontrollohet

* Çdo çift ngjyre teksti dhe sfondi i përdorur nga ndërfaqja, në të tria pamjet dhe me paletën për verbërinë e ngjyrave të ndezur ose të fikur, duhet të arrijë kontrastin 4.5 : 1 (WCAG AA për tekst normal). Ky është një test njësie (`theme::tests::every_look_is_readable`), kështu që një ndryshim ngjyre që e prish e bën ndërtimin të dështojë.
* Ngjyrat e mira/të këqija në paletën për verbërinë e ngjyrave duhet të ndryshojnë edhe në shkëlqim, që të mbeten të dallueshme në nuanca gri.
* Teksti që i dërgohet programit të të folurit udhëton në hyrjen standarde ose në një ndryshore mjedisi, kurrë brenda rreshtit të komandës, kështu që një përgjigje nuk mund të merret kurrë për opsion (e testuar me test njësie).

## Çfarë **nuk** është verifikuar

* Aplikacioni nuk është provuar me një lexues ekrani real (NVDA, JAWS, Narrator, VoiceOver, Orca). Pema e qasshmërisë vjen nga egui/AccessKit; butonat vetëm me ikonë mund të njoftohen dobët. Raportimet mirëpriten.
* Leximi me zë të lartë përdor `espeak-ng`/`espeak`/`spd-say` në Linux, `say` në macOS dhe System.Speech përmes PowerShell në Windows. Është testuar vetëm ndërtimi i komandës; vetë të folurit nuk u dëgjua këtu. Në macOS dhe Windows gjuha e zërit është ajo e zgjedhur në sistem.
* *Hyrja* me zë i lihet diktimit të sistemit operativ (Windows `Win+H`, macOS `Fn` dy herë). Diktimi jashtë linje brenda aplikacionit (whisper.cpp) është planifikuar te `ROADMAP-INTERCONNECT.md`.
* Skanimi me ndërprerës dhe me ndjekje të syve nuk është implementuar; mjetet e sistemit operativ punojnë mbi mbështetjen e tastierës.
