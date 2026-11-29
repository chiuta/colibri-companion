# Paketa të zvogëluara dhe harta cache-i

Dy zgjerime të paketave të kontekstit ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), vetëm motori corbul; clean-room, kod origjinal).

## Paketa të zvogëluara

Kur tekstet dhe pyetja së bashku nuk hyjnë në dritaren e modelit, paketat refuzohen. Me zvogëlim ato shkurtohen në vend të kësaj: `corbul packs --shrink auto` (zvogëlo vetëm aq sa duhet) ose `--shrink R` (mbaj gjithmonë afërsisht pjesën `R`, 0.1 deri 1 e rreshtave të çdo pakete). E njëjta vlen për fushën `"shrink": "auto"` (ose një numër) të `/v1/packs/complete`; përgjigjja atëherë liston çfarë u zvogëlua (`"shrunk"`).

Si: `--shrink-window` tokenët e fundit të një pakete (parazgjedhja 16) rilexohen dhe votojnë për rreshtat që duhen mbajtur (SnapKV); rreshtat e parë mbahen gjithmonë (vëmendja grumbullohet atje); vlerat që mbeten rishtohen ([KV-FIT.md](KV-FIT.md); `--no-refit` e çaktivizon). Çelësat e mbajtur rrotullohen pastaj te pozicionet e vendeve të tyre të reja, kështu paketa bëhet *saktësisht cache-i i tekstit të saj të shkurtuar*: mund të bashkohet dhe të riparohet si çdo paketë tjetër, dhe me riparim të plotë përgjigjja është e barabartë me një prefill të thjeshtë të tekstit të shkurtuar. `--shrink-skip` tekstet e para (parazgjedhja 1, normalisht udhëzimet) lihen të plota. Zvogëlimi ndodh kur paketat bashkohen; rafti i mban paketat e plota.

Në Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Kufizime: humbet informacion, sa varet nga modeli dhe teksti (mate me `corbul kvfit` ose dritaren *Measure cache shrinking…*); modelet me shtresa me dritare rrëshqitëse, cache Q8 dhe cache përshpejtuesish refuzohen; nëse tekstet nuk hyjnë as kur hiqet çdo tekst i zvogëlueshëm, kërkesa dështon. Deri tani provuar vetëm me modele të vogla të rastësishme.

## Harta cache-i mes modeleve të ndryshme

Një paketë e shkruar nga një model është e padobishme për një tjetër. Nëse të dy kanë të njëjtin tokenizues, rreshtat e cache-it të tyre për *të njëjtët tokenë* mund të lidhen: `corbul map-fit SRC DST --text FILE --out MAP` e lexon tekstin me të dy modelet dhe rregullon, për çdo shtresë, një hartë lineare (katrore më të vogla me ridge, me mesataren) nga rreshtat e çelësit dhe vlerës të SRC te ato të DST. Çelësat krahasohen pa pozicionin e tyre (rrotulluar prapa te 0 dhe rrotulluar sërish gjatë hyrjes), ndaj tabelat rotative dhe madhësitë e kokave mund të ndryshojnë; shtresat çiftohen sipas thellësisë relative. Printon gabimin në rreshtat e lënë jashtë rregullimit pranë gabimit të hamendjes së mesatares, dhe paralajmëron nëse harta nuk është më e mirë.

`corbul map-check SRC DST --map MAP --text FILE --question Q` e ndan tekstin në dy paketa të shkruara nga SRC, i sjell në DST nëpërmjet hartës dhe përgjigjet në tri mënyra: prefill-i i plotë i vetë DST (e vërteta), cache-i i hartëzuar me riparimin e zakonshëm (`--tolerance`, parazgjedhja 0.02) dhe cache-i i hartëzuar pa riparim. Printon rreshtat e rillogaritur dhe sa larg është çdo përgjigje nga e vërteta.

Një rresht i hartëzuar është vetëm një hamendje: rreshtat e importuar shënohen si të përafërt, dhe riparimi rillogarit sa të duhet (të gjithë me tolerancë 0, që është e barabartë me një prefill të thjeshtë). Një hartë e keqe pra kushton kohë, kurrë saktësi. Pika e hyrjes në bibliotekë është `ctxpack::compose_mapped`.

Kufizime: tokenizuesit duhet të japin id identike (kontrollohet, përndryshe nuk rregullohet asgjë); harta është për një çift modelesh (kontrollohen shenjat e gishtave); madhësia e saj është `kd × kd' × layers × 8` bajte; rregullimi i mban rreshtat e kalibrimit në memorie (`--rows`, parazgjedhja 1024). Një hartë lineare mes cache-eve të modeleve të palidhur mund të jetë e dobët; nëse ia vlen për çiftin tënd mund të matet vetëm. Nuk është ende në server ose në Companion, dhe asgjë nuk është matur me një çift real modelesh.
