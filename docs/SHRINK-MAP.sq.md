# Paketa të tkurrura dhe harta të cache-it

Dy zgjerime të paketave të kontekstit ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), vetëm motori corbul; clean-room, kod origjinal).

## Paketa të tkurrura

Kur tekstet dhe pyetja së bashku nuk i hyjnë dritares së modelit, paketat refuzohen. Me tkurrjen ato shkurtohen në vend të kësaj: `corbul packs --shrink auto` (tkurret vetëm sa duhet) ose `--shrink R` (mbahet gjithmonë afërsisht pjesa `R`, nga 0.1 në 1 e rreshtave të secilës paketë). Njësoj vlen për fushën `"shrink": "auto"` (ose një numër) të `/v1/packs/complete`; atëherë përgjigjja liston çfarë u tkurr (`"shrunk"`).

Si: `--shrink-window` tokenët e fundit të një pakete (parazgjedhja 16) rilexohen dhe votojnë për rreshtat që do të mbahen (SnapKV); rreshtat e parë mbahen gjithmonë (vëmendja grumbullohet aty); vlerat që mbeten ripërshtaten ([KV-FIT.md](KV-FIT.md); `--no-refit` e fik këtë). Çelësat e mbajtur rrotullohen pastaj në pozicionet e vendeve të tyre të reja, kështu që paketa bëhet *saktësisht cache-i i tekstit të saj të shkurtuar*: mund të ngjitet dhe të riparohet si çdo paketë tjetër, dhe me riparim të plotë përgjigjja barazohet me një prefill të thjeshtë të tekstit të shkurtuar. `--shrink-skip` tekstet e para (parazgjedhja 1, normalisht udhëzimet) lihen të plota. Tkurrja ndodh kur paketat bashkohen; rafti i mban paketat e plota.

Në Colibri Companion: *Dokumentet → Paketa konteksti (corbul)* → *Tkurr tekstet që janë shumë të gjata*.

Kufizime: humbet informacion, sa varet nga modeli dhe teksti (matet me `corbul kvfit` ose me dritaren *Mat tkurrjen e cache-it…*); modelet me shtresa me dritare rrëshqitëse, cache-et Q8 dhe cache-et e përshpejtuesve refuzohen; nëse tekstet nuk hyjnë as kur çdo tekst i tkurrshëm hiqet, kërkesa dështon. Deri tani është testuar vetëm në modele të vogla të rastësishme.

## Harta cache-i mes modeleve të ndryshme

Një paketë e shkruar nga një model është e padobishme për një tjetër. Nëse të dy kanë të njëjtin tokenizues, rreshtat e tyre të cache-it për *të njëjtët tokenë* mund të lidhen: `corbul map-fit SRC DST --text FILE --out MAP` e lexon tekstin me të dy modelet dhe përshtat, për secilën shtresë, një hartë lineare (katrorët më të vegjël me ridge, me mesataren) nga rreshtat e çelësave dhe vlerave të SRC te ato të DST. Çelësat krahasohen pa pozicionin e tyre (rrotulluar prapa në 0 dhe rirrotulluar gjatë hyrjes), kështu që tabelat rrotulluese dhe madhësitë e kokave mund të ndryshojnë; shtresat çiftëzohen sipas thellësisë relative. Shtyp gabimin në rreshtat e lënë jashtë përshtatjes pranë gabimit të hamendjes së mesatares, dhe paralajmëron nëse harta nuk është më e mirë.

`corbul map-check SRC DST --map MAP --text FILE --question Q` e ndan tekstin në dy paketa të shkruara nga SRC, i sjell në DST përmes hartës dhe përgjigjet në tri mënyra: prefill-i i plotë i vetë DST (e vërteta), cache-i i hartuar me riparimin e zakonshëm (`--tolerance`, parazgjedhja 0.02) dhe cache-i i hartuar pa riparim. Shtyp rreshtat e rillogaritur dhe sa larg është çdo përgjigje nga e vërteta.

Një rresht i hartuar është vetëm një hamendje: rreshtat e importuar shënohen si të përafërt, dhe riparimi rillogarit aq sa duhet (të gjithë me tolerancë 0, që barazohet me një prefill të thjeshtë). Prandaj një hartë e keqe kushton kohë, kurrë saktësi. Pika hyrëse e bibliotekës është `ctxpack::compose_mapped`.

Kufizime: tokenizuesit duhet të japin identifikues identikë (kontrollohet, përndryshe nuk përshtatet asgjë); harta vlen për një çift modelesh (kontrollohen shenjat e gishtave); madhësia e saj është `kd × kd' × layers × 8` bajt; përshtatja i mban rreshtat e kalibrimit në memorie (`--rows`, parazgjedhja 1024). Një hartë lineare mes cache-eve të modeleve të palidhura mund të jetë e dobët; nëse ia vlen për çiftin tuaj mund të matet vetëm. Nuk është ende në server apo në Companion, dhe asgjë nuk është matur në një çift real modelesh.
