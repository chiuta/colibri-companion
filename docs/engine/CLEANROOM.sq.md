# Procesi clean-room

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Shqip**

Një shënim i shkurtër e i sinqertë se si u shkrua motori te `crates/engine` dhe `crates/engine-cli`, dhe çfarë do të thotë e çfarë nuk do të thotë këtu “clean-room”. Është një deklaratë procesi, jo një mendim juridik.

## Rregullat që ndoqëm

1. **Burimet.** Specifikime dhe artikuj publikë: strukturat e skedarëve GGUF dhe safetensors, fushat `config.json` dhe `tokenizer.json` të Hugging Face, përshkrime të publikuara të strukturave të kuantizimit me blloqe, standardet e formateve pas dekoduesve të imazheve dhe zërit (RFC 1950/1951, specifikimi PNG, ITU T.81, përshkrimet e BMP dhe Netpbm, RIFF/WAVE), dhe artikujt pas çdo teknike (variante të vëmendjes, drejtimi MoE, Mamba, RWKV, dekodimi spekulativ, H2O, StreamingLLM, SnapKV, TIES, DARE, watermarking me green-list, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Pa kopjim, pa konsultim të kodit burimor.** Kodi burimor i colibri, llama.cpp dhe motorëve të tjerë të inferencës nuk u hap e nuk u kopjua gjatë shkrimit të motorit. Kur një strukturë ishte e paqartë, puna u ndal te përshkrimi publik dhe pasiguria u shkrua në kod dhe në dokumente.
3. **Orakuj në vend të imitimit.** Çdo kernel i shpejtë testohet kundër një versioni skalar të thjeshtë të shkruar më parë; çdo kuantizues kundër blloqeve të llogaritura me dorë dhe udhëtimeve vajtje-ardhje; shtigjet e ndara (mesh, streaming, cache) kundër shtegut të një makine të vetme, bit pas biti aty ku dokumentet e premtojnë. Për tokenizuesin krahasojmë edhe me **skedarë të dhënash referencë** (skedarë fjalori dhe sekuenca tokenesh të pritura) të publikuar në depon llama.cpp dhe të marrë si të dhëna të thjeshta: janë hyrje testimi dhe dalje të pritura, jo kod, dhe rezultati (46 nga 46 raste, 12 familje) nuk thotë asgjë për sjelljen e një modeli të tërë.
4. **Vetëm licenca lejuese.** Biblioteka varet nga `serde_json` dhe `memmap2` gjatë ekzekutimit. Linja e komandave nuk shton asgjë përtej bibliotekës dhe `serde_json`. Paketa GPU shton `wgpu` dhe `pollster` pas veçorisë `wgpu` (e çaktivizuar si parazgjedhje) dhe `naga` për teste. Licencat u kontrolluan me `cargo-deny` te commit-i b496ba5; ndryshimet e mëvonshme nuk janë rikontrolluar ende, ndaj pohimi “vetëm lejuese” është i verifikuar për atë commit dhe i pritur, jo i provuar, për pemën e tanishme.
5. **Hyrja armiqësore është normale.** Madhësitë dhe zhvendosjet e lexuara nga skedarët kontrollohen para se të alokohet çfarëdo, kundër çfarëdo kufiri që vlen: gjatësia e vërtetë e skedarit aty ku formati e lejon (analizimi i GGUF merr gjatësinë e skedarit), përndryshe një tavan i dokumentuar (`Limits` të imazheve, tavane shkarkimi, buxhete pune të gramatikës dhe të kyçit të citimeve, kufij për pjesët e tokenizuesit, kufij për dëftesat dhe shtrëngimin e duarve). Testet në stilin fuzz dhe kundërshtare u japin skedarë të cunguar e të dëmtuar dhe duhet të marrin një gabim, jo një rrëzim. Kjo ul rrezikun; nuk është provë që asnjë hyrje nuk mund të shkaktojë panic.

## Çfarë nuk pretendon kjo

- Clean-room është një proces, jo një garanci. Modeli që shkroi kodin, si çdo model, u stërvit me tekst publik që mund të përfshijë kod me burim të hapur, dhe nuk mund ta përjashtojmë që i ka parë projektet e sipërme. Ne nuk i konsultuam, dhe u përpoqëm ta bëjmë procesin të dukshëm duke mbajtur në kod orakujt, testet dhe burimin e çdo formule.
- Disa formula (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix dhe shtesat e GGUF, blloqet e shikimit dhe të zërit) u shkruan nga përshkrime të publikuara dhe nga kujtesa e tyre dhe u kontrolluan vetëm për qëndrueshmëri të brendshme, sepse nuk kishte asnjë checkpoint real. Mund të ndryshojnë nga referenca në hollësi; trajtoji si të paverifikuara derisa dikush t’i ekzekutojë në modele reale.
- Përputhshmëria me skedarët e motorëve të tjerë është një synim, jo një fakt i verifikuar (shih “Verified and unverified” te [ENGINE.md](ENGINE.sq.md)).
- Deklarata mbulon kodin, jo modelet që ekzekuton: modelet kanë licencat e tyre.

Nëse gjen një vend ku motori riprodhon kodin e dikujt tjetër shumë nga afër, të lutemi hap një issue; do ta rishkruajmë.
