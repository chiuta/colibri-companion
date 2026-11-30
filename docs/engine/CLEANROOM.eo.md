# Clean-room-procezo

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · [Esperanto](CLEANROOM.eo.md)

Mallonga, honesta noto pri tio, kiel la motoro en `crates/engine` kaj `crates/engine-cli` estis verkita, kaj kion «clean-room» signifas kaj ne signifas ĉi tie. Ĝi estas deklaro pri procezo, ne jura opinio.

## La reguloj, kiujn ni sekvis

1. **Fontoj.** Publikaj specifoj kaj artikoloj: la dosierstrukturoj de GGUF kaj safetensors, la kampoj de Hugging Face `config.json` kaj `tokenizer.json`, publikigitaj priskriboj de blokkvantigaj strukturoj, la formatnormoj malantaŭ la bild- kaj sonmalkodiloj (RFC 1950/1951, la PNG-specifo, ITU T.81, la priskriboj de BMP kaj Netpbm, RIFF/WAVE), kaj la artikoloj malantaŭ ĉiu tekniko (atentaj variantoj, MoE-vojigo, Mamba, RWKV, spekulativa malkodado, H2O, StreamingLLM, SnapKV, TIES, DARE, verdlista akvomarkado, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Neniu kopiado, neniu konsultado de fontkodo.** La fontkodo de colibri, llama.cpp kaj aliaj inferencaj motoroj ne estis malfermita nek kopiita dum la verkado de la motoro. Kiam strukturo estis neklara, la laboro haltis ĉe la publika priskribo kaj la necerteco estis skribita en la kodon kaj la dokumentojn.
3. **Oraklaĵoj anstataŭ imitado.** Ĉiu rapida kerno estas testita kontraŭ simpla skalara versio verkita unue; ĉiu kvantigilo kontraŭ mane kalkulitaj blokoj kaj tur-returnaj provoj; dividitaj vojoj (maŝo, fluado, kaŝmemoroj) kontraŭ la unumaŝina vojo, bito post bito kie la dokumentoj tion promesas. Por la tokenigilo ni komparas ankaŭ kun **referencaj datumdosieroj** (vortaroj kaj atendataj ĵetonaj sinsekvoj) publikigitaj en la deponejo de llama.cpp kaj elŝutitaj kiel simplaj datumoj: tiuj estas testaj enigoj kaj atendataj eligoj, ne kodo, kaj la rezulto (46 el 46 kazoj, 12 familioj) nenion diras pri la konduto de tutaj modeloj.
4. **Nur permesemaj licencoj.** La biblioteko dependas dum rulado de `serde_json` kaj `memmap2`. La komandlinio aldonas nenion preter la biblioteko kaj `serde_json`. La GPU-skatolo aldonas `wgpu` kaj `pollster` malantaŭ la funkcio `wgpu` (implicite malŝaltita) kaj `naga` por testoj. Licencoj estis kontrolitaj per `cargo-deny` ĉe commit b496ba5; pli postaj ŝanĝoj ankoraŭ ne estis re-kontrolitaj, do la aserto «nur permesemaj» estas kontrolita por tiu commit kaj atendata, ne pruvita, por la nuna arbo.
5. **Malamika enigo estas normala.** Grandecoj kaj deŝovoj legitaj el dosieroj estas kontrolataj antaŭ ol io estas asignita, kontraŭ la limo, kiu validas: la vera longo de la dosiero kie la formato permesas tion (la analizo de GGUF prenas la longon de la dosiero), alie dokumentita plafono (`Limits` de bildoj, elŝutaj plafonoj, laborbuĝetoj de gramatiko kaj citaĵ-seruro, limoj de tokenigilaj pecoj, limoj de kvitancoj kaj manpremoj). Fuzz-stilaj kaj kontraŭulaj testoj donas tranĉitajn kaj difektitajn dosierojn kaj devas ricevi eraron, ne kraŝon. Tio malpliigas la riskon; ĝi ne pruvas, ke neniu enigo povas kaŭzi panikon.

## Kion ĉi tio ne asertas

- Clean-room estas procezo, ne garantio. La modelo, kiu verkis la kodon, kiel ĉiu modelo, estis trejnita per publika teksto, kiu eble inkluzivas malfermitkodan kodon, kaj ni ne povas ekskludi, ke ĝi vidis la supre menciitajn projektojn. Ni ne konsultis ilin, kaj ni klopodis igi la procezon videbla, tenante oraklaĵojn, testojn kaj la fonton de ĉiu formulo en la kodo.
- Pluraj formuloj (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix kaj GGUF-aldonaĵoj, vidaj kaj sonaj blokoj) estis verkitaj laŭ publikigitaj priskriboj kaj memoro pri ili, kaj kontrolitaj nur pri interna konsekvenco, ĉar neniu reala kontrolpunkto estis disponebla. Ili povas diferenci de la referenco en detaloj; traktu ilin kiel nekontrolitajn, ĝis iu rulos ilin per realaj modeloj.
- Kongruo kun dosieroj de aliaj motoroj estas celo, ne kontrolita fakto (vidu «Kontrolita kaj nekontrolita» en [ENGINE.md](ENGINE.eo.md)).
- La deklaro kovras la kodon, ne la modelojn, kiujn vi rulas: modeloj havas siajn proprajn licencojn.

Se vi trovas lokon, kie la motoro reproduktas la kodon de iu alia tro proksime, bonvolu malfermi problemon (issue); ni reverkos ĝin.
