# Tikne pachetura thaj hartele le cache

Duj zorarde le pachetenge le kontekstosko ([CONTEXT-PACKS.rom.md](CONTEXT-PACKS.rom.md), numa le motorea corbul; clean-room, originalo kodo).

## Tikne pachetura

Kana e teksturja thaj o phučipen mištar ni ačhen ande o prozori le modeleskoro, e pachetura si refuzisarde. Le tikjaripnaha, si kurzone: `corbul packs --shrink auto` (tikjarel numa sode trebul) vaj `--shrink R` (rakhel sakodrom pašo o kotor `R`, katar 0.1 dži ko 1 le rigengo sakone pachetoskoro). Kova isto si vaš o than `"shrink": "auto"` (vaj jekh numero) le `/v1/packs/complete`; o javapi pale ramol so sas tikjardo (`"shrunk"`).

Sar: e paluni `--shrink-window` tokens jekhe pachetoskere (implicito 16) si pale genle thaj del glaso vaš e riga so ačhen (SnapKV); e jekhte riga ačhen sakodrom (kote strinžol o attention); e valori so ačhen si pale adaptisarde ([KV-FIT.rom.md](KV-FIT.rom.md); `--no-refit` phandel kada). E čabi so ačhen si pale rotisarde ke pozicije le nevone thanengere, vaš kodo o pachet ovel *exakto o cache le kurzone tekstosko*: šaj te ovel phandlo thaj reparisardo sar sako aver pachet, thaj le sasti reparacijasa o javapi si jekh le jekhe normalone prefillosa le kurzone tekstosko. E jekhte `--shrink-skip` teksturja (implicito 1, normalo e instrukcije) ačhen pherde. O tikjaripen kerdol kana e pachetura si thode jekhe; o raftu rakhel e pherde pachetura.

Ande Colibri Companion: *Dokumentura → Pachetura le kontekstosko (corbul)* → *Tikjar e teksturja so si but lunge*.

Limiturja: i informacija našavol, sode depandil katar o modeli thaj o teksto (meri les le `corbul kvfit` vaj le prozoreha *Merin o tikjaripen le cache…*); e modelja le layerencar le sliding window, e cache Q8 thaj e cache le akseleratorengere si refuzisarde; te e teksturja ni ačhen vi te sa e teksturja so šaj te ovel tikjarde si čhide avri, o manglipen ni kerel buči. Probime dži akana numa pe tikne modelja kerde pe random.

## Hartele le cache maškar aver modelja

Jekh pachet kerdo katar jekh modeli naj hasnalo vaš aver. Te e duj si le isto tokenizeri, lengere riga le cache vaš e *isto tokens* šaj te ovel phandle: `corbul map-fit SRC DST --text FILE --out MAP` genel o teksto le duje modelenca thaj adaptil, pe sako layer, jekh linearo harta (ridge least squares, le maškaruno) katar e riga le čabengere thaj le valorengere le SRC ke kodola le DST. E čabi si paraleli bi lengi pozicija (rotisarde palal ke 0 thaj pale rotisarde kana avel andre), vaš kodo e tabele le rotary thaj e baripena le koposkere šaj te ovel aver; e layerurja si phandle pe relativo dubinipen. Ramol o errori pe e riga so ačhile avri andar i adaptacija paš o errori le maškaruno phandlo bi džanipen, thaj phenel te i harta naj maj lašo.

`corbul map-check SRC DST --map MAP --text FILE --question Q` tavel o teksto ande duj pachetura kerde katar SRC, anel len ande DST prekal i harta thaj javapil trin drom: o pherdo prefill le DST korkoro (o čačipen), o cache le hartako le normalo reparacijasa (`--tolerance`, implicito 0.02) thaj o cache le hartako bi reparacija. Ramol e riga pale kalkulisarde thaj sode dur si sako javapi katar o čačipen.

Jekh riga le hartako si numa jekh gindipen: e riga andine si markisarde sar kalkulo, thaj i reparacija pale kalkulil sode trebul (sa le tolerancijasa 0, so si jekh le normalone prefillosa). Jekh bišukar harta koštil vakti, khonikor o čačipen. O than le bibliotekako si `ctxpack::compose_mapped`.

Limiturja: e tokenizerurja mešaren te den identikane id-urja (dikhlo, aver khanči ni adaptil pe); i harta si vaš jekh pari le modelengiri (e fingerprinturja si dikhle); lakoro mer si `kd × kd' × layers × 8` bajturja; i adaptacija rakhel e riga le kalibracijako ande memorija (`--rows`, implicito 1024). Jekh linearo harta maškar e cache le modelengere bi legatura šaj te ovel but bišukar; te del buti vaš tiri pari šaj te ovel merisardo numa. Dži akana naj ando server vaj ande Companion, thaj khanči ni sas merisardo pe jekh čači pari le modelengiri.
