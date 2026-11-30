# Cikne pakete thaj kartinke le cache-esko

Duj bară le context-paketengere ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), numa le corbul motoreske; clean-room, nevo kodo).

## Cikne pakete

Kana e lilvara thaj e puči maškar na ašaven ando prozoro le modelosko, e pakete si odhivde. Le shrinking-esa len cikne dikhle: `corbul packs --shrink auto` (ciknarel numa sar but si nevoja) vaj `--shrink R` (sagda ačhavel pale o kotor `R`, 0.1 dži ke 1, katar e rindura sakone paketoskere). Kodo isto si pala o ćhand `"shrink": "auto"` (vaj jekh numero) le `/v1/packs/complete`-ske; e rezposta atunči ginavel so sas ciknardo (`"shrunk"`).

Sar: e palutne `--shrink-window` tokenura jekhe paketoskere (kana na ginavel khanči 16) si genle palpale thaj votinen pala e rindura te ačhon (SnapKV); e angluno rindura ačhon sagda (e attention čedel pes odoj); e valuri save ačhon si pale potrivime ([KV-FIT.md](KV-FIT.md); `--no-refit` ćhivel kodo avri). E ačhade keyura si rotime pe e pozicie le nevenge thanengere, aleske o paketo avel *ćaćes o cache le ciknardone lilvaroskoro*: šaj te si čhivdo ando than thaj ladžo sar sako aver paketo, thaj le sasto repair e rezposta si jekh le jekhe prefill-esa le ciknardone lilvaroske. E angluno `--shrink-skip` lilvara (kana na ginavel khanči 1, normal e instrukcie) ačhon sasti. O shrinking kerelpe kana e pakete si čhide jekhetane; e polica ačhavel e sasti pakete.

Ande Colibri Companion: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Limiti: džal informacia avri, kobor dependinel katar o model thaj o lilvaro (ćhin les le `corbul kvfit`-sa vaj le prozoreja *Measure cache shrinking…*); e modelura le sliding-window layer-enca, e Q8 cache-ura thaj e accelerator cache-ura si odhivde; te e lilvara na ašaven ni kana le sa e ciknarde lilvara ćhidone avri, e rodipe našalol. Probime numa pe tikne random modelura dži akana.

## Kartinke le cache-esko maškar diferite modelura

Jekh paketo ramome katar jekh model si bi folosi pala aver. Te e duj si le jekh tokenizer, lengere cache rindura pala *e isti tokenura* šaj te phandelpe: `corbul map-fit SRC DST --text FILE --out MAP` genel o lilvaro le duvenca thaj ćhinel, pala sako layer, jekh linearo mapo (ridge least squares, le mediasa) katar e SRC-ske key thaj value rindura ke e DST-eske. E key-ura si pherde bi pozicie lengiri (rotime palpale ke 0 thaj rotime pale ando andre džaipe), aleske e rotary tabli thaj e head baripa šaj te si diferite; e layer-ura si dele pale pala e relativo adžavipe. Ćhinel e greša pe e rindura ačhade avri katar o fit paše uti e greša le mediako gindipe, thaj phenel te o mapo na si maj lašo.

`corbul map-check SRC DST --map MAP --text FILE --question Q` xalavel o lilvaro ande duj pakete ramome katar SRC, anel len ando DST prin o mapo thaj del e rezposta ande trin sara: o korkoro sasto prefill le DST-esko (o ćaćipe), o mapime cache le normalo repair-esa (`--tolerance`, kana na ginavel khanči 0.02) thaj o mapime cache bi repair. Ćhinel e rindura kalkulime pale thaj dur si sako rezposta katar o ćaćipe.

Jekh mapime rindo si numa jekh gindo: e anade rindura si markime sar apromativo, thaj o repair kalkulil pale sar but si nevoja (sa lenge le tolerance 0, so si jekh le sade prefill-esa). Jekh nalašo mapo aleske kerel kherči vaxt, ni kana na ćaćipe. O entry point ando biblioteka si `ctxpack::compose_mapped`.

Limiti: e tokenizer-a si te den e isti id-uri (dikhlo, avrijal khanči na si fitime); o mapo si pala jekh pari modelongiri (e fingerprint-ura si dikhle); lesko baripa si `kd × kd' × layers × 8` bytes; o fitting ačhavel e kalibrimo rindura ando memorie (`--rows`, kana na ginavel khanči 1024). Jekh linearo mapo maškar e cache-ura le na phandle modelengere šaj te si bilašo; te pherel tuke buti pala tiri pari šaj te ćhinelpe numa. Na si ni ando serveri ni ando Companion, thaj khanči na si ćhindo pe jekh ćaći pari modelongiri.
