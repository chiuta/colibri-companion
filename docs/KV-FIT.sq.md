# Tkurrja e cache-it dhe ripërshtatja e vlerave

`corbul kvfit MODEL --text FILE --question Q` mat çfarë kushton të mbahet vetëm një pjesë e rreshtave të cache-it të një teksti (SnapKV i zgjedh), me dhe pa **ripërshtatjen e vlerave** që mbeten.

`--window` tokenët e fundit të tekstit regjistrohen si pyetje sonde. Vlerat e rreshtave të mbajtur pastaj zhvendosen sa më pak që vëmendja mbi to të barazohet, në sonda, me atë që dha vëmendja mbi të gjithë rreshtat (katrorët më të vegjël me ridge në formën duale, `crates/engine/src/kvfit.rs`). Përshtatja nuk mund të jetë kurrë më e keqe se vlerat e thjeshta *në sonda*; nëse ndihmon në një pyetje që askush nuk e sondoi varet nga modeli dhe teksti, dhe vetëm kjo komandë, e ekzekutuar në modelin tuaj, ju e tregon.

Opsione: `--budget 0.25` (pjesa e rreshtave që mbahet), `--window 16`, `--ridge 0.01`, `--max-new 32`. Shtyp gabimin e përshtatjes në sonda, diferencën më të madhe të pikëve të para kundrejt cache-it të plotë, nëse tokeni i parë përputhet dhe sa nga tokenët e parë të përgjigjes përputhen.

Kufizime: vetëm vlerat (çelësat mbartin pozicionin dhe mbeten; pesha e rreshtave të hequr nuk modelohet), shtresat me dritare rrëshqitëse lihen siç janë, përshtatja kushton kohë në përpjesëtim me rreshta × sonda për kokë. U bashkua me paketat e kontekstit më pas: shih SHRINK-MAP.md (`--shrink`). Asgjë ende e matur në një model real.

Paketat e kontekstit mund të vendosen edhe në raft në gjysmën e madhësisë: `corbul packs --pack-kv f16` dhe `corbul serve --packs-kv f16` (rrumbullakim F16 në çdo rresht), dhe të kompresohen pa humbje: `--pack-compress`, `--packs-compress`.

Në Colibri Companion: *Dokumentet → Paketa konteksti (corbul)* ka opsionet F16 dhe kompresimit (zbatohen herën tjetër kur nis corbul) dhe *Mat tkurrjen e cache-it…*, që e ekzekuton këtë komandë në modelin që corbul po ekzekuton (e ngarkon modelin për herë të dytë).
