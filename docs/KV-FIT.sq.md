# Zvogëlimi i cache-it dhe rishtimi i vlerave

`corbul kvfit MODEL --text FILE --question Q` mat çfarë kushton mbajtja e vetëm një pjese të rreshtave të cache-it të një teksti (SnapKV i zgjedh), me dhe pa **rishtim të vlerave** që mbeten.

`--window` tokenët e fundit të tekstit regjistrohen si pyetje provë. Vlerat e rreshtave të mbajtur zhvendosen pastaj sa më pak që të jetë e mundur që vëmendja mbi to të jetë e barabartë, në provat, me atë që dha vëmendja mbi të gjithë rreshtat (një katrore më të vogla me ridge në formën duale, `crates/engine/src/kvfit.rs`). Rishtimi nuk mund të jetë kurrë më i keq se vlerat e thjeshta *në provat*; nëse ndihmon në një pyetje që askush nuk e provoi varet nga modeli dhe teksti, dhe vetëm kjo komandë, e ekzekutuar mbi modelin tënd, të tregon.

Opsione: `--budget 0.25` (pjesa e rreshtave që mbahen), `--window 16`, `--ridge 0.01`, `--max-new 32`. Printon gabimin e rishtimit në prova, diferencën më të madhe të rezultateve të para kundrejt cache-it të plotë, nëse tokeni i parë përputhet dhe sa nga tokenët e parë të përgjigjes përputhen.

Kufizime: vetëm vlerat (çelësat mbartin pozicionin dhe mbeten; pesha e rreshtave të hequr nuk modelohet), shtresat me dritare rrëshqitëse lihen siç janë, rishtimi kërkon kohë proporcionale me rreshta × prova për kokë. Bashkuar me paketat e kontekstit që atëherë: shih SHRINK-MAP.md (`--shrink`). Ende asgjë e matur në një model real.

Paketat e kontekstit mund të vendosen në raft edhe në gjysmën e madhësisë: `corbul packs --pack-kv f16` dhe `corbul serve --packs-kv f16` (rrumbullakim F16 në çdo rresht), dhe të ngjeshen pa humbje: `--pack-compress`, `--packs-compress`.

Në Colibri Companion: *Documents → Context packs (corbul)* ka opsionet F16 dhe të ngjeshjes (zbatohen herën tjetër që nis corbul) dhe *Measure cache shrinking…*, që ekzekuton këtë komandë mbi modelin që corbul po ekzekuton (e ngarkon modelin për herë të dytë).
