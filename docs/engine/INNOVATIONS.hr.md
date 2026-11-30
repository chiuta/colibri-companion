# Po čemu se ovaj pogonski sustav razlikuje

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Hrvatski**

Bilješke jednostavnim jezikom o značajkama koje drugi lokalni pogonski sustavi uglavnom nemaju. Uz svaku piše što radi, gdje do nje dolazite i što ne može. Sve je testirano samo na sintetičkim modelima; autori nisu nijednu pokrenuli na stvarnoj kontrolnoj točki. „U `corbul`“ znači da naredba ili zastavica danas postoji (`corbul help`); „samo biblioteka“ znači Rust kod bez naredbe. Vidi [ENGINE.md](ENGINE.hr.md) i [QUICKSTART.md](QUICKSTART.hr.md).

## Cjelovitost, sklopovlje i memorija

### LAN mreža (mesh)

Modul `mesh`. U `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model prevelik za jedno računalo reže se na raspone slojeva, po jedan za svako računalo. Među njima putuje samo skriveno stanje. Računala dokazuju da dijele ključ (obostrani HMAC-SHA256), svaki okvir nosi MAC, veličine rukovanja su ograničene, mrtvi radnik (worker) se izbacuje, a njegovi slojevi preraspodjeljuju. Gusti f32 logiti jednaki su onima na jednom računalu. UDP otkrivanje je neobavezno: radnik odgovara na sonde samo ako je pokrenut s `--discovery` ili `--discovery-port` (`--no-discovery` ga prisilno isključuje), a koordinatorov `--discover` šalje sondu svima i čeka odgovore radnika koji drže isti model. *Ne može:* šifrirati (koristite pouzdanu LAN mrežu ili VPN); testirano je samo na loopbacku; brzina u odnosu na jedno računalo nije mjerena.

### Strujanje slojeva

Modul `stream_layers`. U `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (za procjene). Pokreće gusti model veći od RAM-a držeći u memoriji mali prozor slojeva i dohvaćajući unaprijed u pozadinskoj niti. Rezultati su jednaki modelu u RAM-u. *Ne može:* svaki token čita svaki sloj, pa je brzina ograničena brzinom diska; samo gusti slojevi (modeli mješavine stručnjaka umjesto toga strujaju svoje usmjerene stručnjake, uz `--ram-budget`).

### Citati zaključani uz izvor (quote-locked)

Modul `quotelock`. U `corbul`: `--sources FILE` (može se ponavljati), `--no-lock`, `--citations FILE`; poslužitelj prima `sources` i nudi `POST /v1/quotes/verify`. Tijekom dekodiranja tekst između « i » mora biti doslovan odlomak izvora (tolerantno prema velikim i malim slovima, razmacima, stilovima navodnika i rumunjskim dijakriticima); `[S3]«` ograničava citat na izvor 3. Provjeravač zatim razvrstava svaki citat (doslovan, pogrešan izvor, skraćen, izmijenjen, spojen, nepotkrijepljen) i ocjenjuje rečenice izvan citata; izvješće kaže kad je dosegnuta granica rada (`limit_hit`). *Ne može:* učiniti istinitim tekst oko citata; odgovori koji se strujaju ne nose blok s citatima.

### Planer, regulator (governor) i brojilo energije

Modul `governor` (i `plan`, `hw`). U `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Prije učitavanja kaže stane li model, struji li, radi li sporo ili se ne može pokrenuti, uz procijenjenu brzinu. Tijekom rada regulator čita temperaturu, memoriju i bateriju (Linux) te savjetuje niti i stanke bez oscilacija. *Ne može:* brzine su procjene (`--calibrate` mjeri vaše računalo oko jedne sekunde); energija je pretpostavka osim ako se može očitati RAPL brojač; intenzitet ugljika (400 g/kWh) je rezervirano mjesto.

### Pravila KV predmemorije i snimke sesija

Moduli `kvpolicy`, `snapshot`. U `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Drže duge razgovore unutar proračuna memorije (attention sinks, heavy hitters, sažimanje upita) te spremaju ili nastavljaju razgovor iz datoteke s kontrolnim zbrojem, ponovno koristeći najdulji spremljeni prefiks. Snimke mogu nositi ključani HMAC. *Ne može:* izbacivanje je po dizajnu s gubitkom; `--kv-policy` i `--session` ne mogu se kombinirati; vrlo dugi razgovori mogu premašiti trenirani kontekst.

### Reproducibilni način i potvrde (receipts)

Moduli `simd` (prekidač), `receipt`. U `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potvrda bilježi model (Merkleov otisak težina), tokenizator, postavke uzorkivača, upit i izlaz s lancem sažetaka, zapečaćena SHA-256 i neobveznim HMAC ključem; `replay` je ponovno pokreće. Oštećene težine lokaliziraju se do tenzora i dijela (chunk). *Ne može:* ništa dokazati strancu bez HMAC ključa ili ponovnog pokretanja (nema potpisa javnim ključem); MoE i modeli prostora stanja se odbijaju; ARM nije testiran; reproducibilni način košta brzinu.

### Jezični alati s rumunjskim kao prioritetom

Modul `lang`. U `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (ne na poslužitelju). Normalizira ș/ț i ş/ţ, popravlja mojibake, prepoznaje 27 jezika, zabranjuje strana pisma tijekom dekodiranja (rumunjski: bez ş ţ), oblikuje rumunjske brojeve, novac i datume, vraća izgubljene dijakritike uz oznaku na svakoj nesigurnoj riječi. *Ne može:* vraćanje koristi leksikon od oko 650 oblika i nije mjereno na korpusu; dvosmislene riječi rješavaju se s nekoliko pravila konteksta; za prepoznavanje jezika treba oko pet riječi.

### Analitika nesigurnosti

Modul `confidence`. Samo biblioteka (demo primjer `confidence_demo`). Statistike po tokenu, riječi, rečenici i odgovoru za toplinsku kartu, transparentna heuristika rizika od halucinacije, ocjene samodosljednosti i alati za kalibraciju. *Ne može:* ocjena rizika je heuristika, a ne detektor istine.

## Računanje u vrijeme testiranja, podešavanje, dohvaćanje

### Pretraživanje i gledanje unaprijed (lookahead)

Modul `search`. U `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) i `--lookahead` na `generate` (`--ngram-min`, `--ngram-max`). Pretraživanje snopom (beam search), best-of-N, glasanje po samodosljednosti, stablo razgovora (biblioteka), spekulativno dekodiranje pretraživanjem po upitu. *Ne može:* lookahead pomaže samo kad tekst ponavlja raniji tekst; best-of-N treba dobar ocjenjivač.

### Spekulativno dekodiranje

Moduli `spec`, `selfspec`. U `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Isti pohlepni (greedy) odgovor i ista distribucija uzorkovanja uz manje punih prolaza; izlaz se pojavljuje na kraju. Samo `--temperature`, `--top-k`, `--top-p`; ne sa strukturiranim izlazom, potvrdama, sesijama ni mrežom. *Ne može:* obećati ubrzanje; samospekulacija se vraća na obične korake za prstene kliznog prozora koji bi se preklopili, sabijene predmemorije i slojeve prebačene izvan memorije.

### Automatska miješana kvantizacija i kvantizator

Moduli `autoquant`, `quantize`. U `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) i `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mjeri pogrešku težina po skupini tenzora u svakom formatu i bira formate unutar proračuna veličine (točan problem naprtnjače ili pohlepno). *Ne može:* procjenjuje pogrešku težina, a ne kvalitetu odgovora; pretpostavlja da se oštećenja zbrajaju; i-kvanti ne postoje.

### Vektori usmjeravanja (steering) i logit lens

Modul `steer`. U `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Uči smjer iz dva skupa upita i dodaje ga rezidualnom toku bez mijenjanja težina; lens pokazuje što bi svaki sloj predvidio. *Ne može:* raditi s modelima prostora stanja, strukturiranim izlazom, spekulacijom, potvrdama ili sesijama; vektor iz jednog finog podešavanja prihvaća i drugo istog oblika.

### Lokalno dohvaćanje

Modul `rag`. U `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Rezanje na dijelove s poznavanjem rumunjskog, HNSW indeks u običnom Rustu, BM25 sa zanemarivanjem dijakritika, spajanje rangiranja, odlomci numerirani `[S1]…` koji hrane citate zaključane uz izvor, datoteke s kontrolnim zbrojem. *Ne može:* zadani ugrađivač je ugrađivač hashiranjem (riječi i dijelovi riječi, ne značenje); `--embed-model` koristi skrivena stanja generativnog modela (slabo); naredbeni redak ponovno indeksira pri svakom pozivu i čita običan tekst, a ne PDF ni Office datoteke (biblioteka ima pomoćne funkcije za učitavanje).

### Spajanje modela

Modul `merge`. U `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linearno, SLERP, aritmetika zadataka, TIES, DARE (s početnom vrijednošću) i isječci slojeva, jedan po jedan tenzor. Oblici i rasponi provjeravaju se prije pisanja; simboličke veze se ne slijede. *Ne može:* jamčiti kvalitetu; piše samo safetensors težine, nikad kvantizirane, a `config.json` i tokenizator kopirate sami.

### Vodeni žig teksta

Modul `watermark`. U `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) i `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Pristranost „zelenog popisa“ određena ključem i z-score detektor. *Ne može:* pružiti dokaz; kratki tekstovi, kod i citati nose malo signala; parafraziranje ga uklanja; tko ima ključ, može ga krivotvoriti; izostanak oznake ne dokazuje da je autor čovjek.

## Multimodalno (samo biblioteka)

### Slika

Moduli `vision`, `imageio`. Koder u stilu CLIP/SigLIP, projektor, popločavanje (tiling) i kuka `Model::forward_segments` za unos ugradnji u upit; dekoderi za PNG, JPEG (osnovni i progresivni), BMP i PNM napisani prema specifikacijama, s ograničenjima veličine. *Ne može:* koristiti se iz `corbul` (samo tekst); nijedna stvarna kontrolna točka nije pokrenuta.

### Zvuk

Modul `audio`. Čitanje i pisanje WAV-a, ponovno uzorkovanje, FFT, log-mel značajke, otkrivanje glasovne aktivnosti, izvršitelj u rasporedu Whispera. *Ne može:* koristiti se iz `corbul`; nijedna stvarna Whisper kontrolna točka nije pokrenuta.

## Prostor stanja, hibridni modeli i GPU (vidi ENGINE.md)

Moduli `ssm`, `hybrid`, `mla` i paket `companion-engine-gpu` opisani su, zajedno s ograničenjima, u ENGINE.md.
