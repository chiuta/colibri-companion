# Što je drukčije u ovom pogonu

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · [Qırımtatarca](INNOVATIONS.crh.md) · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · **Hrvatski** · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Bilješke jednostavnim jezikom o značajkama koje drugi lokalni pogoni uglavnom nemaju. Svaka navodi što radi, gdje joj se pristupa i što ne može. Sve je testirano samo na sintetičkim modelima; autori nisu pokrenuli nijednu pravu kontrolnu točku. „U `corbul`” znači da naredba ili zastavica danas postoji (`corbul help`); „samo biblioteka” znači Rust kôd bez naredbe. Vidi [ENGINE.md](ENGINE.md) i [QUICKSTART.md](QUICKSTART.md).

## Cjelovitost, hardver i memorija

### LAN mreža

Modul `mesh`. U `corbul`: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Model prevelik za jedno računalo reže se na raspone slojeva, po jedan za svako računalo. Među njima putuje samo skriveno stanje. Računala dokazuju da dijele ključ (obostrani HMAC-SHA256), svaki okvir nosi MAC, veličine rukovanja su ograničene, mrtvi radnik se izbacuje, a njegovi slojevi preraspodjeljuju. Gusti f32 logiti jednaki su onima na jednom računalu. UDP otkrivanje je opcionalno: radnik odgovara na sonde samo kada je pokrenut s `--discovery` ili `--discovery-port` (`--no-discovery` ga isključuje), a koordinatorov `--discover` emitira sondu i čeka odgovore radnika koji drže isti model. *Ne može:* šifrirati (koristite pouzdanu LAN mrežu ili VPN); testirano je samo na loopbacku; brzina u odnosu na jedno računalo nije mjerena.

### Strujanje slojeva

Modul `stream_layers`. U `corbul`: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (za procjene). Pokreće gusti model veći od RAM-a držeći u memoriji mali prozor slojeva i prethodno dohvaćajući u pozadinskoj dretvi. Rezultati su jednaki modelu u RAM-u. *Ne može:* svaki token čita svaki sloj, pa je brzina ograničena brzinom diska; samo gusti slojevi (mixture-of-experts modeli umjesto toga strujaju svoje usmjerene stručnjake, uz `--ram-budget`).

### Navodi zaključani citatima

Modul `quotelock`. U `corbul`: `--sources FILE` (ponovljivo), `--no-lock`, `--citations FILE`; poslužitelj prihvaća `sources` i nudi `POST /v1/quotes/verify`. Tijekom dekodiranja tekst između « i » mora biti doslovan odlomak izvora (tolerantno na velika/mala slova, razmake, stilove navodnika i rumunjske dijakritike); `[S3]«` ograničava citat na izvor 3. Provjeravatelj zatim razvrstava svaki citat (doslovan, pogrešan izvor, skraćen, izmijenjen, spojen, nepotkrijepljen) i ocjenjuje rečenice izvan citata; izvješće kaže kada je dosegnuto ograničenje rada (`limit_hit`). *Ne može:* učiniti istinitim tekst oko citata; odgovori strujanjem ne nose blok s navodima.

### Planer, guverner i mjerač energije

Modul `governor` (i `plan`, `hw`). U `corbul`: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Prije učitavanja kaže hoće li se model uklopiti, strujati, raditi sporo ili ne može raditi, uz procijenjenu brzinu. Tijekom rada guverner čita temperaturu, memoriju i bateriju (Linux) i savjetuje dretve i stanke bez oscilacija. *Ne može:* brzine su procjene (`--calibrate` mjeri vaše računalo oko sekundu); energija je pretpostavka osim ako se može pročitati RAPL brojač; intenzitet ugljika (400 g/kWh) je rezervirana vrijednost.

### Politike KV predmemorije i snimke sesija

Moduli `kvpolicy`, `snapshot`. U `corbul`: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Drže dugačke razgovore unutar memorijskog proračuna (attention sinks, heavy hitters, kompresija upita) te spremaju ili nastavljaju razgovor iz datoteke s kontrolnim zbrojem, ponovno koristeći najdulji spremljeni prefiks. Snimke mogu nositi ključani HMAC. *Ne može:* izbacivanje je namjerno s gubitkom; `--kv-policy` i `--session` ne mogu se kombinirati; vrlo dugi razgovori mogu prijeći trenirani kontekst.

### Reproducibilni način i potvrde

Moduli `simd` (prekidač), `receipt`. U `corbul`: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Potvrda bilježi model (Merkleov otisak težina), tokenizator, postavke uzorkivača, upit i izlaz s lancem hasheva, zapečaćena SHA-256 i neobaveznim HMAC ključem; `replay` je ponovno pokreće. Oštećene težine lokaliziraju se do tenzora i dijela. *Ne može:* išta dokazati strancu bez HMAC ključa ili ponovnog pokretanja (nema potpisa javnim ključem); MoE i modeli prostora stanja se odbijaju; ARM netestiran; reproducibilni način košta brzinu.

### Jezični alati s rumunjskim na prvom mjestu

Modul `lang`. U `corbul`: `lang detect`, `lang normalize`, `--lang CODE` (nije u poslužitelju). Normalizira ș/ț i ş/ţ, popravlja mojibake, prepoznaje 27 jezika, zabranjuje strana pisma tijekom dekodiranja (rumunjski: bez ş ţ), oblikuje rumunjske brojeve, novac i datume, vraća nedostajuće dijakritike sa zastavicom na svakoj nesigurnoj riječi. *Ne može:* vraćanje koristi leksikon od oko 650 oblika i nije mjereno na korpusu; dvosmislene riječi rješavaju se nekoliko kontekstnih pravila; prepoznavanje jezika treba oko pet riječi.

### Analitika nesigurnosti

Modul `confidence`. Samo biblioteka (demo primjer `confidence_demo`). Statistike po tokenu, riječi, rečenici i odgovoru za toplinsku kartu, transparentna heuristika rizika halucinacije, ocjene samodosljednosti i alati za kalibraciju. *Ne može:* ocjena rizika je heuristika, a ne detektor istine.

## Računanje u vrijeme testiranja, podešavanje, dohvat

### Pretraga i lookahead

Modul `search`. U `corbul`: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) i `--lookahead` na `generate` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, glasanje samodosljednosti, stablo razgovora (biblioteka), spekulativno dekodiranje prompt-lookupom. *Ne može:* lookahead pomaže samo kada tekst ponavlja raniji tekst; best-of-N treba dobar ocjenjivač.

### Spekulativno dekodiranje

Moduli `spec`, `selfspec`. U `corbul`: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Isti pohlepni odgovor i ista raspodjela uzorkovanja uz manje punih prolaza; izlaz se pojavljuje na kraju. Samo `--temperature`, `--top-k`, `--top-p`; ne uz strukturirani izlaz, potvrde, sesije ni mrežu. *Ne može:* obećati ubrzanje; samospekulacija se vraća na obične korake za prstenove kliznog prozora koji bi se preklopili, sažete predmemorije i prebačene slojeve.

### Automatska miješana kvantizacija i kvantizator

Moduli `autoquant`, `quantize`. U `corbul`: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) i `quantize IN OUT.gguf --type NAME | --recipe FILE`. Mjeri pogrešku težina po skupini tenzora u svakom formatu i bira formate unutar proračuna veličine (točan problem ruksaka ili pohlepno). *Ne može:* procjenjuje pogrešku težina, a ne kvalitetu odgovora; pretpostavlja da se oštećenja zbrajaju; i-kvantizacije ne postoje.

### Vektori usmjeravanja i logit lens

Modul `steer`. U `corbul`: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Uči smjer iz dva skupa upita i dodaje ga rezidualnom toku bez mijenjanja težina; lens prikazuje što bi svaki sloj predvidio. *Ne može:* raditi s modelima prostora stanja, strukturiranim izlazom, spekulacijom, potvrdama ni sesijama; vektor iz jednog finog podešavanja prihvaća drugo istog oblika.

### Lokalni dohvat

Modul `rag`. U `corbul`: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Dijeljenje na dijelove svjesno rumunjskog, HNSW indeks u čistom Rustu, BM25 sa svođenjem dijakritika, spajanje rangova, odlomci numerirani `[S1]…` koji hrane navode zaključane citatima, datoteke s kontrolnim zbrojem. *Ne može:* zadani ugradbeni model je hashing ugradnja (riječi i dijelovi riječi, ne značenje); `--embed-model` koristi skrivena stanja generativnog modela (slabo); CLI ponovno indeksira pri svakom pozivu i čita obični tekst, ne PDF ni Office datoteke (biblioteka ima pomoćnike za unos).

### Spajanje modela

Modul `merge`. U `corbul`: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linearno, SLERP, aritmetika zadataka, TIES, DARE (sa sjemenom) i izrezi slojeva, jedan tenzor po jedan. Oblici i rasponi provjeravaju se prije pisanja; simboličke veze se ne prate. *Ne može:* jamčiti kvalitetu; piše samo safetensors težine, nikada kvantizirane, a `config.json` i tokenizator kopirate sami.

### Vodeni žig teksta

Modul `watermark`. U `corbul`: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) i `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Ključani pomak „zelenog popisa” i detektor z-vrijednosti. *Ne može:* dati dokaz; kratki tekstovi, kôd i citati nose malo signala; parafraziranje ga uklanja; tko ima ključ može ga krivotvoriti; izostanak žiga ne dokazuje ljudsko autorstvo.

## Multimodalno (samo biblioteka)

### Vid

Moduli `vision`, `imageio`. Koder u stilu CLIP/SigLIP, projektor, popločavanje i kuka `Model::forward_segments` za ubacivanje ugradnji u upit; dekoderi za PNG, JPEG (osnovni i progresivni), BMP i PNM napisani prema specifikacijama, s ograničenjima veličine. *Ne može:* koristiti se iz `corbul` (samo tekst); nijedna prava kontrolna točka nije pokrenuta.

### Zvuk

Modul `audio`. Čitanje i pisanje WAV-a, ponovno uzorkovanje, FFT, log-mel značajke, detekcija glasovne aktivnosti, pokretač s rasporedom Whispera. *Ne može:* koristiti se iz `corbul`; nijedna prava Whisperova kontrolna točka nije pokrenuta.

## Prostor stanja, hibridni i GPU (vidi ENGINE.md)

Moduli `ssm`, `hybrid`, `mla` i paket `companion-engine-gpu` opisani su, s njihovim ograničenjima, u ENGINE.md.
