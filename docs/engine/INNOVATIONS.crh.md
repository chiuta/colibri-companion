# Bu motorda neniñ farqlı olğanı

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · [Українська](INNOVATIONS.uk.md) · [Romani čhib](INNOVATIONS.rmy.md) · [Türkçe](INNOVATIONS.tr.md) · **Qırımtatarca** · [Русский](INNOVATIONS.ru.md) · [Српски](INNOVATIONS.sr.md) · [Slovenčina](INNOVATIONS.sk.md) · [Български](INNOVATIONS.bg.md) · [Hrvatski](INNOVATIONS.hr.md) · [Ελληνικά](INNOVATIONS.el.md) · [ייִדיש](INNOVATIONS.yi.md) · [Čeština](INNOVATIONS.cs.md) · [Polski](INNOVATIONS.pl.md) · [Հայերեն](INNOVATIONS.hy.md) · [Русиньскый язык](INNOVATIONS.rue.md) · [Shqip](INNOVATIONS.sq.md) · [Македонски](INNOVATIONS.mk.md) · [Esperanto](INNOVATIONS.eo.md) · [Latina](INNOVATIONS.la.md)

Diger yerli motorlarnıñ çoğunda olmağan imkânlar aqqında añlaşıqlı til ile notlar. Er biri neni yapqanını, oña nerede erişilgenini ve neni yapa bilmegenini ayta. Barısı yalıñız sintetik modellerde sınalğan; müelliflerden eç biri aqiqiy checkpoint'te çalıştırmağan. "`corbul` içinde" bugün bir komanda yaki saylav barlığını añlata (`corbul help`); "yalıñız kütüphane" ise komandasız Rust kodını. [ENGINE.md](ENGINE.md) ve [QUICKSTART.md](QUICKSTART.md)'ge baq.

## Bütünlik, aparat ve hafıza

### LAN mesh

`mesh` moduli. `corbul` içinde: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Bir maşinağa sığmağan model qatlam aralıqlarına bölüne, er kompyuterge bir. Olar arasında yalıñız gizli vaziyet keçe. Maşinalar ortaq açarğa saip olğanını isbatlay (qarşılıqlı HMAC-SHA256), er freym MAC taşıy, el sıqışuv büyüklikleri çeklengen, ölgen işçi taşlana ve onıñ qatlamları tekrar bölüştirile. Yoğun f32 logitler bir maşinanıñkine teñ. UDP keşfi açıq razılıqnen: işçi sorğularğa yalıñız `--discovery` yaki `--discovery-port` ile başlatılğanda cevap bere (`--no-discovery` onı mecbur ketkaza), ve koordinatorniñ `--discover`'ı sorğu yayımlay ve aynı modelge saip işçilerniñ cevaplarını bekley. *Yapa bilmey:* şifrelemek (ışanç LAN'ını yaki VPN qullan); yalıñız loopback'te sınalğan; bir maşinağa qarşı tezlik ölçülmegen.

### Qatlam aqımı

`stream_layers` moduli. `corbul` içinde: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (tahminler içün). RAM'den büyük yoğun modelni qatlamlarnıñ kiçik penceresini hafızada tutıp ve arqa ipçikte aldan oqup çalıştıra. Neticeler RAM'deki modelge teñ. *Yapa bilmey:* er token er qatlamnı oquy, şuña köre tezlik disk tezligi ile çeklengen; yalıñız yoğun qatlamlar (uzmanlar qarışığı modelleri onıñ yerine yönlendirilgen uzmanlarını `--ram-budget` ile aqıta).

### Alıntı qulüplı keltirmeler

`quotelock` moduli. `corbul` içinde: `--sources FILE` (tekrarlanabile), `--no-lock`, `--citations FILE`; server `sources`'nı qabul ete ve `POST /v1/quotes/verify` ofere. Deşifrlegende « ve » arasındaki metin bir çeşmeniñ söz-söz parçası olmalı (regista, boşluqqa, tırnaq üslüplerine ve romen diakritiklerine toleranslı); `[S3]«` alıntını 3-nci çeşmege çekley. Soñra tekşerici er alıntını sınıflay (söz-söz, yañlış çeşme, qısqartılğan, deñiştirilgen, birleştirilgen, desteksiz) ve alıntılarnıñ tışındaki cümlelerni baalay; esabat iş çekleminiñ aşılğanını ayta (`limit_hit`). *Yapa bilmey:* alıntılar etrafındaki metinni aqiqiy yapmaq; aqımlı cevaplarda keltirme bloğı yoq.

### Planlayıcı, idareci ve enerji ölçeri

`governor` moduli (ve `plan`, `hw`). `corbul` içinde: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Yüklemezden evel modelniñ sığqanını, aqqanını, yavaş çalışqanını yaki çalışmağanını, tahmin etilgen tezlik ile ayta. Çalışqanda idareci temperaturanı, hafızanı ve batareyanı oquy (Linux) ve cereyan sayısını ve aralıqlarnı tebrenmeden tevsiye ete. *Yapa bilmey:* tezlikler tahmin (`--calibrate` maşinañıznı taqriben bir saniye ölçey); RAPL sayğıçı oqulmasa, enerji bir farzdır; karbon yoğunlığı (400 g/kWh) yer tutuvcıdır.

### KV-cache siyasetleri ve seans anlıq depolar

`kvpolicy`, `snapshot` modulleri. `corbul` içinde: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Uzun söhbetlerni hafıza büdcesi içinde tut (diqqat çöküleri, ağır vuruşçılar, prompt sıqıştıruv) ve söhbetni kontrol toplamlı dosyeden saqla yaki devam ettir, eñ uzun saqlanğan prefiksni tekrar qullanıp. Anlıq depolar açarlı HMAC taşıy bile. *Yapa bilmey:* çıqarıv dizayn boyunca ziyanlı; `--kv-policy` ve `--session` birleştirilmey; pek uzun söhbetler oqutılğan contextni aşa bile.

### Tekrarlanuvçı usul ve makbuzlar

`simd` (almaştırğıç), `receipt` modulleri. `corbul` içinde: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Makbuz modelni (ağırlıqlarnıñ Merkle parmaq izi), tokenizer'ni, sampler ayarlarını, promptnı ve çıqtını heş zinciri ile yaza, SHA-256 ile ve saylav olaraq HMAC açarı ile mühürlene; `replay` onı tekrar çalıştıra. Bozulğan ağırlıqlar tensorğa ve parçağa qadar yerleştirile. *Yapa bilmey:* HMAC açarısız yaki tekrar çalıştırmasız yabancığa bir şey isbatlamaq (açıq-açarlı imzalar yoq); MoE ve vaziyet-fezalı modeller reddetile; ARM sınalmağan; tekrarlanuvçı usul tezlikke mal ola.

### Romence evelki til aletleri

`lang` moduli. `corbul` içinde: `lang detect`, `lang normalize`, `--lang CODE` (serverde degil). ș/ț ve ş/ţ'nı normallaştıra, mojibake'ni tüzete, 27 tilni tanıy, deşifrleme esnasında ecnebiy yazılarnı yasaq ete (romence: ş ţ yoq), romen sanlarını, para ve tarihlerni biçimley, yoq diakritiklerni er şübeli söz içün işaret ile keri qoy. *Yapa bilmey:* keri qoyuv taqriben 650 şekilli lüğat qullana ve korpusta ölçülmegen; müphem sözler bir qaç context qaidesi ile çözüle; til tanuv taqriben beş söz talap ete.

### Şübe tahlili

`confidence` moduli. Yalıñız kütüphane (`confidence_demo` demo nümunesi). Isı haritası içün token, söz, cümle ve cevap başına statistika, şeffaf halüsinatsiya-hatar evristikası, öz-tutarlılıq skorları ve kalibrovka aletleri. *Yapa bilmey:* hatar skoru evristikadır, aqiqat tanıycısı degil.

## Sınav-vaqıtı esaplavı, ayarlav, tapuv

### Qıdıruv ve aldan baqış

`search` moduli. `corbul` içinde: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) ve `generate` üzerinde `--lookahead` (`--ngram-min`, `--ngram-max`). Beam qıdıruvı, best-of-N, öz-tutarlılıq oylaması, söhbet ağacı (kütüphane), prompt-qarap speculative decoding. *Yapa bilmey:* lookahead yalıñız metin evelki metinni tekrarlağanda yardım ete; best-of-N yahşı bir baalayıcığa muhtac.

### Speculative decoding

`spec`, `selfspec` modulleri. `corbul` içinde: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Aynı açgöz cevap ve aynı örnekleme paylaşuvı, daa az tam keçüv ile; çıqtı soñunda ayanlaşa. Yalıñız `--temperature`, `--top-k`, `--top-p`; strukturlı çıqtı, makbuzlar, seanslar yaki mesh ile degil. *Yapa bilmey:* tezlenüvni vaad etmek; öz-speculation sarılacaq sürüşken pencere halqalarında, sıqıştırılğan cache'lerde ve boşatılğan qatlamlarda adiy adımlarğa qayta.

### Avtomatik qarışıq quantizatsiya ve quantizator

`autoquant`, `quantize` modulleri. `corbul` içinde: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) ve `quantize IN OUT.gguf --type NAME | --recipe FILE`. Er formatta tensor grupları başına ağırlıq hatasını ölçey ve büyüklik büdcesi altında formatlarnı saylay (doğru sırt çantası yaki açgöz). *Yapa bilmey:* o ağırlıq hatasını tahmin ete, cevap keyfiyetini degil; zararlarnıñ toplanğanını farz ete; i-quant'lar yoq.

### Yönelticiler ve logit merceği

`steer` moduli. `corbul` içinde: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). İki prompt toplamından bir yönelişni öğrene ve ağırlıqlarnı deñiştirmeden onı qalıq aqımına qoşa; mercek er qatlamnıñ neni tahmin etkenini köstere. *Yapa bilmey:* vaziyet-fezalı modeller, strukturlı çıqtı, speculation, makbuzlar yaki seanslar ile çalışmaq; bir ince ayarlamadan alınğan yöneltici aynı şekildeki başqası tarafından qabul etile.

### Yerli tapuv

`rag` moduli. `corbul` içinde: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Romence-añlayğan parçalav, adiy Rust'ta HNSW indeksi, diakritik katlamalı BM25, sıra birleştirüvi, alıntı qulüplı keltirmelerge berilgen `[S1]…` nomerli parçalar, kontrol toplamlı dosyeler. *Yapa bilmey:* kelişken embedder heşleme embedder'dır (sözler ve söz parçaları, mana degil); `--embed-model` generativ modelniñ gizli vaziyetlerini qullana (zayıf); CLI er çağırışta tekrar indeksley ve adiy metinni oquy, PDF yaki Office dosyelerini degil (kütüphanede içeri aluv yardımcıları bar).

### Model birleştirüvi

`merge` moduli. `corbul` içinde: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Lineyniy, SLERP, vazife aritmetikası, TIES, DARE (tohumlı) ve qatlam kesimleri, bir vaqıtta bir tensor. Şekiller ve aralıqlar yazılmazdan evel tekşerile; simvolik bağlantılarğa uyulmay. *Yapa bilmey:* keyfiyetni kafaletlemek; yalıñız safetensors ağırlıqlarını yaza, aslâ quantizatsiyalanğan degil, ve `config.json` ile tokenizer'ni özüñiz köçürersiñiz.

### Metin damğası

`watermark` moduli. `corbul` içinde: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) ve `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Açarlı "yeşil cedvel" meyli ve z-skor tanıycısı. *Yapa bilmey:* isbat bermek; qısqa metinler, kod ve alıntılar az işaret taşıy; başqa sözlerle ayıtmaq onı ketkaza; açarğa saip kes onı sahtelep bile; damğa yoqluğı insan müellifligini isbatlamay.

## Çoq vasıtalı (yalıñız kütüphane)

### Körüv

`vision`, `imageio` modulleri. CLIP/SigLIP-üslüplı kodlayıcı, projektor, plitkalav ve embedding'lerni promptqa bermek içün `Model::forward_segments` ilmegi; şartnamelerden yazılğan PNG, JPEG (baza ve ilerleyici), BMP ve PNM dekoderleri, büyüklik çeklemeli. *Yapa bilmey:* `corbul`'dan qullanılmaq (yalıñız metin); eç bir aqiqiy checkpoint çalıştırılmağan.

### Ses

`audio` moduli. WAV oquv ve yazuv, nümuneleme tezligini deñiştirüv, FFT, log-mel özellikleri, ses-faaliyeti tanuvı, Whisper-qurulışlı çalıştırğıç. *Yapa bilmey:* `corbul`'dan qullanılmaq; eç bir aqiqiy Whisper checkpoint'i çalıştırılmağan.

## Vaziyet-fezalı, melez ve GPU (ENGINE.md'ge baq)

`ssm`, `hybrid`, `mla` modulleri ve `companion-engine-gpu` crate'i çeklemeleri ile ENGINE.md'de tasvirlengen.
