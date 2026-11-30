# Bu motorda ne ferqli

[English](INNOVATIONS.md) · [Română](INNOVATIONS.ro.md) · [Français](INNOVATIONS.fr.md) · [Italiano](INNOVATIONS.it.md) · [Español](INNOVATIONS.es.md) · [Português](INNOVATIONS.pt.md) · [Deutsch](INNOVATIONS.de.md) · [Magyar](INNOVATIONS.hu.md) · **Qırımtatarca**

Diger yerli motorlarda çoqusınıñ olmağan imkânlar aqqında adiy tilde notlar. Er biri neni yapqanını, oña qayda yetişilgenini ve neni yapa bilmegenini ayta. Er şey yalñız sintetik modellerde sınaldı; hiç biri real checkpoint’te müelliflernen çalıştırılmadı. "`corbul`’da" bugün bir komanda yaki flag bar degen söz; "yalñız kitaphane" komandasız Rust kodu degen söz. [ENGINE.md](ENGINE.md)ge ve [QUICKSTART.md](QUICKSTART.md)ge baqıñız.

## Dürüstlik, cihaz ve bellek

### LAN mesh

`mesh` modülü. `corbul`’da: `worker`, `generate --workers`, `--discover`, `--key`, `--wire-f16`. Bir maşina içün pek büyük model qat aralıqlarına kesile, er kompüterge bir aralıq. Aralarında yalñız gizli vaziyet yürey. Maşinalar bir açar ortaq qullanğanını isbatlay (ekitaraflı HMAC-SHA256), er freymde MAC bar, qol sıqışuv ölçüleri sıñırlı, ölgen worker taşlana ve onıñ qatları yañıdan paylaştırıla. Qalın f32 logit’ler bir maşinağa teñ. UDP tapuv yalñız razılıqnen: worker sınaq paketlerine yalñız `--discovery` yaki `--discovery-port` ile başlatılğanda cevap bere (`--no-discovery` onı mecburen qapata), ve koordinatornıñ `--discover`i bir sınaq yayına ve aynı modelni tutqan worker’lerniñ cevaplarını bekley. *Yapa bilmey:* şifrelemek (ışanılğan LAN yaki VPN qullanıñız); yalñız loopback’te sınaldı; bir maşinağa qarşı tezlik ölçülmedi.

### Qat aqıtuvı

`stream_layers` modülü. `corbul`’da: `--stream-layers`, `--ram-budget`, `--stream-window`, `--disk-mbps` (taxminler içün). RAM’dan büyük qalın modelni, bellekte qatlarnıñ kiçik bir penceresini tutıp ve arqa threadte aldınan oqup, çalıştıra. Netice RAM’daki modelge teñ. *Yapa bilmey:* er token er qatnı oquy, şuña körä tezlik diskniñ tezligi ile sıñırlı; yalñız qalın qatlar (mixture-of-experts modeller onıñ yerine routed experts’lerini `--ram-budget` ile aqıta).

### Alıntığa bekitilgen sitatalar

`quotelock` modülü. `corbul`’da: `--sources FILE` (tekrarlana bile), `--no-lock`, `--citations FILE`; server `sources` qabul ete ve `POST /v1/quotes/verify` teklif ete. Çözüv vaqtında « ve » arasındaki metin bir menbanıñ aynen alınğan parçası olmalı (harf büyüklügi, aralıq, tırnaq üslüpleri ve Romen diakritikalarına qarşı toleranlı); `[S3]«` bir sitatanı 3-nci menbağa sıñırlay. Soñra teşkergiç er sitatanı sınıflandıra (aynen, yañlış menba, kesilgen, deñiştirilgen, birleştirilgen, destekten mahrum) ve sitatalardan tışarıdaki cümlelerni baalay; iş sıñırı toqtatqanda, rapor bunı ayta (`limit_hit`). *Yapa bilmey:* sitatalar etrafındaki metinni doğru yapmaq; aqıtılğan cevaplarda alıntı bloku yoq.

### Planlayıcı, governor ve enerji ölçgiçi

`governor` modülü (ve `plan`, `hw`). `corbul`’da: `plan`, `doctor`, `--governor`, `--no-governor`, `--verbose`, `--calibrate`. Yüklemezden evel modelniñ sığğanını, aqqanını, yavaş çalışqanını yaki çalışa bilmegenini, taxminiy tezlik ile, ayta. Çalışqanda governor temperaturanı, bellekni ve batareyanı oquy (Linux) ve tebranmeden thread’ler ve toqtatuvlar boyunça tevsiye bere. *Yapa bilmey:* tezlikler taxmindir (`--calibrate` maşinañıznı bir saniyeçik ölçey); RAPL sayğıçı oqulmasa, enerji faraziyedir; uglerod yoğunlığı (400 g/kWh) vaqtınca qoyulğan degerdir.

### KV-keş siyasetleri ve sessiya snapshot’ları

`kvpolicy`, `snapshot` modülleri. `corbul`’da: `--kv-policy streaming|h2o|snapkv`, `--kv-budget`, `--kv-sinks`, `--session DIR`, `--session-cap`, `--compress`. Uzun sohbetlerni bellek büdcesiniñ içinde tuta (attention sinks, heavy hitters, prompt sıqıştıruvı) ve sohbetni kontrol sumalı fayldan saqlay yaki devam ettire, eñ uzun saqlanğan başlanğıçnı qaytadan qullanıp. Snapshot’lar açarlı HMAC taşıya bile. *Yapa bilmey:* çıqarıp taşlav qasten zayiatlı; `--kv-policy` ve `--session` birge qullanılamaz; pek uzun sohbetler oquttırılğan kontekstni aşa bile.

### Tekrarlanıp bilgen rejim ve qabzlar

`simd` (almaştıruv), `receipt` modülleri. `corbul`’da: `--reproducible`, `--receipt FILE`, `--receipt-key`, `--receipt-key-file`, `--receipt-topk`, `--keep-steps`, `--leaves`, `verify-receipt`, `replay`. Qabz modelni (ağırlıqlarnıñ Merkle izi), tokenizer’ni, sampler ayarlarını, prompt’nı ve çıqışnı hash zinciri ile yaza, SHA-256 ve ihtiyariy HMAC açarı ile mühürlene; `replay` onı yañıdan çalıştıra. Zarar körgen ağırlıqlar bir tensorğa ve parçağa qadar kösterile. *Yapa bilmey:* HMAC açarısız yaki yañıdan çalıştırmasız yabancı kişige bir şey isbatlamaq (açıq açarlı imzalar yoq); MoE ve state-space modeller red etile; ARM sınalmadı; tekrarlanıp bilgen rejim tezlikke tüşe.

### Romen tilini birinci orunğa qoyğan til vastaları

`lang` modülü. `corbul`’da: `lang detect`, `lang normalize`, `--lang CODE` (serverde yoq). ș/ț ve ş/ţ’ni normallaştıra, mojibake’ni tüzete, 27 tilni tanıy, çözüv vaqtında ecnebiy yazılarnı yasaq ete (Romence: ş ţ yoq), Romen sanlarını, para ve tarihlerni format ete, yoq diakritikalarnı, er belgisiz kelime içün işaret qoyıp, tiklete. *Yapa bilmey:* tiklev 650 qadar şekillik leksikonnı qullana ve korpusta ölçülmedi; mübhem kelimeler bir qaç kontekst qaidesi ile çözüle; tilni tanımaq içün beş kelime qadar kerek.

### Belgisizlik analitikası

`confidence` modülü. Yalñız kitaphane (`confidence_demo` demo nümünesi). Heat-map içün token, kelime, cümle ve cevap istatistikası, açıq bir halüsinatsiya riski evristikası, öz-özüne tutarlılıq ballarını ve kalibrovka vastalarını bere. *Yapa bilmey:* risk balı — evristika, doğrulıq tapqıçı degil.

## Test-time compute, sazlav, retrieval

### İzlev ve lookahead

`search` modülü. `corbul`’da: `search --method beam|best-of-n|vote` (`--width`, `--samples`, `--answer number|text`, `--length-penalty`, `--all`, `--explain`, `--json`) ve `generate`de `--lookahead` (`--ngram-min`, `--ngram-max`). Beam search, best-of-N, öz-özüne tutarlılıq ovozı, sohbet ağacı (kitaphane), prompt-lookup speculative decoding. *Yapa bilmey:* lookahead yalñız metin evelki metinni tekrarlağanda yardım ete; best-of-N yahşı bir baalayıcı kerek eter.

### Speculative decoding

`spec`, `selfspec` modülleri. `corbul`’da: `--draft MODEL`, `--lookahead`, `--self-spec`, `--skip-layers auto|LIST`, `--draft-len`. Aynı greedy cevap ve aynı sampling bölüştirüvi, daa az tam pass ile; çıqış soñunda körüne. Yalñız `--temperature`, `--top-k`, `--top-p`; yapılı çıqış, qabzlar, sessiyalar yaki mesh ile degil. *Yapa bilmey:* tezlenüv vaat etmek; öz-özüne speculation aylanıp keçecek sliding-window halqaları, sıqıştırılğan keşler ve yükü çıqarılğan qatlar içün adiy adımlarğa qayta.

### Avtomatik qarışıq kvantlaştırma ve kvantlaştırıcı

`autoquant`, `quantize` modülleri. `corbul`’da: `autoquant FOLDER --budget 4.5bpw|6g|Q4_K` (`--recipe`, `--report`, `--candidates`, `--base`, `--imatrix`, `--sample-rows`) ve `quantize IN OUT.gguf --type NAME | --recipe FILE`. Ağırlıq hatasını er formatta tensor grupları boyunça ölçey ve ölçü büdcesi içinde formatlarnı saylay (aniq knapsack yaki greedy). *Yapa bilmey:* cevap keyfiyetini degil, ağırlıq hatasını taxmin ete; zararlarnıñ qoşulğanını farz ete; i-quant’lar yoq.

### Steering vektorları ve logit lens

`steer` modülü. `corbul`’da: `steer train|apply|lens` (`--positive`, `--negative`, `--method mean-diff|pca`, `--out`, `--vector`, `--strength`, `--layers`, `--positions`, `--no-attention`). Eki prompt toplamından bir yönelişni ögrene ve ağırlıqlarnı deñiştirmeden onı residual stream’ge qoşa; lens er qat neni taxmin etkenini köstere. *Yapa bilmey:* state-space modeller, yapılı çıqış, speculation, qabzlar yaki sessiyalar ile çalışmaq; bir fine-tune’den alınğan vektor aynı şekilli diger birisi tarafından qabul etile.

### Yerli retrieval

`rag` modülü. `corbul`’da: `rag add|search|ask` (`--query`, `--question`, `--k`, `--chunk-chars`, `--overlap`, `--embed-model`). Romen tilini añlağan parçalav, adiy Rust’taki HNSW indeksi, diakritika esapqa almağan BM25, sıra birleştirüvi, alıntığa bekitilgen sitatalarnı besley turğan `[S1]…` nomerli parçalar, kontrol sumalı fayllar. *Yapa bilmey:* kendi ayarındaki embedder — hashing embedder (kelimeler ve kelime parçaları, mâna degil); `--embed-model` generativ modelniñ gizli vaziyetlerini qullana (zayıf); CLI er çağırıvda yañıdan indekslene ve adiy metin oquy, PDF yaki Office fayllarını degil (kitaphanede ingestion yardımcıları bar).

### Model birleştirüv

`merge` modülü. `corbul`’da: `merge CONFIG.json` (`--out`, `--model`, `--dry-run`, `--max-memory`, `--overwrite`, `--verbose`). Linear, SLERP, task arithmetic, TIES, DARE (tohumlı) ve qat dilimleri, bir vaqıtta bir tensor. Yazmazdan evel şekiller ve aralıqlar teşkerile; symlink’lerge ergeşilmey. *Yapa bilmey:* keyfiyetke kefil olmaq; yalñız safetensors ağırlıqlarını yaza, asla kvantlaşqanını, ve `config.json`ni ve tokenizer’ni özüñiz köçüresiñiz.

### Metin suv işareti

`watermark` modülü. `corbul`’da: `generate --watermark KEY` (`--wm-gamma`, `--wm-delta`, `--wm-context`) ve `watermark detect MODEL --key K --text T | --file F` (`--no-dedup`). Açarlı "yeşil liste" meyli ve z-score tapqıçı. *Yapa bilmey:* isbat bermek; qısqa metinler, kod ve sitatalar az sinyal taşıy; başqa sözlernen ifade etüv onı yoq ete; açarı olğan er kes onı sahte yapa bile; işaretniñ yoqluğı insan müellifligini isbatlamay.

## Multimodal (yalñız kitaphane)

### Körüv

`vision`, `imageio` modülleri. CLIP/SigLIP tarzı encoder, projector, tiling, ve embedding’lerni prompt’qa bermek içün `Model::forward_segments` qancası; PNG, JPEG (baseline ve progressive), BMP ve PNM çözgüçleri spesifikatsiyalardan yazılğan, ölçü sıñırları ile. *Yapa bilmey:* `corbul`’dan qullanılmaq (yalñız metin); hiç bir real checkpoint çalıştırılmadı.

### Ses

`audio` modülü. WAV oquv ve yazuv, resampling, FFT, log-mel özellikleri, ses faaliyeti tapuvı, Whisper şeklinde çalıştırıcı. *Yapa bilmey:* `corbul`’dan qullanılmaq; hiç bir real Whisper checkpoint’i çalıştırılmadı.

## State-space, hybrid ve GPU (ENGINE.md’ge baqıñız)

`ssm`, `hybrid`, `mla` modülleri ve `companion-engine-gpu` crate’i sıñırları ile birlikte ENGINE.md’de tarif etilgen.
