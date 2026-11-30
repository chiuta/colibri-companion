# Emniyet ve sağlamlıq deñişiklikleri

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · **Qırımtatarca** · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Diger hüjjetler: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Bu saife motorıñ ve `corbul`'nıñ düşmancıl tekşerüvinde neniñ tapılğanını ve bu aqqında neniñ yapılğanını sanalay, şuña köre bir imkânğa qaçı ışanmaq kerek ekenini añlap bilesiñiz. Bu tüzetmeler ve çeklemeler cedvelidir, emniyet şahadetnamesi degil: bu yerdeki eç bir şey üçünci taraf tarafından denetlenmegen.

## Server

- **Saifeler arası talaplar.** Vaziyetni deñiştirgen çağırışlar `Origin`'ni tekşere ve JSON `Content-Type` talap ete, şuña köre ziyaret etken veb saife brauzeriñizni yerli `corbul serve`'ge post etmege mecbur ete almay. Brauzerlerge yalıñız `--cors` ile sanalağan menşelerden izin berile.
- **İdare yolları.** `/api/create`, `/api/delete`, `/models/load` ve `/models/unload` baş token'ğa muhtac. API-açar saipleri olarnı yalıñız serverni `--allow-admin` ile başlatqanıñızda qullana bile.
- **Sırlar komanda satırından tışarıda.** `--token-file`, `--key-file`, `--receipt-key-file` ve `CORBUL_TOKEN` ile `CORBUL_MESH_KEY` deñişkenleri sırlarnı işlem cedvelinden tışarıda tuta. Adiy `--token`, `--key` ve `--receipt-key` yine çalışa ve maşinanıñ diger qullanıcılarına körüne.
- **Resurs çeklemeleri.** `--max-kv` KV cache'i pek büyük olacaq talaplarnı reddete (kelişken 8g); `--max-heavy` bir vaqıttaki tokenize, şablon ve verify talaplarını çekley (kelişken 4); `--keys-file`'dan sıklıq çeklemeleri esaplav talap etken er yolnı qapsay; parça-parça beden dekoderi lineyniy; `POST /v1/quotes/verify` metin ve çeşme büyüklikleri içün tavanlarğa sahip.
- **Jurnallar.** Prompt metni `--log-prompts` berilmegence jurnallanmay; `--no-log` jurnalnı ketkaza.
- **Veb interfeys.** Saifeniñ özü açıq (sır tutmay); onıñ yapqan er çağırışı token'ğa muhtac.
- **Qalğan çeklem:** server adiy HTTP ile soyleşe. Onı `127.0.0.1`'ge (kelişken) bağla yaki ögüne TLS qoy.

## Mesh

- En az 8 işaretli ortaq açar ile qarşılıqlı HMAC-SHA256 el sıqışuv, er freymde MAC, el sıqışuv ve freym büyüklikleri içün tavanlar.
- UDP keşfi açıq razılıqnen (`--discovery`, `--discovery-port`) ve cevaplar sorğudan büyük degil, şuña köre işçi büyütkeç olaraq qullanıla bilmey.
- **Qalğan çeklem:** trafik tasdıqlana, lâkin şifrelenmey; açar mesh'taki er kes tarafından ortaq qullanıla; yalıñız loopback'te sınalğan.

## Dosyeler, yüklemeler ve birleştirmeler

- GGUF ayrıştırıvı aqiqiy dosye uzunlığını ala (`parse_with_len`); tokenizer qurulışı parça büyüklik tavanlı trie qullana; kesilgen ve bozuq dosyeler düşmancıl sınavlarda hata qaytara.
- Yüklemeler: commit-SHA sabitleme, büyüklik tavanları, adiy http'ge yönlendirmelerni reddetüv, anonim `wget` yedegi (token oña aslâ berilmey), SHA-256 tekşerüvleri.
- Birleştirmeler simvolik bağlantılarğa uymay ve `--overwrite` berilmegence çıqtını üstüne yazmaqnı reddete; şekiller ve aralıqlar yazılmazdan evel tekşerile.
- Resim dekoderleri ayırmazdan evel `Limits`'ni zorlay ve deflate büyümesini çekley; WAV oquvcısında düşmancıl dosye çeklemeleri bar.

## Deşifrleme ve tekşerüv

- Grammatika, muntazam ifade ve JSON-şema deşifrlemesiniñ iş büdcelari bar; quote lock lineyniy ve tavanlı ve tavan onı toqtatqanda `limit_hit` bildire.
- Makbuzlarnıñ büyüklik tavanları bar; anlıq depolar açarlı HMAC ile mühürlene bile; makbuzlar ve anlıq depolar SHA-256 zincirlerini qullana.
- Tekşerüvde tapılğan doğrulıq tüzetmeleri: top-k/top-p'ten soñ eskirgen ihtimallar (endi tekrar normalizatsiya etile), `typ_p` lâqabı, san işlevinde ondalıq vergüller, context aşqan lookahead çeklemeleri, DeepSeek-V2 grup skoru, quantizatsiyalanğan toplu doğrulıq (`exact_batch`).

## Yapılmağan yaki tekşerilmegen

- Üçünci taraf denetlevi yoq, depositoriyniñ düşmancıl sınavlarından başqa fuzz kampaniyası yoq, `corbul serve` içün sızuv sınavı yoq.
- `ToolStream::push` öz buferini tekrar-tekrar tekrar taray bile (`--max-tokens`'qa qadar çıqtı uzunlığına nisbeten kvadratik).
- `GrammarCache` bar, amma CLI tarafından daa qullanılmay.
- Bağlılıq lisenziyaları soñki kere b496ba5 commit'inde `cargo-deny` ile tekşerilgen.
- CI workflow'ları aslâ çalışmağan; ARM, macOS ve Windows kod yolları bu yerde icra etilmegen.
