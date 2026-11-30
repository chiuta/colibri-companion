# Emniyet ve sağlamlıq deñişiklikleri

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Qırımtatarca**

Diger hüjjetler: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Bu sahife motorğa ve `corbul`ğa qarşı yapılğan tenqidiy teşkerüvde nelerniñ tapılğanını ve olar ile ne yapılğanını sayıp çıqa; beraberce bir imkânğa ne qadar ışanmaq kerekligini baalamağa yardım eter. Bu — tüzetmeler ve sıñırlar listesi, emniyet şahadetnamesi degil: bunda yazılğan hiç bir şey üçünci taraf tarafından teşkerilmedi.

## Server

- **Saytlar arası talaplar.** Vaziyetni deñiştirgen çağırıvlar `Origin`ni teşkere ve JSON `Content-Type` talap ete; şuña körä ziyaret etken bir veb sahife brauzeriñizni yerli `corbul serve`ge post yapmağa mecbur ete bilmey. Brauzerler yalñız `--cors` ile sayğan menşelerden izinli.
- **İdare yolları.** `/api/create`, `/api/delete`, `/models/load` ve `/models/unload` baş token talap eter. API açarı saibleri olarnı yalñız serverni `--allow-admin` ile başlatqanıñızda qullana bile.
- **Sırlar komanda satırından tışarıda.** `--token-file`, `--key-file`, `--receipt-key-file` ve `CORBUL_TOKEN` ile `CORBUL_MESH_KEY` deñişkenleri sırlarnı proses listesinden uzaq tuta. Adiy `--token`, `--key` ve `--receipt-key` yine de çalışa ve maşinanıñ diger qullanıcılarına körüne.
- **Resurs sıñırları.** `--max-kv` KV keşi pek büyük olacaq talaplarnı red eter (kendi ayarı 8g); `--max-heavy` bir vaqıtta çalışqan tokenize, template ve verify talaplarını sıñırlay (kendi ayarı 4); `--keys-file`dan kelgen talap sıñırları esaplav talap etken er yolnı qaplay; bölekli (chunked) beden çözgüçi çızıqlıdır; `POST /v1/quotes/verify`niñ metin ve menba ölçülerine sıñırları bar.
- **Loglar.** `--log-prompts` berilmegence prompt metini logğa yazılmay; `--no-log` logu qapata.
- **Veb arayüz.** Sahifeniñ özü açıqtır (içinde sır yoq); onıñ yapqan er çağırıvı token talap eter.
- **Qalğan sıñır:** server adiy HTTP ile ayta. Onı `127.0.0.1`ge bağlañız (kendi ayarı) yaki aldına TLS qoyuñız.

## Mesh

- Ortaq açarnen (eñ az 8 işaret) ekitaraflı HMAC-SHA256 qol sıqışuv, er freymde MAC, qol sıqışuv ve freym ölçülerine sıñırlar.
- UDP tapuv — yalñız razılıqnen (`--discovery`, `--discovery-port`); cevaplar sınaq paketinden büyük degil, şuña körä worker kücleyici olaraq qullanılamaz.
- **Qalğan sıñır:** trafik tasdıqlanğan, amma şifrelenmegen; açar mesh’teki er kes tarafından ortaq qullanıla; yalñız loopback’te sınaldı.

## Fayllar, endirmeler ve birleştirmeler

- GGUF çözüv faylnıñ real uzunlığını ala (`parse_with_len`); tokenizer qurulışı parça ölçüsüne sıñırı olğan trie qullana; kesilgen ve bozuq fayllar adversarial sınaqlarda hata qaytara.
- Endirmeler: commit-SHA bekitüv, ölçü tavanları, adiy http’ke yönelticiniñ red etilüvi, anonim `wget` yedegi (token oña asla berilmey), SHA-256 teşkerüvleri.
- Birleştirmeler symlink’lerni taqip etmey ve `--overwrite` berilmegence çıqış faylnıñ üstüne yazmaqtan red eter; yazmazdan evel şekiller ve aralıqlar teşkerile.
- Resim çözgüçleri yer ayırmazdan evel `Limits`ni tatbiq eter ve deflate büyümesini sıñırlay; WAV oquvçısınıñ yaramaz fayllarğa qarşı sıñırları bar.

## Çözüv ve teşkerüv

- Grammar, regular-expression ve JSON-schema çözüvine iş büdceleri bar; quote lock çızıqlıdır, sıñırlarlı, ve sıñır onı toqtatqanda `limit_hit` bildire.
- Qabzlarnıñ (receipt) ölçü sıñırları bar; snapshot’lar açarlı HMAC ile mühürlenip bile; qabzlar ve snapshot’lar SHA-256 zincirlerini qullana.
- Teşkerüvde tapılğan doğrulıq tüzetmeleri: top-k/top-p’den soñ eskirgen ihtimallar (endi yañıdan normallaştırıla), `typ_p` lağabı, sanlarnı işlegende ondalıq vergüller, kontekstten tışarı lookahead sıñırları, DeepSeek-V2 grup ballı, kvantlaştırılğan batch aniqlığı (`exact_batch`).

## Yapılmağan yaki teşkerilmegen

- Üçünci taraf auditi yoq, deposınıñ adversarial sınaqlarından tışarı fuzzing kampaniyası yoq, `corbul serve` üzerinde penetration test yoq.
- `ToolStream::push` buferini tekrar-tekrar qayta taray bile (`--max-tokens`ğa qadar çıqış uzunlığında kvadratik).
- `GrammarCache` bar, amma CLI onı daa qullanmay.
- Bağımlılıq lisenziyaları soñki kere commit b496ba5’te `cargo-deny` ile teşkerildi.
- CI iş akışları asla çalışmadı; ARM, macOS ve Windows kod yolları bu yerde çalıştırılmadı.
