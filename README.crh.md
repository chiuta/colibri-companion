# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Qırımtatarca**

**Veb saytı: https://colibri-companion.chiuta.ro** — endirmek, video ögretmeler, yardım. Ayrıca: ögbirikli yapay zeka ilâvelerinen taqayese ve slayd rejimi (**Slaydlar** düymesi).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

[colibri](https://github.com/JustVugg/colibri) içün dostane masaüstü programma: kompüteriñizge yarağan modelni saylañız, bir basuv ile endiriñiz, soñra sohbet etiñiz — model kompüteriñizde çalışa; hesap yoq, bulut hızmeti yoq.

## Çalıştırmaq

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Dört adım

(1) Python’nı ve colibri’ni tapa (colibri yoq olsa, endirmekni teklif eter), (2) model saylamağa imkân bere (RAM’ıñızğa sığmağanları gizlene; tevsiye etilgeni işaretlene), (3) cereyan, toqtatuv ve devam etüv ile endire ve qura, (4) serverni başlata ve sohbetni aça.

Sohbet: aqıp kelgen cevaplar, derhal Stop, Markdown, açılıp-qapanğan fikirleme, saqlanğan sohbetler, üslüp (Aniq / Muvazeneli / Yaratıcı), köçürme ve yañıdan yaratma; sohbetlerde izlev (Ctrl/⌘+K), olarnıñ atını deñiştirmek (sağ tuş), soñki mektubnı tüzetmek, mektubğa metin fayllarnı sürükleñiz ve sohbetni .md faylı olaraq saqlamaq. Temalar: açıq, qaranğı, yüksek kontrast.

**Hüjjetler ve vastalar:** fayllarnı qoşuñız (**More → Documents**) ve olar aqqında sualler beriñiz: programma olarnı kompüteriñizde izley (açar söz izlevi, bulutsız) ve er cevapnıñ altında qullanğan yerlerni köstere. **More → MCP tools** özüñiz qoşqan ve başlatqan MCP serverlerini bağlay; model bir vastanı qullanmağa soray bile ve er çağırıv sizniñ onayıñıznı talap eter (erte imkân, modelniñ formatqa uyğanından asılı).

Modeller: bir qaç modelni kompüterde saqlañız, olar arasında deñiştiriñiz yaki bir pencereden (**Models**) yañılarnı qoşuñız; kompüteriñiz çalıştıra bilgen eñ qudretli model evel teklif etile (az RAM’lı kompüterler uzmanlarnı SSD’den aqıta). Tezlik: NVIDIA içün CUDA, ğayrı grafik çiplerı içün Vulkan, yoq olsa işlemci — avtomatik saylana. **Resources** işlemci, bellek, grafik kartası ve disk qullanuvını canlı köstere, ayrıca hiç bir şeyniñ kompüteriñizden çıqmağanınıñ isbatını (programmanıñ ve motornıñ er açıq bağlantısı, ve onı özüñiz teşkermek içün komanda). colibri yoq olsa, o siziñ içün endirile (git kerek degil). colibri yaki bu programmanıñ yañı versiyaları yalñız Eyarlarda «Yañı versiyanı qıdır» tüymesini basqanıñızda qıdırıla (api.github.com ile bağlanıladı, o siziñ IP adresiñizni köre); künde bir kere teşkerüvni orada açmaq mümkün, o kendiliginden qapalı.

**Kompüteriñiz, tahlil etilgen:** **Resources** içinde programma grafik kartalarıñıznı özü tapa ve adiy sözler ile modelniñ belleğe sığğanını ve nege yavaş olabilgenini (swap, başqa programmalar, qullanılmağan karta) ayta. Yalñız tevsiye bere; öz-özüne hiç bir sazlamanı deñiştirmey.

**Yañı vastalar (er biri real modelsiz sınaldı; nelerniñ teşkerilgeni ve teşkerilmegeni içün veb saytqa baqıñız):** er modelniñ altında endirmezden evel tezlik aralığı (bellegiñizden, diskiñizden ve katalogtan; asla ölçüv degil) ve ROUTE_TRACE yazuvı ile disk oquvlarını neler azaltırını tahlil; sabit bellekniñ ve threadlerniñ avto-sazlaması (**Resources**); Models penceresinde **Light models for your memory** (11 kiçik model, hüjjetlengen vasta çağırıvı içün süzgüç, `ollama run` komandasını köçürmek); Documents penceresinde **Check citations** ve **Scanned files (LegatorOCR)** (ekincisi ayrı LegatorOCR programmasını talap eter, Apache-2.0 lisenziyası; OCR metini teşkerilgen transkripsiya degil); ve er cevapnıñ yanında **Usage** paneli (vaqıt, ilk token, kirgen ve çıqqan tokenler, şimdiki tezlik, ortacha ve eñ yüksek, qullanılğan kontekst, bu kompüterniñ işlemcisi, bellegi, swapı ve grafik kartası; ≈ ile rakamlar taxmin). Documents penceresiniñ **Bibliography** bölümi BibTeX, RIS ve CSL JSON’nı çevire ve ariza listesini (APA, Harvard, IEEE) köçüre; yalñız yaratılğan yazılarda sınaldı. Aynı pencerede endi **Research tools** bar: sahife nomerli izlev, real sahifeli atıf teşkerüvi, menşe qabzları ve olarnıñ teşkerüvi, 8 tilde yapay zekâ qullanuvı beyanatı ve izlevniñ ölçüvi; Bibliography ayrıca fayllarnı saqlay, tekrar yazılarnı birleştire, DOI/ISBN/ISSN/ORCID’ni teşkere ve metin içi atıflarnı yaza. Özüñiz başlatqan embeddings serveri ile (mesele `corbul serve --encoder`) mânâğa köre izlev de pencerede çalışa; yalñız yalan server ile sınaldı, ve atıf üslüplerine endi Chicago ve Vancouver de kirdi. Bunıñ er şeyi kiçik yaratılğan fayllarda sınaldı, real tezislerde degil. Daa fazlası `docs/` içinde, er fayl sekiz tilde (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). alpha.7’de yañı: Documents penceresinde **Citations** bölümi er hüjjetke Check citations tanığan atıf (`[@name]`) bere ve bütün listeni BibTeX, RIS, CSL JSON, APA, Harvard yaki IEEE olaraq köçüre; pencereler asla ekrandan büyümey (mazmun sürüşe ve qapatma düymeli başlıq satırı erişilebilir qala) ve Esc açıq pencereni metin kutusından da qapata.

**Diskiñizdeki er model, ve tarihıñız:** **Models** colibri endirmegen modellerni de listeley (`config.json` ve ağırlıqlı papka, mesele Gemma, “Local copy” olaraq körüne; programma olarnı asla silmey). **Load models from a folder** qoşqan papkalarıñıznı (yol ile yaki sürüklep) esinde tuta, içindeki .gguf fayllarnı listeley ve **Convert and use** birini çevire ve başlata. Yan panelde **History: export / import** bütün sohbetlerni açıq formatta bir JSON faylı olaraq ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), CartaColibri de oquy) yaki er sohbet içün bir Markdown faylı olaraq saqlay ve olarnı qayta ithal ete (yañı köçürme eskisini deñiştire, asla tersini degil). Yalñız simulyasiya faylları ile sınaldı, real model ile degil.

**Programmada corbul (alpha.20):** **Models** içinde “Recommended for the corbul engine” er yazuvınıñ endirüv düymesi bar (Python 3.10 yaki yañısı kerek): modelniñ Hugging Face repozitoriyasında listelengen fayllarnı Settings’te sazlanğan models papkasına (`<models folder>/<owner>__<name>`) ala, boş yerni teşkere, cereyannı köstere, bekitilebile, yarım yazılğan faylğa devam ete ve ölçülerni repozitoriyanıñ listesine köre teşkere. **Engine switch** (Models ve Settings) `.gguf`’nıñ corbul’da (qurulğanda kendi ayarı) yaki colibri’de (evel çevire) çalışacağını saylay. **Choose folder…** sistemanıñ öz papka penceresini aça, ve **Load models from a folder** arhiv papkasını (ve onıñ altındaki papkalarnı) tara ve içindeki modellerni listeley. corbul endi Settings’teki adreste (`server_url`, kendi ayarı `http://127.0.0.1:8000`) cevap bere, şuña CartaColibri ve başqa programmalar onı kören; o port meşğul olsa, corbul başqasını qullana ve programma bunı ayta. HQQ `view_as_float` fayllar endi açıla. Alâ teşkerilmedi: real masaüstü (papka penceresi), Hugging Face’niñ özünden endirüv ve grafik kartasında tezlik.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Nasıl işley

Programma colibri’ni içine almay. colibri’niñ JSON komandalarını (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) çalıştıra ve `127.0.0.1` üzerindeki OpenAI-uyumlı gateway ile söyleşe. Sistema paketlerini asla qurmay: bir şey yoq olsa, köçürmek içün komandanı köstere. Malümatıñız (sazlamalar, sohbetler) malümat papkasında yerli qala; `COLIBRI_COMPANION_HOME` onı deñiştire bile.

**alpha.28-de yañı:** Üçlük ağırlıqlar (TQ2_0) — [docs/TERNARY.crh.md](docs/TERNARY.crh.md)

**alpha.27-da yañı:** Gemma 4 endi suálıñıznı bir token yerine 256 tokenge qadar parçalar ile oquy ve uzun metinniñ alını diskte saqlay, onıñ aqqında soñraki suál onı tekrar oqumasın dep. `corbul bench` kompyuteriñizde oqumaq ve yazmaq sür'atini ölçe. Şimdige qadar yalıñız kiçik kompyuterniñ bir matritsasında ölçülgen, hakiki modelde degil. alpha.27'de yañılıq: uzun sualde ilova ilk parçalarda video kartasını da, protsessorını da sınap, tezini saqlay ve kartanıñ cevabı protsessornikinden ayrılsa kartanı ögüşley; `CORBUL_PREFILL_DEVICE=gpu` yaki `=cpu` bir tarafnı mejbur ete. Bunıñ cerçek kompyuterde ne qadar tez olğanı daa ölçülmedi.

![corbul bench](assets/bench.svg)

*Ölçülgen, tahmin etilmegen: `corbul bench` dört cerçek modelde, 2 yadrolı kiçik kompyuterde video kartasız (alpha.27). Model başına bir çalıştırma; başqa programlarnen qarşılaştırma degil. Tafsilât: docs/BENCHMARKS.md.*

## corbul: temiz-oda motor (alpha)

Masaüstü programmadan ğayrı, repozitoriyada Rust’ta sıfırdan yazılğan inference motorı bar, ve `corbul` — onıñ komanda satırı ve yerli serveri (OpenAI, Ollama ve Anthropic üslüplerinde, `/` adresinde veb interfeys ile). Programmada colibri’niñ yerine keçmey.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Dürüst vaziyet:** yalñız kiçik sintetik modellerde ve tokenizer qaynaq fayllarında sınaldı (12 model ailesi, llama.cpp qaynaq malümatına 46 alınışnıñ 46’sı eş). Real modeller şimdiye qadar yalñız bir sınayıcınıñ Windows kompyuterinde çalıştı (GGUF fayllarından Gemma 4, qısmen videokartada), yavaş ve alâ izlegen toqtalmalar ile; macOS yaki ARM maşinası onı çalıştırmadı; tezlikler taxmin. Sıqlı ve uzman qarışıqlı modeller yüklene; Mamba, RWKV ve Jamba/Bamba adiy devam olaraq çalışa; DeepSeek tarzı diqqat, bütün i-quant’lar (IQ1–IQ4) ve RoBERTa/XLM-R encoderleri tatbiq etilgen, `corbul serve` resimlerni (`--mmproj`) qabul ete ve WAV sesni (`--whisper`) yazıya çevire, amma bunlardan hiç biri tamam bir fayl üzerinde çalışmadı; GPU `corbul`’da peki qısmen bar. Embeddings çalışa, ve reranking `--encoder` ile BERT yaki RoBERTa cross-encoder ile çalışa.

Hüjjetler (alâ İngilizce, tercimeler azırlana): [ne olğanı ve ne yapmağanı](docs/engine/ENGINE.md) · [tez başlanğıç ve er bayraq](docs/engine/QUICKSTART.md) · [farqlı imkânlar](docs/engine/INNOVATIONS.md) · [temiz-oda cereyanı](docs/engine/CLEANROOM.md) · [qorçalav deñişiklikleri](docs/engine/CHANGES-SECURITY.md).

## Lisenziyalar

- Bu proyekt: Apache-2.0 (`LICENSE`, `NOTICE`), colibri kibi.
- Bağlılıqlar: yalñız serbest lisenziyalar, `cargo deny check licenses` ile teşkerildi (`deny.toml`); tam liste `THIRD_PARTY_LICENSES.md` içinde. Şriftler: Inter, JetBrains Mono ve Atkinson Hyperlegible (SIL OFL 1.1, `licenses/` içinde).
- Modellerniñ öz lisenziyaları bar; programma olarnı köstere ve endirmezden evel tasdıq soray.

## Platformalar

Linux (x86-64, ARM64; Wayland ve X11), Windows 10/11 ve macOS (Intel ve Apple Silicon) — bir kod bazası, OpenGL render (eski grafik kartalarında ve virtual maşinalarda çalışa). `.github/workflows/build.yml` er variantnı yığa ve sına ve azır arhivler yapa. Linux’ta `packaging/linux/install.sh` programmanı menyuğa qoşa. HiDPI ölçekleme, Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, ve Esc qısqa yolları, ve ekran oqucı desteği (AccessKit). Avtomatik yığuv ve sınaqlar üç sistemanı da qapsay; real Windows ve macOS kompüterlerinde elle sınaq alâ sıñırlı, ve ekran oqucı etiketleri (AccessKit) real ekran oqucıları ile sınalmadı.

Eski Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): `linux-x86_64-glibc2.17` ve `linux-aarch64-glibc2.17` ek yığuvları glibc 2.17’ge bağlanğan; CI sembol baza çizgisini teşkere ve programmanı Ubuntu 16.04’te yükley. Pencere ve grafik kitaplıqları yine de sistemañızdan kele.

## Tiller

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — Settings’te, `--lang en|ro|fr|it|es|pt|de|hu` ile, yaki ilk başlağanda sistema tili ile saylana. Tercimeler `crates/app/src/i18n.rs` içinde (açar — İngilizce metin); bir sınaq er interfeys metniniñ bütün tercimelerinin barlığını teşkere. Olar yapay zekâ yardımı ile yapıldı ve ana tilde söyleşkenler tarafından teşkerilmedi.

## İnkişaf

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

<!-- fff:quality:start -->
## Keyfiyet ve emniyet

- **Zaifliklerni bildirüv:** `SECURITY.md` faylına baqıñız.
- **Bağlılıq yañıruvları:** Dependabot qoşulğan (`.github/dependabot.yml`).

Soñki tekşerüvlerniñ teferruatı (formatlav, linting, testler, bağlılıq auditi) baş README’de bardır.
<!-- fff:quality:end -->
