# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · [Türkçe](README.tr.md) · **Qırımtatarca** · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Web saytı: https://colibri-companion.chiuta.ro** — yüklep almaq, video dersler, yardım.

[colibri](https://github.com/JustVugg/colibri) içün qolay qullanılğan masa üstü ilovesi: kompyuteriñizge ey kelgen bir model sayñız, onı bir basuv ile yüklep alıñ, soñra sohbet etiñiz — model kompyuteriñizde işleye; hesap yoq, bulut hızmeti yoq.

## Çalıştırma

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Dört adım

(1) Python'nı ve colibri'ni tapa (colibri yoq olsa, onı yüklep almağa teklif ete), (2) model saylamağa imkân bere (RAM'ıñızğa sığmağanları gizlengen; tevsiye etilgeni belgilengen), (3) ilerleyiş, toqtatuv ve devam ettirüv ile yükley ve quraşdıra, (4) serverni başlata ve sohbetni aça.

Sohbet: aqım ile cevaplar, derhal Toqtat, Markdown, büktürilebilgen muhakeme, saqlanğan sohbetler, üslüp (Tam / Muvazeneli / Yaratıcı), köçirüv ve yañıdan peyda etüv; sohbetleriñizde qıdıruv (Ctrl/⌘+K), olarnı yañıdan adlandıruv (sağ basuv), soñki mektübiñizni tüzetüv, metin dosyalarını mektüpke sürüklep taşlav ve sohbetni .md dosyası olaraq saqlav. Temalar: açıq, qaranğı, yüksek zıtlıqlı.

**Vesikalar ve aletler:** dosyalar ekleñiz (**Daha fazla → Vesikalar**) ve olar aqqında suallar beriñiz: ilove olarnı kompyuteriñizde qıdıra (anahtar söz qıdıruvı, bulut yoq) ve er cevapnıñ altında qullanğan parçalarını köstere. **Daha fazla → MCP aletleri** özüñiz ekleğen ve başlatqan MCP serverlerini bağlay; model bir aletni qullanmağa rica ete bile ve er çağırışnı siz tasdıqlamalısıñız (erte vaziyetteki bir hususiyet, modelniñ biçimge riayet etüvine bağlı).

Modeller: kompyuterde bir qaç model saqlañız, olar arasında çevrilińiz yaki yañılarını bir pencereden (**Modeller**) ekleñiz; kompyuteriñiz çalıştıra bilgen en qabiliyetli model ilk teklif etile (az RAM'lı kompyuterler ekspertlerni SSD'den aqım ile yükley). Sür'at: NVIDIA içün CUDA, ögeki grafik çipleri içün Vulkan, aksı hâlde işlemci; ög-özünden saylana. **Resurslar** işlemci, hâfıza, video kartı ve disk qullanuvını canlı köstere, ayrıca hiç bir şeynen kompyuteriñizden çıqmağanınıñ isbatını da (ilovenıñ ve motornıñ er açıq bağlantısı, onı özüñiz tekşermek içün komanda ile). colibri yoq olsa, siz içün yüklenip alına (git kerek degil), ve künde bir kere yapılğan tekşerüv (ağılaştırıla bile) colibri'niñ yaki bu ilovenıñ yañı versiyası çıqqanda sizge haber bere.

**Kompyuteriñiz, tahlil etilgen:** **Resurslar** içinde ilove video kartlarıñızını ög-özünden tapa ve modelniñ hâfızağa sığıp-sığmağanını ve nişin yavaş ola bilgenini (swap, ögeki programlar, qullanılmağan kart) añlaşılğan sözlerinen ayta. Tek maslahat bere; hiç bir ayarnı kendi başına deñiştirmey.

**Daha yañı aletler (episi aqiqiy model olmadan sınaldı; nelerniñ tasdıqlanğanını ve nelerniñ tasdıqlanmağanını web saytında körüñiz):** yüklep almazdan evel er modelniñ altında sür'at aralığı (hâfızañızdan, diskiñizden ve katalogdan; asla ölçüv degil) ve diskten oqumalarnıñ neni tasarruf ettirecegini tahlil eten ROUTE_TRACE yazuvı; sabitlengen hâfıza ve ipliklerniñ ög-özünden sazlanuvı (**Resurslar**); Modeller penceresinde **Hâfızañız içün yenil modeller** (11 kiçik model, vesiqalanğan alet çağırışı içün süzgüç, `ollama run` komandasını köçirüv); Vesikalar penceresinde **Alıntılarnı tekşer** ve **Taralğan dosyalar (LegatorOCR)** (ekinçisi ayrı LegatorOCR programmasını talap ete, MIT ruhsatı; OCR metni tasdıqlanğan bir transkripsiya degil); ve er cevapnıñ yanında **Qullanuv** paneli (vaqıt, ilk token, kirgen ve çıqqan tokenler, şimdiki, ortaça ve eñ yüksek sür'at, qullanılğan mezmun, bu kompyuterniñ işlemcisi, hâfızası, swap'ı ve video kartı; ≈ olğan qıymetler tahminlerdir). Vesikalar penceresiniñ **Bibliografiya** bölümi BibTeX, RIS ve CSL JSON'nı çevire ve bir qaynaqlar tizimini köçire (APA, Harvard, IEEE); sadece peyda etilgen kirişlerde sınaldı. Şu pencerede endi **Tedqiqat aletleri** bar: saife numaraları ile qıdıruv, aqiqiy saifelerinen alıntı tekşerüvi, menşe makbuzları ve olarnıñ tekşerüvi, 8 tilde yapay zekâ qullanuv beyanatı ve qıdıruvnıñ ölçüvi; Bibliografiya ayrıca dosyalarnı saqlay, ekilengenlerni birleştire, DOI/ISBN/ISSN/ORCID'ni tekşere ve metin içindeki alıntılarnı yaza. Mana boyunca qıdıruv da, özüñiz bir embeddings serveri başlatsañız (meselâ `corbul serve --encoder`), pencerede işley; sadece bir deñiştirme server ile sınaldı, ve alıntı üslüpleri endi Chicago ve Vancouver'ni da öz içine ala. Episi kiçik peyda etilgen dosyalarda sınaldı, aqiqiy tezlerde degil. Daha fazlası `docs/` içinde, er dosya sekiz tilniñ episinde (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). alpha.7'de yañılıq: Vesikalar penceresindeki **Alıntılar** bölümi er vesikağa Alıntılarnı tekşer tanığan bir alıntı (`[@name]`) bere ve bütün tizimni BibTeX, RIS, CSL JSON, APA, Harvard yaki IEEE olaraq köçire; pencereler asla ekrannıñ haricine çıqmay (mezmun kaydırıla, ve yapuv töğmesi ile başlıq çubuğı irişilir qala) ve Esc açıq pencereni metin qutusından bile yapa.

**Diskiñizdeki er model ve tarihıñız:** **Modeller** colibri yüklemegen modellerni de tizip köstere (`config.json` ve ağırlıqları olğan bir papka, meselâ Gemma, “Mahalliy nusha” olaraq körüne; ilove olarnı asla silmey). **Modellerni papkadan yükle** ekleğen papkalarıñıznı (yol ile yaki sürüklep) hatırlay, olardaki .gguf dosyalarını tize ve **Çevir ve qullan** birini çevirip başlata. Yan çubuqta **Tarih: ihraç / ithal** bütün sohbetlerni açıq biçimde bir JSON dosyası olaraq ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), CartaColibri de oquy) yaki er sohbet içün bir Markdown dosyası olaraq saqlay ve olarnı keri ithal ete (daha yañı nusha eskisiniñ yerine keçe, asla aksi degil). Sadece taqlid etilgen dosyalarnen sınaldı, aqiqiy model ile degil.

**İlovede corbul (alpha.20):** **Modeller** içinde “corbul motorı içün tevsiye etilgenler” bölümindeki er kirişniñ bir yüklep almaq töğmesi bar (Python 3.10 yaki daha yañısı kerek): modelniñ tizilgen dosyalarını onıñ Hugging Face deposından Ayarlarda berilgen modeller papkasına (`<models folder>/<owner>__<name>`) ketire, boş yerni tekşere, ilerleyişni köstere, ilğa etilip ola, yarım yazılğan dosyanı devam ettire ve ölçülerni deponıñ tizimi ile tekşere. Bir **motor deñiştirgiçi** (Modeller ve Ayarlar) `.gguf` dosyasınıñ corbul'da (quraşdırılğan olsa, kelişik) yoqsa colibri'de (evel çevire) işlegenini saylay. **Papka sayla…** sistemanıñ öz papka diyaloğını aça, ve **Modellerni papkadan yükle** arhiv papkasını (ve onıñ altındaki papkalarnı) tara ve içindeki modellerni tize. corbul endi Ayarlardaki adreste (`server_url`, kelişik `http://127.0.0.1:8000`) cevap bere, şöyleki CartaColibri ve ögeki programlar onı kören ola; eger bu port meşğul olsa, corbul başqasını qullana ve ilove bunı ayta. HQQ `view_as_float` dosyaları endi açıla. Taki tasdıqlanmadı: aqiqiy masa üstü (papka diyaloğı), Hugging Face'niñ özünden yüklep almaq ve video kartında sür'at.

## Nasıl işley

İlove colibri'ni öz içine almay. colibri'niñ JSON komandalarını (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) çalıştıra ve `127.0.0.1` adresindeki OpenAI ile uyumlu şlüzi ile söyleşe. Asla sistema paketlerini quraşdırmay: bir şey yetişmese, sizge köçirmek içün komandanı köstere. Malümatıñız (ayarlar, sohbetler) qullanıcı malümat papkasında mahalliy qala; `COLIBRI_COMPANION_HOME` onı deñiştire bile.

## corbul: clean-room motor (alfa)

Masa üstü ilovesinden ğayrı, depo Rust'ta sıfırdan yazılğan bir çıqarım motorını ve `corbul`'nı, onıñ komanda satırını ve mahalliy serverini (OpenAI, Ollama ve Anthropic üslüplerinde, `/` adresinde bir web arayüzü ile) öz içine ala. İlovede colibri'niñ yerine keçmey.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Samimiy vaziyet:** sadece ufaq sintetik modellerde ve tokenizer referans dosyalarında sınaldı (12 model ailesi, 46 vaqianıñ 46'sı llama.cpp'niñ referans malümatına teñ). Hiç bir aqiqiy yüklengen model, hiç bir GPU ve hiç bir Windows, macOS yaki ARM maşinası onı taki çalıştırmadı; sür'atler tahminlerdir. Yoğun ve ekspertler qarışımı modeller yüklene; Mamba, RWKV ve Jamba/Bamba oddiy devam olaraq işley; DeepSeek üslübindeki diqqat, resimler, ses ve GPU `corbul` içinde yoq; embeddings işley, ve yañıdan sıralav `--encoder` ile BERT cross-encoder ile işley. IQ4_NL ve IQ4_XS'dan ğayrı i-kvantlamalar ve RoBERTa üslübindeki kodlayıcılar desteklenmey.

Vesiqalar (şimdilik inglizce, tercimeler hazırlanıla): [bu ne ve ne yapmay](docs/engine/ENGINE.md) · [tez başlav ve er bayraq](docs/engine/QUICKSTART.md) · [farqlı hususiyetler](docs/engine/INNOVATIONS.md) · [clean-room cereyanı](docs/engine/CLEANROOM.md) · [emniyet deñişiklikleri](docs/engine/CHANGES-SECURITY.md).

## Ruhsatlar

- Bu proyekt: Apache-2.0 (`LICENSE`, `NOTICE`), colibri kibi.
- Bağlılıqlar: sadece izin bergen ruhsatlar, `cargo deny check licenses` (`deny.toml`) ile tekşerildi; tam tizim `THIRD_PARTY_LICENSES.md` içinde. Yazı şriftleri: Inter, JetBrains Mono ve Atkinson Hyperlegible (SIL OFL 1.1, `licenses/` içinde).
- Modellerniñ öz ruhsatları bar; ilove olarnı köstere ve yüklep almazdan evel tasdıq ister.

## Platformalar

Linux (x86-64, ARM64; Wayland ve X11), Windows 10/11 ve macOS (Intel ve Apple Silicon) — bir kod bazası, OpenGL ile çizim (eski video kartlarında ve virtual maşinalarda işley). `.github/workflows/build.yml` er variantnı yığa ve sına ve tarqatuvğa azır arhivler peyda ete. Linux'ta `packaging/linux/install.sh` ilovesini menüge ekley. HiDPI ölçeklev, Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, ve Esc qısqa yolları ve ekran oquyıcı desteği (AccessKit). Avtomatik yığuvlar ve sınavlar üç sistemanıñ episini qaplay; aqiqiy Windows ve macOS kompyuterlerinde qol ile sınav taki sınırlı, ve ekran oquyıcı etiketleri (AccessKit) aqiqiy ekran oquyıcılarnen denenmedi.

Daha eski Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): `linux-x86_64-glibc2.17` ve `linux-aarch64-glibc2.17` ek yığuvları glibc 2.17'ge bağlanğan; CI sembol esas çizgisini tekşere ve programmanı Ubuntu 16.04'te yükley. Pencere ve grafik kütüphaneleri taki sistemañızdan kele.

## Tiller

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — Ayarlarda, `--lang en|ro|fr|it|es|pt|de|hu` ile yaki birinci açılışta sistema tili boyunca saylana. Tercimeler `crates/app/src/i18n.rs` içinde yaşay (anahtar inglizce metin); bir sınav er arayüz metniniñ bütün tercimelerge malik olğanını tekşere. Olar yapay zekâ yardımı ile yapıldı ve ana tilini bilgenler tarafından közden keçirilmedi.

## İnkişaf

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
