# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · [Українська](README.uk.md) · [Romani čhib](README.rmy.md) · **Türkçe** · [Qırımtatarca](README.crh.md) · [Русский](README.ru.md) · [Српски](README.sr.md) · [Slovenčina](README.sk.md) · [Български](README.bg.md) · [Hrvatski](README.hr.md) · [Ελληνικά](README.el.md) · [ייִדיש](README.yi.md) · [Čeština](README.cs.md) · [Polski](README.pl.md) · [Հայերեն](README.hy.md) · [Русиньскый язык](README.rue.md) · [Shqip](README.sq.md) · [Македонски](README.mk.md) · [Esperanto](README.eo.md) · [Latina](README.la.md)

**Web sitesi: https://colibri-companion.chiuta.ro** — indirme, video eğitimler, yardım.

[colibri](https://github.com/JustVugg/colibri) için kullanımı kolay bir masaüstü uygulaması: bilgisayarınıza uygun bir model seçin, tek tıkla indirin, ardından sohbet edin — model sizin bilgisayarınızda çalışır; hesap yok, bulut hizmeti yok.

## Çalıştırma

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Dört adım

(1) Python'u ve colibri'yi bulur (colibri yoksa indirmeyi önerir), (2) bir model seçmenizi sağlar (RAM'inize sığmayanlar gizlenir; önerilen olan işaretlenir), (3) ilerleme göstergesi, duraklatma ve devam ettirme ile indirir ve kurar, (4) sunucuyu başlatır ve sohbeti açar.

Sohbet: akış halinde yanıtlar, anında Durdur, Markdown, daraltılabilir akıl yürütme, kaydedilen sohbetler, stil (Kesin / Dengeli / Yaratıcı), kopyalama ve yeniden üretme; sohbetlerinizde arama (Ctrl/⌘+K), yeniden adlandırma (sağ tık), son mesajınızı düzenleme, metin dosyalarını mesajın içine sürükleme ve bir sohbeti .md dosyası olarak kaydetme. Temalar: açık, koyu, yüksek karşıtlık.

**Belgeler ve araçlar:** dosyalar ekleyin (**Daha fazla → Belgeler**) ve bunlar hakkında soru sorun: uygulama onları bilgisayarınızda arar (anahtar sözcük araması, bulut yok) ve kullandığı pasajları her yanıtın altında gösterir. **Daha fazla → MCP araçları**, sizin eklediğiniz ve başlattığınız MCP sunucularını bağlar; model bir aracı kullanmak isteyebilir ve her çağrı sizin onayınızı gerektirir (erken aşama bir özellik, modelin biçime uymasına bağlıdır).

Modeller: bilgisayarda birkaç model tutun, aralarında geçiş yapın veya tek bir pencereden (**Modeller**) yenilerini ekleyin; bilgisayarınızın çalıştırabileceği en yetenekli model ilk olarak önerilir (küçük RAM'li bilgisayarlar uzmanları SSD'den akışla yükler). Hız: NVIDIA için CUDA, diğer grafik yongaları için Vulkan, yoksa işlemci; otomatik seçilir. **Kaynaklar**, işlemci, bellek, ekran kartı ve disk kullanımını canlı gösterir; ayrıca hiçbir şeyin bilgisayarınızdan çıkmadığının kanıtını sunar (uygulamanın ve motorun her açık bağlantısı ile bunu kendiniz denetlemeniz için komut). colibri yoksa sizin için indirilir (git gerekmez) ve günde bir kez yapılan bir denetim (kapatılabilir), colibri'nin ya da bu uygulamanın yeni bir sürümü olduğunda size haber verir.

**Bilgisayarınız, analiz edilmiş olarak:** **Kaynaklar** bölümünde uygulama ekran kartlarınızı kendisi bulur ve modelin belleğe sığıp sığmadığını ve neden yavaş olabileceğini (takas alanı, diğer programlar, kullanılmayan bir kart) sade sözlerle söyler. Yalnızca tavsiye verir; hiçbir ayarı kendi kendine değiştirmez.

**Daha yeni araçlar (hepsi gerçek bir model olmadan test edildi; nelerin doğrulanıp nelerin doğrulanmadığı için web sitesine bakın):** indirmeden önce her modelin altında bir hız aralığı (belleğinizden, sürücünüzden ve katalogdan; asla bir ölçüm değildir) ve sürücü okumalarından neyin tasarruf sağlayacağının analizini içeren ROUTE_TRACE kaydı; sabitlenmiş bellek ve iş parçacıklarının otomatik ayarı (**Kaynaklar**); Modeller penceresinde **Belleğiniz için hafif modeller** (11 küçük model, belgelenmiş araç çağırma için filtre, `ollama run` komutunu kopyalama); Belgeler penceresinde **Alıntıları denetle** ve **Taranmış dosyalar (LegatorOCR)** (ikincisi ayrı LegatorOCR programını gerektirir, MIT lisansı; OCR metni doğrulanmış bir dökümleme değildir); ve her yanıtın yanında bir **Kullanım** paneli (süre, ilk belirteç, giren ve çıkan belirteçler, anlık, ortalama ve en yüksek hız, kullanılan bağlam, bu bilgisayarın işlemcisi, belleği, takas alanı ve ekran kartı; ≈ içeren değerler tahmindir). Belgeler penceresinin **Kaynakça** bölümü BibTeX, RIS ve CSL JSON'u dönüştürür ve bir kaynak listesini kopyalar (APA, Harvard, IEEE); yalnızca üretilmiş girdilerle test edildi. Aynı pencerede artık **Araştırma araçları** var: sayfa numaralı arama, gerçek sayfalarla alıntı denetimi, kaynak belirleme makbuzları ve bunların denetimi, 8 dilde yapay zekâ kullanım beyanı ve aramanın bir ölçümü; Kaynakça ayrıca dosyaları kaydeder, yinelenenleri birleştirir, DOI/ISBN/ISSN/ORCID'i denetler ve metin içi alıntıları yazar. Anlama göre arama, kendiniz bir gömme (embeddings) sunucusu başlatırsanız (örneğin `corbul serve --encoder`) pencerede de çalışır; yalnızca yerine konmuş bir sunucuyla test edildi ve alıntı stilleri artık Chicago ve Vancouver'ı da içeriyor. Hepsi küçük üretilmiş dosyalarla test edildi, gerçek tezlerle değil. Daha fazlası `docs/` içinde, her dosya sekiz dilin hepsinde (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). alpha.7'deki yenilik: Belgeler penceresindeki **Alıntılar** bölümü her belgeye Alıntıları denetle'nin tanıdığı bir alıntı (`[@name]`) verir ve tüm listeyi BibTeX, RIS, CSL JSON, APA, Harvard veya IEEE olarak kopyalar; pencereler artık ekranın dışına taşmaz (içerik kayar ve kapatma düğmeli başlık çubuğu erişilebilir kalır) ve Esc, açık pencereyi bir metin kutusundayken bile kapatır.

**Diskinizdeki her model ve geçmişiniz:** **Modeller**, colibri'nin indirmediği modelleri de listeler (`config.json` ve ağırlıkları olan bir klasör, örneğin Gemma, “Yerel kopya” olarak görünür; uygulama bunları asla silmez). **Modelleri bir klasörden yükle**, eklediğiniz klasörleri (yol ile veya sürükleyerek) hatırlar, içlerindeki .gguf dosyalarını listeler ve **Dönüştür ve kullan** birini dönüştürüp başlatır. Kenar çubuğunda **Geçmiş: dışa aktar / içe aktar**, tüm sohbetleri açık bir biçimde tek bir JSON dosyası olarak ([docs/CHAT-HISTORY.md](docs/CHAT-HISTORY.md), CartaColibri de okur) veya sohbet başına bir Markdown dosyası olarak kaydeder ve bunları geri içe aktarır (daha yeni bir kopya eskisinin yerini alır, tersi asla olmaz). Yalnızca simüle edilmiş dosyalarla test edildi, gerçek bir modelle değil.

**Uygulamada corbul (alpha.20):** **Modeller** içinde “corbul motoru için önerilenler” bölümündeki her girdinin bir indirme düğmesi vardır (Python 3.10 veya daha yenisi gerekir): modelin listelenen dosyalarını Hugging Face deposundan Ayarlar'da belirlenen modeller klasörüne (`<models folder>/<owner>__<name>`) getirir, boş alanı denetler, ilerlemeyi gösterir, iptal edilebilir, yarım yazılmış bir dosyayı devam ettirir ve boyutları deponun listesiyle karşılaştırır. Bir **motor anahtarı** (Modeller ve Ayarlar), bir `.gguf` dosyasının corbul üzerinde mi (kuruluysa varsayılan) yoksa colibri üzerinde mi (önce dönüştürür) çalışacağını seçer. **Klasör seç…** sistemin kendi klasör iletişim kutusunu açar ve **Modelleri bir klasörden yükle** bir arşiv klasörünü (ve altındaki klasörleri) tarar ve içindeki modelleri listeler. corbul artık Ayarlar'daki adreste (`server_url`, varsayılan `http://127.0.0.1:8000`) yanıt verir; böylece CartaColibri ve diğer programlar onu görebilir; bu bağlantı noktası meşgulse corbul başka birini kullanır ve uygulama bunu söyler. HQQ `view_as_float` dosyaları artık açılıyor. Hâlâ doğrulanmadı: gerçek bir masaüstü (klasör iletişim kutusu), Hugging Face'in kendisinden bir indirme ve bir ekran kartında hız.

## Nasıl çalışır

Uygulama colibri'yi içermez. colibri'nin JSON komutlarını (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) çalıştırır ve `127.0.0.1` üzerindeki OpenAI uyumlu ağ geçidiyle konuşur. Hiçbir zaman sistem paketi kurmaz: bir şey eksikse size kopyalamanız için komutu gösterir. Verileriniz (ayarlar, sohbetler) kullanıcı veri klasöründe yerel olarak kalır; `COLIBRI_COMPANION_HOME` bunu değiştirebilir.

## corbul: clean-room motor (alfa)

Masaüstü uygulamasının yanı sıra depo, Rust ile sıfırdan yazılmış bir çıkarım motorunu ve onun komut satırı ile yerel sunucusu olan `corbul`'u (OpenAI, Ollama ve Anthropic tarzlarında, `/` adresinde bir web arayüzüyle) içerir. Uygulamada colibri'nin yerini almaz.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Dürüst durum:** yalnızca minik sentetik modellerde ve belirteçleyici referans dosyalarında test edildi (12 model ailesi, 46 vakanın 46'sı llama.cpp'nin referans verisine eşit). Hiçbir gerçek indirilmiş model, hiçbir GPU ve hiçbir Windows, macOS veya ARM makinesi onu henüz çalıştırmadı; hızlar tahmindir. Yoğun ve uzman karışımı modeller yüklenir; Mamba, RWKV ve Jamba/Bamba düz devam ettirme olarak çalışır; DeepSeek tarzı dikkat, görüntüler, ses ve GPU `corbul` içinde yoktur; gömmeler çalışır ve yeniden sıralama `--encoder` ile bir BERT cross-encoder ile çalışır. IQ4_NL ve IQ4_XS dışındaki i-nicemlemeler ve RoBERTa tarzı kodlayıcılar desteklenmez.

Belgeler (şimdilik İngilizce, çeviriler hazırlanıyor): [nedir ve ne yapmaz](docs/engine/ENGINE.md) · [hızlı başlangıç ve her bayrak](docs/engine/QUICKSTART.md) · [farklı olan özellikler](docs/engine/INNOVATIONS.md) · [clean-room süreci](docs/engine/CLEANROOM.md) · [güvenlik değişiklikleri](docs/engine/CHANGES-SECURITY.md).

## Lisanslar

- Bu proje: Apache-2.0 (`LICENSE`, `NOTICE`), colibri gibi.
- Bağımlılıklar: yalnızca izin verici lisanslar, `cargo deny check licenses` (`deny.toml`) ile denetlenir; tam liste `THIRD_PARTY_LICENSES.md` içindedir. Yazı tipleri: Inter, JetBrains Mono ve Atkinson Hyperlegible (SIL OFL 1.1, `licenses/` içinde).
- Modellerin kendi lisansları vardır; uygulama bunları gösterir ve indirmeden önce onay ister.

## Platformlar

Linux (x86-64, ARM64; Wayland ve X11), Windows 10/11 ve macOS (Intel ve Apple Silicon) — tek kod tabanı, OpenGL ile çizim (eski ekran kartlarında ve sanal makinelerde çalışır). `.github/workflows/build.yml` her varyantı derler ve test eder ve dağıtıma hazır arşivler üretir. Linux'ta `packaging/linux/install.sh` uygulamayı menüye ekler. HiDPI ölçekleme, Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, ve Esc kısayolları ile ekran okuyucu desteği (AccessKit). Otomatik derlemeler ve testler üç sistemin hepsini kapsar; gerçek Windows ve macOS bilgisayarlarında elle test hâlâ sınırlıdır ve ekran okuyucu etiketleri (AccessKit) gerçek ekran okuyucularla denenmemiştir.

Daha eski Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): `linux-x86_64-glibc2.17` ve `linux-aarch64-glibc2.17` ek derlemeleri glibc 2.17'ye bağlanmıştır; CI sembol taban çizgisini denetler ve programı Ubuntu 16.04'te yükler. Pencereleme ve grafik kitaplıkları yine sisteminizden gelir.

## Diller

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — Ayarlar'da, `--lang en|ro|fr|it|es|pt|de|hu` ile veya ilk açılışta sistem diline göre seçilir. Çeviriler `crates/app/src/i18n.rs` içindedir (anahtar İngilizce metindir); bir test, her arayüz metninin tüm çevirilere sahip olduğunu denetler. Yapay zekâ yardımıyla yapıldılar ve anadili konuşanlar tarafından gözden geçirilmediler.

## Geliştirme

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
