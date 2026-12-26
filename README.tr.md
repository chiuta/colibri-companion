# Colibri Companion

[English](README.md) · [Română](README.ro.md) · [Français](README.fr.md) · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md) · **Türkçe**

**Web sitesi: https://colibri-companion.chiuta.ro** — indirme, video eğitimleri, yardım. Ayrıca: diğer yerel yapay zekâ uygulamalarıyla karşılaştırma ve slayt kipi (**Slaytlar** düğmesi).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

[colibri](https://github.com/JustVugg/colibri) için dost canlısı bir masaüstü uygulaması: bilgisayarınıza uygun bir model seçin, tek tıkla indirin, sonra sohbet edin — model bilgisayarınızda çalışır; hesap yok, bulut hizmeti yok.

## Çalıştırma

```bash
cargo run --release -p colibri-companion            # the real app
cargo run --release -p colibri-companion -- --demo  # demo, no colibri needed
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Dört adım

(1) Python'u ve colibri'yi bulur (colibri eksikse indirmeyi önerir), (2) bir model seçmenizi sağlar (RAM'inize sığmayanlar gizlenir; önerilen işaretlenir), (3) ilerleme göstergesi, duraklatma ve sürdürme ile indirir ve kurar, (4) sunucuyu başlatır ve sohbeti açar.

Sohbet: akan yanıtlar, anında Durdur, Markdown, açılıp kapanabilen akıl yürütme, kaydedilen sohbetler, üslup (Kesin / Dengeli / Yaratıcı), kopyalama ve yeniden üretme; sohbetlerinizde arama (Ctrl/⌘+K), yeniden adlandırma (sağ tık), son iletinizi düzenleme, metin dosyalarını iletiye bırakma ve bir sohbeti .md dosyası olarak kaydetme. Temalar: açık, koyu, yüksek karşıtlık.

**Belgeler ve araçlar:** dosya ekleyin (**Daha fazla → Belgeler**) ve onlar hakkında soru sorun: uygulama dosyaları bilgisayarınızda arar (anahtar sözcük araması, bulut yok) ve her yanıtın altında kullandığı bölümleri gösterir. **Daha fazla → MCP araçları**, kendi eklediğiniz ve başlattığınız MCP sunucularını bağlar; model bir aracı kullanmak için izin isteyebilir ve her çağrı onayınızı gerektirir (erken bir özellik, modelin biçimi izlemesine bağlıdır).

Modeller: bilgisayarda birkaç tane tutun, aralarında geçiş yapın veya tek bir pencereden yenilerini ekleyin (**Modeller**); bilgisayarınızın çalıştırabildiği en yetenekli model ilk sırada önerilir (az RAM'li bilgisayarlar uzmanları SSD'den akıtır). Hız: NVIDIA için CUDA, diğer grafik yongaları için Vulkan, yoksa işlemci; otomatik seçilir. **Kaynaklar**, işlemci, bellek, ekran kartı ve disk kullanımını canlı gösterir; ayrıca hiçbir şeyin bilgisayarınızdan çıkmadığının kanıtını da (uygulamanın ve motorun açık olan her bağlantısı, kendiniz denetlemeniz için komutla birlikte). colibri eksikse sizin için indirilir (git gerekmez). colibri'nin veya bu uygulamanın yeni sürümleri yalnızca Ayarlar'da «Yeni sürüm ara» düğmesine bastığınızda aranır (api.github.com ile bağlantı kurulur ve IP adresinizi görür); orada günlük denetim açılabilir, varsayılan olarak kapalıdır.

**Bilgisayarınızın çözümlemesi:** **Kaynaklar**'da uygulama ekran kartlarınızı kendiliğinden bulur ve modelin belleğe sığıp sığmadığını ve neden yavaş olabileceğini (takas, diğer programlar, kullanılmayan bir kart) sade sözcüklerle söyler. Yalnızca tavsiye eder; hiçbir ayarı kendiliğinden değiştirmez.

**Daha yeni araçlar (hepsi gerçek bir model olmadan denendi; nelerin doğrulanıp nelerin doğrulanmadığı için web sitesine bakın):** indirmeden önce her modelin altında bir hız aralığı (belleğinizden, sürücünüzden ve katalogdan hesaplanır; asla bir ölçüm değildir) ve sürücü okumalarından neyin tasarruf sağlayacağının çözümlemesiyle ROUTE_TRACE kaydı; sabitlenmiş belleğin ve iş parçacıklarının otomatik ayarı (**Kaynaklar**); Modeller penceresinde **Belleğinize uygun hafif modeller** (11 küçük model, belgelenmiş araç çağırma için süzgeç, `ollama run` komutunu kopyalama); Belgeler penceresinde **Alıntıları denetle** ve **Taranmış dosyalar (LegatorOCR)** (ikincisi ayrı LegatorOCR programını gerektirir, Apache-2.0 lisansı; OCR metni doğrulanmış bir transkripsiyon değildir); ve her yanıtın yanında bir **Kullanım** paneli (süre, ilk token, gelen ve giden token'lar, anlık hız, ortalama ve en yüksek hız, kullanılan bağlam, bu bilgisayarın işlemcisi, belleği, takası ve ekran kartı; ≈ ile işaretli rakamlar tahmindir). Belgeler penceresinin **Kaynakça** bölümü BibTeX, RIS ve CSL JSON'u dönüştürür ve bir kaynak listesini (APA, Harvard, IEEE) kopyalar; yalnızca üretilmiş girdilerle denendi. Aynı pencerede artık **Araştırma araçları** da var: sayfa numaralı arama, gerçek sayfalarla alıntı denetimi, köken makbuzları ve bunların denetimi, 8 dilde bir yapay zekâ kullanım beyanı ve aramanın bir ölçüsü; Kaynakça ayrıca dosyaları kaydeder, yinelenenleri birleştirir, DOI/ISBN/ISSN/ORCID'i denetler ve metin içi alıntıları yazar. Anlama göre arama, kendiniz bir gömme (embeddings) sunucusu başlatırsanız (örneğin `corbul serve --encoder`) pencerede de çalışır; yalnızca yerine geçen bir sunucuyla denendi ve alıntı biçimleri artık Chicago ve Vancouver'ı da içeriyor. Bunların hepsi küçük üretilmiş dosyalarla denendi, gerçek tezlerle değil. Daha fazlası `docs/` içinde, her dosya sekiz dilin hepsinde (`NAME.md`, `NAME.ro.md`, `NAME.fr.md`, `NAME.it.md`, `NAME.es.md`, `NAME.pt.md`, `NAME.de.md`, `NAME.hu.md`). alpha.7'de yeni: Belgeler penceresindeki bir **Alıntılar** bölümü her belgeye Alıntıları denetle'nin tanıdığı bir alıntı (`[@name]`) verir ve tüm listeyi BibTeX, RIS, CSL JSON, APA, Harvard veya IEEE olarak kopyalar; pencereler artık ekranı aşmaz (içerik kayar ve kapatma düğmeli başlık çubuğuna her zaman ulaşılabilir) ve Esc, bir metin kutusundan bile olsa açık pencereyi kapatır.

**Diskinizdeki her model ve geçmişiniz:** **Modeller**, colibri'nin indirmediği modelleri de listeler (`config.json` ve ağırlıkları olan bir klasör, örneğin Gemma, “Yerel kopya” olarak görünür; uygulama bunları asla silmez). **Bir klasörden model yükle**, eklediğiniz klasörleri (yolla veya sürükleyerek) hatırlar, içlerindeki .gguf dosyalarını listeler ve **Dönüştür ve kullan** birini dönüştürüp başlatır. Kenar çubuğunda **Geçmiş: dışa / içe aktar**, tüm sohbetleri açık bir biçimde tek bir JSON dosyası olarak ([docs/CHAT-HISTORY.tr.md](docs/CHAT-HISTORY.tr.md), CartaColibri de okur) veya sohbet başına bir Markdown dosyası olarak kaydeder ve geri aktarır (daha yeni bir kopya eskisinin yerini alır, tersi asla olmaz). Yalnızca simüle edilmiş dosyalarla denendi, gerçek bir modelle değil.

**Uygulamada corbul (alpha.20):** **Modeller**'de “corbul motoru için önerilenler” bölümündeki her girdinin bir indirme düğmesi vardır (Python 3.10 veya daha yenisi gerekir): modelin listelenen dosyalarını Hugging Face deposundan Ayarlar'da belirlenen model klasörüne (`<models folder>/<owner>__<name>`) getirir, boş alanı denetler, ilerlemeyi gösterir, iptal edilebilir, yarım yazılmış bir dosyayı sürdürür ve boyutları deponun listesiyle karşılaştırır. Bir **motor anahtarı** (Modeller ve Ayarlar), bir `.gguf` dosyasının corbul'da (kuruluysa varsayılan) mı yoksa colibri'de mi (önce dönüştürür) çalışacağını seçer. **Klasör seç…** sistemin kendi klasör iletişim kutusunu açar ve **Bir klasörden model yükle** bir arşiv klasörünü (ve altındaki klasörleri) tarar, içindeki modelleri listeler. corbul artık Ayarlar'daki adreste (`server_url`, varsayılan `http://127.0.0.1:8000`) yanıt verir; böylece CartaColibri ve diğer programlar onu görebilir; bu bağlantı noktası meşgulse corbul başka birini kullanır ve uygulama bunu söyler. HQQ `view_as_float` dosyaları artık açılıyor. Hâlâ doğrulanmadı: gerçek bir masaüstü (klasör iletişim kutusu), Hugging Face'in kendisinden bir indirme ve bir ekran kartında hız.

**New in alpha.23:** the app's windows and buttons are now in **27 languages** (AI-assisted translations, not checked by native speakers; Yiddish is right to left but only short labels are in display order). corbul has its own chat layout for Gemma 4, answers are no longer cut at 512 tokens and a model that repeats itself is stopped. **Light models** download straight from Hugging Face without Ollama, in the best of Q8_0, Q6_K or Q4_K_M that fits memory. **Settings > Folders** accepts `.gguf` model archives.

## Nasıl çalışır

Uygulama colibri'yi içermez. colibri'nin JSON komutlarını (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) çalıştırır ve `127.0.0.1` üzerindeki OpenAI uyumlu ağ geçidiyle konuşur. Sistem paketlerini asla kurmaz: bir şey eksikse size kopyalayacağınız komutu gösterir. Verileriniz (ayarlar, sohbetler) kullanıcı veri klasöründe yerel olarak kalır; `COLIBRI_COMPANION_HOME` onu değiştirebilir.

**alpha.28'de yeni:** Üçlü ağırlıklar (TQ2_0) — [docs/TERNARY.tr.md](docs/TERNARY.tr.md)

**alpha.27'da yeni:** Gemma 4 artık sorunuzu token token yerine en çok 256 tokenlik parçalar hâlinde okuyor ve uzun bir metnin durumunu diskte tutuyor; böylece onunla ilgili sonraki soru metni yeniden okumuyor. `corbul bench` bilgisayarınızda okuma ve yazma hızını ölçer. Şimdiye kadar yalnızca küçük bir bilgisayarda tek bir matriste ölçüldü, gerçek bir modelde değil. alpha.27'de yeni: uzun bir soruda uygulama ilk parçalarda hem ekran kartını hem işlemciyi dener, hızlı olanı tutar ve kartın yanıtı işlemcinin yanıtından farklıysa kartı kapatır; `CORBUL_PREFILL_DEVICE=gpu` veya `=cpu` bir tarafı zorlar. Bunun gerçek bir bilgisayarda ne kadar hızlı olduğu henüz ölçülmedi.

![corbul bench](assets/bench.svg)

*Ölçüldü, tahmin edilmedi: `corbul bench` dört gerçek modelde, 2 çekirdekli küçük bir bilgisayarda, ekran kartı olmadan (alpha.27). Model başına tek çalıştırma; başka programlarla karşılaştırma değildir. Ayrıntılar: docs/BENCHMARKS.md.*

## corbul: temiz oda (clean-room) motoru (alfa)

Masaüstü uygulamasının yanı sıra depo, sıfırdan Rust ile yazılmış bir çıkarım motorunu ve onun komut satırı ile yerel sunucusu olan `corbul`'u (OpenAI, Ollama ve Anthropic biçimleri, `/` adresinde bir web arayüzüyle) içerir. Uygulamada colibri'nin yerini almaz.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**Dürüst durum:** yalnızca küçük sentetik modellerde ve belirteçleyici (tokenizer) referans dosyalarında denendi (12 model ailesi, 46 durumun 46'sı llama.cpp'nin referans verileriyle aynı). Gerçek modeller şimdiye kadar yalnızca bir test kullanıcısının Windows bilgisayarında çalıştı (GGUF dosyalarından Gemma 4, kısmen ekran kartında), yavaş ve hâlâ izini sürdüğümüz takılmalarla; hiçbir macOS veya ARM makinesi onu çalıştırmadı; hızlar tahmindir. Yoğun (dense) ve uzman karışımı modeller yüklenir; Mamba, RWKV ve Jamba/Bamba salt devam ettirme olarak çalışır; DeepSeek tarzı dikkat (attention), tüm i-niceleme türleri (IQ1–IQ4) ve RoBERTa/XLM-R kodlayıcıları gerçekleştirilmiştir; `corbul serve` görüntüleri (`--mmproj`) kabul eder ve WAV sesi yazıya çevirir (`--whisper`), ancak bunların hiçbiri gerçek bir dosyada çalıştırılmadı; GPU `corbul`'da yalnızca kısmen kullanılır. Gömmeler (embeddings) çalışır ve yeniden sıralama `--encoder` ile bir BERT veya RoBERTa çapraz kodlayıcısıyla çalışır.

Belgeler (şimdilik İngilizce, çeviriler hazırlanıyor): [ne olduğu ve ne yapmadığı](docs/engine/ENGINE.md) · [hızlı başlangıç ve tüm bayraklar](docs/engine/QUICKSTART.md) · [farklı olan özellikler](docs/engine/INNOVATIONS.md) · [temiz oda süreci](docs/engine/CLEANROOM.md) · [güvenlik değişiklikleri](docs/engine/CHANGES-SECURITY.md).

<!-- fff:quality:start -->
## Kalite ve güvenlik

- **Güvenlik açıklarını bildirme:** bkz. `SECURITY.md`.
- **Bağımlılık güncellemeleri:** Dependabot etkindir (`.github/dependabot.yml`).

Son denetimlerin ayrıntıları (biçimlendirme, linting, testler, bağımlılık denetimi) ana README'de yer alır.
<!-- fff:quality:end -->

## Lisanslar

- Bu proje: Apache-2.0 (`LICENSE`, `NOTICE`), colibri gibi.
- Bağımlılıklar: yalnızca izin verici lisanslar, `cargo deny check licenses` ile denetlenir (`deny.toml`); tam liste `THIRD_PARTY_LICENSES.md` içinde. Yazı tipleri: Inter, JetBrains Mono ve Atkinson Hyperlegible (SIL OFL 1.1, `licenses/` içinde).
- Modellerin kendi lisansları vardır; uygulama bunları gösterir ve indirmeden önce onay ister.

## Platformlar

Linux (x86-64, ARM64; Wayland ve X11), Windows 10/11 ve macOS (Intel ve Apple Silicon) — tek kod tabanı, OpenGL ile çizim (eski ekran kartlarında ve sanal makinelerde çalışır). `.github/workflows/build.yml` her varyantı derler ve sınar, gönderime hazır arşivler üretir. Linux'ta `packaging/linux/install.sh` uygulamayı menüye ekler. HiDPI ölçekleme, Ctrl/⌘+N, Ctrl/⌘+K, Ctrl/⌘+, ve Esc kısayolları ve ekran okuyucu desteği (AccessKit). Otomatik derlemeler ve sınamalar üç sistemi de kapsar; gerçek Windows ve macOS bilgisayarlarında elle sınama hâlâ sınırlıdır ve ekran okuyucu etiketleri (AccessKit) gerçek ekran okuyucularla denenmemiştir.

Eski Linux (Debian 8+, Ubuntu 14.04+, CentOS 7+): ek `linux-x86_64-glibc2.17` ve `linux-aarch64-glibc2.17` derlemeleri glibc 2.17'ye bağlanmıştır; CI sembol tabanını denetler ve programı Ubuntu 16.04'te yükler. Pencere ve grafik kütüphaneleri yine de sisteminizden gelir.

## Diller

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — Ayarlar'dan, `--lang en|ro|fr|it|es|pt|de|hu` ile veya ilk açılışta sistem diliyle seçilir. Çeviriler `crates/app/src/i18n.rs` içinde bulunur (anahtar İngilizce metindir); bir test, her arayüz metninin tüm çevirilere sahip olduğunu denetler. Yapay zekâ yardımıyla hazırlandılar ve anadili konuşanlarca gözden geçirilmediler.

## Geliştirme

```bash
cargo test --workspace   # includes an end-to-end test with a fake `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```
