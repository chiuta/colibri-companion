# GGUF dosyalarını corbul ile çalıştırma

colibri yalnızca uyguladığı model ailelerini içe aktarır (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo ve birkaçı daha). Başka bir ailenin GGUF dosyası, örneğin Gemma, içe aktarılamaz. Colibri Companion bu durumda `.gguf` dosyasını doğrudan okuyan kendi motoru **corbul**'u dener.

- *Modellerim → Bir klasörden GGUF modelleri yükle* içinde her dosyanın bir *corbul ile çalıştır* düğmesi vardır (`corbul` uygulamanın yanında veya PATH içinde olduğunda görünür; sürüm arşivleri onu içerir).
- Bir içe aktarma başarısız olduğunda ileti dosyanın adını, bildirdiği mimariyi ve günlüğün son satırlarını belirtir ve corbul otomatik olarak denenir.
- corbul, Ayarlar'da belirlenen adreste (`server_url`, varsayılan `http://127.0.0.1:8000`) yanıt verir; böylece CartaColibri ve orada arayan diğer programlar onu görebilir; bu bağlantı noktası meşgulse başka birini kullanır ve uygulama bunu söyler. Bağlantı noktasının, daha önce çalışan model tarafından serbest bırakılması için yarım saniye bekler. Bağlam paketleri rafı uygulamanın veri klasöründedir (bkz. CONTEXT-PACKS). Modeli durdurduğunuzda, başka birini başlattığınızda veya uygulamayı kapattığınızda durur. Günlüğü *Günlüğü göster* ile gösterilir.
- *.gguf dosyaları için motor* (Modeller penceresi ve Ayarlar): corbul (kendi motoru, doğrudan) veya colibri (yerel, önce dönüştürür). corbul kuruluyken varsayılandır; *Dönüştür ve kullan* her zaman colibri'yi kullanır ve corbul'un uygulamadığı bir ailenin `.gguf` dosyası, corbul seçili olsa bile colibri'ye gider. *corbul ile çalıştır* ayrıca bir safetensors model klasörünü de başlatır.
- *corbul motoru için önerilenler*'de her model için bir indirme düğmesi vardır (Python 3.10 veya daha yenisi gerekir): modelin Hugging Face deposunda listelenen dosyaları `<models folder>/<owner>__<name>` içine getirir, boş alanı denetler, ilerlemeyi gösterir, iptal edilebilir, yarım yazılmış bir dosyayı sürdürür ve boyutları deponun listesiyle karşılaştırır. Giriş gerektiren kapılı depolar bildirilir, aşılmaya çalışılmaz. Yalnızca yerel bir sınama sunucusuna karşı denendi, Hugging Face'in kendisine karşı değil.
- *Klasör seç…* (arşiv klasörü alanının yanında ve Ayarlar > Modeller'in yanındaki *Seç…*) sistemin kendi klasör iletişim kutusunu açar (Windows'ta PowerShell, macOS'ta `osascript`, Linux'ta `zenity` veya `kdialog`); hiçbiri yoksa size bildirilir ve yolu yapıştırmak yine de çalışır. *Bir klasörden model yükle*, eklediğiniz klasörleri ve altındakileri tarar ve her `.gguf` dosyasını ve model klasörünü listeler. Gerçek bir masaüstünde denenmedi.
- Sınırlar: corbul çok büyük modellerde colibri'den yavaştır, uzman akıtması (expert streaming) yoktur ve kendi motorunun uyguladığı aileleri destekler; dosyayı yükleyemezse ileti nedenini söyler.

## Görseller, ses, i-quant'lar, RoBERTa (alpha.24)
`corbul serve` ile elle başlatılır: `--mmproj PROJEKTÖR.gguf` iletilerde görsellere izin verir (`image_url`, yalnızca `data:` URI); `--whisper KLASÖR` `POST /v1/audio/transcriptions` uç noktasını sunar (yalnızca WAV); i-quant dosyaları (IQ1–IQ3) işlemcide çalışır; RoBERTa/XLM-RoBERTa klasörleri `--encoder` ile çalışır. Yalnızca küçük sentetik modellerde ve referans vektörlerde denendi, hiçbir gerçek dosyada denenmedi.

## Uzun bir soruyu hızlı okumak (alpha.27)

Gemma 4 soruyu en çok 256 tokenlik parçalar hâlinde okur: her ağırlık matrisi token başına bir kez değil, parça başına bir kez okunur. Yanıtın yazılması hâlâ token token ilerler. alpha.27'de yeni: uzun bir soruda uygulama ilk parçalarda hem ekran kartını hem işlemciyi dener, hızlı olanı tutar ve kartın yanıtı işlemcinin yanıtından farklıysa kartı kapatır; `CORBUL_PREFILL_DEVICE=gpu` veya `=cpu` bir tarafı zorlar. Bunun gerçek bir bilgisayarda ne kadar hızlı olduğu henüz ölçülmedi.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` bir modelin bu bilgisayarda ne kadar hızlı okuyup yazdığını ölçer. Çıktısını hız hakkındaki bir bildirimle birlikte gönderin.

Uzun bir sorudan sonra (768 token veya daha fazla) corbul modelin durumunu uygulama verilerindeki `state` klasöründe (ya da `--state-dir` / `CORBUL_STATE_DIR` içinde; sınır 2 GB, `--state-max`) saklar. Aynı metinle ilgili yeni bir soru, metni yeniden okumak yerine buradan başlar; yeniden başlatmadan sonra bile. Bunu yalnızca Gemma 4 yapabilir. Dosyaları yalnızca sahibi okuyabilir ve metninizden türetilmiştir: kaldırmak için klasörü silin. Bir denetim noktası, ona kadar okumak en az 5 saniye sürdüyse saklanır (`--state-min-secs`); böylece hızlı metinler diski doldurmaz.
