# Temiz oda (clean-room) süreci

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md)

`crates/engine` ve `crates/engine-cli` içindeki motorun nasıl yazıldığına ve “temiz oda” teriminin burada neyi ifade edip neyi etmediğine dair kısa ve dürüst bir not. Bu bir süreç beyanıdır, hukuki görüş değildir.

## İzlediğimiz kurallar

1. **Kaynaklar.** Herkese açık şartnameler ve makaleler: GGUF ve safetensors dosya düzenleri, Hugging Face `config.json` ve `tokenizer.json` alanları, blok niceleme (quantisation) düzenlerinin yayımlanmış açıklamaları, görüntü ve ses kod çözücülerinin dayandığı biçim standartları (RFC 1950/1951, PNG şartnamesi, ITU T.81, BMP ve Netpbm açıklamaları, RIFF/WAVE) ve her tekniğin arkasındaki makaleler (dikkat (attention) türleri, MoE yönlendirmesi, Mamba, RWKV, spekülatif kod çözme, H2O, StreamingLLM, SnapKV, TIES, DARE, yeşil liste filigranı, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Kopyalama yok, kaynak koda bakma yok.** colibri'nin, llama.cpp'nin ve diğer çıkarım motorlarının kaynak kodu, motor yazılırken ne açıldı ne de kopyalandı. Bir düzen belirsiz olduğunda çalışma herkese açık açıklamada durdu ve belirsizlik koda ve belgelere yazıldı.
3. **Taklit yerine kıstaslar (oracle).** Her hızlı çekirdek (kernel), önce yazılmış sade bir skaler sürümle sınanır; her nicelleyici elle hesaplanmış bloklarla ve gidiş-dönüşlerle; bölünmüş yollar (mesh, akış, önbellekler) tek makineli yolla, belgelerin söz verdiği yerlerde bit bit. Belirteçleyici (tokenizer) için ayrıca llama.cpp deposunda yayımlanan ve düz veri olarak getirilen **referans veri dosyalarıyla** (sözcük dağarcığı dosyaları ve beklenen belirteç dizileri) karşılaştırırız: bunlar kod değil, test girdileri ve beklenen çıktılardır ve sonuç (12 aile, 46 durumun 46'sı) tüm modellerin davranışı hakkında bir şey söylemez.
4. **Yalnızca izin verici (permissive) lisanslar.** Kütüphane çalışma zamanında `serde_json` ve `memmap2`'ye bağlıdır. Komut satırı, kütüphane ve `serde_json` dışında hiçbir şey eklemez. GPU kasası (crate) `wgpu` özelliğinin (varsayılan olarak kapalı) arkasında `wgpu` ve `pollster`'ı, testler için de `naga`'yı ekler. Lisanslar b496ba5 commit'inde `cargo-deny` ile denetlendi; sonraki değişiklikler henüz yeniden denetlenmedi; bu yüzden “yalnızca izin verici” iddiası o commit için doğrulanmıştır, güncel ağaç için beklenen bir durumdur, kanıtlanmış değildir.
5. **Düşmanca girdi olağandır.** Dosyalardan okunan boyutlar ve ofsetler, bir şey ayrılmadan önce geçerli olan her sınıra karşı denetlenir: biçimin izin verdiği yerde gerçek dosya uzunluğu (GGUF ayrıştırma dosya uzunluğunu alır), aksi hâlde belgelenmiş bir üst sınır (görüntü `Limits`, indirme üst sınırları, dilbilgisi ve alıntı kilidi iş bütçeleri, belirteçleyici parça üst sınırları, makbuz ve el sıkışma üst sınırları). Fuzz tarzı ve düşmanca testler kesik ve bozuk dosyalar verir ve çökme değil hata almalıdır. Bu riski azaltır; hiçbir girdinin panik yaratamayacağının kanıtı değildir.

## Bunun iddia etmedikleri

- Temiz oda bir süreçtir, garanti değildir. Kodu yazan model, her model gibi, açık kaynak kodu da içerebilecek herkese açık metinlerle eğitildi ve yukarıdaki projeleri görmüş olmasını dışlayamayız. Onlara başvurmadık ve kıstasları, testleri ve her formülün kaynağını kodda tutarak süreci görünür kılmaya çalıştık.
- Birkaç formül (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix ve GGUF ekstraları, görüntü ve ses blokları) yayımlanmış açıklamalardan ve bunların hatırlanmasından yazıldı ve gerçek bir kontrol noktası (checkpoint) bulunmadığından yalnızca iç tutarlılık açısından denetlendi. Ayrıntılarda referanstan farklı olabilirler; biri bunları gerçek modellerde çalıştırana kadar doğrulanmamış sayın.
- Diğer motorların dosyalarıyla uyumluluk bir hedeftir, doğrulanmış bir olgu değildir ([ENGINE.md](ENGINE.tr.md) içindeki “Doğrulananlar ve doğrulanmayanlar” bölümüne bakın).
- Beyan kodu kapsar, çalıştırdığınız modelleri değil: modellerin kendi lisansları vardır.

Motorun başkasının kodunu fazla yakından yeniden ürettiği bir yer bulursanız lütfen bir issue açın; onu yeniden yazacağız.
