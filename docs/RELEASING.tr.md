# Sürüm yayımlama

Bir sürüm nasıl yapılır (bakımcı için)

1. **Sürüm.** Kök `Cargo.toml` içindeki `version` değerini ve `index.html` içindeki `TAG` değerini yeni numaraya çevirin (örneğin `0.1.0-alpha.15` ve `v0.1.0-alpha.15`), `cargo update -w --offline` çalıştırın, `docs/releases/<tag>.md` ekleyin, işleyin (commit) ve `main`'e gönderin (push).
2. **Derleme.** O işlemedeki `build` ve `engine-ci` çalıştırmalarının yeşil olmasını bekleyin. Sonra `build` iş akışını elle başlatın (Actions, Run workflow) ve etiketi yazın, örneğin `v0.1.0-alpha.15`. Her platformu derler ve bir **taslak** sürüm oluşturur.
3. **Yayımlama.** Taslağı açın, `docs/releases/<tag>.md` içeriğini açıklamaya yapıştırın, ön sürümü (pre-release) işaretleyin ve Publish'e basın. **Taslaktaki etiket adını değiştirmeyin**: içindeki dosyalar `Cargo.toml`'daki sürüm olarak derlendi ve farklı bir etiket, sürüm başka bir şey söylerken programın bir sürüm bildirmesine yol açar (böylece güncelleme denetimi sonsuza dek bir güncelleme önerir). İş akışı, zaten başka bir işlemeyi işaret eden bir etiketi reddeder.

## Bir numara yanlışlıkla yayımlandıysa

Onu yeniden kullanmayın. O sürümü ve etiketini elle silin ve sonraki numarayı yayımlayın.

## Sürümü asla elle oluşturmayın

`build` iş akışı taslağı, eklenmiş her dosyayla birlikte kendisi oluşturur. Aynı etiketle elle yapılmış bir sürüm (taslak olsa bile) boştur ve o son adımın başarısız olmasına yol açar. Böyle olursa: boş sürümü silin (etiketi tutun) ve build çalıştırmasında **Re-run failed jobs** seçeneğini kullanın.
