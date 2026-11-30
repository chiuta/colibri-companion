# Sürüm yayımlama

Bir sürüm nasıl yapılır (bakımcı için)

1. **Sürüm.** Kök `Cargo.toml` içindeki `version` değerini ve `index.html` içindeki `TAG` değerini yeni numaraya çevirin (örneğin `0.1.0-alpha.15` ve `v0.1.0-alpha.15`), `cargo update -w --offline` çalıştırın, `docs/releases/<tag>.md` ekleyin, commit edip `main`'e gönderin.
2. **Derleme.** O commit üzerindeki `build` ve `engine-ci` çalıştırmalarının yeşil olmasını bekleyin. Ardından `build` iş akışını elle başlatın (Actions, Run workflow) ve etiketi yazın, örneğin `v0.1.0-alpha.15`. Her platformu derler ve bir **taslak** sürüm oluşturur.
3. **Yayımlama.** Taslağı açın, `docs/releases/<tag>.md` dosyasını açıklamaya yapıştırın, pre-release'i işaretleyin ve Publish'e basın. **Taslakta etiket adını değiştirmeyin**: içindeki dosyalar `Cargo.toml` içindeki sürüm olarak derlendi ve farklı bir etiket, sürüm bir şey söylerken programın başka bir sürüm bildirmesine yol açar (böylece güncelleme denetimi sonsuza dek bir güncelleme sunar). İş akışı, zaten başka bir commit'i gösteren bir etiketi reddeder.

## Bir numara yanlışlıkla yayımlandıysa

Yeniden kullanmayın. O sürümü ve etiketini elle silin ve sonraki numarayı yayımlayın.

## Sürümü asla elle oluşturmayın

`build` iş akışı taslağı, her dosya ekli olarak kendisi oluşturur. Aynı etiketle elle yapılmış bir sürüm (taslak bile olsa) boştur ve bu son adımın başarısız olmasına yol açar. Olursa: boş sürümü silin (etiketi koruyun) ve build çalıştırmasında **Re-run failed jobs** kullanın.
