# Sohbet geçmişi dosyası

Sohbet geçmişi tek bir düz JSON dosyasıdır; böylece Colibri Companion, CartaColibri ve herhangi bir betik bunu birbirleriyle değiş tokuş edebilir. Uygulamada: kenar çubuğu, “Geçmiş: dışa / içe aktar”.

```json
{
  "format": "colibri-chat-history",
  "version": 1,
  "app": "colibri-companion",
  "exported": 1790000000,
  "conversations": [
    {
      "id": "c1790000000-000000001",
      "title": "…",
      "created": 1790000000,
      "updated": 1790000500,
      "messages": [
        { "role": "user", "content": "…" },
        { "role": "assistant", "content": "…", "reasoning": "…", "sources": ["…"] }
      ]
    }
  ]
}
```

## Yazanlar ve okuyanlar için kurallar

- `format`, `colibri-chat-history` olmalıdır; `version` `1`'dir. Okuyucu daha büyük bir sürümü reddeder.
- Zamanlar 1970'ten bu yana geçen saniyelerdir (UTC). `id` yalnızca harf, rakam, `-` ve `_` kullanır (en çok 80); başka her şey atılır.
- `role`, `user`, `assistant` veya `system` olur. İsteğe bağlı ileti alanları: `reasoning`, `display`, `sources` (metin listesi), `stopped` (true), `images` (yalnızca `data:image/…` URL'leri ve yalnızca “resimlerle” dışa aktarıldığında).
- Bilinmeyen alanlar yok sayılır; böylece başka programlar kendi alanlarını ekleyebilir.
- İçe aktarma yeni kimlikler (id) ekler ve bilinen bir kimliği yalnızca dosyadaki `updated` daha yeniyse değiştirir. İletisiz sohbetler atlanır.
- Okurken sınırlar: dosya 128 MB, 20.000 sohbet, sohbet başına 100.000 ileti.

Bir geçmiş dosyasını pencereye bırakmak onu içe aktarır.
