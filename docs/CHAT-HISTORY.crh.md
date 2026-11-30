# Söhbet tarihı dosyesi

Söhbet tarihı bir oddiy JSON dosyesidir, Colibri Companion, CartaColibri ve er hangi skript onı almaşa bilsin dep. İlâvede: yan panel, “History: export / import”.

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

## Yazuvcılar ve oquyıcılar içün qaideler

- `format` `colibri-chat-history` olmalı; `version` `1`dir. Oquyıcı daha büyük versiyanı ret eter.
- Vaqıtlar 1970'ten berli sekundlardır (UTC). `id` yalıñız arif, rakam, `-` ve `_` qullana (80'ge qadar); ğayrı er şey taşlana.
- `role` `user`, `assistant` yaki `system`dir. İhtiyariy mesaj saalary: `reasoning`, `display`, `sources` (metinler cedveli), `stopped` (true), `images` (yalıñız `data:image/…` URL'leri, ve yalıñız “resimler ile” ihraç etilgende).
- Bilinmegen saalar ğayrı programlar öz saalarını qoşıp bilsin dep közden qaçırıla.
- İçeri aluv yañı id'ler qoşa ve bilinğen id'ni yalıñız dosyeniñ `updated` değeri daha yañı olğanda almaştıra. Mesajsız söhbetler atlana.
- Oqığanda çeklemeler: dosye 128 MB, 20,000 söhbet, söhbet başına 100,000 mesaj.

Tarih dosyesini pencereniñ üstüne taşlamaq onı içeri ala.
