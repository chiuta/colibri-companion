# Sohbet tarihı faylı

Sohbet tarihı bir adiy JSON faylı, şuña köre Colibri Companion, CartaColibri ve er skript onı almaşa bile. Programmada: yan panel, “History: export / import”.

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

## Yazğanlar ve oqığanlar içün qaidelerı

- `format` `colibri-chat-history` olmaq kerek; `version` `1`. Oquvcı daa büyük versiyanı red ete.
- Vaqıtlar 1970’ten berli saniyeler (UTC). `id` yalñız arif, rakam, `-` ve `_` qullana (80’ge qadar); qalğanı taşlana.
- `role` `user`, `assistant` yaki `system`. İhtiyarî mektub alanları: `reasoning`, `display`, `sources` (metinler listesi), `stopped` (true), `images` (yalñız `data:image/…` URL’leri, ve yalñız “resimler ile” ihraç etilgende).
- Belgisiz alanlar ğayrıetibar etile, şuña köre başqa programmalar öz alanlarını qoşabile.
- İthal yañı id’lerni qoşa ve belli id’ni yalñız faylnıñ `updated` yañıraq olğanda deñiştire. Mektubsız sohbetler taşlana.
- Oqığanda sıñırlar: fayl 128 MB, 20 000 sohbet, er sohbette 100 000 mektub.

Tarih faylını pencereğe sürüklesañız, ithal etile.
