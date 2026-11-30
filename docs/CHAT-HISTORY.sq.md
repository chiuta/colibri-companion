# Skedari i historikut të bisedave

Historiku i bisedave është një skedar i vetëm JSON i thjeshtë, që Colibri Companion, CartaColibri dhe çdo skript të mund ta shkëmbejnë. Në aplikacion: shiriti anësor, “History: export / import”.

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

## Rregullat për shkruesit dhe lexuesit

- `format` duhet të jetë `colibri-chat-history`; `version` është `1`. Një lexues refuzon një version më të madh.
- Kohët janë sekonda nga viti 1970 (UTC). `id` përdor vetëm shkronja, shifra, `-` dhe `_` (deri në 80); çdo gjë tjetër hiqet.
- `role` është `user`, `assistant` ose `system`. Fushat opsionale të mesazhit: `reasoning`, `display`, `sources` (listë tekstesh), `stopped` (true), `images` (vetëm URL `data:image/…`, dhe vetëm kur eksportohet “with pictures”).
- Fushat e panjohura injorohen, kështu programet e tjera mund të shtojnë të vetat.
- Importimi shton id të reja dhe zëvendëson një id të njohur vetëm kur `updated` i skedarit është më i ri. Bisedat pa mesazhe anashkalohen.
- Kufijtë gjatë leximit: skedari 128 MB, 20,000 biseda, 100,000 mesazhe për bisedë.

Hedhja e një skedari historiku mbi dritare e importon.
