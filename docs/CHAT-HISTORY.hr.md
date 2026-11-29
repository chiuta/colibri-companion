# Datoteka povijesti razgovora

Povijest razgovora jedna je obična JSON datoteka, kako bi je Colibri Companion, CartaColibri i bilo koja skripta mogli razmjenjivati. U aplikaciji: bočna traka, „Povijest: izvoz / uvoz“.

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

## Pravila za pisce i čitače

- `format` mora biti `colibri-chat-history`; `version` je `1`. Čitač odbija veću inačicu.
- Vremena su sekunde od 1970. (UTC). `id` koristi samo slova, znamenke, `-` i `_` (do 80); sve ostalo se odbacuje.
- `role` je `user`, `assistant` ili `system`. Neobvezna polja poruke: `reasoning`, `display`, `sources` (popis tekstova), `stopped` (true), `images` (samo URL-ovi `data:image/…`, i to samo kad se izvozi „sa slikama“).
- Nepoznata polja se zanemaruju, pa drugi programi mogu dodati vlastita.
- Uvoz dodaje nove id-ove, a poznati id zamjenjuje samo kad je `updated` u datoteci noviji. Razgovori bez poruka preskaču se.
- Ograničenja pri čitanju: datoteka 128 MB, 20 000 razgovora, 100 000 poruka po razgovoru.

Povlačenjem datoteke povijesti na prozor uvozi se.
