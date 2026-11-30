# File le istorijako le chat-osko

O istorija le chat-osko si jekh plain JSON file, aj Colibri Companion, CartaColibri thaj sa script te šaj te del les jekh avereske. Ando app: o sidebar, „History: export / import”.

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

## Pravilurja vaś e pišinde thaj e citinde

- `format` si `colibri-chat-history`; `version` si `1`. Jekh reader na primil jekh majbaro version.
- E vaxtura si sekundurja katar 1970 (UTC). `id` isteminel samo lilavurja, cifre, `-` thaj `_` (dži ko 80); sa aver si thovdo avri.
- `role` si `user`, `assistant` vaj `system`. Opcionalne ćheta ando mesaj: `reasoning`, `display`, `sources` (lista le textongi), `stopped` (true), `images` (samo `data:image/…` URL-urja, thaj samo kana si eksportuime „le pozeja”).
- E na-džandine ćheta si na dikhle, aj e avere programurja šaj te thon pengere.
- O import thol nevo id-urja thaj paruvel jekh džando id samo kana o `updated` le file-osko si majnevo. E vorbi bi mesajurja si nakhade.
- Limiturja kana citines: file 128 MB, 20,000 vorbi, 100,000 mesajurja pe vorba.

Te mukhes jekh istorija file pe o fereastra, importil pes.
