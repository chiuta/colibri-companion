# Fišieri le istorijako le chatosko

I istorija le chatosko si jekh JSON fišieri uje, vaš kodo Colibri Companion, CartaColibri thaj sako skript te šaj te del la maškar pende. Ande aplikacija: o rig, „Istorija: export / import”.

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

## Regule vaš kola so ramon thaj kola so genen

- `format` mešarel te ovel `colibri-chat-history`; `version` si `1`. Jekh genči-program ni lel jekh maj bari version.
- O vakti si sekunde katar 1970 (UTC). `id` hasnisarel numa lila, cifre, `-` thaj `_` (dži ko 80); sa aver čhivel pe avri.
- `role` si `user`, `assistant` vaj `system`. Opcionale thana le mesažoskere: `reasoning`, `display`, `sources` (lista le tekstongiri), `stopped` (true), `images` (numa URL-urja `data:image/…`, thaj numa kana si exportisarde „le slikenca”).
- E thana so naj pindžarde si na dikhle, vaš kodo aver programe šaj te thon peskere.
- O importipen thol nevo id thaj ćhivel pe jekh id so si pindžardo numa kana o `updated` le fišierosko si maj nevo. E vakeripena bi mesažura si na dikhle.
- Limiturja kana genel: fišieri 128 MB, 20.000 vakeripena, 100.000 mesažura vaš sako vakeripen.

Te ćhives jekh fišieri le istorijako upro prozori, importil pe.
