# Fasciculus historiae colloquiorum

Historia colloquiorum est unus fasciculus JSON simplex, ut Colibri Companion, CartaColibri et quodvis scriptum eam permutare possint. In applicatione: latus, «History: export / import».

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

## Regulae pro scriptoribus et lectoribus

- `format` esse debet `colibri-chat-history`; `version` est `1`. Lector versionem maiorem recusat.
- Tempora sunt secunda ab anno 1970 (UTC). `id` solum litteris, digitis, `-` et `_` utitur (ad 80); cetera omittuntur.
- `role` est `user`, `assistant` vel `system`. Campi nuntii optionales: `reasoning`, `display`, `sources` (index textuum), `stopped` (true), `images` (solum URL `data:image/…`, et solum cum «cum imaginibus» exportantur).
- Campi ignoti ignorantur, itaque alia programmata suos addere possunt.
- Importatio novos id addit et id notum solum substituit cum `updated` fasciculi recentior est. Colloquia sine nuntiis praetermittuntur.
- Limites in lectione: fasciculus 128 MB, 20,000 colloquia, 100,000 nuntii per colloquium.

Fasciculum historiae in fenestram trahere eum importat.
