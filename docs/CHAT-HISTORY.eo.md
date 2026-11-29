# Dosiero de babilhistorio

La babilhistorio estas unu simpla JSON-dosiero, por ke Colibri Companion, CartaColibri kaj ajna skripto povu interŝanĝi ĝin. En la aplikaĵo: la flanka kolumno, «Historio: eksporti / importi».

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

## Reguloj por verkantoj kaj legantoj

- `format` devas esti `colibri-chat-history`; `version` estas `1`. Leganto rifuzas pli grandan version.
- Tempoj estas sekundoj ekde 1970 (UTC). `id` uzas nur literojn, ciferojn, `-` kaj `_` (ĝis 80); ĉio alia estas forĵetata.
- `role` estas `user`, `assistant` aŭ `system`. Laŭvolaj kampoj de mesaĝo: `reasoning`, `display`, `sources` (listo de tekstoj), `stopped` (true), `images` (nur URL-oj `data:image/…`, kaj nur kiam eksportite «kun bildoj»).
- Nekonataj kampoj estas ignorataj, do aliaj programoj povas aldoni siajn proprajn.
- Importado aldonas novajn id kaj anstataŭas konatan id nur kiam `updated` de la dosiero estas pli nova. Konversacioj sen mesaĝoj estas preterlasataj.
- Limoj dum legado: dosiero 128 MB, 20 000 konversacioj, 100 000 mesaĝoj por konversacio.

Treŝovo de historia dosiero sur la fenestron importas ĝin.
