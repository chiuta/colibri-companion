# Dosiero de babila historio

La babila historio estas unu simpla JSON-dosiero, por ke Colibri Companion, CartaColibri kaj ajna skripto povu interŝanĝi ĝin. En la apo: la flanka breto, “History: export / import”.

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

## Reguloj por skribantoj kaj legantoj

- `format` devas esti `colibri-chat-history`; `version` estas `1`. Leganto rifuzas pli grandan version.
- Tempoj estas sekundoj ekde 1970 (UTC). `id` uzas nur literojn, ciferojn, `-` kaj `_` (ĝis 80); ĉio alia estas forĵetata.
- `role` estas `user`, `assistant` aŭ `system`. Laŭvolaj mesaĝaj kampoj: `reasoning`, `display`, `sources` (listo de tekstoj), `stopped` (true), `images` (nur `data:image/…` URL-oj, kaj nur kiam eksportite “with pictures”).
- Nekonataj kampoj estas ignorataj, do aliaj programoj povas aldoni siajn proprajn.
- Importo aldonas novajn id-ojn kaj anstataŭigas konatan id nur kiam la `updated` de la dosiero estas pli nova. Konversacioj sen mesaĝoj estas preterlasataj.
- Limoj dum legado: dosiero 128 MB, 20 000 konversacioj, 100 000 mesaĝoj por konversacio.

Demeti historian dosieron sur la fenestron importas ĝin.
