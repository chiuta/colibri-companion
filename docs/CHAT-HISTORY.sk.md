# Súbor histórie rozhovorov

História rozhovorov je jeden obyčajný súbor JSON, aby si ho mohli vymieňať Colibri Companion, CartaColibri a ľubovoľný skript. V aplikácii: bočný panel, „História: export / import“.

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

## Pravidlá pre zapisovateľov a čitateľov

- `format` musí byť `colibri-chat-history`; `version` je `1`. Čitateľ odmietne vyššiu verziu.
- Časy sú v sekundách od roku 1970 (UTC). `id` používa iba písmená, číslice, `-` a `_` (najviac 80); všetko ostatné sa vynechá.
- `role` je `user`, `assistant` alebo `system`. Voliteľné polia správy: `reasoning`, `display`, `sources` (zoznam textov), `stopped` (true), `images` (iba adresy URL `data:image/…` a iba pri exporte „s obrázkami“).
- Neznáme polia sa ignorujú, takže ich môžu pridávať aj iné programy.
- Import pridá nové id a nahradí známe id iba vtedy, keď je `updated` v súbore novšie. Rozhovory bez správ sa preskočia.
- Limity pri čítaní: súbor 128 MB, 20 000 rozhovorov, 100 000 správ na rozhovor.

Pustením súboru histórie na okno sa importuje.
