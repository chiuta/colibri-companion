# Plik historii czatu

Historia czatu to jeden zwykły plik JSON, dzięki któremu Colibri Companion, CartaColibri i dowolny skrypt mogą ją wymieniać. W aplikacji: panel boczny, „Historia: eksport / import”.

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

## Zasady dla zapisujących i odczytujących

- `format` musi mieć wartość `colibri-chat-history`; `version` to `1`. Czytnik odrzuca większą wersję.
- Czasy podawane są w sekundach od 1970 roku (UTC). `id` zawiera wyłącznie litery, cyfry, `-` i `_` (do 80 znaków); wszystko inne jest usuwane.
- `role` to `user`, `assistant` lub `system`. Opcjonalne pola wiadomości: `reasoning`, `display`, `sources` (lista tekstów), `stopped` (true), `images` (tylko adresy URL `data:image/…` i tylko wtedy, gdy eksport wykonano „z obrazami”).
- Nieznane pola są ignorowane, więc inne programy mogą dodawać własne.
- Import dodaje nowe identyfikatory `id` i zastępuje znany `id` tylko wtedy, gdy `updated` w pliku jest nowsze. Rozmowy bez wiadomości są pomijane.
- Limity przy odczycie: plik 128 MB, 20 000 rozmów, 100 000 wiadomości na rozmowę.

Upuszczenie pliku historii na okno importuje go.
