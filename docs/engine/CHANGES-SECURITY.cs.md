# Změny v zabezpečení a odolnosti

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Čeština**

Další dokumenty: [ENGINE.md](ENGINE.cs.md) · [QUICKSTART.md](QUICKSTART.cs.md)

Tato stránka uvádí, co odhalila nepřátelská revize enginu a `corbul`, a co se s tím udělalo, abyste mohli posoudit, nakolik funkci důvěřovat. Je to seznam oprav a omezení, ne bezpečnostní certifikace: nic z toho neauditovala třetí strana.

## Server

- **Požadavky z cizích webů.** Volání, která mění stav, kontrolují `Origin` a vyžadují `Content-Type` JSON, takže webová stránka, kterou navštívíte, nemůže přimět váš prohlížeč, aby odeslal data na lokální `corbul serve`. Prohlížečům jsou povoleny jen původy, které uvedete pomocí `--cors`.
- **Správcovské cesty.** `/api/create`, `/api/delete`, `/models/load` a `/models/unload` vyžadují hlavní token. Držitelé klíčů API je smějí používat, jen pokud server spustíte s `--allow-admin`.
- **Tajné údaje mimo příkazový řádek.** `--token-file`, `--key-file`, `--receipt-key-file` a proměnné `CORBUL_TOKEN` a `CORBUL_MESH_KEY` drží tajné údaje mimo seznam procesů. Prosté `--token`, `--key` a `--receipt-key` stále fungují a jsou viditelné ostatním uživatelům počítače.
- **Omezení zdrojů.** `--max-kv` odmítne požadavky, jejichž cache KV by byla příliš velká (výchozí 8g); `--max-heavy` omezuje počet souběžných požadavků na tokenizaci, šablony a ověření (výchozí 4); limity četnosti z `--keys-file` pokrývají každou cestu, která stojí výpočetní výkon; dekodér dělených těl (chunked) je lineární; `POST /v1/quotes/verify` má horní meze velikosti textu a zdrojů.
- **Protokoly.** Text promptů se do protokolu nezapisuje, pokud nezadáte `--log-prompts`; `--no-log` protokol vypne.
- **Webové rozhraní.** Samotná stránka je veřejná (nic tajného neobsahuje); každé volání, které provádí, vyžaduje token.
- **Omezení, které zůstává:** server mluví prostým HTTP. Navažte ho na `127.0.0.1` (výchozí) nebo před něj dejte TLS.

## Mesh

- Vzájemné ověření HMAC-SHA256 pomocí sdíleného klíče o délce alespoň 8 znaků, MAC na každém rámci, horní meze velikosti navázání spojení a rámců.
- Objevování přes UDP je dobrovolné (`--discovery`, `--discovery-port`) a odpovědi nejsou větší než dotaz, takže worker nelze zneužít jako zesilovač.
- **Omezení, které zůstává:** provoz je ověřený, ale není šifrovaný; klíč sdílejí všichni v meshi; vyzkoušeno jen na loopbacku.

## Soubory, stahování a slučování

- Čtení GGUF používá skutečnou délku souboru (`parse_with_len`); tokenizér se staví pomocí trie s horní mezí velikosti kusů; useknuté a poškozené soubory v nepřátelských testech vracejí chyby.
- Stahování: připnutí na SHA commitu, stropy velikosti, odmítnutí přesměrování na prosté http, anonymní záložní `wget` (token se mu nikdy nepředává), kontroly SHA-256.
- Slučování nenásleduje symbolické odkazy a odmítne přepsat výstup, pokud nezadáte `--overwrite`; tvary a rozsahy se kontrolují před zápisem.
- Dekodéry obrázků vynucují `Limits` před alokací paměti a omezují rozbalení deflate; čtečka WAV má limity proti nepřátelským souborům.

## Dekódování a ověřování

- Dekódování podle gramatiky, regulárního výrazu a schématu JSON má rozpočty práce; zámek citací je lineární s horními mezemi a když ho mez zastaví, ohlásí `limit_hit`.
- Stvrzenky mají horní meze velikosti; snímky lze zpečetit klíčovaným HMAC; stvrzenky a snímky používají řetězce SHA-256.
- Opravy správnosti nalezené při revizi: zastaralé pravděpodobnosti po top-k/top-p (nyní znovu normalizované), alias `typ_p`, desetinné čárky při zpracování čísel, meze předhledávání za kontextem, skóre skupin DeepSeek-V2, přesnost kvantizovaných dávek (`exact_batch`).

## Nehotové nebo neověřené

- Žádný audit třetí stranou, žádná fuzzingová kampaň nad rámec nepřátelských testů v repozitáři, žádný penetrační test `corbul serve`.
- `ToolStream::push` může opakovaně prohledávat svůj buffer (kvadraticky vzhledem k délce výstupu až do `--max-tokens`).
- `GrammarCache` existuje, ale příkazový řádek ho zatím nepoužívá.
- Licence závislostí byly naposledy zkontrolovány pomocí `cargo-deny` u commitu b496ba5.
- Workflow CI nikdy neběžely; cesty kódu pro ARM, macOS a Windows se tu nespouštěly.
