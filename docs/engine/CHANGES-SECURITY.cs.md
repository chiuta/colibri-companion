# Změny v bezpečnosti a robustnosti

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · **Čeština** · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Další dokumenty: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Tato stránka uvádí, co zjistila útočná revize enginu a `corbul`, a co se s tím udělalo, abyste mohli posoudit, nakolik funkci důvěřovat. Je to seznam oprav a omezení, ne bezpečnostní certifikace: nic z toho neauditovala třetí strana.

## Server

- **Požadavky napříč weby.** Volání měnící stav kontrolují `Origin` a vyžadují JSON `Content-Type`, takže webová stránka, kterou navštívíte, nemůže přimět váš prohlížeč k odeslání požadavku na místní `corbul serve`. Prohlížeče jsou povoleny jen z původů, které uvedete pomocí `--cors`.
- **Administrátorské routy.** `/api/create`, `/api/delete`, `/models/load` a `/models/unload` vyžadují hlavní token. Držitelé klíčů API je mohou používat, jen pokud server spustíte s `--allow-admin`.
- **Tajné údaje mimo příkazovou řádku.** `--token-file`, `--key-file`, `--receipt-key-file` a proměnné `CORBUL_TOKEN` a `CORBUL_MESH_KEY` udržují tajné údaje mimo seznam procesů. Prosté `--token`, `--key` a `--receipt-key` stále fungují a jsou viditelné ostatním uživatelům stroje.
- **Limity zdrojů.** `--max-kv` odmítne požadavky, jejichž cache KV by byla příliš velká (výchozí 8g); `--max-heavy` omezuje souběžné požadavky tokenize, template a verify (výchozí 4); limity četnosti z `--keys-file` pokrývají každou routu, která stojí výpočet; dekodér chunked těla je lineární; `POST /v1/quotes/verify` má stropy na velikost textu a zdrojů.
- **Logy.** Text promptů se nelogují, pokud není zadáno `--log-prompts`; `--no-log` log vypne.
- **Webové rozhraní.** Samotná stránka je veřejná (neobsahuje žádná tajemství); každé její volání vyžaduje token.
- **Zbývající omezení:** server mluví prostým HTTP. Navažte ho na `127.0.0.1` (výchozí) nebo před něj dejte TLS.

## Mesh

- Vzájemný handshake HMAC-SHA256 se sdíleným klíčem o délce alespoň 8 znaků, MAC na každém rámci, stropy na velikosti handshaku a rámců.
- Objevování přes UDP je opt-in (`--discovery`, `--discovery-port`) a odpovědi nejsou větší než sonda, takže worker nelze zneužít jako zesilovač.
- **Zbývající omezení:** provoz je ověřený, ale nešifrovaný; klíč sdílejí všichni v meshi; testováno jen na loopbacku.

## Soubory, stahování a slučování

- Parsování GGUF bere skutečnou délku souboru (`parse_with_len`); konstrukce tokenizéru používá trie se stropem na velikost částí; useknuté a poškozené soubory vracejí v útočných testech chyby.
- Stahování: připnutí na SHA commitu, stropy velikosti, odmítnutí přesměrování na prosté http, záložní anonymní `wget` (token se mu nikdy nepředává), kontroly SHA-256.
- Slučování nenásleduje symbolické odkazy a odmítne přepsat výstup, pokud není zadáno `--overwrite`; tvary a rozsahy se před zápisem kontrolují.
- Dekodéry obrázků vynucují `Limits` před alokací a omezují expanzi deflate; čtečka WAV má limity proti nepřátelským souborům.

## Dekódování a ověřování

- Dekódování podle gramatiky, regulárního výrazu a schématu JSON má rozpočty práce; zámek citací je lineární se stropy a hlásí `limit_hit`, když ho strop zastaví.
- Potvrzení mají stropy velikosti; snímky lze zapečetit klíčovaným HMAC; potvrzení a snímky používají řetězce SHA-256.
- Opravy správnosti nalezené při revizi: zastaralé pravděpodobnosti po top-k/top-p (nyní znovu normalizovány), alias `typ_p`, desetinné čárky při zpracování čísel, meze lookahead za kontextem, skóre skupin DeepSeek-V2, přesnost kvantizovaných dávek (`exact_batch`).

## Neprovedeno nebo neověřeno

- Žádný audit třetí stranou, žádná fuzzingová kampaň nad rámec útočných testů repozitáře, žádný penetrační test `corbul serve`.
- `ToolStream::push` může svůj buffer opakovaně přeskenovat (kvadraticky vzhledem k délce výstupu až do `--max-tokens`).
- `GrammarCache` existuje, ale CLI ho zatím nepoužívá.
- Licence závislostí byly naposledy zkontrolovány pomocí `cargo-deny` u commitu b496ba5.
- Workflow CI nikdy neběhla; cesty kódu pro ARM, macOS a Windows tu nebyly spuštěny.
