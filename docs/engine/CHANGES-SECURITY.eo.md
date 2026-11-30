# Sekurecaj kaj fortikecaj ŝanĝoj

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · **Esperanto** · [Latina](CHANGES-SECURITY.la.md)

Aliaj dokumentoj: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Ĉi tiu paĝo listigas tion, kio estis trovita per malamika revizio de la motoro kaj de `corbul`, kaj kio estis farita pri tio, por ke vi povu juĝi, kiom fidi funkcion. Ĝi estas listo de riparoj kaj limoj, ne sekureca atestado: nenio ĉi tie estis revizita de triaparta instanco.

## Servilo

- **Transretejaj petoj.** Ŝanĝaj vokoj kontrolas `Origin` kaj postulas JSON-`Content-Type`, do retpaĝo, kiun vi vizitas, ne povas igi vian retumilon sendi al loka `corbul serve`. Retumiloj estas permesataj nur el la devenoj, kiujn vi listigas per `--cors`.
- **Administraj vojoj.** `/api/create`, `/api/delete`, `/models/load` kaj `/models/unload` bezonas la ĉefan ĵetonon. Posedantoj de API-ŝlosiloj povas ilin uzi nur se vi startigas la servilon per `--allow-admin`.
- **Sekretoj ekster la komandlinio.** `--token-file`, `--key-file`, `--receipt-key-file` kaj la variabloj `CORBUL_TOKEN` kaj `CORBUL_MESH_KEY` tenas sekretojn ekster la procezlisto. La simplaj `--token`, `--key` kaj `--receipt-key` ankoraŭ funkcias kaj estas videblaj al aliaj uzantoj de la maŝino.
- **Rimedaj limoj.** `--max-kv` rifuzas petojn, kies KV-kaŝmemoro estus tro granda (defaŭlte 8g); `--max-heavy` limigas samtempajn petojn de tokenizado, ŝablono kaj kontrolo (defaŭlte 4); rapidlimoj el `--keys-file` kovras ĉiun vojon, kiu kostas komputadon; la malkodilo de pecaj korpoj estas lineara; `POST /v1/quotes/verify` havas limojn por tekstaj kaj fontaj grandoj.
- **Protokoloj.** Prompta teksto ne estas protokolata, krom se `--log-prompts` estas donita; `--no-log` malŝaltas la protokolon.
- **Retinterfaco.** La paĝo mem estas publika (ĝi ne tenas sekretojn); ĉiu voko, kiun ĝi faras, bezonas la ĵetonon.
- **Limo, kiu restas:** la servilo parolas simplan HTTP. Ligu ĝin al `127.0.0.1` (la defaŭlto) aŭ metu TLS antaŭ ĝin.

## Maŝo

- Reciproka HMAC-SHA256-manpremo kun komuna ŝlosilo de almenaŭ 8 signoj, MAC sur ĉiu kadro, limoj de grandoj de manpremo kaj kadro.
- UDP-malkovro estas laŭvola (`--discovery`, `--discovery-port`) kaj respondoj ne estas pli grandaj ol la prob-mesaĝo, do laboristo ne povas esti uzata kiel plifortigilo.
- **Limo, kiu restas:** trafiko estas aŭtentigita sed ne ĉifrita; la ŝlosilo estas komuna al ĉiuj en la maŝo; provita nur sur loopback.

## Dosieroj, elŝutoj kaj kunfandoj

- La analizo de GGUF prenas la realan dosierlongon (`parse_with_len`); la konstruo de la tokenizilo uzas trie kun limo de pecgrando; detranĉitaj kaj difektitaj dosieroj redonas erarojn en la malamikaj testoj.
- Elŝutoj: alpinglo de enmeta SHA, grandaj plafonoj, rifuzo de alidirektoj al simpla http, anonima rezerva `wget` (la ĵetono neniam estas pasata al ĝi), kontroloj de SHA-256.
- Kunfandoj ne sekvas simbolajn ligilojn kaj rifuzas surskribi eligon, krom se `--overwrite` estas donita; formoj kaj amplekoj estas kontrolataj antaŭ skribo.
- Bildaj malkodiloj trudas `Limits` antaŭ asignado kaj limigas malkunpremon de deflate; la WAV-legilo havas limojn kontraŭ malamikaj dosieroj.

## Malkodado kaj kontrolo

- Malkodado per gramatiko, regula esprimo kaj JSON-skemo havas laborbuĝetojn; la citaĵ-seruro estas lineara kun limoj kaj raportas `limit_hit`, kiam limo ĝin haltigas.
- Kvitancoj havas grandajn limojn; momentkopioj povas esti sigelitaj per ŝlosita HMAC; kvitancoj kaj momentkopioj uzas SHA-256-ĉenojn.
- Ĝustecaj riparoj trovitaj en revizio: malnovaj probabloj post top-k/top-p (nun renormaligitaj), la kromnomo `typ_p`, decimalaj komoj en pritrakto de nombroj, limoj de lookahead preter la kunteksto, grupa poento de DeepSeek-V2, ekzakteco de kvantigita aro (`exact_batch`).

## Ne farita aŭ ne kontrolita

- Neniu triaparta revizio, neniu fuzz-kampanjo preter la malamikaj testoj de la deponejo, neniu penetra testo de `corbul serve`.
- `ToolStream::push` povas ripete reskani sian bufron (kvadrate laŭ la longo de la eligo ĝis `--max-tokens`).
- La `GrammarCache` ekzistas sed ankoraŭ ne estas uzata de la CLI.
- Licencoj de dependaĵoj estis laste kontrolitaj per `cargo-deny` ĉe la enmeto b496ba5.
- La CI-laborfluoj neniam ruliĝis; la kodvojoj por ARM, macOS kaj Windows ne estis ekzekutitaj ĉi tie.
