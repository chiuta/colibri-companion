# Ŝanĝoj pri sekureco kaj fortikeco

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Esperanto](CHANGES-SECURITY.eo.md)

Aliaj dokumentoj: [ENGINE.md](ENGINE.eo.md) · [QUICKSTART.md](QUICKSTART.eo.md)

Ĉi tiu paĝo listigas, kion trovis kontraŭula kontrolado de la motoro kaj de `corbul`, kaj kion oni faris pri tio, por ke vi povu juĝi, kiom vi fidu ĉiun funkcion. Ĝi estas listo de riparoj kaj limoj, ne sekureca atestado: nenio ĉi tie estis revizita de triaj personoj.

## Servilo

- **Transejaj petoj.** Petoj, kiuj ŝanĝas staton, kontrolas `Origin` kaj postulas JSON-an `Content-Type`, tiel ke retpaĝo, kiun vi vizitas, ne povas igi vian retumilon sendi datumojn al loka `corbul serve`. Retumiloj estas permesataj nur el la fontoj, kiujn vi listigas per `--cors`.
- **Administraj vojoj.** `/api/create`, `/api/delete`, `/models/load` kaj `/models/unload` postulas la ĉefan ĵetonon. Posedantoj de API-ŝlosiloj povas uzi ilin nur se vi startigas la servilon per `--allow-admin`.
- **Sekretoj ne en la komandlinio.** `--token-file`, `--key-file`, `--receipt-key-file` kaj la variabloj `CORBUL_TOKEN` kaj `CORBUL_MESH_KEY` tenas sekretojn ekster la listo de procezoj. La simplaj `--token`, `--key` kaj `--receipt-key` ankoraŭ funkcias kaj estas videblaj por aliaj uzantoj de la maŝino.
- **Rimedlimoj.** `--max-kv` rifuzas petojn, kies KV-kaŝmemoro estus tro granda (implicite 8g); `--max-heavy` limigas samtempajn petojn de tokenigo, ŝablono kaj kontrolo (implicite 4); la rapidlimoj el `--keys-file` kovras ĉiun vojon, kiu kostas komputadon; la malkodilo de pecaj korpoj estas lineara; `POST /v1/quotes/verify` havas limojn por la grandeco de teksto kaj fontoj.
- **Protokoloj.** La teksto de promptoj ne estas protokolata, krom se oni donas `--log-prompts`; `--no-log` malŝaltas la protokolon.
- **Reta interfaco.** La paĝo mem estas publika (ĝi enhavas neniun sekreton); ĉiu voko, kiun ĝi faras, postulas la ĵetonon.
- **Limo, kiu restas:** la servilo parolas simplan HTTP. Ligu ĝin al `127.0.0.1` (la implicito) aŭ metu TLS antaŭ ĝin.

## Maŝo

- Reciproka HMAC-SHA256-manpremo kun komuna ŝlosilo de almenaŭ 8 signoj, MAC sur ĉiu kadro, limoj por la grandeco de manpremoj kaj kadroj.
- UDP-malkovro estas laŭvola (`--discovery`, `--discovery-port`) kaj la respondoj ne estas pli grandaj ol la sondo, do laboranto ne povas servi kiel plifortigilo.
- **Limo, kiu restas:** la trafiko estas aŭtentigita, sed ne ĉifrita; la ŝlosilo estas komuna por ĉiuj en la maŝo; testita nur en loopback.

## Dosieroj, elŝutoj kaj kunfandoj

- La analizo de GGUF uzas la veran longon de la dosiero (`parse_with_len`); la konstruo de la tokenigilo uzas trie kun limo por la grandeco de pecoj; tranĉitaj kaj difektitaj dosieroj redonas erarojn en la kontraŭulaj testoj.
- Elŝutoj: fiksado de la commit-SHA, grandaj plafonoj, rifuzo de alidirektoj al simpla http, anonima rezerva `wget` (la ĵetono neniam estas donita al ĝi), SHA-256-kontroloj.
- Kunfandoj ne sekvas simbolajn ligilojn kaj rifuzas surskribi eliron krom se oni donas `--overwrite`; formoj kaj intervaloj estas kontrolataj antaŭ skribado.
- Bildmalkodiloj devigas `Limits` antaŭ ol asigni memoron kaj limigas la vastiĝon de deflate; la WAV-legilo havas limojn kontraŭ malamikaj dosieroj.

## Malkodado kaj kontrolado

- Malkodado per gramatiko, regula esprimo kaj JSON-skemo havas laborbuĝetojn; la citaĵ-seruro estas lineara kun limoj kaj raportas `limit_hit`, kiam limo haltigas ĝin.
- Kvitancoj havas grandajn limojn; momentaĵoj povas esti sigelitaj per ŝlosila HMAC; kvitancoj kaj momentaĵoj uzas SHA-256-ĉenojn.
- Ĝustecaj riparoj trovitaj dum la kontrolado: malfreŝaj probabloj post top-k/top-p (nun renormaligitaj), la alinomo `typ_p`, decimalaj komoj en la traktado de nombroj, antaŭrigardaj limoj preter la kunteksto, la grupa poentaro de DeepSeek-V2, ĝusteco de kvantigita aro (`exact_batch`).

## Ne farita aŭ ne kontrolita

- Neniu triapersona revizio, neniu fuzzing-kampanjo preter la kontraŭulaj testoj de la deponejo, neniu penetra testo de `corbul serve`.
- `ToolStream::push` povas reskani sian bufron plurfoje (kvadrate laŭ la longo de la eligo ĝis `--max-tokens`).
- La `GrammarCache` ekzistas, sed la CLI ankoraŭ ne uzas ĝin.
- Dependaj licencoj estis laste kontrolitaj per `cargo-deny` ĉe commit b496ba5.
- La CI-laborfluoj neniam rulis; la kodvojoj por ARM, macOS kaj Windows ne estis ekzekutitaj ĉi tie.
