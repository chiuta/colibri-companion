# Paruvipa pala siguranca thaj zor

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · **Romani čhib** · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · [Latina](CHANGES-SECURITY.la.md)

Aver dokumenti: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Kaja phurd ginavel so sas arakhlo le adversarial review le motorkako thaj le `corbul`-eskoro, thaj so sas kerdo pala lende, te šaj te ćhines kobor šaj te pačas jekh funkcia. Si jekh lista le ladžaripengiri thaj le limitenge, na jekh certifikato le sigurancake: khanči adaj na sas auditime katar jekh trito rig.

## Serveri

- **Cross-site mangipa.** E akharipa save paruven o state dikhen `Origin` thaj mangen jekh JSON `Content-Type`, aleske jekh web phurd save dikhes na šaj te kerel tiro browser te bičhalel post ke jekh lokalo `corbul serve`. E browseri si mukle numa katar e origini save ćhives le `--cors`.
- **Admin drumura.** `/api/create`, `/api/delete`, `/models/load` thaj `/models/unload` kamen o master token. E API-key-oskere len šaj te folosinen len numa te startines o serveri le `--allow-admin`.
- **Secretura avri katar e komanda.** `--token-file`, `--key-file`, `--receipt-key-file` thaj e variabli `CORBUL_TOKEN` thaj `CORBUL_MESH_KEY` ačhaven e secreturen avri katar e process lista. E sade `--token`, `--key` thaj `--receipt-key` kerenbuti ni akana thaj si dikhle le avere folosinitorenge le mašinaki.
- **Limiti pala resursi.** `--max-kv` odhivel e mangipa save lengo KV cache ka avel but baro (kana na ginavel khanči 8g); `--max-heavy` ćhinel e jekhetane tokenize, template thaj verify mangipa (kana na ginavel khanči 4); e rate limit-a katar `--keys-file` phanden sako drom save kerel kalkulacia; o chunked-body dekoderi si linearo; `POST /v1/quotes/verify` si le tavana pala o baripa le lilvaresko thaj le sursengoro.
- **Logura.** O lilvaro le prompt-esko na ramolpe te na del pes `--log-prompts`; `--no-log` ćhivel o log avri.
- **Web interfaso.** E phurd korkori si publiko (na ačhavel secretura); sako akharipe save kerel mangel o token.
- **Limita save ačhel:** o serveri vorbil sade HTTP. Phandel les ke `127.0.0.1` (kana na ginavel khanči) vaj čhiv TLS angla leste.

## Mesh

- Mutual HMAC-SHA256 handshake le jekh shared key katar 8 semne vaj maj but, jekh MAC pe sako frame, tavana pe handshake thaj frame baripa.
- E UDP discovery si opt-in (`--discovery`, `--discovery-port`) thaj e rezpoze na si maj bare sar e probe, aleske jekh worker na šaj te folosinelpe sar amplifier.
- **Limita save ačhel:** o trafik si autentifikuime ali na kriptime; o key si shared katar sako ande mesh; probime numa pe loopback.

## Fișierura, telejaribe thaj merge-ura

- O GGUF parsing lel e ćaći lungimos le fișierosko (`parse_with_len`); o tokenizer kerelpe le jekh trie le tavasa pe e baripa le kotorengoro; e phagle thaj xasarde fișierura den greši ande e adversarial testi.
- Telejaribe: commit-SHA pinning, tavana pe baripa, odhivipe le redirecturengoro ke sade http, anonimo `wget` fall-back (o token ni kana na džal ke lo), SHA-256 dikhiben.
- E merge-ura na džan pala symlink-i thaj na kerenpe pe jekh output te na del pes `--overwrite`; e formi thaj e intervali si dikhle angla o ramipe.
- E dekoderi le fotografiengere kamen `Limits` angla te alokinen thaj ćhinen e deflate bariben; o WAV reader si le limite pala dušmane fișierura.

## Decoding thaj verifikacia

- O decoding le grammar, regular-expression thaj JSON-schema si le buti budgets; o quote lock si linearo le tavasa thaj phenel `limit_hit` kana jekh tavano ačhavel les.
- E receipt-ura si le tavana pe baripa; e snapshot-ura šaj te si phandle le jekh keyed HMAC; e receipt-ura thaj e snapshot-ura folosinen SHA-256 lanci.
- Ladžaripa le ćaćipaske arakhle ando review: phurde probabilitati pala top-k/top-p (akana normalizime pale), o alias `typ_p`, e decimale kome ande numere, lookahead limiti pašal o context, DeepSeek-V2 group score, kvantizime batch exactness (`exact_batch`).

## So na si kerdo vaj na si verifikuime

- Bi trito rigako audit, bi fuzzing kampania pašal e adversarial testi le repozitoriosko, bi penetration test le `corbul serve`.
- `ToolStream::push` šaj te ćel pale o buffer but vari (kvadratiko ande e lungimos le output dži ke `--max-tokens`).
- O `GrammarCache` si, ali na si folosime le CLI dži akana.
- E licenci le dependenciengere sas dikhle palutni vari le `cargo-deny` pe commit b496ba5.
- E CI workflow-ura ni kana na ćelde; e ARM, macOS thaj Windows kodo drumura na sas ćelde adaj.
