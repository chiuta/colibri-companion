# Mutationes securitatis et robustitatis

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · [Українська](CHANGES-SECURITY.uk.md) · [Romani čhib](CHANGES-SECURITY.rmy.md) · [Türkçe](CHANGES-SECURITY.tr.md) · [Qırımtatarca](CHANGES-SECURITY.crh.md) · [Русский](CHANGES-SECURITY.ru.md) · [Српски](CHANGES-SECURITY.sr.md) · [Slovenčina](CHANGES-SECURITY.sk.md) · [Български](CHANGES-SECURITY.bg.md) · [Hrvatski](CHANGES-SECURITY.hr.md) · [Ελληνικά](CHANGES-SECURITY.el.md) · [ייִדיש](CHANGES-SECURITY.yi.md) · [Čeština](CHANGES-SECURITY.cs.md) · [Polski](CHANGES-SECURITY.pl.md) · [Հայերեն](CHANGES-SECURITY.hy.md) · [Русиньскый язык](CHANGES-SECURITY.rue.md) · [Shqip](CHANGES-SECURITY.sq.md) · [Македонски](CHANGES-SECURITY.mk.md) · [Esperanto](CHANGES-SECURITY.eo.md) · **Latina**

Alia documenta: [ENGINE.md](ENGINE.md) · [QUICKSTART.md](QUICKSTART.md)

Haec pagina enumerat quid per recognitionem adversariam motoris et `corbul` inventum sit, et quid inde actum, ut iudicare possis quantum functioni fidendum sit. Est index emendationum et limitum, non certificatio securitatis: nihil hic a tertia parte auditum est.

## Servitor

- **Petitiones inter-situs.** Vocationes statum mutantes `Origin` inspiciunt et `Content-Type` JSON requirunt, ita ut pagina interretialis quam visitas navigatrum tuum ad `corbul serve` locale post facere non possit. Navigatra solum ex originibus quas per `--cors` enumeras permittuntur.
- **Viae administrationis.** `/api/create`, `/api/delete`, `/models/load` et `/models/unload` tokenum magistrum requirunt. Possessores clavium API iis uti possunt solum si servitorem cum `--allow-admin` incipis.
- **Secreta extra lineam mandati.** `--token-file`, `--key-file`, `--receipt-key-file` et variabiles `CORBUL_TOKEN` et `CORBUL_MESH_KEY` secreta ex indice processuum seponunt. `--token`, `--key` et `--receipt-key` simplices adhuc operantur et aliis usoribus machinae visibiles sunt.
- **Limites facultatum.** `--max-kv` petitiones recusat quarum cache KV nimis magna esset (praesumptum 8g); `--max-heavy` petitiones tokenize, template et verify concurrentes limitat (praesumptum 4); limites frequentiae ex `--keys-file` omnem viam quae computationem constat tegunt; decodificator corporis chunked linearis est; `POST /v1/quotes/verify` limites in magnitudinibus textus et fontium habet.
- **Acta.** Textus promptorum non in acta scribitur nisi `--log-prompts` datur; `--no-log` acta exstinguit.
- **Interfacies interretialis.** Ipsa pagina publica est (nulla secreta tenet); omnis vocatio quam facit tokenum requirit.
- **Limes qui manet:** servitor HTTP simplex loquitur. Eum ad `127.0.0.1` liga (praesumptum) vel TLS ante eum pone.

## Mesh

- Handshake HMAC-SHA256 mutuum cum clave communi saltem 8 characterum, MAC in omni quadro, limites in magnitudinibus handshake et quadrorum.
- Detectio UDP opt-in est (`--discovery`, `--discovery-port`) et responsa non maiora sunt quam sonda, ita ut operarius ut amplificator adhiberi non possit.
- **Limes qui manet:** commercium authenticatum est sed non encryptum; clavis ab omnibus in mesh communicatur; solum in loopback probatum.

## Fasciculi, depositiones et confusiones

- Parsing GGUF veram longitudinem fasciculi accipit (`parse_with_len`); constructio tokenizeris trie cum limite magnitudinis frustuli adhibet; fasciculi truncati et corrupti in probationibus adversariis errores reddunt.
- Depositiones: fixio commit-SHA, culmina magnitudinis, recusatio redirectionum ad http simplex, receptus `wget` anonymus (tokenum ei numquam traditur), inspectiones SHA-256.
- Confusiones symlinks non sequuntur et scriptionem outputus supra scribere recusant nisi `--overwrite` datur; formae et ambitus ante scribendum inspiciuntur.
- Decodificatores imaginum `Limits` ante allocationem exigunt et expansionem deflate limitant; lector WAV limites fasciculorum hostilium habet.

## Decodificatio et verificatio

- Decodificatio grammaticae, expressionum regularium et schematis JSON rationes operis habet; quote lock linearis est cum limitibus et `limit_hit` refert cum limes eum sistit.
- Apochae limites magnitudinis habent; instantanea sigillari possunt cum HMAC clavi; apochae et instantanea catenis SHA-256 utuntur.
- Correctiones correctionis in recognitione inventae: probabilitates obsoletae post top-k/top-p (nunc renormalizatae), alias `typ_p`, commata decimalia in tractatione numerorum, limites lookahead ultra contextum, score gregis DeepSeek-V2, exactitudo batch quantisati (`exact_batch`).

## Non facta vel non verificata

- Nulla auditio tertiae partis, nulla expeditio fuzzing ultra probationes adversarias repositorii, nulla probatio penetrationis `corbul serve`.
- `ToolStream::push` bufferam suam saepe iterum perlustrare potest (quadraticum in longitudine outputus usque ad `--max-tokens`).
- `GrammarCache` exstat sed a CLI nondum adhibetur.
- Licentiae dependentiarum ultimo cum `cargo-deny` ad commit b496ba5 inspectae sunt.
- Fluxus CI numquam cucurrerunt; itinera codicis ARM, macOS et Windows hic non exsecuta sunt.
