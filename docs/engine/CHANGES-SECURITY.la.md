# Mutationes ad securitatem et firmitatem

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Latina**

Alia documenta: [ENGINE.md](ENGINE.la.md) · [QUICKSTART.md](QUICKSTART.la.md)

Haec pagina recenset quid recognitione adversaria machinae et `corbul` repertum sit et quid de eo actum sit, ut iudicare possis quantum facultati fidendum sit. Index est emendationum et limitum, non testimonium securitatis: nihil hic ab tertia parte examinatum est.

## Servitor

- **Petitiones inter loca.** Vocationes quae statum mutant `Origin` verificant et `Content-Type` JSON requirunt, ita ut pagina interretialis quam visitas navigatrum tuum cogere non possit ut ad `corbul serve` localem mittat. Navigatra solum ex originibus quas per `--cors` recensuisti admittuntur.
- **Viae administrationis.** `/api/create`, `/api/delete`, `/models/load` et `/models/unload` indicium principale requirunt. Possessores clavium API eis uti possunt solum si servitorem cum `--allow-admin` incipis.
- **Secreta extra lineam imperativam.** `--token-file`, `--key-file`, `--receipt-key-file` et variabiles `CORBUL_TOKEN` et `CORBUL_MESH_KEY` secreta ex indice processuum removent. `--token`, `--key` et `--receipt-key` simplices adhuc operantur et aliis usoribus machinae visibiles sunt.
- **Limites facultatum.** `--max-kv` petitiones recusat quarum cella KV nimis magna esset (ex defectu 8g); `--max-heavy` petitiones simul currentes tokenizandi, formularum et verificandi circumscribit (ex defectu 4); limites frequentiae ex `--keys-file` omnem viam quae computationem postulat comprehendunt; decoder corporum per partes missorum linearis est; `POST /v1/quotes/verify` limites magnitudinis textus et fontium habet.
- **Diaria.** Textus suggesti non in diario scribitur nisi `--log-prompts` datur; `--no-log` diarium exstinguit.
- **Facies interretialis.** Pagina ipsa publica est (nulla secreta continet); omnis vocatio quam facit indicium requirit.
- **Limes qui manet:** servitor HTTP simplici loquitur. Eum ad `127.0.0.1` liga (ex defectu) vel TLS ante eum pone.

## Reticulum (mesh)

- Salutatio mutua HMAC-SHA256 cum clave communi minimum octo litterarum, MAC in omni tabula, limites magnitudinum salutationis et tabularum.
- Inventio UDP ex voluntate est (`--discovery`, `--discovery-port`) et responsa non maiora sunt quam sonda, ita ut operarius ut amplificator adhiberi non possit.
- **Limes qui manet:** commercium authenticum est sed non cryptatum; clavis ab omnibus in reticulo communis est; in loopback solo probatum.

## Fasciculi, depositiones et mixturae

- Analysis GGUF veram longitudinem fasciculi accipit (`parse_with_len`); constructio tokenizatoris trie cum limite magnitudinis fragmentorum utitur; fasciculi truncati et corrupti in probationibus adversariis errores reddunt.
- Depositiones: pactio SHA commissionis, limites magnitudinis, recusatio redirectionum ad http simplex, `wget` anonymum ut subsidium (indicium numquam ei traditur), verificationes SHA-256.
- Mixturae nexus symbolicos non sequuntur et exitum non superscribunt nisi `--overwrite` datur; formae et ambitus ante scribendum verificantur.
- Decoders imaginum `Limits` ante allocationem exigunt et expansionem deflate circumscribunt; lector WAV limites contra fasciculos hostiles habet.

## Decodificatio et verificatio

- Decodificatio per grammaticam, expressionem regularem et schema JSON budgeta operis habet; clausura citationum linearis est cum limitibus et `limit_hit` nuntiat cum limes eam sistit.
- Apochae limites magnitudinis habent; imagines status clave HMAC signari possunt; apochae et imagines status catenis SHA-256 utuntur.
- Emendationes correctionis in recognitione repertae: probabilitates obsoletae post top-k/top-p (nunc renormalizatae), alias `typ_p`, commata decimalia in tractatione numerorum, limites prospectus ultra contextum, aestimatio gregis in DeepSeek-V2, exactitudo coacervationis quantizatae (`exact_batch`).

## Non factum vel non verificatum

- Nulla recognitio tertiae partis, nulla expeditio fuzzing praeter probationes adversarias repositorii, nulla probatio penetrationis `corbul serve`.
- `ToolStream::push` bufferam suam saepe iterum perscrutari potest (quadraticum in longitudine exitus usque ad `--max-tokens`).
- `GrammarCache` exstat sed a CLI nondum adhibetur.
- Licentiae dependentiarum ultimo cum `cargo-deny` ad commissionem b496ba5 verificatae sunt.
- Fluxus operis CI numquam cucurrerunt; viae codicis ARM, macOS et Windows hic non exsecutae sunt.
