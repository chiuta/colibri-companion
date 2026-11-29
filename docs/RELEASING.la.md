# Emissio

Quomodo emissio fiat (pro curatore)

1. **Versio.** `version` in `Cargo.toml` radicis et `TAG` in `index.html` ad numerum novum muta (exempli gratia `0.1.0-alpha.15` et `v0.1.0-alpha.15`), `cargo update -w --offline` curre, `docs/releases/<tag>.md` adde, committe et in `main` impelle.
2. **Constructio.** Exspecta dum cursus `build` et `engine-ci` in illo commisso virides sunt. Deinde workflow `build` manu incipe (Actions, Run workflow) et tag scribe, exempli gratia `v0.1.0-alpha.15`. Omnia suggesta construit et emissionem **schedam** (draft) creat.
3. **Publicatio.** Schedam aperi, `docs/releases/<tag>.md` in descriptionem inice, signa pre-release et preme Publish. **Nomen tag in scheda ne mutes**: fasciculi intus ut versio in `Cargo.toml` constructi sunt, et tag diversum facit ut programma unam versionem referat dum emissio aliam dicit (itaque verificatio renovationis in perpetuum renovationem offert). Workflow tag recusat qui iam ad aliud commissum ostendit.

## Si numerus errore publicatus est

Eum ne reutaris. Emissionem illam et tag eius manu dele et numerum proximum publica.

## Emissionem numquam manu crea

Workflow `build` ipse schedam creat, cum omnibus fasciculis adiunctis. Emissio manu facta cum eodem tag (etiam scheda) vacua est et gradum ultimum deficere facit. Si accidit: emissionem vacuam dele (tag retine) et **Re-run failed jobs** in cursu build utere.
