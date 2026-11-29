# Lansaripen le versijako

Sar kerdol jekh versija (vaš o maintainer)

1. **Versija.** Pharuv `version` ando `Cargo.toml` le jekhto than thaj `TAG` ando `index.html` ke nevo numero (sar `0.1.0-alpha.15` thaj `v0.1.0-alpha.15`), startin `cargo update -w --offline`, thav `docs/releases/<tag>.md`, kerdes commit thaj ćhiv pe `main`.
2. **Build.** Ažukar dži kaj e startura `build` thaj `engine-ci` pe kova commit si zelena. Pale startin o workflow `build` vastesa (Actions, Run workflow) thaj ramo o tag, sar `v0.1.0-alpha.15`. Kerel sa e platforme thaj kerel jekh **skica** le lansaripnaski (draft release).
3. **Publikisaripen.** Phundrav i skica, ćhiv `docs/releases/<tag>.md` ando opisi, thav tik pe pre-release thaj dab Publish. **Ma pharuv o nav le tagosko ande skica**: e fišierja andre sas kerde sar i versija andar `Cargo.toml`, thaj jekh aver tag kerel o program te phenel jekh versija thaj o release te phenel aver (thaj o dikhipen le nevipnaskoro del bi agor jekh nevipen). O workflow ni lel jekh tag so si dži akana pe jekh aver commit.

## Te sas publikisardo jekh numero pe bistaripen

Ma hasnisar les pale. Čhiv avri kova release thaj lesko tag vastesa thaj publikisar o aver numero.

## Ma ker khonikor o release vastesa

O workflow `build` korkoro kerel i skica, le sa e fišierja thode. Jekh release kerdo vastesa le isto tag (vi jekh skica) si ćućo thaj phagel kova agorutno pasul. Te ovel kada: čhiv avri o ćućo release (rakh o tag) thaj hasnisar **Re-run failed jobs** pe o build.
