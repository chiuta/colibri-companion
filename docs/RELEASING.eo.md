# Eldonado

Kiel eldono estas farata (por la prizorganto)

1. **Versio.** Ŝanĝu `version` en la radika `Cargo.toml` kaj `TAG` en `index.html` al la nova numero (ekzemple `0.1.0-alpha.15` kaj `v0.1.0-alpha.15`), ruligu `cargo update -w --offline`, aldonu `docs/releases/<tag>.md`, enmetu (commit) kaj puŝu al `main`.
2. **Konstruo.** Atendu, ke la ruligoj `build` kaj `engine-ci` sur tiu enmeto estu verdaj. Poste startigu la laborfluon `build` permane (Actions, Run workflow) kaj tajpu la etikedon, ekzemple `v0.1.0-alpha.15`. Ĝi konstruas ĉiun platformon kaj kreas **malnetan** eldonon.
3. **Publikigo.** Malfermu la malneton, algluu `docs/releases/<tag>.md` en la priskribon, marku antaŭ-eldono kaj premu Publish. **Ne ŝanĝu la etikedan nomon en la malneto**: la dosieroj ene estis konstruitaj kiel la versio en `Cargo.toml`, kaj alia etikedo kaŭzas, ke la programo raportas unu version dum la eldono diras alian (do la ĝisdatiga kontrolo proponas ĝisdatigon eterne). La laborfluo rifuzas etikedon, kiu jam montras al alia enmeto.

## Se numero estis publikigita erare

Ne reuzu ĝin. Forigu tiun eldonon kaj ĝian etikedon permane kaj publikigu la sekvan numeron.

## Neniam kreu la eldonon permane

La laborfluo `build` mem kreas la malneton, kun ĉiu dosiero alkroĉita. Permane farita eldono kun la sama etikedo (eĉ malneto) estas malplena kaj malsukcesigas tiun finan paŝon. Se tio okazas: forigu la malplenan eldonon (konservu la etikedon) kaj uzu **Re-run failed jobs** sur la konstrua ruligo.
