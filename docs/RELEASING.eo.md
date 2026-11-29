# Eldonado

Kiel eldono estas farata (por la prizorganto)

1. **Versio.** Ŝanĝu `version` en la radika `Cargo.toml` kaj `TAG` en `index.html` al la nova numero (ekzemple `0.1.0-alpha.15` kaj `v0.1.0-alpha.15`), rulu `cargo update -w --offline`, aldonu `docs/releases/<tag>.md`, enkomitu kaj puŝu al `main`.
2. **Konstruo.** Atendu, ke la rulado de `build` kaj `engine-ci` sur tiu komito estu verdaj. Poste startigu la laborfluon `build` mane (Actions, Run workflow) kaj tajpu la etikedon, ekzemple `v0.1.0-alpha.15`. Ĝi konstruas ĉiun platformon kaj kreas **malnetan** eldonon.
3. **Publikigo.** Malfermu la malnetan eldonon, algluu `docs/releases/<tag>.md` en la priskribon, markas «pre-release» kaj premu Publish. **Ne ŝanĝu la nomon de la etikedo en la malneto**: la dosieroj ene estis konstruitaj kiel la versio en `Cargo.toml`, kaj malsama etikedo igas la programon raporti unu version dum la eldono diras alian (do la kontrolo de ĝisdatigoj proponas ĝisdatigon eterne). La laborfluo rifuzas etikedon, kiu jam montras al alia komito.

## Se numero estis publikigita erare

Ne reuzu ĝin. Forigu tiun eldonon kaj ĝian etikedon mane kaj publikigu la sekvan numeron.

## Neniam kreu la eldonon mane

La laborfluo `build` mem kreas la malneton, kun ĉiu dosiero aldonita. Eldono farita mane kun la sama etikedo (eĉ malneto) estas malplena kaj malsukcesigas tiun finan paŝon. Se tio okazas: forigu la malplenan eldonon (tenu la etikedon) kaj uzu **Re-run failed jobs** sur la konstruo.
