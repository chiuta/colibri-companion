# Botimi i një versioni

Si bëhet një botim (për mirëmbajtësin)

1. **Versioni.** Ndrysho `version` në `Cargo.toml` rrënjë dhe `TAG` në `index.html` me numrin e ri (për shembull `0.1.0-alpha.15` dhe `v0.1.0-alpha.15`), ekzekuto `cargo update -w --offline`, shto `docs/releases/<tag>.md`, bëj commit dhe push në `main`.
2. **Ndërtimi.** Prit që ekzekutimet `build` dhe `engine-ci` në atë commit të jenë të gjelbra. Pastaj nise me dorë workflow-n `build` (Actions, Run workflow) dhe shkruaj tagun, për shembull `v0.1.0-alpha.15`. Ndërton çdo platformë dhe krijon një botim **draft**.
3. **Publikimi.** Hap draftin, ngjit `docs/releases/<tag>.md` në përshkrim, shëno pre-release dhe shtyp Publish. **Mos e ndrysho emrin e tagut në draft**: skedarët brenda u ndërtuan si versioni në `Cargo.toml`, dhe një tag tjetër bën që programi të raportojë një version ndërsa botimi thotë një tjetër (ndaj kontrolli i përditësimit ofron një përditësim përgjithmonë). Workflow-ja refuzon një tag që tashmë tregon një commit tjetër.

## Nëse një numër u publikua gabimisht

Mos e ripërdor. Fshi atë botim dhe tagun e tij me dorë dhe publiko numrin tjetër.

## Mos e krijo kurrë botimin me dorë

Workflow-ja `build` e krijon vetë draftin, me çdo skedar të bashkëngjitur. Një botim i bërë me dorë me të njëjtin tag (edhe një draft) është bosh dhe e bën atë hap të fundit të dështojë. Nëse ndodh: fshi botimin bosh (mbaje tagun) dhe përdor **Re-run failed jobs** në ekzekutimin e build.
