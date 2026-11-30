# Botimi

Si bëhet një botim (për mirëmbajtësin)

1. **Versioni.** Ndryshoni `version` te `Cargo.toml` rrënjë dhe `TAG` te `index.html` në numrin e ri (për shembull `0.1.0-alpha.15` dhe `v0.1.0-alpha.15`), ekzekutoni `cargo update -w --offline`, shtoni `docs/releases/<tag>.md`, bëni commit dhe push te `main`.
2. **Ndërtimi.** Prisni që ekzekutimet `build` dhe `engine-ci` në atë commit të jenë të gjelbra. Pastaj nisni workflow-n `build` me dorë (Actions, Run workflow) dhe shkruani tag-un, për shembull `v0.1.0-alpha.15`. Ndërton çdo platformë dhe krijon një botim **draft**.
3. **Publikimi.** Hapni draftin, ngjitni `docs/releases/<tag>.md` në përshkrim, shënoni pre-release dhe shtypni Publish. **Mos e ndryshoni emrin e tag-ut në draft**: skedarët brenda u ndërtuan si versioni te `Cargo.toml`, dhe një tag tjetër e bën programin të raportojë një version ndërsa botimi thotë një tjetër (kështu kontrolli i përditësimeve ofron përditësim pafundësisht). Workflow-ja refuzon një tag që tashmë tregon një commit tjetër.

## Nëse një numër u publikua gabimisht

Mos e ripërdorni. Fshini atë botim dhe tag-un e tij me dorë dhe publikoni numrin tjetër.

## Mos e krijoni kurrë botimin me dorë

Workflow-ja `build` e krijon vetë draftin, me çdo skedar të bashkëngjitur. Një botim i bërë me dorë me të njëjtin tag (edhe draft) është bosh dhe e bën atë hap të fundit të dështojë. Nëse ndodh: fshini botimin bosh (mbani tag-un) dhe përdorni **Re-run failed jobs** te ekzekutimi i build.
