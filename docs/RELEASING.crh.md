# Neşir yapmaq

Neşir nasıl yapıla (saqlayıcı içün)

1. **Versiya.** Kök `Cargo.toml` içinde `version`'nı ve `index.html` içinde `TAG`'nı yañı numaraga deñiştir (meselâ `0.1.0-alpha.15` ve `v0.1.0-alpha.15`), `cargo update -w --offline` çalıştır, `docs/releases/<tag>.md` qoş, commit yap ve `main`'ge push et.
2. **Qurma.** O commit içün `build` ve `engine-ci` çalıştırmalarınıñ yeşil olmasını bekle. Soñra `build` workflow'ını qol ile başlat (Actions, Run workflow) ve tag'nı yaz, meselâ `v0.1.0-alpha.15`. O er platforma içün qura ve **taslaq** neşir yarata.
3. **Neşir.** Taslaqnı aç, `docs/releases/<tag>.md`'ni tasvirge yapıştır, pre-release'ni işaretle ve Publish'ni bas. **Taslaqta tag adını deñiştirme**: içindeki dosyeler `Cargo.toml`'daki versiya olaraq qurulğan, ve başqa tag programmanıñ bir versiyanı, neşirniñ ise başqasını bildirmesine sebep ola (şuña köre yañılanuv tekşerüvi ebediy yañılanuv teklif ete). Workflow başqa commit'ke işaret etken tag'nı reddete.

## Eger bir numara yañlışlıqnen neşir etilse

Onı tekrar qullanma. O neşirni ve onıñ tag'nı qol ile sil ve soñraki numarani neşir et.

## Neşirni aslâ qol ile yaratma

`build` workflow'ı taslaqnı er dosye ekli olaraq özü yarata. Aynı tag ile qol ile yaratılğan neşir (taslaq da olsa) boştır ve o soñki adımnı muvafaqiyetsiz ete. Olsa: boş neşirni sil (tag'nı sağla) ve build çalıştırmasında **Re-run failed jobs**'nı qullan.
