# Release çıqarmaq

Release nasıl yapıla (maintainer içün)

1. **Versiya.** Kök `Cargo.toml`’daki `version`’nı ve `index.html`’deki `TAG`’nı yañı nomerge deñiştiriñiz (mesele `0.1.0-alpha.15` ve `v0.1.0-alpha.15`), `cargo update -w --offline` çalıştırıñız, `docs/releases/<tag>.md` qoşuñız, commit ve `main`’ğa push etiñiz.
2. **Yığuv.** O commit içün `build` ve `engine-ci` çalıştırıvları yeşil olğanğa qadar bekleñiz. Soñra `build` workflow’nı elle başlatıñız (Actions, Run workflow) ve tag’nı yazıñız, mesele `v0.1.0-alpha.15`. O er platformanı yığa ve **taslaq** release yarata.
3. **Neşir.** Taslaqnı açıñız, `docs/releases/<tag>.md`’ni tasvirge yapıştırıñız, pre-release’ni belgileñiz ve Publish basıñız. **Taslaqta tag adını deñiştirmeñiz**: içindeki fayllar `Cargo.toml`’daki versiya olaraq yığıldı, ve başqa tag programmanıñ bir versiyanı, release ise başqasını aytmasına sebep ola (şuña köre yañılanuv teşkerüvi daima yañılanuv teklif eter). Workflow, evelden başqa commit’ke işaret etken tag’nı red ete.

## Nomer yañlışlıqtan neşir etilse

Onı qayta qullanmañız. O release’ni ve tag’nı elle silip, soñraki nomerni neşir etiñiz.

## Release’ni elle asla yaratmañız

`build` workflow taslaqnı özü, er fayl qoşulğan olaraq, yarata. Aynı tag ile elle yapılğan release (taslaq bile) boş ola ve soñki adımnı muvafaqiyetsiz ete. Olğan olsa: boş release’ni siliñiz (tag’nı saqlañız) ve build çalıştırıvında **Re-run failed jobs** qullanıñız.
