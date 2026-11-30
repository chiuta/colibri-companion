# Vydávání

Jak se dělá vydání (pro správce)

1. **Verze.** Změňte `version` v kořenovém `Cargo.toml` a `TAG` v `index.html` na nové číslo (například `0.1.0-alpha.15` a `v0.1.0-alpha.15`), spusťte `cargo update -w --offline`, přidejte `docs/releases/<tag>.md`, commitněte a pushněte do `main`.
2. **Sestavení.** Počkejte, až běhy `build` a `engine-ci` na tomto commitu budou zelené. Poté spusťte workflow `build` ručně (Actions, Run workflow) a zadejte tag, například `v0.1.0-alpha.15`. Sestaví všechny platformy a vytvoří **koncept** vydání.
3. **Publikace.** Otevřete koncept, vložte `docs/releases/<tag>.md` do popisu, zaškrtněte pre-release a stiskněte Publish. **Neměňte název tagu v konceptu**: soubory uvnitř byly sestaveny jako verze v `Cargo.toml` a jiný tag způsobí, že program hlásí jednu verzi, zatímco vydání říká jinou (takže kontrola aktualizací nabízí aktualizaci donekonečna). Workflow odmítne tag, který už ukazuje na jiný commit.

## Pokud bylo číslo publikováno omylem

Nepoužívejte ho znovu. Smažte to vydání a jeho tag ručně a publikujte další číslo.

## Nikdy nevytvářejte vydání ručně

Workflow `build` vytvoří koncept samo, se všemi připojenými soubory. Ručně vytvořené vydání se stejným tagem (i koncept) je prázdné a způsobí selhání tohoto posledního kroku. Pokud se to stane: smažte prázdné vydání (tag ponechte) a u běhu sestavení použijte **Re-run failed jobs**.
