# Vydávání verzí

Jak se vytváří vydání (pro správce)

1. **Verze.** Změňte `version` v kořenovém `Cargo.toml` a `TAG` v `index.html` na nové číslo (například `0.1.0-alpha.15` a `v0.1.0-alpha.15`), spusťte `cargo update -w --offline`, přidejte `docs/releases/<tag>.md`, commitněte a pushněte do `main`.
2. **Sestavení.** Počkejte, až budou běhy `build` a `engine-ci` na tomto commitu zelené. Pak ručně spusťte workflow `build` (Actions, Run workflow) a zadejte tag, například `v0.1.0-alpha.15`. Sestaví všechny platformy a vytvoří **koncept** vydání (draft).
3. **Publikování.** Otevřete koncept, vložte `docs/releases/<tag>.md` do popisu, zaškrtněte pre-release a stiskněte Publish. **Neměňte název tagu v konceptu**: soubory uvnitř byly sestaveny jako verze z `Cargo.toml` a jiný tag způsobí, že program hlásí jednu verzi, zatímco vydání říká jinou (takže kontrola aktualizací nabízí aktualizaci donekonečna). Workflow odmítne tag, který už ukazuje na jiný commit.

## Pokud bylo číslo zveřejněno omylem

Nepoužívejte ho znovu. Smažte toto vydání a jeho tag ručně a publikujte další číslo.

## Nikdy nevytvářejte vydání ručně

Workflow `build` vytváří koncept samo, se všemi připojenými soubory. Vydání vytvořené ručně se stejným tagem (i koncept) je prázdné a způsobí, že tento poslední krok selže. Pokud se to stane: smažte prázdné vydání (tag ponechte) a u běhu sestavení použijte **Re-run failed jobs**.
