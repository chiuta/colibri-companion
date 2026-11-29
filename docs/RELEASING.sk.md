# Vydávanie

Ako sa robí vydanie (pre správcu)

1. **Verzia.** Zmeňte `version` v koreňovom `Cargo.toml` a `TAG` v `index.html` na nové číslo (napríklad `0.1.0-alpha.15` a `v0.1.0-alpha.15`), spustite `cargo update -w --offline`, pridajte `docs/releases/<tag>.md`, potvrďte (commit) a pushnite do `main`.
2. **Zostavenie.** Počkajte, kým behy `build` a `engine-ci` na tomto commite budú zelené. Potom spustite workflow `build` ručne (Actions, Run workflow) a zadajte tag, napríklad `v0.1.0-alpha.15`. Zostaví všetky platformy a vytvorí **koncept** (draft) vydania.
3. **Zverejnenie.** Otvorte koncept, vložte `docs/releases/<tag>.md` do popisu, zaškrtnite pre-release a stlačte Publish. **Nemeňte názov tagu v koncepte**: súbory vnútri boli zostavené ako verzia v `Cargo.toml` a iný tag spôsobí, že program ohlási jednu verziu, zatiaľ čo vydanie uvádza inú (kontrola aktualizácií potom ponúka aktualizáciu donekonečna). Workflow odmietne tag, ktorý už ukazuje na iný commit.

## Ak bolo číslo zverejnené omylom

Nepoužívajte ho znova. Ručne zmažte toto vydanie a jeho tag a zverejnite ďalšie číslo.

## Nikdy nevytvárajte vydanie ručne

Workflow `build` vytvorí koncept sám, so všetkými priloženými súbormi. Vydanie vytvorené ručne s rovnakým tagom (aj koncept) je prázdne a spôsobí zlyhanie tohto posledného kroku. Ak sa to stane: zmažte prázdne vydanie (tag ponechajte) a použite **Re-run failed jobs** na behu build.
