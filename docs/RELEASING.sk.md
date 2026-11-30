# Vydávanie

Ako sa robí vydanie (pre správcu)

1. **Verzia.** Zmeňte `version` v koreňovom `Cargo.toml` a `TAG` v `index.html` na nové číslo (napríklad `0.1.0-alpha.15` a `v0.1.0-alpha.15`), spustite `cargo update -w --offline`, pridajte `docs/releases/<tag>.md`, urobte commit a push do `main`.
2. **Zostavenie.** Počkajte, kým behy `build` a `engine-ci` na tomto commite budú zelené. Potom ručne spustite workflow `build` (Actions, Run workflow) a napíšte tag, napríklad `v0.1.0-alpha.15`. Zostaví všetky platformy a vytvorí **koncept** vydania (draft).
3. **Publikovanie.** Otvorte koncept, vložte `docs/releases/<tag>.md` do popisu, označte pre-release a stlačte Publish. **Nemeňte názov tagu v koncepte**: súbory vo vnútri boli zostavené ako verzia v `Cargo.toml` a iný tag spôsobí, že program ohlási jednu verziu, kým vydanie uvádza inú (takže kontrola aktualizácií bude navždy ponúkať aktualizáciu). Workflow odmietne tag, ktorý už ukazuje na iný commit.

## Ak bolo číslo publikované omylom

Nepoužívajte ho znova. Ručne zmažte toto vydanie a jeho tag a publikujte nasledujúce číslo.

## Nikdy nevytvárajte vydanie ručne

Workflow `build` vytvorí koncept sám, so všetkými pripojenými súbormi. Ručne vytvorené vydanie s rovnakým tagom (aj koncept) je prázdne a spôsobí zlyhanie posledného kroku. Ak sa to stane: zmažte prázdne vydanie (tag ponechajte) a použite **Re-run failed jobs** na behu build.
