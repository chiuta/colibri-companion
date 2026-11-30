# Postup clean-room

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Čeština**

Stručná a upřímná poznámka o tom, jak vznikl engine v `crates/engine` a `crates/engine-cli`, a co „clean-room“ zde znamená a neznamená. Je to popis postupu, ne právní stanovisko.

## Pravidla, kterými jsme se řídili

1. **Zdroje.** Veřejné specifikace a odborné články: rozvržení souborů GGUF a safetensors, pole `config.json` a `tokenizer.json` z Hugging Face, zveřejněné popisy rozvržení blokové kvantizace, standardy formátů, na nichž stojí dekodéry obrázků a zvuku (RFC 1950/1951, specifikace PNG, ITU T.81, popisy BMP a Netpbm, RIFF/WAVE), a články k jednotlivým technikám (varianty pozornosti, směrování MoE, Mamba, RWKV, spekulativní dekódování, H2O, StreamingLLM, SnapKV, TIES, DARE, vodoznak se zelenými seznamy, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Žádné kopírování, žádné nahlížení do zdrojového kódu.** Zdrojový kód colibri, llama.cpp a dalších inferenčních enginů se při psaní enginu neotevíral ani nekopíroval. Když bylo rozvržení nejasné, práce se zastavila u veřejného popisu a nejistota se zapsala do kódu a dokumentace.
3. **Orákula místo napodobování.** Každé rychlé jádro (kernel) se testuje proti jednoduché skalární verzi napsané jako první; každý kvantizér proti ručně spočítaným blokům a zpětným převodům; rozdělené cesty (mesh, streamování, cache) proti cestě na jednom počítači, bit po bitu tam, kde to dokumentace slibuje. U tokenizéru porovnáváme také s **referenčními datovými soubory** (soubory slovníků a očekávané posloupnosti tokenů) zveřejněnými v repozitáři llama.cpp a staženými jako prostá data: jsou to testovací vstupy a očekávané výstupy, ne kód, a výsledek (46 z 46 případů, 12 rodin) nic neříká o chování celých modelů.
4. **Jen volné licence.** Knihovna za běhu závisí na `serde_json` a `memmap2`. Příkazový řádek nepřidává nic kromě knihovny a `serde_json`. Crate pro GPU přidává `wgpu` a `pollster` za funkcí `wgpu` (ve výchozím stavu vypnuto) a `naga` pro testy. Licence se kontrolovaly pomocí `cargo-deny` u commitu b496ba5; pozdější změny se zatím znovu nekontrolovaly, takže tvrzení „jen volné licence“ je pro tento commit ověřené a pro současný strom očekávané, ne dokázané.
5. **Nepřátelský vstup je normální.** Velikosti a posuny načtené ze souborů se kontrolují dřív, než se cokoli alokuje, proti té mezi, která platí: skutečná délka souboru, kde to formát dovoluje (čtení GGUF bere délku souboru), jinak zdokumentovaný strop (`Limits` u obrázků, stropy stahování, rozpočty práce gramatiky a zámku citací, meze velikosti kusů tokenizéru, meze stvrzenek a navázání spojení). Fuzzingové a nepřátelské testy podstrkují useknuté a poškozené soubory a musí dostat chybu, ne pád. Tím se riziko snižuje; není to důkaz, že žádný vstup nemůže způsobit panic.

## Co tím netvrdíme

- Clean-room je postup, ne záruka. Model, který kód napsal, byl jako každý model trénován na veřejném textu, který může zahrnovat open-source kód, a nemůžeme vyloučit, že výše uvedené projekty viděl. Nenahlíželi jsme do nich a snažili jsme se postup učinit viditelným tím, že v kódu ponecháváme orákula, testy a zdroj každého vzorce.
- Několik vzorců (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix a rozšíření GGUF, bloky pro obraz a zvuk) bylo napsáno z publikovaných popisů a z paměti na ně a bylo ověřeno jen na vnitřní soulad, protože nebyl k dispozici žádný skutečný checkpoint. V detailech se mohou od reference lišit; považujte je za neověřené, dokud je někdo nespustí na skutečných modelech.
- Kompatibilita se soubory jiných enginů je cíl, ne ověřená skutečnost (viz „Ověřeno a neověřeno“ v [ENGINE.md](ENGINE.cs.md)).
- Prohlášení se týká kódu, ne modelů, které spouštíte: modely mají vlastní licence.

Pokud najdete místo, kde engine reprodukuje cizí kód příliš věrně, otevřete prosím issue; přepíšeme ho.
