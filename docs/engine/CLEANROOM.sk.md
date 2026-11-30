# Proces „clean-room“

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Slovenčina**

Krátka a úprimná poznámka o tom, ako vznikol motor v `crates/engine` a `crates/engine-cli` a čo „clean-room“ (čistá miestnosť) tu znamená a neznamená. Je to vyhlásenie o postupe, nie právne stanovisko.

## Pravidlá, ktoré sme dodržali

1. **Zdroje.** Verejné špecifikácie a odborné články: rozloženia súborov GGUF a safetensors, polia `config.json` a `tokenizer.json` z Hugging Face, zverejnené opisy rozložení blokovej kvantizácie, štandardy formátov, na ktorých stoja dekodéry obrázkov a zvuku (RFC 1950/1951, špecifikácia PNG, ITU T.81, opisy BMP a Netpbm, RIFF/WAVE), a články k jednotlivým technikám (varianty attention, smerovanie MoE, Mamba, RWKV, špekulatívne dekódovanie, H2O, StreamingLLM, SnapKV, TIES, DARE, vodoznak so „zelenými zoznamami“, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Žiadne kopírovanie, žiadne nahliadanie do zdrojového kódu.** Zdrojový kód colibri, llama.cpp a iných inferenčných motorov sme pri písaní motora neotvorili ani neskopírovali. Keď bolo rozloženie nejasné, práca sa zastavila pri verejnom opise a neistota sa zapísala do kódu a dokumentácie.
3. **Orákulá namiesto napodobňovania.** Každé rýchle jadro (kernel) sa testuje proti jednoduchej skalárnej verzii napísanej ako prvá; každý kvantizér proti ručne vypočítaným blokom a cyklom tam a späť; rozdelené cesty (mesh, streamovanie, cache) proti ceste na jednom stroji, bit po bite tam, kde to dokumentácia sľubuje. V prípade tokenizátora porovnávame aj s **referenčnými dátovými súbormi** (súbory slovníkov a očakávané postupnosti tokenov) zverejnenými v repozitári llama.cpp a stiahnutými ako obyčajné dáta: sú to vstupy testov a očakávané výstupy, nie kód, a výsledok (46 z 46 prípadov, 12 rodín) nehovorí nič o správaní celých modelov.
4. **Len liberálne licencie.** Knižnica za behu závisí od `serde_json` a `memmap2`. Príkazový riadok nepridáva nič okrem knižnice a `serde_json`. Crate pre GPU pridáva `wgpu` a `pollster` za funkciou `wgpu` (predvolene vypnutou) a `naga` pre testy. Licencie sa kontrolovali pomocou `cargo-deny` pri commite b496ba5; neskoršie zmeny sa ešte znovu nekontrolovali, takže tvrdenie „len liberálne licencie“ je pre tento commit overené a pre aktuálny strom očakávané, nie dokázané.
5. **Nepriateľský vstup je bežná vec.** Veľkosti a posuny načítané zo súborov sa kontrolujú skôr, než sa čokoľvek alokuje, voči tej hranici, ktorá sa uplatňuje: skutočná dĺžka súboru tam, kde to formát dovoľuje (spracovanie GGUF preberá dĺžku súboru), inak zdokumentovaný strop (`Limits` pre obrázky, stropy sťahovania, pracovné rozpočty gramatiky a zámku citátov, horné hranice kúskov tokenizátora, horné hranice potvrdeniek a podania ruky). Fuzzingové a adversariálne testy podsúvajú skrátené a poškodené súbory a musia dostať chybu, nie pád. Znižuje to riziko; nie je to dôkaz, že žiadny vstup nemôže spôsobiť panic.

## Čo týmto netvrdíme

- Clean-room je proces, nie záruka. Model, ktorý napísal kód, bol – ako každý model – trénovaný na verejnom texte, ktorý môže obsahovať open-source kód, a nemôžeme vylúčiť, že uvedené projekty videl. Nenahliadali sme do nich a snažili sme sa urobiť proces viditeľným tým, že v kóde ponechávame orákulá, testy a zdroj každého vzorca.
- Viacero vzorcov (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix a doplnky GGUF, bloky pre obraz a zvuk) bolo napísaných z uverejnených opisov a spomienky na ne a overených len na vnútornú konzistenciu, pretože nebol k dispozícii žiadny skutočný checkpoint. V detailoch sa môžu líšiť od referencie; považujte ich za neoverené, kým ich niekto nespustí na skutočných modeloch.
- Kompatibilita so súbormi iných motorov je cieľ, nie overený fakt (pozri „Overené a neoverené“ v [ENGINE.md](ENGINE.sk.md)).
- Vyhlásenie sa týka kódu, nie modelov, ktoré spúšťate: modely majú vlastné licencie.

Ak nájdete miesto, kde motor reprodukuje cudzí kód príliš verne, otvorte prosím issue; prepíšeme ho.
