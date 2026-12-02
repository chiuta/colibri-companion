# Spouštění souborů GGUF pomocí corbul

Colibri importuje jen rodiny modelů, které implementuje (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo a několik dalších). GGUF jiné rodiny, například Gemma, se importovat nepodaří. Colibri Companion pak zkusí svůj vlastní engine, **corbul**, který čte `.gguf` přímo.

- V *Moje modely → Načíst modely GGUF ze složky* má každý soubor tlačítko *Spustit pomocí corbul* (zobrazí se, když je `corbul` vedle aplikace nebo v PATH; archivy vydání ho obsahují).
- Když import selže, zpráva uvede soubor, jeho deklarovanou architekturu a poslední řádky protokolu a corbul se zkusí automaticky.
- corbul odpovídá na adrese nastavené v Nastavení (`server_url`, výchozí `http://127.0.0.1:8000`), takže ho vidí CartaColibri a další programy, které se dívají tam; pokud je tento port obsazen, použije jiný a aplikace to oznámí. Půl sekundy čeká, až model, který běžel předtím, port uvolní. Police kontextových balíčků je v datové složce aplikace (viz CONTEXT-PACKS). Zastaví se, když zastavíte model, spustíte jiný nebo zavřete aplikaci. Jeho protokol zobrazí *Zobrazit protokol*.
- *Engine pro soubory .gguf* (okno Modely a Nastavení): corbul (vlastní, přímý) nebo colibri (nativní, nejdřív převádí). corbul je výchozí, když je nainstalován; *Převést a použít* vždy používá colibri a `.gguf` rodiny, kterou corbul neimplementuje, jde na colibri, i když je zvolen corbul. *Spustit pomocí corbul* spustí také složku modelu safetensors.
- *Doporučeno pro engine corbul* má pro každý model tlačítko stažení (vyžaduje Python 3.10 nebo novější): stáhne soubory uvedené v repozitáři modelu na Hugging Face do `<models folder>/<owner>__<name>`, zkontroluje volné místo, ukazuje průběh, lze ho zrušit, naváže na napůl zapsaný soubor a zkontroluje velikosti podle výpisu repozitáře. Chráněné repozitáře, které vyžadují přihlášení, se ohlásí, ne obejdou. Vyzkoušeno jen s lokálním testovacím serverem, ne se samotným Hugging Face.
- *Vybrat složku…* (vedle pole archivní složky a *Vybrat…* vedle Nastavení > Modely) otevře systémový dialog složky (PowerShell ve Windows, `osascript` na macOS, `zenity` nebo `kdialog` na Linuxu); pokud žádný neexistuje, aplikace vám to řekne a vložení cesty stále funguje. *Načíst modely ze složky* prohledá složky, které přidáte, i složky pod nimi a vypíše každý `.gguf` a každou složku modelu. Nevyzkoušeno na skutečném desktopu.
- Omezení: corbul je na velmi velkých modelech pomalejší než colibri, nemá streamování expertů a podporuje rodiny, které jeho vlastní engine implementuje; pokud soubor nedokáže načíst, zpráva řekne proč.

## Obrázky, zvuk, i-quanty, RoBERTa (alpha.24)
Spouštějí se ručně příkazem `corbul serve`: `--mmproj PROJEKTOR.gguf` povolí obrázky ve zprávách (`image_url`, jen URI `data:`); `--whisper SLOŽKA` nabízí `POST /v1/audio/transcriptions` (jen WAV); soubory i-quant (IQ1–IQ3) běží na procesoru; složky RoBERTa/XLM-RoBERTa fungují s `--encoder`. Ověřeno jen na malých syntetických modelech a referenčních vektorech, nikdy na skutečném souboru.

## Rychlé čtení dlouhé otázky (alpha.27)

Gemma 4 čte otázku po částech do 256 tokenů: každá matice vah se čte jednou na část, ne jednou na token. Odpověď se dál píše token po tokenu. Novinka v alpha.27: u dlouhé otázky aplikace na prvních kusech vyzkouší grafickou kartu i procesor, ponechá rychlejší a kartu vypne, pokud se její odpověď liší od odpovědi procesoru; `CORBUL_PREFILL_DEVICE=gpu` nebo `=cpu` vynutí jednu stranu. O kolik je to rychlejší na skutečném počítači, zatím nebylo změřeno.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` změří, jak rychle model na tomto počítači čte a píše. Výstup pošlete s hlášením o rychlosti.

Po dlouhé otázce (768 tokenů a více) corbul uloží stav modelu do složky `state` v datech aplikace (nebo do `--state-dir` / `CORBUL_STATE_DIR`; limit 2 GB, `--state-max`). Nová otázka k témuž textu začne odtud, aniž by text četla znovu, i po restartu. Umí to jen Gemma 4. Soubory může číst jen jejich vlastník a pocházejí z vašeho textu: smažte složku, abyste je odstranili. Kontrolní bod se uloží jen tehdy, pokud čtení až k němu trvalo alespoň 5 sekund (`--state-min-secs`), aby rychlé texty nezaplňovaly disk.
