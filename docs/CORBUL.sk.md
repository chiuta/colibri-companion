# Spúšťanie súborov GGUF pomocou corbul

Colibri importuje len rodiny modelov, ktoré implementuje (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo a niekoľko ďalších). GGUF inej rodiny, napríklad Gemma, sa nepodarí importovať. Colibri Companion potom skúsi vlastný motor **corbul**, ktorý číta `.gguf` priamo.

- V *Moje modely → Načítať modely GGUF z priečinka* má každý súbor tlačidlo *Spustiť pomocou corbul* (zobrazí sa, keď je `corbul` vedľa aplikácie alebo v PATH; archívy vydaní ho obsahujú).
- Keď import zlyhá, správa uvedie súbor, jeho deklarovanú architektúru a posledné riadky záznamu a corbul sa vyskúša automaticky.
- corbul odpovedá na adrese nastavenej v Nastaveniach (`server_url`, predvolene `http://127.0.0.1:8000`), takže ho môže vidieť CartaColibri a ďalšie programy, ktoré tam hľadajú; ak je tento port obsadený, použije iný a aplikácia to oznámi. Čaká pol sekundy, kým model, ktorý bežal predtým, uvoľní port. Polica kontextových balíkov je v dátovom priečinku aplikácie (pozri CONTEXT-PACKS). Zastaví sa, keď zastavíte model, spustíte iný alebo zatvoríte aplikáciu. Jeho záznam zobrazí *Zobraziť záznam*.
- *Motor pre súbory .gguf* (okno Modely a Nastavenia): corbul (vlastný, priamy) alebo colibri (natívny, najprv prevádza). corbul je predvolený, ak je nainštalovaný; *Previesť a použiť* vždy používa colibri a `.gguf` rodiny, ktorú corbul neimplementuje, ide ku colibri, aj keď je zvolený corbul. *Spustiť pomocou corbul* spustí aj priečinok modelu safetensors.
- *Odporúčané pre motor corbul* má pre každý model tlačidlo na stiahnutie (vyžaduje Python 3.10 alebo novší): stiahne súbory uvedené v repozitári modelu na Hugging Face do `<models folder>/<owner>__<name>`, skontroluje voľné miesto, ukáže priebeh, dá sa zrušiť, pokračuje v nedokončenom súbore a porovná veľkosti so zoznamom v repozitári. Chránené repozitáre, ktoré vyžadujú prihlásenie, sa oznámia, nie obchádzajú. Otestované len proti lokálnemu testovaciemu serveru, nie proti samotnému Hugging Face.
- *Vybrať priečinok…* (vedľa poľa archívneho priečinka a *Vybrať…* vedľa Nastavenia > Modely) otvorí vlastný dialóg systému na výber priečinka (PowerShell vo Windows, `osascript` na macOS, `zenity` alebo `kdialog` na Linuxe); ak žiadny neexistuje, oznámi sa vám to a vloženie cesty stále funguje. *Načítať modely z priečinka* prehľadá priečinky, ktoré pridáte, a priečinky pod nimi a vypíše každý `.gguf` a priečinok modelu. Nevyskúšané na skutočnom desktope.
- Obmedzenia: corbul je pri veľmi veľkých modeloch pomalší než colibri, nemá streamovanie expertov a podporuje rodiny, ktoré implementuje jeho vlastný motor; ak súbor nevie načítať, správa povie prečo.

## Obrázky, zvuk, i-quanty, RoBERTa (alpha.24)
Spúšťajú sa ručne príkazom `corbul serve`: `--mmproj PROJEKTOR.gguf` povolí obrázky v správach (`image_url`, len URI `data:`); `--whisper PRIEČINOK` ponúka `POST /v1/audio/transcriptions` (len WAV); súbory i-quant (IQ1–IQ3) bežia na procesore; priečinky RoBERTa/XLM-RoBERTa fungujú s `--encoder`. Overené len na malých syntetických modeloch a referenčných vektoroch, nikdy na skutočnom súbore.

## Rýchle čítanie dlhej otázky (alpha.27)

Gemma 4 číta otázku po častiach do 256 tokenov: každá matica váh sa číta raz na časť, nie raz na token. Odpoveď sa naďalej píše token po tokene. Novinka v alpha.27: pri dlhej otázke aplikácia na prvých kusoch vyskúša grafickú kartu aj procesor, ponechá rýchlejšiu stranu a kartu vypne, ak sa jej odpoveď líši od odpovede procesora; `CORBUL_PREFILL_DEVICE=gpu` alebo `=cpu` vynúti jednu stranu. O koľko je to rýchlejšie na skutočnom počítači, zatiaľ nebolo zmerané.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` zmeria, ako rýchlo model na tomto počítači číta a píše. Výstup pošlite s hlásením o rýchlosti.

Po dlhej otázke (768 tokenov a viac) corbul uloží stav modelu do priečinka `state` v dátach aplikácie (alebo do `--state-dir` / `CORBUL_STATE_DIR`; limit 2 GB, `--state-max`). Nová otázka k tomu istému textu začne odtiaľ, bez opätovného čítania textu, aj po reštarte. Dokáže to iba Gemma 4. Súbory môže čítať iba ich vlastník a pochádzajú z vášho textu: zmažte priečinok, aby ste ich odstránili. Kontrolný bod sa uloží len vtedy, ak čítanie až k nemu trvalo aspoň 5 sekúnd (`--state-min-secs`), aby rýchle texty nezapĺňali disk.
