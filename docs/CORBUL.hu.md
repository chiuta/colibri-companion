# GGUF-fájlok futtatása a corbullal

A colibri csak az általa megvalósított modellcsaládokat importálja (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo és még néhány). Más család GGUF-ja, például a Gemma, nem importálható. A Colibri Companion ilyenkor a saját motorját, a **corbult** próbálja, amely közvetlenül olvassa a `.gguf` fájlt.

- A *Modelljeim → GGUF-modellek betöltése mappából* alatt minden fájlnál ott van a *Futtatás corbullal* gomb (akkor látszik, ha a `corbul` az alkalmazás mellett vagy a PATH-ban van; a kiadási csomagok tartalmazzák).
- Ha egy importálás meghiúsul, az üzenet megnevezi a fájlt, a bejelentett architektúrát és a napló utolsó sorait, és a corbul automatikusan megpróbálódik.
- A corbul a Beállításokban megadott címen válaszol (`server_url`, alapértelmezetten `http://127.0.0.1:8000`), így a CartaColibri és más, ott kereső programok látják; ha a port foglalt, másikat használ, és az alkalmazás jelzi. Fél másodpercet vár, hogy az előzőleg futott modell felszabadítsa a portot. A kontextuscsomagok polca az alkalmazás adatmappájában van (lásd CONTEXT-PACKS). Leáll, ha leállítod a modellt, másikat indítasz vagy bezárod az alkalmazást. Naplója a *Napló megjelenítése* alatt látszik.
- *Motor a .gguf fájlokhoz* (Modellek ablak és Beállítások): corbul (saját, közvetlen) vagy colibri (natív, előbb konvertál). A corbul az alapértelmezés, ha telepítve van; a *Konvertálás és használat* mindig colibrit használ, és egy olyan család `.gguf`-ja, amelyet a corbul nem valósít meg, akkor is a colibrihez kerül, ha a corbul van kiválasztva. A *Futtatás corbullal* safetensors modellmappát is elindít.
- Az *Ajánlott a corbul motorhoz* minden modelljéhez van letöltés gomb (Python 3.10 vagy újabb kell hozzá): a modell Hugging Face tárolójában felsorolt fájlokat a `<modellmappa>/<tulajdonos>__<név>` mappába tölti, ellenőrzi a szabad helyet, mutatja az előrehaladást, megszakítható, folytatja a félig megírt fájlt, és a méreteket a tároló listájával veti össze. A bejelentkezést kérő, zárt tárolókat jelzi, nem kerüli meg. Csak helyi próbaszerverrel tesztelve, magával a Hugging Facéel nem.
- A *Mappa kiválasztása…* (az archív mappa mezője mellett, és a *Kiválasztás…* a Beállítások > Modellek mellett) megnyitja a rendszer saját mappaválasztóját (Windowson PowerShell, macOS-en `osascript`, Linuxon `zenity` vagy `kdialog`); ha egyik sincs, szól, és az útvonal beillesztése továbbra is működik. A *Modellek betöltése mappából* átvizsgálja a hozzáadott mappákat és az alattuk lévőket, és kilistáz minden `.gguf` fájlt és modellmappát. Valódi asztali gépen nem próbálva.
- Korlátok: a corbul nagyon nagy modelleknél lassabb a colibrinél, nem streameli a szakértőket lemezről, és a saját motorja családjait támogatja; ha nem tudja betölteni a fájlt, az üzenet megmondja, miért.

## Képek, hang, i-quantok, RoBERTa (alpha.24)
Kézzel indítandók a `corbul serve` paranccsal: a `--mmproj VETÍTŐ.gguf` képeket enged a csevegőüzenetekben (`image_url`, csak `data:` URI); a `--whisper MAPPA` a `POST /v1/audio/transcriptions` végpontot adja (csak WAV); az i-quant fájlok (IQ1–IQ3) a processzoron futnak; a RoBERTa/XLM-RoBERTa mappák az `--encoder` kapcsolóval működnek. Csak kis szintetikus modelleken és referenciavektorokon ellenőrizve, valódi fájlon soha.

## Hosszú kérdés gyors beolvasása (alpha.27)

A Gemma 4 legfeljebb 256 tokenes darabokban olvassa a kérdést: minden súlymátrixot darabonként egyszer olvas be, nem tokenenként. A válasz írása továbbra is token-token után történik. Újdonság az alpha.27-ben: hosszú kérdésnél az alkalmazás az első darabokon a videokártyát és a processzort is kipróbálja, a gyorsabbat tartja meg, és kikapcsolja a kártyát, ha a válasza eltér a processzoréétől; a `CORBUL_PREFILL_DEVICE=gpu` vagy `=cpu` az egyik oldalt kényszeríti. Hogy ez egy valódi gépen mennyivel gyorsabb, azt még nem mértük.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

A `corbul bench` megméri, milyen gyorsan olvas és ír egy modell ezen a számítógépen. A kimenetét a sebességről szóló jelentéssel együtt küldd el.

Hosszú kérdés (768 token vagy több) után a corbul az alkalmazás adatainak `state` mappájában (vagy a `--state-dir` / `CORBUL_STATE_DIR` helyen; korlát 2 GB, `--state-max`) elmenti a modell állapotát. Ugyanarról a szövegről szóló új kérdés innen indul, nem olvassa újra a szöveget, újraindítás után sem. Ezt csak a Gemma 4 tudja. A fájlokat csak a tulajdonosuk olvashatja, és a szövegedből származnak: a mappa törlésével eltávolíthatók. Az ellenőrzőpont csak akkor marad meg, ha az odáig tartó olvasás legalább 5 másodpercig tartott (`--state-min-secs`), hogy a gyorsan olvasható szövegek ne töltsék meg a lemezt.
