# Startipen le GGUF fišierengo le corbul

Colibri importil numa e familije le modelengiri so implementil (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo thaj nekobor aver). Jekh GGUF le averi familijako, sar Gemma, ni importil pe. Colibri Companion pale probil lesko korkoro motori, **corbul**, so genel o `.gguf` direkto.

- Ande *Mire modelja → Ladin GGUF modelja andar jekh foldero* sako fišieri si les jekh buton *Startin le corbul* (sikado kana `corbul` si paš i aplikacija vaj ando PATH; e arhivurja le lansaripnaskere si les les).
- Kana jekh importipen ni kerel buči, o mesaži phenel o fišieri, lesko phendi arhitektura thaj e paluni riga le jurnaliskere, thaj corbul si probisardo korkoro.
- corbul javapil pe adresa so si ande Setari (`server_url`, implicito `http://127.0.0.1:8000`), vaš kodo CartaColibri thaj aver programe so dikhen kote šaj te dikhen les; te kova port si zaužimo, hasnisarel aver thaj i aplikacija phenel kada. Ažukerel jekh phaki sekunda dži kaj o modeli so sas angluno mukhel o port. O raftu le pachetenca le kontekstosko si ando foldero le datengo le aplikaciako (dikh CONTEXT-PACKS). Ačhel kana tu ačhes o modeli, startines jekh aver vaj phandes i aplikacija. Lesko jurnali sikavel les *Sikav o jurnali*.
- *Motori vaš .gguf fišierja* (prozori Modelja thaj Setari): corbul (peskoro, direkto) vaj colibri (nativo, konvertil angluno). corbul si o implicito kana si instalisardo; *Konvertin thaj hasnisar* hasnisarel sakodrom colibri, thaj jekh `.gguf` le familijako so corbul ni implementil džal ke colibri vi te si alosardo corbul. *Startin le corbul* vi startil jekh foldero le modeleskoro safetensors.
- *Sugerisarde vaš o motori corbul* si les jekh buton vaš ladinipen vaš sako modeli (trebul Python 3.10 vaj maj nevo): ladinel e fišierja kataloginime ando Hugging Face repozitorjo le modeleskoro ande `<foldero le modelengo>/<owner>__<name>`, dikhel o slobodno than, sikavel o progresi, šaj te ačhel pe, džal majdur le jekhe fišierosa so sas ramome ni agorisardo thaj dikhel e mere le katalogosa le repozitorjosko. E repozitorjurja phandle so mangen jekh login si phenle, na rodle jekh drom avri. Probime numa pe jekh lokalo test server, na pe o Hugging Face korkoro.
- *Alosar foldero…* (paš o than le arhivosko folderoskoro, thaj *Alosar…* paš Setari > Modelja) phundravel o dialogo le sistemosko vaš foldero (PowerShell pe Windows, `osascript` pe macOS, `zenity` vaj `kdialog` pe Linux); te naj, phenen tut kada, thaj te ćhives o drom le vastenca kerel buči pale. *Ladin modelja andar jekh foldero* skanil e folderurja so tu thos thaj kola tela lende thaj kataloginel sako `.gguf` thaj sako foldero le modeleskoro. Ni sas probime pe jekh čačo desktopi.
- Limiturja: corbul si maj pomalo sar colibri pe but bare modelja, naj les expert streaming, thaj suportil e familije so lesko motori implementil; te ni šaj te ladinel o fišieri, o mesaži phenel sostar.

## Fotografie, glaso, i-quants, RoBERTa (alpha.24)
Startinen vasteste le `corbul serve`: `--mmproj PROJEKTORO.gguf` mukhel fotografie ando mesaji (`image_url`, numaj `data:` URI); `--whisper FOLDERO` del `POST /v1/audio/transcriptions` (numaj WAV); le i-quant fajli (IQ1–IQ3) bešen ko procesoro; le RoBERTa/XLM-RoBERTa foldere kerenpe buti le `--encoder`. Dikhle numaj pe cikne sintetikone modelja thaj referenco vektora, ni jekhvar pe čačipnaskeri fajla.

## Sigo cititcheski dugo puchipen (alpha.27)

Gemma 4 cinel o puchipen ando kotora ji ki 256 tokenura: sarin matritsa le kilenge cinel pe jekh bar vash o kotor, na jekh bar vash o token. O ladipen le ghinipnasko sa jekh token jekhe-jekhe. Neve ando alpha.27: kana si bari puchipe i aplikacija probil pe e angluno kotora haj e grafikani karta haj o procesori, rakhel e maj zoralo thaj mudarel i karta te lakoro ćaćipen si aver katar o procesori; `CORBUL_PREFILL_DEVICE=gpu` vaj `=cpu` zorarel jekh rig. Keci maj zoralo si pe ćaćimos kompjutera, ni mothodilo hari.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` maril sar sigo cinel thaj ladinel jekh model pe adava kompjuteri. Bichhal leskoro rezultato mishto jekhe lekhipnaha vash i sigopen.

Pala jekh dugo puchipen (768 tokenura vaj buteder) o corbul rakhel o than le modelesko ando dosie `state` le aplikatsiakere datenge (vaj ando `--state-dir` / `CORBUL_STATE_DIR`; limit 2 GB, `--state-max`). Jekh neva puchipen pe o ischi lekhipen shuzhdel katar adaleste, bi te cinel but o lekhipen pale, vi pala o neve startuvipen. Kodo shaj kerel numa Gemma 4. O faili shaj chinen numa lengo develesko, thaj aven katar tiro lekhipen: shin o dosie te nakhaves len. Jekh kontrolno punkto rakhelpe numa te o cinipen dži kaj leste lelas kamoni 5 sekundi (`--state-min-secs`), te na pherenpe o disko le sigo lekhipnenca.
