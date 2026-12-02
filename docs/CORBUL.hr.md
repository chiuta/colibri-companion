# Pokretanje GGUF datoteka pomoću corbula

Colibri uvozi samo obitelji modela koje implementira (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo i još nekoliko). GGUF druge obitelji, na primjer Gemma, ne može se uvesti. Colibri Companion tada pokušava vlastiti pogonski sustav, **corbul**, koji `.gguf` čita izravno.

- U *Moji modeli → Učitaj GGUF modele iz mape* svaka datoteka ima gumb *Pokreni pomoću corbula* (prikazuje se kad je `corbul` uz aplikaciju ili u PATH-u; arhive izdanja ga uključuju).
- Kad uvoz ne uspije, poruka navodi datoteku, njezinu deklariranu arhitekturu i posljednje retke zapisnika, a corbul se isprobava automatski.
- corbul odgovara na adresi određenoj u Postavkama (`server_url`, zadano `http://127.0.0.1:8000`), pa ga CartaColibri i drugi programi koji tamo gledaju mogu vidjeti; ako je taj port zauzet, koristi drugi, a aplikacija to javlja. Čeka pola sekunde da model koji je ranije radio oslobodi port. Polica paketa konteksta nalazi se u podatkovnoj mapi aplikacije (vidi CONTEXT-PACKS). Zaustavlja se kad zaustavite model, pokrenete drugi ili zatvorite aplikaciju. Njegov zapisnik prikazuje *Prikaži zapisnik*.
- *Pogonski sustav za .gguf datoteke* (prozor Modeli i Postavke): corbul (vlastiti, izravni) ili colibri (izvorni, prvo pretvara). corbul je zadan kad je instaliran; *Pretvori i koristi* uvijek koristi colibri, a `.gguf` obitelji koju corbul ne implementira ide na colibri čak i kad je odabran corbul. *Pokreni pomoću corbula* pokreće i mapu modela u formatu safetensors.
- *Preporučeno za pogonski sustav corbul* ima gumb za preuzimanje po modelu (potreban je Python 3.10 ili noviji): dohvaća datoteke navedene u Hugging Face repozitoriju modela u `<models folder>/<owner>__<name>`, provjerava slobodan prostor, prikazuje napredak, može se otkazati, nastavlja napola zapisanu datoteku i provjerava veličine prema popisu repozitorija. Zaštićeni repozitoriji koji traže prijavu se prijavljuju, ne zaobilaze. Testirano samo prema lokalnom probnom poslužitelju, ne prema samom Hugging Faceu.
- *Odaberi mapu…* (uz polje arhivske mape, i *Odaberi…* uz Postavke > Modeli) otvara sistemski dijalog mape (PowerShell na Windowsu, `osascript` na macOS-u, `zenity` ili `kdialog` na Linuxu); ako nijedan ne postoji, bit ćete obaviješteni, a upisivanje putanje i dalje radi. *Učitaj modele iz mape* skenira mape koje dodate i one ispod njih te navodi svaki `.gguf` i mapu modela. Nije isprobano na stvarnom računalu.
- Ograničenja: corbul je sporiji od programa colibri na vrlo velikim modelima, nema prijenos stručnjaka (expert streaming) i podržava obitelji koje njegov vlastiti pogonski sustav implementira; ako ne može učitati datoteku, poruka kaže zašto.

## Slike, zvuk, i-quantovi, RoBERTa (alpha.24)
Pokreću se ručno s `corbul serve`: `--mmproj PROJEKTOR.gguf` dopušta slike u porukama (`image_url`, samo `data:` URI); `--whisper MAPA` poslužuje `POST /v1/audio/transcriptions` (samo WAV); i-quant datoteke (IQ1–IQ3) rade na procesoru; mape RoBERTa/XLM-RoBERTa rade s `--encoder`. Provjereno samo na malim sintetičkim modelima i referentnim vektorima, nikad na stvarnoj datoteci.

## Brzo čitanje dugog pitanja (alpha.27)

Gemma 4 čita pitanje u dijelovima do 256 tokena: svaka matrica težina čita se jednom po dijelu, a ne jednom po tokenu. Pisanje odgovora i dalje ide token po token. Novo u alpha.27: kod dugog pitanja aplikacija na prvim dijelovima isprobava grafičku karticu i procesor, zadržava bržu stranu i isključuje karticu ako se njezin odgovor razlikuje od procesorskog; `CORBUL_PREFILL_DEVICE=gpu` ili `=cpu` nameće jednu stranu. Koliko je to brže na stvarnom računalu još nije izmjereno.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mjeri koliko brzo model čita i piše na ovom računalu. Pošaljite izlaz uz izvještaj o brzini.

Nakon dugog pitanja (768 tokena ili više) corbul čuva stanje modela u mapi `state` u podacima aplikacije (ili u `--state-dir` / `CORBUL_STATE_DIR`; ograničenje 2 GB, `--state-max`). Novo pitanje o istom tekstu kreće odatle umjesto da ponovno čita tekst, čak i nakon ponovnog pokretanja. To može samo Gemma 4. Datoteke može čitati samo vlasnik i potječu iz vašeg teksta: obrišite mapu da ih uklonite. Kontrolna točka čuva se samo ako je čitanje do nje trajalo najmanje 5 sekundi (`--state-min-secs`), kako brzi tekstovi ne bi punili disk.
