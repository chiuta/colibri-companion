# Clean-room postupak

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Hrvatski**

Kratka, iskrena bilješka o tome kako je napisan pogonski sustav u `crates/engine` i `crates/engine-cli` te što „clean-room“ ovdje znači, a što ne znači. To je izjava o postupku, a ne pravno mišljenje.

## Pravila kojih smo se držali

1. **Izvori.** Javne specifikacije i radovi: rasporedi datoteka GGUF i safetensors, polja `config.json` i `tokenizer.json` s Hugging Facea, objavljeni opisi rasporeda blokovske kvantizacije, normativi formata iza dekodera slika i zvuka (RFC 1950/1951, specifikacija PNG-a, ITU T.81, opisi BMP-a i Netpbma, RIFF/WAVE) te radovi iza svake tehnike (varijante pažnje, usmjeravanje MoE-a, Mamba, RWKV, spekulativno dekodiranje, H2O, StreamingLLM, SnapKV, TIES, DARE, vodeni žig s „zelenim popisom“, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Bez kopiranja, bez pregledavanja izvornog koda.** Izvorni kod programa colibri, llama.cpp i drugih pogonskih sustava za zaključivanje nije otvaran niti kopiran tijekom pisanja pogonskog sustava. Kad je neki raspored bio nejasan, rad se zaustavio na javnom opisu, a nesigurnost je zapisana u kod i dokumentaciju.
3. **Orakli umjesto oponašanja.** Svaka brza jezgra (kernel) testira se prema jednostavnoj skalarnoj inačici napisanoj prva; svaki kvantizator prema ručno izračunatim blokovima i povratnim putovanjima (round trip); podijeljene putanje (mreža, strujanje, predmemorije) prema putanji na jednom računalu, bit po bit gdje to dokumentacija obećava. Za tokenizator uspoređujemo i s **referentnim podatkovnim datotekama** (datoteke rječnika i očekivani nizovi tokena) objavljenima u repozitoriju llama.cpp i dohvaćenima kao obični podaci: to su ulazi i očekivani izlazi testova, a ne kod, i rezultat (46 od 46 slučajeva, 12 obitelji) ne govori ništa o ponašanju cijelog modela.
4. **Samo permisivne licencije.** Biblioteka u vrijeme izvođenja ovisi o `serde_json` i `memmap2`. Naredbeni redak ne dodaje ništa osim biblioteke i `serde_json`. GPU paket (crate) dodaje `wgpu` i `pollster` iza značajke `wgpu` (zadano isključeno) i `naga` za testove. Licencije su provjerene pomoću `cargo-deny` na commitu b496ba5; kasnije izmjene još nisu ponovno provjerene, pa je tvrdnja „samo permisivne“ provjerena za taj commit, a za trenutačno stablo očekivana, ne dokazana.
5. **Zlonamjeran ulaz je uobičajen.** Veličine i pomaci pročitani iz datoteka provjeravaju se prije bilo kakve dodjele memorije, prema onoj granici koja vrijedi: stvarnoj duljini datoteke gdje format to dopušta (čitanje GGUF-a koristi duljinu datoteke), inače dokumentiranoj gornjoj granici (`Limits` za slike, gornje granice preuzimanja, proračuni rada za gramatiku i zaključavanje citata, gornje granice dijelova tokenizatora, gornje granice potvrda i rukovanja). Testovi u stilu fuzzinga i protivnički testovi daju skraćene i oštećene datoteke i moraju dobiti pogrešku, a ne rušenje. To smanjuje rizik; nije dokaz da nijedan ulaz ne može izazvati panic.

## Što ovo ne tvrdi

- Clean-room je postupak, a ne jamstvo. Model koji je napisao kod, kao i svaki model, treniran je na javnom tekstu koji može uključivati kod otvorenog koda, pa ne možemo isključiti da je vidio gore navedene projekte. Njih nismo konzultirali i pokušali smo postupak učiniti vidljivim čuvajući u kodu orakle, testove i izvor svake formule.
- Nekoliko formula (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix i dodaci za GGUF, blokovi za sliku i zvuk) napisano je prema objavljenim opisima i sjećanju na njih te provjereno samo na unutarnju dosljednost, jer nije bila dostupna nijedna stvarna kontrolna točka (checkpoint). Mogu se u pojedinostima razlikovati od reference; smatrajte ih neprovjerenima dok ih netko ne pokrene na stvarnim modelima.
- Kompatibilnost s datotekama drugih pogonskih sustava cilj je, a ne provjerena činjenica (vidi „Provjereno i neprovjereno“ u [ENGINE.md](ENGINE.hr.md)).
- Izjava obuhvaća kod, a ne modele koje pokrećete: modeli imaju vlastite licencije.

Ako pronađete mjesto na kojem pogonski sustav preblisko reproducira tuđi kod, otvorite prijavu (issue); prepisat ćemo ga.
