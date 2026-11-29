# Skupljeni paketi i karte predmemorije

Dva proširenja paketa konteksta ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), samo pogonski sustav corbul; clean-room, izvorni kod).

## Skupljeni paketi

Kad se tekstovi i pitanje zajedno ne uklapaju u prozor modela, paketi se odbijaju. Sa skupljanjem se umjesto toga skraćuju: `corbul packs --shrink auto` (skupi samo koliko je potrebno) ili `--shrink R` (uvijek zadrži otprilike udio `R`, od 0,1 do 1 redaka svakog paketa). Isto vrijedi za polje `"shrink": "auto"` (ili broj) u `/v1/packs/complete`; odgovor tada navodi što je skupljeno (`"shrunk"`).

Kako: posljednjih `--shrink-window` tokena paketa (zadano 16) ponovno se čita i glasuje za retke koje treba zadržati (SnapKV); prvi reci uvijek se zadržavaju (tamo se nakuplja pažnja); vrijednosti koje ostaju ponovno se prilagođavaju ([KV-FIT.md](KV-FIT.md); `--no-refit` to isključuje). Zadržani ključevi zatim se rotiraju na položaje svojih novih mjesta, pa paket postaje *točno predmemorija svojeg skraćenog teksta*: može se spajati i popravljati kao svaki drugi paket, a uz potpuni popravak odgovor je jednak običnom prefillu skraćenog teksta. Prvih `--shrink-skip` tekstova (zadano 1, obično upute) ostavlja se cijelima. Skupljanje se događa pri slaganju paketa; polica čuva pune pakete.

U Colibri Companionu: *Dokumenti → Paketi konteksta (corbul)* → *Skupi tekstove koji su predugi*.

Ograničenja: informacije se gube, koliko ovisi o modelu i tekstu (izmjerite pomoću `corbul kvfit` ili prozora *Izmjeri smanjivanje predmemorije…*); modeli sa slojevima kliznog prozora, Q8 predmemorije i predmemorije akceleratora se odbijaju; ako se tekstovi ne uklapaju ni kad se ukloni svaki tekst koji se može skupiti, zahtjev ne uspijeva. Zasad testirano samo na sitnim nasumičnim modelima.

## Karte predmemorije među različitim modelima

Paket koji je napisao jedan model beskoristan je drugom. Ako dva modela dijele tokenizator, njihovi reci predmemorije za *iste tokene* mogu se povezati: `corbul map-fit SRC DST --text FILE --out MAP` čita tekst s oba modela i po sloju prilagođava linearnu kartu (ridge najmanjih kvadrata, sa srednjom vrijednosti) od redaka ključeva i vrijednosti modela SRC do onih modela DST. Ključevi se uspoređuju bez njihova položaja (rotiraju se natrag na 0 i ponovno rotiraju pri unosu), pa se rotacijske tablice i veličine glava mogu razlikovati; slojevi se uparuju prema relativnoj dubini. Ispisuje pogrešku na recima izuzetim iz prilagodbe uz pogrešku pogađanja srednje vrijednosti te upozorava ako karta nije bolja.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dijeli tekst na dva paketa koja je napisao SRC, unosi ih u DST preko karte i odgovara na tri načina: vlastiti potpuni prefill modela DST (istina), preslikana predmemorija s uobičajenim popravkom (`--tolerance`, zadano 0,02) i preslikana predmemorija bez popravka. Ispisuje ponovno izračunate retke i koliko je svaki odgovor udaljen od istine.

Preslikani redak samo je pogodak: uvezeni reci označeni su kao približni, a popravak ponovno računa koliko god je potrebno (sve uz toleranciju 0, što je jednako običnom prefillu). Loša karta stoga košta vrijeme, nikad ispravnost. Ulazna točka biblioteke je `ctxpack::compose_mapped`.

Ograničenja: tokenizatori moraju davati identične id-ove (provjerava se, inače se ništa ne prilagođava); karta vrijedi za jedan par modela (provjeravaju se otisci); njezina je veličina `kd × kd' × layers × 8` bajtova; prilagodba drži kalibracijske retke u memoriji (`--rows`, zadano 1024). Linearna karta između predmemorija nepovezanih modela može biti loša; isplati li se za vaš par može se samo izmjeriti. Još nije u poslužitelju ni u Companionu, a na stvarnom paru modela ništa nije izmjereno.
