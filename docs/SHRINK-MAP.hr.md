# Skupljeni paketi i karte predmemorije

Dva proširenja paketa konteksta ([CONTEXT-PACKS.md](CONTEXT-PACKS.md), samo pogon corbul; clean-room, izvorni kôd).

## Skupljeni paketi

Kada se tekstovi i pitanje zajedno ne uklapaju u prozor modela, paketi se odbijaju. Uz skupljanje se umjesto toga skraćuju: `corbul packs --shrink auto` (skuplja samo koliko je potrebno) ili `--shrink R` (uvijek zadržava otprilike udio `R`, od 0,1 do 1 redaka svakog paketa). Isto vrijedi za polje `"shrink": "auto"` (ili broj) u `/v1/packs/complete`; odgovor tada navodi što je skupljeno (`"shrunk"`).

Kako: zadnjih `--shrink-window` tokena paketa (zadano 16) ponovno se čita i glasa za retke koje treba zadržati (SnapKV); prvi se reci uvijek zadržavaju (pažnja se tamo nakuplja); vrijednosti koje ostaju ponovno se prilagođavaju ([KV-FIT.md](KV-FIT.md); `--no-refit` to isključuje). Zadržani se ključevi zatim rotiraju na položaje svojih novih mjesta, pa paket postaje *točno predmemorija svojeg skraćenog teksta*: može se spajati i popravljati kao svaki drugi paket, a uz potpuni popravak odgovor je jednak običnom prefillu skraćenog teksta. Prvih `--shrink-skip` tekstova (zadano 1, obično upute) ostavlja se cijelo. Skupljanje se događa pri sastavljanju paketa; polica čuva pune pakete.

U Colibri Companionu: *Documents → Context packs (corbul)* → *Shrink texts that are too long*.

Ograničenja: informacije se gube, a koliko ovisi o modelu i tekstu (izmjerite to s `corbul kvfit` ili prozorom *Measure cache shrinking…*); modeli sa slojevima kliznog prozora, predmemorije Q8 i predmemorije akceleratora se odbijaju; ako se tekstovi ne uklope ni kada se ukloni svaki tekst koji se može skupiti, zahtjev ne uspijeva. Do sada testirano samo na sitnim nasumičnim modelima.

## Karte predmemorije između različitih modela

Paket koji je napisao jedan model beskoristan je drugome. Ako dva modela dijele tokenizator, njihovi retci predmemorije za *iste tokene* mogu se povezati: `corbul map-fit SRC DST --text FILE --out MAP` čita tekst s oba modela i prilagođava, po sloju, linearnu kartu (ridge najmanji kvadrati, sa srednjom vrijednošću) iz SRC-ovih redaka ključeva i vrijednosti u retke DST-a. Ključevi se uspoređuju bez svojeg položaja (rotiraju se natrag na 0 i ponovno rotiraju pri ulasku), pa rotacijske tablice i veličine glava mogu biti različite; slojevi se uparuju po relativnoj dubini. Ispisuje pogrešku na recima izostavljenima iz prilagodbe pokraj pogreške nagađanja srednje vrijednosti i upozorava ako karta nije bolja.

`corbul map-check SRC DST --map MAP --text FILE --question Q` dijeli tekst na dva paketa koje je napisao SRC, unosi ih u DST kroz kartu i odgovara na tri načina: vlastitim punim prefillom DST-a (istina), kartiranom predmemorijom s uobičajenim popravkom (`--tolerance`, zadano 0,02) i kartiranom predmemorijom bez popravka. Ispisuje ponovno izračunate retke i koliko je svaki odgovor udaljen od istine.

Kartirani redak samo je nagađanje: uvezeni su reci označeni kao približni, a popravak ponovno izračunava onoliko koliko je potrebno (sve uz toleranciju 0, što je jednako običnom prefillu). Loša karta stoga košta vrijeme, nikada ispravnost. Ulazna točka u biblioteci je `ctxpack::compose_mapped`.

Ograničenja: tokenizatori moraju davati identične id-ove (provjerava se, inače se ništa ne prilagođava); karta vrijedi za jedan par modela (provjeravaju se otisci); njezina je veličina `kd × kd' × layers × 8` bajtova; prilagodba drži kalibracijske retke u memoriji (`--rows`, zadano 1024). Linearna karta između predmemorija nepovezanih modela može biti slaba; isplati li se za vaš par, može se samo izmjeriti. Još nije u poslužitelju ni u Companionu, a ništa nije izmjereno na pravom paru modela.
