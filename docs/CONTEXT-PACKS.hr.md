# Paketi konteksta

Ponovno iskoristite rad učinjen na tekstu kada se pojavi opet unutar drukčijeg upita (samo pogon corbul; clean-room, izvorni kôd).

Predmemorija prefiksa pogađa samo kada zajednički tekst dolazi prvi. *Paket* je KV predmemorija jednog teksta izračunata zasebno i držana na polici (potpisana pohrana snimki ograničena LRU-om).

`compose` slaže pakete jedan za drugim: reci se kopiraju, a njihovi ključevi rotiraju za razliku položaja (točno), zatim se početak svakog kasnijeg paketa ponovno izračunava u rastućim prozorima dok izmjerena promjena redaka ne padne ispod tolerancije. Pitanje se uvijek računa iznova.

`tolerance = 0` ponovno izračunava sve i jednako je punom prefillu. Modeli sa slojevima kliznog prozora, izbačenim predmemorijama ili predmemorijama akceleratora se odbijaju i vraćaju na običan prefill.

Nije točno dok se ne popravi: stanje s uvezenim recima javlja `is_exact() == false` i nikada se ne zapisuje na disk.

Ograničenja: JustVuggov pogon colibri ne može izvoziti predmemorije, pa ovo radi samo s corbulom. Testirano na malim sintetičkim modelima; kvaliteta na pravim modelima još nije izmjerena.

## Naredbeni redak

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` jednom odlaže svaku datoteku, zatim odgovara koristeći pohranjene pakete bilo kojim redoslijedom. `--check` također pokreće puni prefill i ispisuje razliku rezultata i vrijeme svakog.

## Poslužitelj

`corbul serve MODEL --packs DIR [--packs-cap 2g]` dodaje `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odgovor ima `text`, `usage` i objekt `packs` (koji su tekstovi već bili na polici, reci kopirani, ponovno izračunati, novi i spremljeni te promjena izmjerena na svakom spoju). Običan pohlepni završetak teksta; bez predloška razgovora.

## U Colibri Companionu

Uz uključene dokumente označite *Reuse earlier work*. Svaki dohvaćeni odlomak postaje paket označen svojim izvorom (a ne rangom), pa se isti odlomak ponovno koristi bez obzira na redoslijed. Treba corbul pokrenut s `--packs`; s bilo kojim drugim pogonom postavka se zanemaruje i radi običan razgovor. Odgovor stiže cijeli, ne riječ po riječ.
