# Paketi konteksta

Ponovno iskoristite rad obavljen na nekom tekstu kad se on opet pojavi u drukčijem upitu (samo pogonski sustav corbul; clean-room, izvorni kod).

Predmemorija prefiksa pogađa samo kad zajednički tekst dolazi prvi. *Paket* je KV predmemorija jednog teksta izračunatog samostalno i spremljenog na policu (potpisana pohrana snimki s ograničenjem LRU).

`compose` slaže pakete jedan za drugim: reci se kopiraju, a njihovi ključevi rotiraju za razliku u položaju (točno), zatim se početak svakog kasnijeg paketa ponovno računa u rastućim prozorima dok izmjerena promjena redaka ne padne ispod tolerancije. Pitanje se uvijek računa iznova.

`tolerance = 0` ponovno računa sve i jednako je potpunom prefillu. Modeli sa slojevima kliznog prozora, izbačenim predmemorijama ili predmemorijama akceleratora se odbijaju i vraćaju se na običan prefill.

Nije točno dok se ne popravi: stanje s premještenim recima javlja `is_exact() == false` i nikad se ne zapisuje na disk.

Ograničenja: pogonski sustav colibri autora JustVugg ne može izvoziti predmemorije, pa ovo radi samo s corbulom. Testirano na malim sintetičkim modelima; kvaliteta na stvarnim modelima još nije izmjerena.

## Naredbeni redak

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` jednom stavlja na policu svaku datoteku, a zatim odgovara pomoću spremljenih paketa bilo kojim redoslijedom. `--check` također pokreće potpuni prefill i ispisuje razliku u rezultatu i vrijeme svakog.

## Poslužitelj

`corbul serve MODEL --packs DIR [--packs-cap 2g]` dodaje `POST /v1/packs/complete` s `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Odgovor sadrži `text`, `usage` i objekt `packs` (koji su tekstovi već bili na polici, koliko je redaka kopirano, ponovno izračunato, svježe i spremljeno te promjena izmjerena na svakom spoju). Običan tekstualni greedy completion; bez predloška razgovora.

## U Colibri Companionu

Kad su dokumenti uključeni, označite *Ponovno iskoristi raniji rad*. Svaki dohvaćeni odlomak postaje paket označen svojim izvorom (a ne rangom), pa se isti odlomak ponovno koristi bez obzira na redoslijed. Potreban je corbul pokrenut s `--packs`; s bilo kojim drugim pogonskim sustavom postavka se zanemaruje i radi običan razgovor. Odgovor stiže u cijelosti, ne riječ po riječ.
