# Clean-room pogon (`companion-engine` i `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · [Українська](ENGINE.uk.md) · [Romani čhib](ENGINE.rmy.md) · [Türkçe](ENGINE.tr.md) · [Qırımtatarca](ENGINE.crh.md) · [Русский](ENGINE.ru.md) · [Српски](ENGINE.sr.md) · [Slovenčina](ENGINE.sk.md) · [Български](ENGINE.bg.md) · **Hrvatski** · [Ελληνικά](ENGINE.el.md) · [ייִדיש](ENGINE.yi.md) · [Čeština](ENGINE.cs.md) · [Polski](ENGINE.pl.md) · [Հայերեն](ENGINE.hy.md) · [Русиньскый язык](ENGINE.rue.md) · [Shqip](ENGINE.sq.md) · [Македонски](ENGINE.mk.md) · [Esperanto](ENGINE.eo.md) · [Latina](ENGINE.la.md)

Ostali dokumenti: [INNOVATIONS.md](INNOVATIONS.md) · [QUICKSTART.md](QUICKSTART.md) · [CLEANROOM.md](CLEANROOM.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.md)

**Status: alfa.** Sve niže testirano je na malim sintetičkim kontrolnim točkama, na referentnim datotekama tokenizatora i na snimljenom uzorku teksta. **Autori nisu kroz ovaj pogon pokrenuli nijedan pravi model preuzet s Hugging Facea**, nijedan GPU nije izvršio ništa od toga, a putovi kôda za ARM, macOS i Windows ovdje nisu pokrenuti. Pročitajte „Provjereno i neprovjereno” prije nego što povjerujete nekoj tvrdnji. `corbul capabilities` ispisuje ista ograničenja iz samog binarnog programa.

## Što je to

Lokalni pogon za zaključivanje jezičnih modela, napisan od nule u Rustu iz javnih opisa formata datoteka i objavljenih radova.

| Paket | Što je |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formati datoteka, tokenizator, kvantizacija, prolazi unaprijed, uzorkovanje i dodatni alati iz INNOVATIONS.md. Ovisnosti u vrijeme izvođenja: samo `serde_json` i `memmap2`. |
| `crates/engine-cli` (`corbul`) | Naredbeni redak i lokalni poslužitelj kompatibilan s OpenAI-jem / Ollamom / Anthropicom s ugrađenim web-sučeljem. Ovisi o biblioteci i `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL jezgre i njihova CPU emulacija. Pokretač uređaja (`wgpu`, `pollster`) nalazi se iza cargo značajke `wgpu`, koja je prema zadanim postavkama isključena. **`corbul` ne radi na njoj; izgrađen s `--features gpu`, `corbul doctor` samo ispisuje njezino izvješće o mogućnostima.** |

Odvojen je od desktop aplikacije Colibri Companion i ne zamjenjuje je; ona i dalje pokreće JustVuggov colibri. Korištenje ovog pogona kao alternativnog pozadinskog sustava aplikacije planirano je, nije učinjeno.

## Što podržava

**Datoteke.** GGUF v2 i v3 (zaglavlje i tablica tenzora čitaju se bez dodirivanja težina); strujeći GGUF pisač za izlaze veće od RAM-a; safetensors, jedan ili podijeljen s indeksom; Hugging Face `config.json`, `tokenizer.json` i predlošci razgovora; preuzimatelj modela (modul `hub`, preko `curl`, s `wget` kao anonimnom rezervom; nastavak, provjere SHA-256, preuzimanja prikvačena na commit, gornje granice veličine, odbijanje preusmjeravanja na obični http).

**Kvantizacija.** Dekodirano: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 vrsta). Koderi postoje za iste vrste, s ponderiranjem matricom važnosti i receptima po tenzoru. Težine ostaju kvantizirane u memoriji; umnožak matrice i vektora nikada ne širi cijelu matricu. **Nije podržano:** ostale i-kvantizacije (IQ1, IQ2, IQ3), čije tablice pretraživanja ovdje nisu reproducirane, i svaka vrsta koje nema na popisu. IQ4_NL i IQ4_XS napisani su iz opisa formata i provjereni ručno izgrađenim blokovima; nijedna datoteka izrađena drugim alatom nije pročitana.

**Arhitekture.**

| Obitelj | Stanje u `corbul` |
|---|---|
| Gusti dekoderi: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 i slični (RMS ili layer norma, GQA/MQA, RoPE s linearnim, Llama-3, YaRN i LongRoPE skaliranjem i djelomičnom rotacijom, QK-norma, pomaci, meko ograničavanje, klizni prozori, MLP s vratima ili običan) | Učitano i pokreće se (predložak razgovora, serve, sve opcije) |
| Mixture of experts: Mixtral, Qwen-MoE, GGUF složeni stručnjaci, zajednički stručnjaci, usmjereni stručnjaci strujeni s diska uz LRU predmemoriju | Učitano i pokreće se |
| Prostor stanja: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Pokreću `generate` i `chat` kao **nastavak običnog teksta**: bez predloška razgovora, bez strukturiranog izlaza, bez `serve`. RWKV u GGUF obliku nije podržan (samo safetensors) |
| Hibridni: Jamba i Bamba (modul `hybrid`) | Isto kao redak prostora stanja. Zamba i Zamba2 nisu podržani |
| Višeglava latentna pažnja (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Samo biblioteka.** Blok postoji i testiran je na unutarnju dosljednost, ali `corbul` ne sastavlja takav model (`corbul capabilities` kaže ne) |
| Koder vida (ViT, CLIP, SigLIP; modul `vision`, dekoderi u `imageio`) i govorno sučelje plus pokretač s rasporedom Whispera (modul `audio`) | **Samo biblioteka.** `corbul` prihvaća samo tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modeli koder-dekoder (T5…), RoBERTa/XLM-R i drugi koderi koji nisu BERT | Nije podržano; `corbul` to kaže umjesto da pogađa |
| Koderi obitelji BERT (BERT, MiniLM, bge, e5, ms-marco cross-koderi; moduli `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Samo mape Hugging Facea. Provjereno prema običnoj f64 referenci, a WordPiece tokenizator prema BERT referenci llama.cpp-a (46 od 46 slučajeva); nijedna prava kontrolna točka nije pokrenuta |
| Krajnje točke ugradnji (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Rade: združena završna skrivena stanja (mean, last ili first), po zadanom jedinične duljine |
| Krajnje točke za rerank | Odgovaraju 501 (nije implementirano) |

**Tokenizator.** Modeli BPE na razini bajta i u stilu SentencePiecea, pravila pretokenizatora za 12 obitelji, dodani tokeni, povratak na bajtove, predlošci iz `tokenizer_config.json` i GGUF metapodataka. WordPiece (obitelj BERT) ima vlastiti tokenizator u modulu `wordpiece`: Hugging Face `tokenizer.json` i GGUF `bert` vokabulari, 46 od 46 slučajeva jednako BERT referenci llama.cpp-a.

**Uzorkovanje.** Temperatura, top-k, top-p, min-p, typical-p, kazne za ponavljanje / prisutnost / učestalost, Mirostat 1 i 2, DRY, XTC, JSON specifikacija uzorkivača, nasumičnost sa sjemenom; ograničeno dekodiranje preko JSON-a, JSON sheme, regularnog izraza ili GBNF gramatike (s proračunima rada kako zlonamjerna gramatika ne bi mogla zamrznuti proces); pomak logita i zaustavni nizovi preko poslužitelja. Spekulativno dekodiranje: model-skica, prompt lookup, samospekulacija (vidi INNOVATIONS.md).

**Poslužitelj.** `corbul serve` nudi `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` i `/v1/messages/count_tokens` (u Anthropicovu stilu), Ollamine krajnje točke `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, upravljanje modelima `/models`, `/models/load`, `/models/unload`, plus `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` i web-sučelje na `/` i `/ui` (osam jezika). Pozivanje alata podržano je preko predložaka razgovora. Rute ugradnji (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vraćaju jedan vektor po ulazu iz završno normaliziranih skrivenih stanja zadnjeg sloja; tijelo prima `input` (niz, id-ove tokena ili popis jednog ili drugog; najviše 64 ulaza i 65,536 tokena), `pooling` (`mean` zadano, `last`, `first`), `normalize` (zadano true), `dimensions`, `truncate` i `encoding_format` (`float` ili `base64`). Namijenjene su dekoderskim modelima, čiji su vektori upotrebljivi, ali nisu trenirani za dohvat. S `--encoder FOLDER` (mapa obitelji BERT) iste rute odgovaraju iz tog kodera kada je `model` naziv njegove mape ili nijedan dekoder nije učitan, koristeći združivanje s kojim je treniran (`pooling` može biti `cls` ili `mean`); `/v1/rerank` i `/rerank` tada ocjenjuju `documents` prema `query` cross-koderom (`top_n`, `return_documents`). Bez `--encoder` rute za rerank odgovaraju 501; koder bez klasifikacijske glave odgovara 400. Odgovori strujanjem ne nose blok s navodima.

**Hardver.** CPU jezgre biraju se u vrijeme izvođenja: skalarna, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon i neon+dotprod (aarch64); `ENGINE_SIMD` nameće jednu. Trajni skup dretvi, otkrivanje hardvera i NUMA-e te planer (`corbul plan`, `corbul doctor`) odlučuju što ostaje u RAM-u. GPU jezgre nikada nisu pokrenute na GPU-u (vidi niže).

## Točnost

- **Gusti f32 težine:** skupni i jednotokenski putovi, mreža, strujanje slojeva i predmemorije daju bitovno identične logite.
- **Kvantizirane težine:** bitovna identičnost između skupne i jednotokenske evaluacije vrijedi samo kada je `exact_batch` uključen. Provjera, samospekulativni krugovi provjere i izvršitelj skupnog obrađivanja uključuju ga. Običan prefill koristi bržu putanju dekvantiziraj-pa-popločaj i od jednotokenske se evaluacije razlikuje samo šumom zaokruživanja.
- **Reproducibilni način** (`--reproducible` ili `ENGINE_REPRODUCIBLE=1`): identični rezultati kroz x86 varijante jezgri i brojeve dretvi koje smo mogli testirati. ARM nije testiran. Košta brzinu.
- Mirostat 1 u svojoj procjeni koristi broj preostalih kandidata, a ne veličinu rječnika (dokumentirano odstupanje).

## Provjereno i neprovjereno

| Područje | Stanje |
|---|---|
| Jedinični, integracijski, neprijateljski i fuzz testovi na sintetičkim kontrolnim točkama (Linux x86-64). Brojevi se mijenjaju sa svakim commitom; pokrenite `cargo test --workspace` za trenutni broj | Prolaze pri zadnjem punom pokretanju. Zlonamjerne i skraćene datoteke vraćaju pogreške. |
| Tokenizator prema referentnim datotekama llama.cpp-a, 12 obitelji | 46 od 46 slučajeva jednako (referentne datoteke dohvaćene s GitHuba; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Samo tokenizator, ne cijeli modeli. |
| Pravi Hugging Face model kroz `corbul` (bilo koja obitelj) | **Autori nisu pokrenuli.** Izgradbeni sandbox nije mogao doći do huggingface.co. Ručni CI posao pokreće sićušan llama GGUF (`stories260K`) kroz CLI; još nije pokrenut |
| Permutacija redaka Q/K u stilu llama.cpp-a, varijante GGUF metapodataka | Implementirano iz javnih opisa; nije provjereno na pravim datotekama |
| Kvantizatori i dekvantizatori | Ručno izračunati blokovi i povratna putovanja; nisu uspoređeni s datotekama koje pišu drugi alati |
| GPU izvršavanje | **Nije pokrenuto.** Jezgre se provjeravaju samo s `naga` i Rust emulacijom; `corbul` ih ne koristi |
| ARM / NEON, macOS, Windows | **Ovdje nije pokrenuto.** Sonde se testiraju na snimljenom uzorku teksta. CI tijek rada ima matricu za njih, ali nikada nije pokrenut |
| Mamba, RWKV, Jamba/Bamba, MLA, vid, zvuk | Samo testovi unutarnje dosljednosti; nijedna prava kontrolna točka nije korištena |
| Mreža | Samo loopback; autentificirano, nije šifrirano; bez mjerenja brzine |
| Brzina | **Nema pouzdanih brojeva.** Računalo za izgradnju imalo je dvije dijeljene jezgre. Brzine autopilota su procjene |
| Licence ovisnosti | Provjereno s `cargo-deny` na commitu b496ba5; kasnije promjene nisu ponovno provjerene |
| Prijevodi dokumenata | Uz pomoć stroja; još bez izvorne recenzije |

## Varijable okoline

| Varijabla | Učinak |
|---|---|
| `COLIBRI_THREADS` | Veličina globalnog skupa dretvi (zadano: iskoristive jezgre). Prvo je čita biblioteka |
| `ENGINE_SIMD` | Nameće varijantu jezgre po imenu (mjerila, prijave grešaka) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` ili `on`: reproducibilni način od početka |
| `ENGINE_BACKEND` | `cpu`, `gpu` ili `auto` (nepostavljeno = auto). `corbul` u oba slučaja radi na CPU-u |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Odabir adaptera za GPU paket: indeks, grafički API, dopuštanje softverskog adaptera. `corbul` ih ne koristi |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Pristupni token za zaštićene repozitorije (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrcalo hosta Hugging Face |
| `CORBUL_TOKEN` | Zajednički bearer token za `corbul serve` (isto što i `--token`) |
| `CORBUL_MESH_KEY` | Ključ mreže za `worker` i `--workers`/`--discover` (isto što i `--key`) |
| `CORBUL_CONFIG_DIR` | Gdje se čuvaju Modelfileovi stvoreni s `POST /api/create` (isto što i `--config-dir`; zadano `~/.config/corbul`) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Čita ih sonda hardvera na Windowsima; ne postavljate ih |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Kontrole testnog paketa: mapa vokabulara, ograničavanje obitelji, neuspjeh preskočenog testa, neuspjeh kada nema `curl`/`wget`, ponovno generiranje zlatnih hasheva, veličina neprijateljskog pokretanja |

## Clean-room izjava

Nijedan kôd iz colibrija, llama.cpp-a ni bilo kojeg drugog pogona za zaključivanje nije pročitan niti kopiran tijekom pisanja ovog pogona. Formati i algoritmi potječu iz javnih specifikacija, radova i rasporeda datoteka. Model koji je napisao kôd treniran je na javnom tekstu koji može uključivati takve projekte; za postupak i njegova ograničenja vidi [CLEANROOM.md](CLEANROOM.md).

## Kako se uspoređuje s drugim lokalnim pogonima

Nismo proveli izravno mjerenje, pa ovdje nema tvrdnji o brzini ni kvaliteti.

- Utvrđeni pogoni (llama.cpp, Ollama, mistral.rs, vLLM) pokretani su na tisućama pravih kontrolnih točaka, imaju radne GPU pozadinske sustave, pokrivaju više arhitektura i formata kvantizacije uključujući i-kvantizacije te rukuju modelima vida. Ovaj pogon još nema nijedan takav dokaz. Ako trebate nešto što danas radi na određenom velikom modelu, upotrijebite jedan od njih.
- Što ovaj pogon pokušava raditi drukčije: ugrađeni alati cjelovitosti (navodi zaključani citatima, reproducibilni način s potvrdama, analitika nesigurnosti, planer koji kaže „ovo neće raditi” umjesto da se sruši), jezični alati s rumunjskim na prvom mjestu, modeli veći od vašeg RAM-a ili vašeg računala, mala Rust baza kôda s dvije ovisnosti biblioteke i samo permisivne licence.

## Karta biblioteke

Formati i učitavanje: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeli: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Izvođenje: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Osobite značajke: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Računanje u vrijeme testiranja, podešavanje, dohvat: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodalno: `vision`, `audio`. Koje od njih `corbul` doseže navedeno je u INNOVATIONS.md; API-ji biblioteke još se mogu mijenjati.
