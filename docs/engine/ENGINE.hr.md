# Clean-room pogonski sustav (`companion-engine` i `corbul`)

[English](ENGINE.md) · [Română](ENGINE.ro.md) · [Français](ENGINE.fr.md) · [Italiano](ENGINE.it.md) · [Español](ENGINE.es.md) · [Português](ENGINE.pt.md) · [Deutsch](ENGINE.de.md) · [Magyar](ENGINE.hu.md) · **Hrvatski**

Ostali dokumenti: [INNOVATIONS.md](INNOVATIONS.hr.md) · [QUICKSTART.md](QUICKSTART.hr.md) · [CLEANROOM.md](CLEANROOM.hr.md) · [CHANGES-SECURITY.md](CHANGES-SECURITY.hr.md)

**Status: alfa.** Sve navedeno u nastavku testirano je na malim sintetičkim kontrolnim točkama (checkpoint), na referentnim datotekama tokenizatora i na snimljenom uzorku teksta. **Autori nisu kroz ovaj pogonski sustav pokrenuli nijedan stvarni model preuzet s Hugging Facea**, grafička kartica ga je pokrenula samo u zapisniku jednog testera (RTX 2080: dio matrica modela Gemma 4; točnost u odnosu na procesor i brzina nisu mjereni), a putanje koda za ARM, macOS i Windows ovdje nisu pokretane. Pročitajte „Provjereno i neprovjereno“ prije nego što povjerujete bilo kojoj tvrdnji. `corbul capabilities` ispisuje ista ograničenja iz samog izvršnog programa.

## Što je to

Lokalni pogonski sustav za zaključivanje (inferenciju) jezičnih modela, napisan od nule u Rustu prema javnim opisima formata datoteka i objavljenim radovima.

| Crate | Što je |
|---|---|
| `crates/engine` (`companion-engine`) | Biblioteka: formati datoteka, tokenizator, kvantizacija, prolazi unaprijed (forward pass), uzorkovanje i dodatni alati iz INNOVATIONS.md. Ovisnosti u vrijeme izvođenja: samo `serde_json` i `memmap2`. |
| `crates/engine-cli` (`corbul`) | Naredbeni redak i lokalni poslužitelj kompatibilan s OpenAI-jem, Ollamom i Anthropicom, s ugrađenim web-sučeljem. Ovisi o biblioteci i `serde_json`. |
| `crates/engine-gpu` (`companion-engine-gpu`) | WGSL jezgre (kernels) i njihova emulacija na procesoru. Izvršitelj na uređaju (`wgpu`, `pollster`) nalazi se iza cargo značajke `wgpu`, koja je zadano isključena. **Izdane verzije programa `corbul` koriste `--features wgpu`: gusti modeli i Gemma 4 stavljaju svoje velike matrice na karticu unutar memorijskog proračuna (90 % kartice, uvijek ostavljajući 1,5 GB slobodno), a ostatak drže na procesoru; bez te značajke `corbul doctor` samo ispisuje svoje izvješće o mogućnostima.** |

Odvojen je od stolne aplikacije Colibri Companion i ne zamjenjuje je; ona i dalje upravlja programom colibri autora JustVugg. Korištenje ovog pogonskog sustava kao alternativne pozadinske komponente aplikacije planirano je, ali nije učinjeno.

## Što podržava

**Datoteke.** GGUF v2 i v3 (zaglavlje i tablica tenzora čitaju se bez diranja težina); GGUF pisač koji radi strujanjem za izlaze veće od RAM-a; safetensors, jedan ili podijeljen na dijelove s indeksom; Hugging Face `config.json`, `tokenizer.json` i predlošci razgovora; preuzimač modela (modul `hub`, putem `curl`, s `wget` kao anonimnom rezervnom opcijom; nastavak, SHA-256 provjere, preuzimanja prikvačena na commit, gornje granice veličine, odbijanje preusmjeravanja na običan http).

**Kvantizacija.** Dekodira: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS (16 vrsta). Koderi postoje za iste vrste, uz vaganje matricom važnosti (importance matrix) i recepte po tenzoru. Težine u memoriji ostaju kvantizirane; umnožak matrice i vektora nikad ne širi cijelu matricu. **Nije podržano:** ostali i-kvanti (IQ1, IQ2, IQ3), čije tablice pretraživanja ovdje nisu reproducirane, i svaka vrsta koje nema na popisu. IQ4_NL i IQ4_XS napisani su prema opisu formata i provjereni ručno izgrađenim blokovima; nijedna datoteka napravljena drugim alatom nije pročitana.

**Arhitekture.**

| Obitelj | Stanje u `corbul` |
|---|---|
| Gusti dekoderi: Llama, Mistral, Qwen 2/3, Gemma 1–3, Phi-3, StarCoder2 i slični (RMS ili layer norm, GQA/MQA, RoPE s linearnim, Llama-3, YaRN i LongRoPE skaliranjem i djelomičnom rotacijom, QK-norm, pristranosti (biases), soft-capping, klizni prozori, MLP s vratima ili običan) | Učitano i pokreće se (predložak razgovora, serve, sve opcije) |
| Mješavina stručnjaka: Mixtral, Qwen-MoE, GGUF složeni stručnjaci, zajednički stručnjaci, usmjereni stručnjaci koji se strujaju s diska uz LRU predmemoriju | Učitano i pokreće se |
| Prostor stanja: Mamba-1, Mamba-2, RWKV-6, RWKV-7 (modul `ssm`) | Pokreću ga `generate` i `chat` kao **nastavak običnog teksta**: bez predloška razgovora, bez strukturiranog izlaza, bez `serve`. RWKV u GGUF obliku nije podržan (samo safetensors) |
| Hibridni: Jamba i Bamba (modul `hybrid`) | Isto kao redak za prostor stanja. Zamba i Zamba2 nisu podržani |
| Višeglava latentna pažnja (DeepSeek-V2/V3, Kimi-K2; modul `mla`) | **Samo biblioteka.** Blok postoji i testiran je na unutarnju dosljednost, ali `corbul` ne sastavlja takav model (`corbul capabilities` kaže ne) |
| Koder za sliku (ViT, CLIP, SigLIP; modul `vision`, dekoderi u `imageio`) i ulazni stupanj za govor plus izvršitelj u rasporedu Whispera (modul `audio`) | **Samo biblioteka.** `corbul` prihvaća samo tekst |
| Falcon, GPT-2, GPT-J, OPT, BLOOM, MPT, OLMoE, gpt-oss, modeli koder-dekoder (T5…), RoBERTa/XLM-R i drugi koderi koji nisu BERT | Nije podržano; `corbul` to kaže umjesto da pogađa |
| Koderi iz obitelji BERT (BERT, MiniLM, bge, e5, ms-marco unakrsni koderi; moduli `bert`, `wordpiece`) | `corbul embed`, `corbul rerank`, `corbul serve --encoder`. Samo mape s Hugging Facea. Provjereno prema običnoj f64 referenci, a WordPiece tokenizator prema BERT referenci programa llama.cpp (46 od 46 slučajeva); nijedna stvarna kontrolna točka nije pokrenuta |
| Krajnje točke za ugradnje (embeddings) (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) | Rade: objedinjena završna skrivena stanja (srednja vrijednost, zadnje ili prvo), zadano jedinične duljine |
| Krajnje točke za ponovno rangiranje | Odgovaraju 501 (nije implementirano) |

**Tokenizator.** Modeli BPE na razini bajtova i u stilu SentencePiece, pravila predtokenizatora za 12 obitelji, dodani tokeni, povratak na bajtove, predlošci iz `tokenizer_config.json` i GGUF metapodataka. WordPiece (obitelj BERT) ima vlastiti tokenizator u modulu `wordpiece`: Hugging Face `tokenizer.json` i GGUF `bert` rječnici, 46 od 46 slučajeva jednako BERT referenci programa llama.cpp.

**Uzorkovanje.** Temperatura, top-k, top-p, min-p, typical-p, kazne za ponavljanje / prisutnost / učestalost, Mirostat 1 i 2, DRY, XTC, JSON specifikacija uzorkivača, slučajnost s početnom vrijednošću (seed); ograničeno dekodiranje po JSON-u, JSON shemi, regularnom izrazu ili GBNF gramatici (s proračunima rada kako zlonamjerna gramatika ne bi mogla zamrznuti proces); pristranost logita i zaustavni nizovi putem poslužitelja. Spekulativno dekodiranje: pomoćni (draft) model, pretraživanje po upitu (prompt lookup), samospekulacija (vidi INNOVATIONS.md).

**Poslužitelj.** `corbul serve` nudi `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages` i `/v1/messages/count_tokens` (u stilu Anthropica), Ollama krajnje točke `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/create`, `/api/delete`, `/api/ps`, `/api/version`, upravljanje modelima `/models`, `/models/load`, `/models/unload`, te `/metrics`, `/props`, `/slots`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/v1/capabilities`, `/v1/quotes/verify` i web-sučelje na `/` i `/ui` (osam jezika). Pozivanje alata podržano je putem predložaka razgovora. Rute za ugradnje (`/v1/embeddings`, `/api/embed`, `/api/embeddings`) vraćaju jedan vektor po ulazu iz završno normaliziranih skrivenih stanja zadnjeg sloja; tijelo zahtjeva prima `input` (niz znakova, ID-ove tokena ili popis jednog ili drugog; najviše 64 ulaza i 65.536 tokena), `pooling` (`mean` zadano, `last`, `first`), `normalize` (zadano true), `dimensions`, `truncate` i `encoding_format` (`float` ili `base64`). Namijenjene su dekoderskim modelima, čiji su vektori upotrebljivi, ali nisu trenirani za dohvaćanje. S `--encoder FOLDER` (mapa iz obitelji BERT) iste rute odgovaraju iz tog kodera kad je `model` naziv njegove mape ili nijedan dekoder nije učitan, koristeći objedinjavanje s kojim je treniran (`pooling` može biti `cls` ili `mean`); `/v1/rerank` i `/rerank` tada ocjenjuju `documents` prema `query` unakrsnim koderom (`top_n`, `return_documents`). Bez `--encoder` rute za ponovno rangiranje odgovaraju 501; koder bez klasifikacijske glave odgovara 400. Odgovori koji se strujaju ne nose blok s citatima.

**Sklopovlje.** CPU jezgre biraju se u vrijeme izvođenja: scalar, avx2+fma, avx2+fma+avxvnni, avx512, avx512+vnni (x86-64), neon i neon+dotprod (aarch64); `ENGINE_SIMD` prisiljava jednu. Trajni skup niti, otkrivanje sklopovlja i NUMA te planer (`corbul plan`, `corbul doctor`) odlučuju što ostaje u RAM-u. GPU jezgre nikad nisu pokrenute na GPU-u (vidi dolje).

## Točnost

- **Guste f32 težine:** skupni putevi i putevi s jednim tokenom, mreža, strujanje slojeva i predmemorije daju bit-identične logite.
- **Kvantizirane težine:** bit-identičnost između skupnog izračuna i izračuna jednog tokena vrijedi samo kad je `exact_batch` uključen. Provjera, krugovi samospekulativne provjere i izvršitelj grupiranja uključuju ga. Obično predpopunjavanje (prefill) koristi bržu putanju dekvantizacije pa popločavanja (tile) i od izračuna jednog tokena razlikuje se samo šumom zaokruživanja.
- **Reproducibilni način** (`--reproducible` ili `ENGINE_REPRODUCIBLE=1`): jednaki rezultati kroz x86 varijante jezgri i brojeve niti koje smo mogli testirati. ARM nije testiran. Košta brzinu.
- Mirostat 1 u svojoj procjeni koristi broj preostalih kandidata, a ne veličinu rječnika (dokumentirano odstupanje).

## Provjereno i neprovjereno

| Područje | Stanje |
|---|---|
| Jedinični, integracijski, protivnički i fuzz testovi na sintetičkim kontrolnim točkama (Linux x86-64). Brojevi se mijenjaju sa svakim commitom; pokrenite `cargo test --workspace` za trenutačni broj | Prolaze pri zadnjem potpunom pokretanju. Zlonamjerne i skraćene datoteke vraćaju pogreške. |
| Tokenizator prema referentnim datotekama programa llama.cpp, 12 obitelji | 46 od 46 slučajeva jednako (referentne datoteke dohvaćene s GitHuba; `crates/engine/tests/tokenizer_real.rs`, `ENGINE_VOCAB_DIR`). Samo tokenizator, ne cijeli modeli. |
| Stvarni model s Hugging Facea kroz `corbul` (bilo koja obitelj) | **Autori nisu pokretali.** Okruženje za izgradnju (sandbox) nije mogao doseći huggingface.co. Ručni CI posao pokreće sitni llama GGUF (`stories260K`) kroz naredbeni redak; još nije pokrenut |
| Permutacija redaka Q/K u stilu programa llama.cpp, inačice GGUF metapodataka | Implementirano prema javnim opisima; nije provjereno na stvarnim datotekama |
| Kvantizatori i dekvantizatori | Ručno izračunati blokovi i povratna putovanja; nije uspoređeno s datotekama koje su napisali drugi alati |
| Izvršavanje na GPU-u | **Djelomično pokrenuto.** Jezgre provjeravaju `naga` i emulacija u Rustu; `corbul` počinje samoprovjerom na kartici i za matrice bez jezgre vraća se na procesor. Zapisnik jednog testera (RTX 2080) pokazuje 181 od 329 matrica na kartici; brzina, točnost u odnosu na procesor i drugi proizvođači nisu provjereni |
| ARM / NEON, macOS, Windows | **Ovdje nije pokretano.** Sonde su testirane na snimljenom uzorku teksta. CI tijek rada ima matricu za njih, ali nikad nije pokrenut |
| Mamba, RWKV, Jamba/Bamba, MLA, slika, zvuk | Samo testovi unutarnje dosljednosti; nije korištena nijedna stvarna kontrolna točka |
| Mreža (mesh) | Samo loopback; autenticirano, nešifrirano; bez mjerenja brzine |
| Brzina | **Nema pouzdanih brojeva.** Računalo na kojem je građeno imalo je dvije dijeljene jezgre. Brzine autopilota su procjene |
| Licencije ovisnosti | Provjereno pomoću `cargo-deny` na commitu b496ba5; kasnije izmjene nisu ponovno provjerene |
| Prijevodi dokumenata | Strojno potpomognuti; još nema pregleda izvornih govornika |

## Varijable okoline

| Varijabla | Učinak |
|---|---|
| `COLIBRI_THREADS` | Veličina globalnog skupa niti (zadano: iskoristive jezgre). Prvo je čita biblioteka |
| `ENGINE_SIMD` | Prisiljava varijantu jezgre po imenu (mjerenja, prijave grešaka) |
| `ENGINE_REPRODUCIBLE` | `1`, `true` ili `on`: reproducibilni način od početka |
| `ENGINE_BACKEND` | `cpu`, `gpu` ili `auto` (nepostavljeno = auto). Čita ga i `corbul`: `ENGINE_BACKEND=cpu` drži sve na procesoru (korisno za usporedbu brzina ili za isključivanje grafičke kartice) |
| `ENGINE_GPU`, `ENGINE_GPU_API`, `ENGINE_GPU_SOFTWARE` | Odabir adaptera za GPU paket: indeks, grafički API, dopuštanje softverskog adaptera. Čita ga izvješće o mogućnostima u `corbul doctor`; sam pogon bira adapter prema zadanim pravilima |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | Pristupni token za zaštićene repozitorije (`download`, `inspect owner/repo`) |
| `HF_ENDPOINT` | Zrcalo poslužitelja Hugging Face |
| `CORBUL_TOKEN` | Zajednički bearer token programa `corbul serve` (isto kao `--token`) |
| `CORBUL_MESH_KEY` | Ključ mreže za `worker` i `--workers`/`--discover` (isto kao `--key`) |
| `CORBUL_CONFIG_DIR` | Gdje se čuvaju Modelfile datoteke stvorene pomoću `POST /api/create` (isto kao `--config-dir`; zadano `~/.config/corbul`) |
| `CORBUL_STATE_DIR` | Mapa s kontrolnim točkama pitanja pohranjenim na disku (isto kao `--state-dir`; aplikacija je postavlja na mapu `state` u svojim podacima; ograničenje veličine `--state-max`, zadano 2 GB). Samo Gemma 4 sprema svoje stanje |
| `CORBUL_PREFILL_DEVICE` | `gpu` ili `cpu`: tko čita dugi prompt (zadano: prvi se dijelovi mjere na oboje i ostaje brža strana; zapisnik kaže koja) |
| `NUMBER_OF_PROCESSORS`, `PROCESSOR_IDENTIFIER` | Na Windowsu ih čita sonda sklopovlja; ne postavljate ih vi |
| `ENGINE_VOCAB_DIR`, `ENGINE_VOCAB_ONLY`, `ENGINE_REQUIRE_VOCAB`, `ENGINE_REQUIRE_TOOLS`, `ENGINE_PRINT_GOLDEN`, `ADVERSARIAL_N` | Upravljanje paketom testova: mapa rječnika, ograničavanje na obitelji, test koji je preskočen postaje neuspjeh, nedostatak `curl`/`wget` postaje neuspjeh, ponovna izrada zlatnih sažetaka (hash), veličina protivničkog pokretanja |

## Clean-room izjava

Nijedan kod iz programa colibri, llama.cpp ili bilo kojeg drugog pogonskog sustava za zaključivanje nije pročitan niti kopiran tijekom pisanja ovog pogonskog sustava. Formati i algoritmi potječu iz javnih specifikacija, radova i rasporeda datoteka. Model koji je napisao kod treniran je na javnom tekstu koji može uključivati takve projekte; postupak i njegova ograničenja vidi u [CLEANROOM.md](CLEANROOM.hr.md).

## Kako se uspoređuje s drugim lokalnim pogonskim sustavima

Nismo proveli izravno mjerenje jedan na jedan, pa ovdje nema tvrdnji o brzini ni kvaliteti.

- Utvrđeni pogonski sustavi (llama.cpp, Ollama, mistral.rs, vLLM) pokretani su na tisućama stvarnih kontrolnih točaka, imaju radne GPU pozadinske komponente, pokrivaju više arhitektura i formata kvantizacije uključujući i-kvante te podržavaju modele za sliku. Ovaj pogonski sustav za sada nema nijedan od tih dokaza. Ako vam treba nešto što danas radi na određenom velikom modelu, koristite jedan od njih.
- Što ovaj pogonski sustav pokušava raditi drugačije: ugrađeni alati za cjelovitost (citati zaključani uz izvor, reproducibilni način s potvrdama, analitika nesigurnosti, planer koji kaže „ovo se neće pokrenuti“ umjesto da se sruši), jezični alati s rumunjskim kao prioritetom, modeli veći od vašeg RAM-a ili vašeg računala, mala Rust baza koda s dvije ovisnosti biblioteke i samo permisivne licencije.
- Od alpha.26 pogon čita dugo pitanje u dijelovima do 256 tokena, teške umnoške može prepustiti grafičkoj kartici (mjeri obje strane i zadržava bržu; kartica koja odgovara pogrešno isključuje se) i na disku čuva kontrolne točke dugih pitanja kako se ponovljeno pitanje ne bi ponovno čitalo. Ništa od toga nije izmjereno u odnosu na llama.cpp, Ollama ili LM Studio. Njihovo čitanje na grafičkoj kartici (CUDA, Vulkan, ROCm) je zrelo i treba pretpostaviti da je na istom računalu brže. Pokrenite `corbul bench model.gguf` za mjerenje na vlastitom računalu.

## Karta biblioteke

Formati i učitavanje: `gguf`, `gguf_write`, `loader`, `hub`, `quant`, `quantize`, `tokenizer`, `wordpiece`, `imageio`. Modeli: `arch`, `model`, `moe`, `mla`, `ssm`, `hybrid`, `bert`, `family`, `ops`, `qmatmul`, `simd`, `pool`, `backend`. Izvođenje: `plan`, `hw`, `sched`, `sampling`, `grammar`, `spec`, `lora`, `eval`. Osobite značajke: `mesh`, `stream_layers`, `quotelock`, `governor`, `kvpolicy`, `snapshot`, `receipt`, `lang`, `confidence`. Računanje u vrijeme testiranja, podešavanje, dohvaćanje: `search`, `selfspec`, `autoquant`, `steer`, `rag`, `merge`, `watermark`. Multimodalno: `vision`, `audio`. Koje od njih `corbul` doseže navedeno je u INNOVATIONS.md; API-ji biblioteke još se mogu mijenjati.
