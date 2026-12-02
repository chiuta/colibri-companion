# Usporedba s drugim aplikacijama za lokalni UI (2. prosinca 2026.)

Gdje su Colibri Companion i njegov pogon corbul u odnosu na programe kojima se najčešće pokreću jezični modeli na vlastitom računalu. Provjereno 2. prosinca 2026. prema stranicama i bilješkama o izdanjima svakog projekta; verzije se brzo mijenjaju, provjerite ponovno prije nego se osloni na neki redak.

## Tablica

| Funkcija | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Licencija otvorenog koda | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Vlastiti pogon za zaključivanje (nije llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Desktop aplikacija za obične korisnike | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Ubrzanje grafičkom karticom u svakodnevnoj uporabi | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| Poslužitelj u stilu OpenAI-ja | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Poslužitelj u stilu Anthropica | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Razgovor s vlastitim dokumentima | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Citati provjereni riječ po riječ pri pisanju | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP alati | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Više računala dijeli jedan model | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Ulaz slika | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Govor u tekst | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Generiranje slika | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Spekulativno dekodiranje | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Stanje dugog pitanja pohranjeno na disk | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Obnovljiv način s potvrdama | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Aplikacija na mnogo jezika | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Zadnja viđena verzija | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ dokumentirano · ~ djelomično ili samo preko drugog programa · ✗ nije nađeno u provjerenoj dokumentaciji (ne dokazuje da ne postoji) · ? nije provjereno u ovom ažuriranju · — nije primjenjivo (koristi drugi pogon).

## Kako čitati tablicu

Colibri Companion je mlad (alfa). Ollama, LM Studio, llama.cpp i Jan imaju znatno više korisnika, rade na znatno više modela i imaju zrelu podršku za grafičke kartice, mobilne aplikacije, MCP alate i veće ekosustave; naš put preko grafičke kartice je eksperimentalan, a njegova brzina na pravim modelima nije izmjerena (vidi BENCHMARKS.md). Ovaj projekt razlikuje se u provjeri i ograničenjima: citati provjereni riječ po riječ, obnovljiva izvođenja s potvrdama, planer koji prije učitavanja kaže stane li model, modeli veći od memorije jednog računala, alati za rumunjski i sučelje na 27 jezika. Za najširu podršku modelima danas koristite alat temeljen na llama.cpp.

## Izvori

- https://lmstudio.ai/changelog
- https://github.com/ollama/ollama/releases
- https://en.wikipedia.org/wiki/Ollama
- https://github.com/janhq/jan
- https://jan.ai/platforms
- https://realpython.com/ref/ai-coding-tools/gpt4all/
- https://docs.gpt4all.io
- https://github.com/ggml-org/llama.cpp
- https://github.com/LostRuins/koboldcpp
- https://docs.anythingllm.com/changelog/v1.20.0
- https://openwebui.com/blog
- https://localai.io/basics/news/
- https://msty.ai/resources/changelog/studio/
- https://msty.ai/studio/pricing
