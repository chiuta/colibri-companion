# Srovnání s dalšími aplikacemi pro lokální AI (2. prosince 2026)

Kde stojí Colibri Companion a jeho motor corbul vedle programů, kterými se nejčastěji spouštějí jazykové modely na vlastním počítači. Ověřeno 2. prosince 2026 podle stránek a poznámek k vydání každého projektu; verze se rychle mění, před spoléháním na řádek ověřte znovu.

## Tabulka

| Funkce | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Open-source licence | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Vlastní inferenční motor (ne llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Desktopová aplikace pro běžné uživatele | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Akcelerace grafickou kartou v běžném provozu | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| Server ve stylu OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Server ve stylu Anthropic | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Chat s vlastními dokumenty | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Citace ověřené slovo od slova při psaní | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Nástroje MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Více počítačů sdílí jeden model | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Vstup obrázků | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Řeč na text | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Generování obrázků | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Spekulativní dekódování | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Stav dlouhé otázky uložený na disku | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Reprodukovatelný režim s potvrzenkami | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Aplikace v mnoha jazycích | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Poslední viděná verze | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ zdokumentováno · ~ částečně nebo jen přes jiný program · ✗ nenalezeno v ověřené dokumentaci (neprokazuje, že chybí) · ? v této aktualizaci neověřeno · — nepoužitelné (používá jiný motor).

## Jak číst tabulku

Colibri Companion je mladý (alfa). Ollama, LM Studio, llama.cpp a Jan mají mnohem víc uživatelů, běží na mnohem víc modelech a mají vyspělou podporu grafických karet, mobilní aplikace, nástroje MCP a větší ekosystémy; naše cesta přes grafickou kartu je experimentální a její rychlost na skutečných modelech není změřena (viz BENCHMARKS.md). Tento projekt se liší v ověřování a mezích: citace ověřené slovo od slova, reprodukovatelné běhy s potvrzenkami, plánovač, který před načtením řekne, zda se model vejde, modely větší než paměť jednoho počítače, nástroje pro rumunštinu a rozhraní ve 27 jazycích. Pro nejširší podporu modelů dnes použijte nástroj založený na llama.cpp.

## Zdroje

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
