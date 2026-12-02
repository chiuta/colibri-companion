# Porovnanie s ďalšími aplikáciami pre lokálnu AI (2. decembra 2026)

Kde stoja Colibri Companion a jeho motor corbul popri programoch, ktorými sa najčastejšie spúšťajú jazykové modely na vlastnom počítači. Overené 2. decembra 2026 podľa stránok a poznámok k vydaniu každého projektu; verzie sa rýchlo menia, pred spoliehaním sa na riadok overte znova.

## Tabuľka

| Funkcia | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Open-source licencia | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ? | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? |
| Vlastný inferenčný motor (nie llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ |
| Desktopová aplikácia pre bežných používateľov | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Akcelerácia grafickou kartou v bežnej prevádzke | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ |
| Server v štýle OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ |
| Server v štýle Anthropic | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ |
| Chat s vlastnými dokumentmi | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ |
| Citácie overené slovo od slova pri písaní | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Nástroje MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? |
| Viac počítačov zdieľa jeden model | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Vstup obrázkov | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? |
| Reč na text | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? |
| Generovanie obrázkov | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ |
| Špekulatívne dekódovanie | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Stav dlhej otázky uložený na disku | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Reprodukovateľný režim s potvrdenkami | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Aplikácia v mnohých jazykoch | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? |
| Posledná videná verzia | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 |

✓ zdokumentované · ~ čiastočne alebo len cez iný program · ✗ nenájdené v overenej dokumentácii (nedokazuje, že chýba) · ? v tejto aktualizácii neoverené · — nepoužiteľné (používa iný motor).

## Ako čítať tabuľku

Colibri Companion je mladý (alfa). Ollama, LM Studio, llama.cpp a Jan majú oveľa viac používateľov, bežia na oveľa viac modeloch a majú vyspelú podporu grafických kariet, mobilné aplikácie, nástroje MCP a väčšie ekosystémy; naša cesta cez grafickú kartu je experimentálna a jej rýchlosť na skutočných modeloch nie je zmeraná (pozri BENCHMARKS.md). Tento projekt sa líši v overovaní a hraniciach: citácie overené slovo od slova, reprodukovateľné behy s potvrdenkami, plánovač, ktorý pred načítaním povie, či sa model zmestí, modely väčšie než pamäť jedného počítača, nástroje pre rumunčinu a rozhranie v 27 jazykoch. Pre najširšiu podporu modelov dnes použite nástroj založený na llama.cpp.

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
