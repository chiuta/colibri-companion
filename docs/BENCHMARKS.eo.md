# Mezuritaj rapidoj (corbul alpha.27)

![corbul bench](../assets/bench.svg)

Mezurite per `corbul bench MODELO --prompt-tokens 32,128,512 --gen-tokens 24` sur malgranda komputilo: 2 fadenoj, AVX-512, 7 GB da RAM, **sen grafika karto**. Legado estas la enirata demando (en pecoj, en aro); skribado estas la elirata respondo, po unu ĵetono. Unu ruliĝo por modelo, sur unu maŝino; ne komparo kun aliaj programoj.

| Modelo (GGUF) | Ĵetonoj de la demando | Legado ĵet/s | Skribado ĵet/s |
|---|---|---|---|
| SmolLM2 360M Instruct Q8_0 | 32 / 128 / 512 | 42.4 / 40.5 / 32.2 | 8.9 / 8.2 / 7.6 |
| Qwen3 0.6B Q8_0 | 32 / 128 / 512 | 24.1 / 25.1 / 23.4 | 5.1 / 4.9 / 4.9 |
| Llama 3.2 1B Instruct Q8_0 | 32 / 128 / 512 | 12.2 / 12.6 / 11.9 | 2.9 / 2.6 / 2.6 |
| Gemma 4 E2B it Q4_K_M | 32 / 128 / 512 | 2.7 / 8.9 / 7.6 | 1.2 / 0.9 / 1.0 |

La grafikaĵo montras la linion de 128 ĵetonoj. Ĉe Gemma 4 E2B la linio de 32 ĵetonoj inkluzivas la unuan ŝargon de la pezoj el disko. Antaŭ la aro-legado la legado iris kun la rapido de skribado; ĉi tie ĝi estas ĉirkaŭ 5 ĝis 10-oble pli rapida.

Ne mezurite: rapido sur grafika karto, pli grandaj modeloj kaj ajna alia programo. Por aldoni viajn nombrojn, rulu `corbul bench` kaj sendu la rezulton.
