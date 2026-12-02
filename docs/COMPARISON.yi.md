# פֿאַרגלײַך מיט אַנדערע אַפּליקאַציעס פֿאַר לאָקאַלע KI (2טן דעצעמבער 2026)

וווּ שטייען Colibri Companion און זײַן מאָטאָר corbul לעבן די פּראָגראַמען וואָס מען נוצט אַמיסטן צו לויפֿן שפּראַך־מאָדעלן אויפֿן אייגענעם קאָמפּיוטער. געפּרוּװט דעם 2טן דעצעמבער 2026 לױט די אייגענע זײַטן און אַרויסגאַבע־נאָטיצן פֿון יעדן פּראָיעקט; ווערסיעס טוישן זיך גיך, קוקט נאָך אַ מאָל איידער איר פֿאַרלאָזט זיך אויף אַ שורה.

## טאַבעלע

| פֿונקציע | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio | vLLM | Chatbox | SillyTavern | Foundry Local | LobeChat | Dify | MLC LLM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| אָפֿענע־קוואַל לײַצענץ | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ✓ Apache-2.0 | ✓ | ~ AGPL-3.0 | ✓ Apache-2.0 | ✓ GPL-3.0 | ✓ AGPL-3.0 | ~ SDK MIT | ~ custom | ~ custom | ✓ Apache-2.0 |
| אייגענער אינפֿערענץ־מאָטאָר (נישט llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ✗ | ✓ | ✗ | ✗ | — | ✓ | — | — | ✗ | — | — | ✓ |
| דעסקטאַפּ־אַפּ פֿאַר געוויינלעכע באַניצער | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| גראַפֿיק־קאַרטע־פֿאַרשנעלערונג אין טאָג־טעגלעכן גברויך | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — | ✓ | — | — | ✓ | — | — | ✓ |
| סערווער אין OpenAI־שטייגער | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ✓ | — | ? | ✓ |
| סערווער אין Anthropic־שטייגער | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ? | — | ? | ? |
| שמועסן מיט אייגענע דאָקומענטן | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| ציטאַטן וואָרט־בײַ־וואָרט געפּרוּװט בשעת שרײַבן | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| MCP־געצייג | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ~ | ✓ | ~ | ? | ? | ? | ✓ | ✓ | ? |
| עטלעכע קאָמפּיוטערס טיילן איין מאָדעל | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — | ✓ | — | — | ? | — | — | ? |
| בילד־אַרײַנגאַנג | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ? | ✓ | ? | ? | ? |
| רעדע צו טעקסט | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| בילד־שאַפֿונג | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| ספּעקולאַטיווע דעקאָדירונג | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| צושטאַנד פֿון לאַנגער פֿראַגע אויף דער דיסק | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| רעפּראָדוצירבאַרער רעזשים מיט קוויטלעך | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| אַפּ אין סך שפּראַכן | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ 9 | ? | ? | ? | ? | ? |
| קרויז פֿון געצייג (פֿונקציעס) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? |
| סטרוקטורירטער אויסגאַנג (JSON schema, גראַמאַטיקעס) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ |
| Embeddings (טעקסט־וועקטאָרן) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| זוכן אין נעץ | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? |
| קאָד־אויספֿירן אָדער אַגענטן | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ? |
| עטלעכע באַניצער מיט ראָלעס | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ~ | ? |
| טעקסט צו רעדע | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ~ | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| NPU־שטיצע | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| באַפֿעל־שורה / אָן אינטערפֿייס | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ✓ |
| גאַנצן אָפֿליין, אָן טעלעמעטריע | ~ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| קען אויך נוצן וואָלקן־מאָדעלן | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| טראָגבאַר, אָן אינסטאַלירן | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? |
| Docker / סערווער־אינסטאַלאַציע | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ✓ | ? | ✓ | ✓ | ? |
| ווײַזט דעם מאָדעלס „טראַכטן” | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? |
| פֿײַן־סטראָיען (LoRA) אין דער אַפּ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? |
| אײַנגעבויטער מאָדעל־קאַטאַלאָג מיט אַראָפּלאָדן | ✓ | ✓ | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? |
| לעצטע געזען ווערסיע | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 | 0.24.0 | 1.23.5 | 1.18.0 | ? | 2.2.0 | 1.19.0 | 0.2.85 (WebLLM) |

✓ דאָקומענטירט · ~ טײלווײַז אָדער נאָר דורך אַן אַנדער פּראָגראַם · ✗ נישט געפֿונען אין דער געפּרוּװטער דאָקומענטאַציע (באַװײַזט נישט אַז עס פֿעלט) · ? נישט געפּרוּװט אין דער דאָזיקער דערהײַנטיקונג · — נישט אָנווענדלעך (נוצט אַן אַנדער מאָטאָר).

## ווי אַזוי לייענט מען די טאַבעלע

Colibri Companion איז יונג (אַלפֿאַ). Ollama, LM Studio, llama.cpp און Jan האָבן פֿיל מער באַניצער, לויפֿן אויף פֿיל מער מאָדעלן און האָבן צײַטיקע שטיצע פֿאַר גראַפֿיק־קאַרטעס, מאָבילע אַפּס, MCP־געצייג און גרעסערע עקאָסיסטעמען; אונדזער וועג דורך דער גראַפֿיק־קאַרטע איז עקספּערימענטאַל, און זײַן גיכקייט אויף עכטע מאָדעלן איז נישט געמאָסטן (זען BENCHMARKS.md). וואָס דאָס פּראָיעקט טוט אַנדערש איז פּרוּװן און גרענעצן: ציטאַטן וואָרט־בײַ־וואָרט געפּרוּװט, רעפּראָדוצירבאַרע לײַפֿן מיט קוויטלעך, אַ פּלאַנירער וואָס זאָגט פֿאַרן לאָדן צי דער מאָדעל פּאַסט, מאָדעלן גרעסער ווי דער זכּרון פֿון איין קאָמפּיוטער, געצייג פֿאַר רומענישע שפּראַך און אַ אינטערפֿייס אין 27 שפּראַכן. פֿאַר דער ברײטסטער מאָדעל־שטיצע הײַנט נוצט אַ געצייג באַזירט אויף llama.cpp.

## קוואַלן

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
- https://docs.ollama.com/api/anthropic-compatibility.md
- https://docs.ollama.com/web-search
- https://lmstudio.ai/docs/app
- https://github.com/oobabooga/textgen
- https://www.librechat.ai/changelog/v0.8.9
- https://enterprisedna.co/directories/open-source/librechat
- https://docs.rs/crate/mistralrs-cli/latest/source/README.md
- https://phoronix.com/news/Llamafile-0.10.4
- https://phoronix.com/news/Lemonade-2026.45.3
- https://phoronix.com/news/amd-lemonade-10.7-released
- https://github.com/cherryhq/cherry-studio
- https://codersera.com/blog/install-and-run-cherry-studio-on-linux-ubuntu-a-complete-guide/
- https://github.com/mintplex-labs/anything-llm
- https://docs.anythingllm.com/installation-desktop/overview
- https://simple-repository.app.cern.ch/project/vllm
- https://docs.vllm.ai/en/stable/api/vllm/entrypoints/openai/models/
- https://docs.vllm.ai/en/v0.24.0/api/vllm/entrypoints/anthropic/api_router/
- https://github.com/chatboxai/chatbox
- https://www.majorgeeks.com/files/details/chatbox_ai.html
- https://docs.sillytavern.app/
- https://dev.co/ai/frameworks/sillytavern
- https://github.com/microsoft/foundry-local
- https://www.developersdigest.tech/local-models/runtimes/foundry-local
- https://devblogs.microsoft.com/foundry/foundry-local-v1-1/
- https://wiki.linux-server-admin.com/web-apps/genai/lobechat/history
- https://gitcode.com/GitHub_Trending/lo/lobe-chat/blob/canary/CHANGELOG.md
- https://github.com/langgenius/dify/releases
- https://www.everydev.ai/tools/dify/llms.txt
- https://sourceforge.net/projects/mlc-llm.mirror/
- https://www.everydev.ai/tools/webllm/llms.txt
