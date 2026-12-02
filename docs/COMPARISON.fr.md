# Comparaison avec d'autres applications d'IA locale (2 décembre 2026)

Où se situent Colibri Companion et son moteur corbul par rapport aux programmes les plus utilisés pour faire tourner des modèles de langage sur son propre ordinateur. Vérifié le 2 décembre 2026 d'après les pages et notes de version de chaque projet ; les versions évoluent vite, revérifiez avant de vous fier à une ligne.

## Tableau

| Fonction | Colibri Companion | LM Studio | Ollama | Jan | GPT4All | llama.cpp | KoboldCpp | AnythingLLM | Open WebUI | LocalAI | Msty | LibreChat | TextGen | mistral.rs | llamafile | Lemonade | Cherry Studio | vLLM | Chatbox | SillyTavern | Foundry Local | LobeChat | Dify | MLC LLM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Licence open source | ✓ Apache-2.0 | ? | ? | ✓ Apache-2.0 | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ~ custom | ? | ? | ✓ MIT | ✓ AGPL-3.0 | ✓ MIT | ✓ Apache-2.0 | ✓ | ~ AGPL-3.0 | ✓ Apache-2.0 | ✓ GPL-3.0 | ✓ AGPL-3.0 | ~ SDK MIT | ~ custom | ~ custom | ✓ Apache-2.0 |
| Gratuit | ✓ | ? | ? | ✓ | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ? | ~ | ? |
| Application de bureau pour tous | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ |
| Windows, macOS et Linux | ✓ | ✓ | ✓ | ? | ? | ? | ? | ✓ | ? | ? | ? | — | ✓ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ~ | ✓ | ? | — | ? |
| Thèmes clair et sombre | ✓ | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? |
| Application en plusieurs langues | ✓ 27 | ? | ? | ? | ✓ 15 | ? | ? | ~ | ? | ~ | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ 9 | ? | ? | ? | ? | ? |
| Portable, sans installation | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ~ | ? | ? | ? |
| Entièrement hors ligne, sans télémétrie | ~ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Catalogue de modèles et téléchargement intégrés | ✓ | ✓ | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Téléchargements de modèles reprenables | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? |
| Recherche et export des conversations | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Application mobile (Android / iOS) | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ~ | ~ | ? | ? | ✓ |
| Affiche la « réflexion » du modèle | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? |
| Peut aussi utiliser des modèles cloud | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Ligne de commande / mode sans interface | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ✓ |
| Accélération par carte graphique au quotidien | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ~ | — | ? | ✓ | ✓ | ✓ | — | ✓ | — | — | ✓ | — | — | ✓ |
| Serveur de style OpenAI | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ✓ | — | ? | ✓ |
| Serveur de style Anthropic | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | — | ✓ | ✓ | ? | ✓ | ? | ✓ | — | ? | ? | — | ? | ? |
| Appel d'outils (fonctions) | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ✓ | ? |
| Sortie structurée (JSON schema, grammaires) | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ |
| Embeddings (vecteurs de texte) | ✓ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Entrée d'images | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ✓ | ? | ? | ? | ✓ | ✓ | ? | ✓ | ? | ? | ? |
| Parole vers texte | ✓ | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ~ | ✓ | ✓ | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Synthèse vocale | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ~ | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Génération d'images | ✗ | ? | ? | ? | ? | ? | ✓ | ? | ? | ✓ | ✓ | ✓ | ✓ | ? | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? |
| Recherche web | ✗ | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ✓ | ? |
| Discuter avec ses documents | ~ | ✓ | ? | ? | ✓ | ~ | ? | ✓ | ✓ | ? | ✓ | ✓ | ? | ? | ? | ~ | ✓ | ? | ✓ | ~ | ? | ✓ | ✓ | ? |
| Outils MCP | ✗ | ✓ | ? | ✓ | ? | ~ | ✓ | ✓ | ✓ | ✓ | ? | ✓ | ✓ | ✓ | ? | ~ | ✓ | ~ | ? | ? | ? | ✓ | ✓ | ? |
| Personas / cartes de personnage | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? |
| Plusieurs modèles chargés en même temps | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Plugins ou extensions | ✗ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? |
| Docker / déploiement serveur | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ✓ | ✓ | ? | ? | ? | ✓ | ? | ✓ | ? | ✓ | ✓ | ? |
| Plusieurs utilisateurs avec rôles | ✗ | ? | ? | ? | ? | ? | ? | ~ | ? | ? | ? | ✓ | ~ | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ~ | ? |
| Moteur d'inférence propre (pas llama.cpp) | ✓ | ✗ | ~ | ✗ | ✗ | — | ✗ | — | — | ~ | ✗ | — | ✗ | ✓ | ✗ | ✗ | — | ✓ | — | — | ✗ | — | — | ✓ |
| Décodage spéculatif | ~ | ✓ | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Reranking (reclassement) | ✓ | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? |
| Prise en charge du NPU | ✗ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ✓ | ? | ? | ✓ | ? | ? | ? |
| Plusieurs cartes graphiques dans un ordinateur | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Partage CPU + GPU pour les modèles plus grands que la mémoire vidéo | ~ | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Fonctionne dans un navigateur | ✗ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ |
| Plusieurs ordinateurs se partagent un modèle | ✓ | ✓ | ? | ? | ? | ✓ | ? | ? | ? | ✓ | ? | — | ? | ? | ? | ? | — | ✓ | — | — | ? | — | — | ? |
| État d'une longue question conservé sur disque | ✓ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Nombreuses requêtes simultanées (batching) | ~ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ? | ? |
| Exécution de code ou agents | ✗ | ? | ? | ? | ? | ? | ? | ✓ | ✓ | ? | ? | ✓ | ? | ~ | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ✓ | ? |
| Affinage (LoRA) dans l'application | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ? | ? |
| Constructeur visuel de flux de travail | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? |
| Authentification unique (OIDC) | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ~ | ? | ? | ? | ? | ✓ | ? | ? |
| Métriques d'usage et traçage | ✗ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ✓ | ? | ? | ? | ? | ✓ | ? |
| Citations vérifiées mot pour mot à l'écriture | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Mode reproductible avec reçus | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Dernière version vue | 0.1.0-alpha.27 | 0.4.26 | 0.40.19 | 0.8.8 | 3.10.0 | b11414 | 1.123.1 | 1.20.0 | 0.13.4 | 4.11.0 | 2.9.6 | 0.8.9 | 4.9 | 0.9.1 | 0.10.4 | 2026.45.3 | 1.9.6 | 0.24.0 | 1.23.5 | 1.18.0 | ? | 2.2.0 | 1.19.0 | 0.2.85 (WebLLM) |

✓ documenté · ~ en partie ou via un autre programme · ✗ introuvable dans la documentation consultée (ne prouve pas l'absence) · ? non vérifié dans cette mise à jour · — sans objet (utilise un autre moteur).

## Lire le tableau

Colibri Companion est jeune (alpha). Ollama, LM Studio, llama.cpp et Jan ont beaucoup plus d'utilisateurs, tournent sur beaucoup plus de modèles et offrent une prise en charge mûre des cartes graphiques, des applications mobiles, des outils MCP et des écosystèmes plus vastes ; notre chemin par carte graphique est expérimental et sa vitesse sur de vrais modèles n'est pas mesurée (voir BENCHMARKS.md). Ce que ce projet fait autrement tient à la vérification et aux limites : citations vérifiées mot pour mot, exécutions reproductibles avec reçus, un planificateur qui dit avant le chargement si le modèle tient, des modèles plus grands que la mémoire d'un ordinateur, des outils pour le roumain et une interface en 27 langues. Pour la plus large prise en charge de modèles aujourd'hui, utilisez un outil basé sur llama.cpp.

## Sources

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
