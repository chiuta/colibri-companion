# Colibri Companion

[English](README.md) · [Română](README.ro.md) · **Français** · [Italiano](README.it.md) · [Español](README.es.md) · [Português](README.pt.md) · [Deutsch](README.de.md) · [Magyar](README.hu.md)

**Site web : https://colibri-companion.chiuta.ro** — téléchargement, tutoriels vidéo, aide. Aussi : une comparaison avec d'autres applications d'IA locale et un mode diapositives (bouton **Diapositives**).

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

Une application de bureau conviviale pour [colibri](https://github.com/JustVugg/colibri) : choisis un modèle adapté à ton ordinateur, télécharge-le en un clic, puis discute — le modèle tourne sur ton ordinateur, sans compte ni service cloud.

## Lancement

```bash
cargo run --release -p colibri-companion            # l'application réelle
cargo run --release -p colibri-companion -- --demo  # démo, sans colibri
# options: --lang en|ro|fr|it|es|pt|de|hu   --version   --help
```

### Les quatre étapes

(1) trouve Python et colibri (et propose de télécharger colibri s'il manque), (2) te laisse choisir un modèle (ceux qui ne tiennent pas en RAM sont masqués ; le recommandé est marqué), (3) télécharge et installe avec progression, pause et reprise, (4) démarre le serveur et ouvre la conversation.

Conversation : réponses en flux, Arrêt immédiat, Markdown, raisonnement repliable, conversations enregistrées, style (Précis / Équilibré / Créatif), copie et régénération. Thèmes : clair, sombre, contraste élevé.

**Tous les modèles de votre disque, et votre historique :** **Modèles** liste aussi les modèles que colibri n'a pas téléchargés (un dossier avec `config.json` et des poids, par exemple Gemma, apparaît comme « Copie locale » ; l'application ne les supprime jamais). **Charger des modèles depuis un dossier** retient les dossiers ajoutés (par chemin ou par glisser-déposer), liste les fichiers .gguf qu'ils contiennent, et **Convertir et utiliser** en convertit et démarre un. Dans la barre latérale, **Historique : export / import** enregistre toutes les conversations dans un seul fichier JSON au format ouvert ([docs/CHAT-HISTORY.fr.md](docs/CHAT-HISTORY.fr.md), lu aussi par CartaColibri) ou un fichier Markdown par chat, et les réimporte (une copie plus récente remplace une plus ancienne, jamais l'inverse). Testé seulement avec des fichiers simulés, pas avec un vrai modèle.

**corbul dans l'application (alpha.20) :** dans **Modèles**, chaque entrée de « Recommandés pour le moteur corbul » a un bouton de téléchargement (Python 3.10 ou plus récent requis) : il récupère les fichiers listés pour le modèle depuis son dépôt Hugging Face dans le dossier de modèles défini dans Paramètres (`<dossier des modèles>/<propriétaire>__<nom>`), vérifie l'espace libre, affiche la progression, peut être annulé, reprend un fichier à moitié écrit et contrôle les tailles d'après la liste du dépôt. Un **sélecteur de moteur** (Modèles et Paramètres) choisit si un `.gguf` tourne sur corbul (par défaut s'il est installé) ou sur colibri (convertit d'abord). **Choisir un dossier…** ouvre la boîte de dialogue de dossier du système, et **Charger des modèles depuis un dossier** analyse un dossier d'archive (et les dossiers qu'il contient) et en liste les modèles. corbul répond désormais à l'adresse des Paramètres (`server_url`, par défaut `http://127.0.0.1:8000`), si bien que CartaColibri et d'autres programmes peuvent le voir ; si ce port est occupé, corbul en utilise un autre et l'application le signale. Les fichiers HQQ `view_as_float` s'ouvrent maintenant. Pas encore vérifiés : un vrai bureau (dialogue de dossier), un téléchargement depuis Hugging Face même, et la vitesse sur carte graphique.

**Nouveau dans alpha.23 :** les fenêtres et boutons de l'application sont maintenant en **27 langues** (traductions faites avec l'aide d'une IA, non relues par des locuteurs natifs ; le yiddish est de droite à gauche, mais seuls les libellés courts sont mis dans l'ordre d'affichage). corbul a son propre format de conversation pour Gemma 4, les réponses ne sont plus coupées à 512 jetons et un modèle qui se répète est arrêté. Les **modèles légers** se téléchargent directement depuis Hugging Face, sans Ollama, dans la meilleure quantification (Q8_0, Q6_K ou Q4_K_M) qui tient en mémoire. **Réglages > Dossiers** accepte des archives de modèles `.gguf`.

## Fonctionnement

L'application n'inclut pas colibri. Elle lance les commandes JSON de colibri (`setup --list --json`, `status --json`, `setup`, `start`, `stop`) et dialogue avec sa passerelle compatible OpenAI sur `127.0.0.1`. Elle n'installe jamais de paquets système : s'il manque quelque chose, elle affiche la commande à copier. Tes données (réglages, conversations) restent en local dans le dossier de données de l'utilisateur ; `COLIBRI_COMPANION_HOME` permet de le changer.

**Nouveau dans alpha.28:** Poids ternaires (TQ2_0) — [docs/TERNARY.fr.md](docs/TERNARY.fr.md)

**Nouveau dans alpha.27:** Gemma 4 lit désormais votre question par morceaux de 256 jetons au plus au lieu d'un jeton à la fois, et garde sur le disque l'état d'un long texte pour que la question suivante à son sujet ne le relise pas. `corbul bench` mesure la vitesse de lecture et d'écriture sur votre ordinateur. Mesuré jusqu'ici sur une seule matrice d'un petit ordinateur, pas sur un vrai modèle. Nouveau dans alpha.27 : pour une longue question, l'application essaie la carte graphique et le processeur sur les premiers morceaux, garde le plus rapide et coupe la carte si sa réponse diffère de celle du processeur ; `CORBUL_PREFILL_DEVICE=gpu` ou `=cpu` impose un côté. Le gain sur un vrai ordinateur n'a pas encore été mesuré.

![corbul bench](assets/bench.svg)

*Mesuré, non estimé : `corbul bench` sur quatre vrais modèles, sur un petit ordinateur à 2 cœurs sans carte graphique (alpha.27). Une exécution par modèle ; pas une comparaison avec d'autres programmes. Détails : docs/BENCHMARKS.md.*

## corbul : le moteur clean-room (alpha)

Outre l'application de bureau, le dépôt contient un moteur d'inférence écrit de zéro en Rust, et `corbul`, sa ligne de commande et son serveur local (styles OpenAI, Ollama et Anthropic, avec une interface web sur `/`). Il ne remplace pas colibri dans l'application.

```bash
cargo build --release -p colibri-rs-cli      # target/release/corbul
corbul capabilities                          # what works and what does not
corbul generate ./model --prompt "Hello"     # a folder with safetensors or a .gguf file
```

**État honnête :** testé uniquement sur de minuscules modèles synthétiques et sur des fichiers de référence de tokenizer (12 familles de modèles, 46 cas sur 46 identiques aux données de référence de llama.cpp). De vrais modèles n'ont tourné que sur l'ordinateur Windows d'un testeur (Gemma 4 depuis des fichiers GGUF, en partie sur une carte graphique), lentement et avec des blocages que nous cherchons encore à comprendre ; aucune machine macOS ou ARM ne l'a exécuté ; les vitesses sont des estimations. Les modèles denses et à mélange d'experts sont chargés ; Mamba, RWKV et Jamba/Bamba s'exécutent en simple continuation ; l'attention de style DeepSeek, toutes les i-quants (IQ1 à IQ4) et les encodeurs RoBERTa/XLM-R sont implémentés, et `corbul serve` accepte des images (`--mmproj`) et transcrit le son WAV (`--whisper`), mais rien de cela n'a tourné sur un vrai fichier ; le GPU n'est utilisé que partiellement dans `corbul`. Les embeddings fonctionnent, et le reranking marche avec un cross-encodeur BERT ou RoBERTa via `--encoder`.

Documentation : [ce que c'est et ce que ça ne fait pas](docs/engine/ENGINE.fr.md) · [démarrage rapide et toutes les options](docs/engine/QUICKSTART.fr.md) · [fonctions différentes](docs/engine/INNOVATIONS.fr.md) · [processus clean-room](docs/engine/CLEANROOM.fr.md) · [changements de sécurité](docs/engine/CHANGES-SECURITY.fr.md).

<!-- fff:quality:start -->
## Qualité et sécurité

- **Signalement des vulnérabilités :** voir `SECURITY.md`.
- **Mises à jour des dépendances :** Dependabot est activé (`.github/dependabot.yml`).

Le détail des derniers contrôles (formatage, linting, tests, audit des dépendances) figure dans le README principal.
<!-- fff:quality:end -->

## Licences

- Ce projet : Apache-2.0 (`LICENSE`, `NOTICE`), comme colibri.
- Dépendances : licences permissives uniquement, vérifiées avec `cargo deny check licenses` (`deny.toml`) ; liste complète dans `THIRD_PARTY_LICENSES.md`. Polices : Inter et JetBrains Mono (SIL OFL 1.1, dans `licenses/`).
- Les modèles ont leurs propres licences ; l'application les affiche et demande confirmation avant le téléchargement.

## Plateformes

Linux (x86-64, ARM64 ; Wayland et X11), Windows 10/11 et macOS (Intel et Apple Silicon) — un seul code source, rendu OpenGL (fonctionne sur de vieilles cartes graphiques et en machine virtuelle). `.github/workflows/build.yml` construit et teste toutes les variantes et produit des archives prêtes à distribuer. Sous Linux, `packaging/linux/install.sh` ajoute l'application au menu. Mise à l'échelle HiDPI, raccourcis Ctrl/⌘+N, Ctrl/⌘+, et Échap, prise en charge des lecteurs d'écran (AccessKit). Les compilations et tests automatiques couvrent les trois systèmes ; les essais manuels sur de vrais ordinateurs Windows et macOS restent limités, et les étiquettes pour lecteurs d'écran (AccessKit) n'ont pas encore été essayées avec de vrais lecteurs.

Linux plus ancien (Debian 8+, Ubuntu 14.04+, CentOS 7+) : versions supplémentaires `linux-x86_64-glibc2.17` et `linux-aarch64-glibc2.17`, liées à glibc 2.17 ; la CI vérifie la base des symboles et charge le programme dans Ubuntu 16.04. Les bibliothèques de fenêtrage et de graphisme viennent toujours de ton système.

**Documents et outils :** ajoute des fichiers (**Plus → Documents**) et pose des questions : l'application les cherche sur ton ordinateur (mots-clés, sans cloud) et montre sous chaque réponse les passages utilisés. **Plus → Outils MCP** connecte des serveurs MCP que tu ajoutes et lances ; le modèle peut demander un outil et chaque appel exige ton accord (fonction précoce, dépend du respect du format par le modèle).

Modèles : garde-en plusieurs sur l'ordinateur, passe de l'un à l'autre ou ajoutes-en depuis une seule fenêtre (**Modèles**) ; le plus capable que ton ordinateur peut exécuter est proposé en premier (avec peu de RAM, les experts sont lus depuis le SSD). Vitesse : CUDA pour NVIDIA, Vulkan pour les autres puces graphiques, sinon le processeur, choisis automatiquement. **Ressources** montre en direct processeur, mémoire, carte graphique et disque, avec la preuve que rien ne quitte ton ordinateur (toutes les connexions ouvertes de l'application et du moteur, avec la commande pour vérifier toi-même). Si colibri manque, il est téléchargé pour toi (sans git). Les nouvelles versions de colibri ou de cette application ne sont recherchées que lorsque tu appuies sur « Chercher une nouvelle version » dans les Réglages (cela contacte api.github.com, qui voit ton adresse IP) ; une vérification quotidienne peut y être activée et elle est désactivée par défaut.

**Ton ordinateur, analysé :** dans **Ressources**, l'application trouve seule tes cartes graphiques et dit simplement si le modèle tient en mémoire et pourquoi il peut être lent (swap, autres programmes, carte inutilisée). Elle conseille seulement ; elle ne change aucun réglage seule.

**Outils plus récents (tous testés sans vrai modèle ; le site dit ce qui est vérifié ou non) :** une fourchette de vitesse sous chaque modèle avant le téléchargement (d'après ta mémoire, ton disque et le catalogue ; jamais une mesure) et l'enregistrement ROUTE_TRACE avec une analyse de ce qui économiserait des lectures disque ; le réglage automatique de la mémoire épinglée et des fils (**Ressources**) ; **Modèles légers pour ta mémoire** dans la fenêtre Modèles (11 petits modèles, filtre pour l'appel d'outils documenté, copie de la commande `ollama run`) ; **Vérifier les citations** et **Fichiers numérisés (LegatorOCR)** dans la fenêtre Documents (le second demande le programme séparé LegatorOCR, licence Apache-2.0 ; le texte OCR n'est pas une transcription vérifiée) ; et un panneau **Consommation** à côté de chaque réponse (temps, premier jeton, jetons en entrée et en sortie, vitesse actuelle, moyenne et maximale, contexte utilisé, processeur, mémoire, swap et carte graphique de cet ordinateur ; les chiffres avec ≈ sont estimés). La section **Bibliographie** de la fenêtre Documents convertit BibTeX, RIS et CSL JSON et copie une liste de références (APA, Harvard, IEEE) ; testée seulement sur des entrées générées. La même fenêtre a maintenant des **Outils de recherche** : recherche avec numéros de page, vérification des citations avec de vraies pages, reçus de provenance et leur vérification, déclaration d'usage de l'IA en 8 langues et mesure de la recherche ; la Bibliographie enregistre aussi des fichiers, fusionne les doublons, vérifie DOI/ISBN/ISSN/ORCID et écrit des citations dans le texte. La recherche par le sens fonctionne aussi dans la fenêtre si vous lancez vous-même un serveur d'embeddings (par exemple `corbul serve --encoder`) ; elle n'est testée qu'avec un serveur de substitution, et les styles de citation incluent désormais Chicago et Vancouver. Tout est testé sur de petits fichiers générés, pas sur de vraies thèses. Plus dans `docs/`, chaque fichier dans les huit langues (`NOM.md`, `NOM.ro.md`, `NOM.fr.md`, `NOM.it.md`, `NOM.es.md`, `NOM.pt.md`, `NOM.de.md`, `NOM.hu.md`). Nouveau dans alpha.7 : une section **Citations** dans la fenêtre Documents donne à chaque document une citation (`[@nom]`) que la vérification des citations reconnaît, et copie toute la liste en BibTeX, RIS, CSL JSON, APA, Harvard ou IEEE ; les fenêtres ne dépassent plus l'écran (le contenu défile et la barre de titre avec le bouton de fermeture reste accessible) et Échap ferme la fenêtre ouverte, même depuis une zone de texte.

## Langues

English, Română, Français, Italiano, Español, Português, Deutsch, Magyar — choisies dans les Réglages, avec `--lang en|ro|fr|it|es|pt|de|hu`, ou selon la langue du système au premier lancement. Les traductions sont dans `crates/app/src/i18n.rs` (la clé est le texte anglais) ; un test vérifie que chaque texte de l'interface a toutes ses traductions. Elles ont été réalisées avec l'aide d'une IA et n'ont pas été relues par des locuteurs natifs.

## Développement

```bash
cargo test --workspace   # comprend un test de bout en bout avec un faux `coli` (tests/fixtures/fake_colibri)
cargo clippy --workspace --all-targets
```

Nouveau : recherche dans les conversations (Ctrl/⌘+K), renommage (clic droit), modification du dernier message, fichiers texte glissés dans le message et enregistrement en .md.
