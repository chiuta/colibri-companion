# Lancer des fichiers GGUF avec corbul

Colibri n'importe que les familles de modèles qu'il implémente (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo et quelques autres). Un GGUF d'une autre famille, Gemma par exemple, échoue à l'import. Colibri Companion essaie alors son propre moteur, **corbul**, qui lit directement le `.gguf`.

- Dans *Mes modèles → Charger des modèles GGUF depuis un dossier*, chaque fichier a un bouton *Lancer avec corbul* (affiché quand `corbul` est à côté de l'application ou dans le PATH ; les archives de version l'incluent).
- Quand un import échoue, le message nomme le fichier, son architecture déclarée et les dernières lignes du journal, et corbul est essayé automatiquement.
- corbul répond à l'adresse définie dans Paramètres (`server_url`, par défaut `http://127.0.0.1:8000`), si bien que CartaColibri et les autres programmes qui regardent là peuvent le voir ; si ce port est occupé, il en utilise un autre et l'application le signale. Il attend une demi-seconde que le port soit libéré par le modèle précédent. L'étagère des paquets de contexte est dans le dossier de données de l'application (voir CONTEXT-PACKS). Il s'arrête quand vous arrêtez le modèle, en lancez un autre ou fermez l'application. Son journal s'affiche avec *Afficher le journal*.
- *Moteur pour les fichiers .gguf* (fenêtre Modèles et Paramètres) : corbul (propre, direct) ou colibri (natif, convertit d'abord). corbul est le choix par défaut s'il est installé ; *Convertir et utiliser* utilise toujours colibri, et un `.gguf` d'une famille que corbul n'implémente pas va à colibri même si corbul est choisi. *Lancer avec corbul* démarre aussi un dossier de modèle safetensors.
- *Recommandés pour le moteur corbul* a un bouton de téléchargement par modèle (Python 3.10 ou plus récent requis) : il récupère les fichiers listés dans le dépôt Hugging Face du modèle vers `<dossier des modèles>/<propriétaire>__<nom>`, vérifie l'espace libre, affiche la progression, peut être annulé, reprend un fichier à moitié écrit et contrôle les tailles d'après la liste du dépôt. Les dépôts à accès restreint qui demandent une connexion sont signalés, pas contournés. Testé seulement contre un serveur d'essai local, pas contre Hugging Face lui-même.
- *Choisir un dossier…* (à côté du champ du dossier d'archive, et *Choisir…* à côté de Paramètres > Modèles) ouvre la boîte de dialogue de dossier du système (PowerShell sous Windows, `osascript` sous macOS, `zenity` ou `kdialog` sous Linux) ; s'il n'y en a aucune, vous en êtes informé et coller le chemin fonctionne toujours. *Charger des modèles depuis un dossier* analyse les dossiers ajoutés et ceux qu'ils contiennent et liste chaque `.gguf` et dossier de modèle. Non essayé sur un vrai bureau.
- Limites : corbul est plus lent que colibri sur de très grands modèles, sans diffusion d'experts depuis le disque, et ne gère que les familles de son propre moteur ; s'il ne peut pas charger le fichier, le message dit pourquoi.

## Images, son, i-quants, RoBERTa (alpha.24)
Lancés à la main avec `corbul serve` : `--mmproj PROJECTEUR.gguf` permet des images dans les messages (`image_url`, URI `data:` uniquement) ; `--whisper DOSSIER` sert `POST /v1/audio/transcriptions` (WAV seulement) ; les fichiers i-quant (IQ1–IQ3) tournent sur le processeur ; les dossiers RoBERTa/XLM-RoBERTa fonctionnent avec `--encoder`. Vérifiés seulement sur de petits modèles synthétiques et des vecteurs de référence, jamais sur un vrai fichier.

## Lire vite une longue question (alpha.27)

Gemma 4 lit la question par morceaux de 256 jetons au plus : chaque matrice de poids est lue une fois par morceau et non une fois par jeton. L'écriture de la réponse reste un jeton à la fois. Nouveau dans alpha.27 : pour une longue question, l'application essaie la carte graphique et le processeur sur les premiers morceaux, garde le plus rapide et coupe la carte si sa réponse diffère de celle du processeur ; `CORBUL_PREFILL_DEVICE=gpu` ou `=cpu` impose un côté. Le gain sur un vrai ordinateur n'a pas encore été mesuré.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mesure la vitesse de lecture et d'écriture d'un modèle sur cet ordinateur. Joignez sa sortie à un rapport sur la vitesse.

Après une longue question (768 jetons ou plus), corbul garde l'état du modèle dans le dossier `state` des données de l'application (ou dans `--state-dir` / `CORBUL_STATE_DIR` ; limite 2 Go, `--state-max`). Une nouvelle question sur le même texte part de cet état au lieu de relire le texte, même après un redémarrage. Seul Gemma 4 en est capable. Les fichiers ne sont lisibles que par leur propriétaire et dérivent de votre texte : supprimez le dossier pour les effacer. Un point de reprise n'est gardé que si la lecture jusqu'à lui a pris au moins 5 secondes (`--state-min-secs`), pour que les textes rapides ne remplissent pas le disque.
