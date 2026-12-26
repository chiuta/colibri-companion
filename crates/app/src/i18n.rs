//! Interface translations for the six languages beyond Romanian and English.
//! English text is the key; Romanian and English live next to the code (`t(ro, en)`).
//! Order of each row: fr, it, es, pt, de, hu. Written with AI help; native review is welcome.

use companion_core::Lang;
use std::collections::HashMap;
use std::sync::OnceLock;

static TABLE: &[(&str, [&str; 6])] = &[
    (
        "Still looking for Python, which the download needs. Try again in a few seconds.",
        [
            "Je cherche encore Python, nécessaire au téléchargement. Réessayez dans quelques secondes.",
            "Sto ancora cercando Python, necessario per il download. Riprova tra qualche secondo.",
            "Aún busco Python, necesario para la descarga. Inténtalo de nuevo en unos segundos.",
            "Ainda estou à procura do Python, necessário para a transferência. Tente novamente dentro de alguns segundos.",
            "Python, das für den Download nötig ist, wird noch gesucht. Versuchen Sie es in einigen Sekunden erneut.",
            "Még keresem a letöltéshez szükséges Pythont. Próbáld újra néhány másodperc múlva.",
        ],
    ),
    (
        "The app's own engine: starts the file directly, without conversion, and answers on the address from Settings. Slower than colibri on large models.",
        [
            "Le moteur propre de l'application : démarre le fichier directement, sans conversion, et répond à l'adresse des Réglages. Plus lent que colibri sur les grands modèles.",
            "Il motore proprio dell'app: avvia il file direttamente, senza conversione, e risponde all'indirizzo delle Impostazioni. Più lento di colibri sui modelli grandi.",
            "El motor propio de la aplicación: inicia el archivo directamente, sin conversión, y responde en la dirección de Ajustes. Más lento que colibri en modelos grandes.",
            "O motor próprio da aplicação: inicia o ficheiro diretamente, sem conversão, e responde no endereço das Definições. Mais lento do que o colibri em modelos grandes.",
            "Die eigene Engine der App: startet die Datei direkt, ohne Konvertierung, und antwortet unter der Adresse aus den Einstellungen. Bei großen Modellen langsamer als colibri.",
            "Az alkalmazás saját motorja: közvetlenül, átalakítás nélkül indítja a fájlt, és a Beállításokban megadott címen válaszol. Nagy modelleknél lassabb a colibrinél.",
        ],
    ),
    (
        "The app's own engine (corbul) was not found next to the app: .gguf files are converted with colibri.",
        [
            "Le moteur propre de l'application (corbul) est introuvable à côté de l'application : les fichiers .gguf sont convertis avec colibri.",
            "Il motore proprio dell'app (corbul) non è stato trovato accanto all'app: i file .gguf vengono convertiti con colibri.",
            "El motor propio de la aplicación (corbul) no se encontró junto a la aplicación: los archivos .gguf se convierten con colibri.",
            "O motor próprio da aplicação (corbul) não foi encontrado junto da aplicação: os ficheiros .gguf são convertidos com o colibri.",
            "Die eigene Engine der App (corbul) wurde neben der App nicht gefunden: .gguf-Dateien werden mit colibri konvertiert.",
            "Az alkalmazás saját motorja (a corbul) nem található az alkalmazás mellett: a .gguf fájlokat a colibri alakítja át.",
        ],
    ),
    (
        "corbul starts the file directly and answers on the address from Settings (127.0.0.1:8000 by default), so CartaColibri and other programs see it. Models only colibri runs are not affected.",
        [
            "corbul démarre le fichier directement et répond à l'adresse des Réglages (127.0.0.1:8000 par défaut) ; CartaColibri et d'autres programmes le voient donc. Les modèles que seul colibri exécute ne sont pas concernés.",
            "corbul avvia il file direttamente e risponde all'indirizzo delle Impostazioni (127.0.0.1:8000 di default), quindi CartaColibri e altri programmi lo vedono. I modelli che esegue solo colibri non cambiano.",
            "corbul inicia el archivo directamente y responde en la dirección de Ajustes (127.0.0.1:8000 por defecto), así que CartaColibri y otros programas lo ven. Los modelos que solo ejecuta colibri no cambian.",
            "O corbul inicia o ficheiro diretamente e responde no endereço das Definições (127.0.0.1:8000 por predefinição), por isso o CartaColibri e outros programas veem-no. Os modelos que só o colibri executa não mudam.",
            "corbul startet die Datei direkt und antwortet unter der Adresse aus den Einstellungen (standardmäßig 127.0.0.1:8000), sodass CartaColibri und andere Programme es sehen. Modelle, die nur colibri ausführt, bleiben unverändert.",
            "A corbul közvetlenül indítja el a fájlt, és a Beállításokban megadott címen válaszol (alapból 127.0.0.1:8000), így a CartaColibri és más programok látják. Azok a modellek, amelyeket csak a colibri futtat, nem változnak.",
        ],
    ),
    (
        "colibri (native, converts first)",
        [
            "colibri (natif, avec conversion)",
            "colibri (nativo, con conversione)",
            "colibri (nativo, con conversión)",
            "colibri (nativo, com conversão)",
            "colibri (nativ, mit Konvertierung)",
            "colibri (natív, előbb konvertál)",
        ],
    ),
    (
        "corbul (own, direct)",
        [
            "corbul (propre, direct)",
            "corbul (proprio, diretto)",
            "corbul (propio, directo)",
            "corbul (próprio, direto)",
            "corbul (eigener, direkt)",
            "corbul (saját, közvetlen)",
        ],
    ),
    (
        "Engine for .gguf files:",
        [
            "Moteur pour les fichiers .gguf :",
            "Motore per i file .gguf:",
            "Motor para archivos .gguf:",
            "Motor para ficheiros .gguf:",
            "Engine für .gguf-Dateien:",
            "Motor a .gguf fájlokhoz:",
        ],
    ),
    (
        "I cannot open the folder dialog ({}). Paste the path in the field or drag the folder onto the window.",
        [
            "Impossible d'ouvrir la fenêtre de choix du dossier ({}). Collez le chemin dans le champ ou faites glisser le dossier sur la fenêtre.",
            "Non riesco ad aprire la finestra di scelta della cartella ({}). Incolla il percorso nel campo o trascina la cartella sulla finestra.",
            "No puedo abrir la ventana para elegir la carpeta ({}). Pega la ruta en el campo o arrastra la carpeta a la ventana.",
            "Não consigo abrir a janela de escolha da pasta ({}). Cole o caminho no campo ou arraste a pasta para a janela.",
            "Das Ordnerfenster lässt sich nicht öffnen ({}). Fügen Sie den Pfad in das Feld ein oder ziehen Sie den Ordner auf das Fenster.",
            "Nem tudom megnyitni a mappaválasztó ablakot ({}). Illeszd be az útvonalat a mezőbe, vagy húzd a mappát az ablakra.",
        ],
    ),
    (
        "Choose the folder where models are kept",
        [
            "Choisissez le dossier où les modèles sont conservés",
            "Scegli la cartella in cui si conservano i modelli",
            "Elige la carpeta donde se guardan los modelos",
            "Escolha a pasta onde os modelos são guardados",
            "Wählen Sie den Ordner, in dem die Modelle liegen",
            "Válaszd ki a mappát, ahol a modellek vannak",
        ],
    ),
    (
        "Choose the folder with models",
        [
            "Choisissez le dossier des modèles",
            "Scegli la cartella con i modelli",
            "Elige la carpeta con los modelos",
            "Escolha a pasta com os modelos",
            "Wählen Sie den Ordner mit den Modellen",
            "Válaszd ki a modelleket tartalmazó mappát",
        ],
    ),
    (
        "Choose…",
        [
            "Choisir…",
            "Scegli…",
            "Elegir…",
            "Escolher…",
            "Wählen…",
            "Kiválasztás…",
        ],
    ),
    (
        "Choose folder…",
        [
            "Choisir un dossier…",
            "Scegli cartella…",
            "Elegir carpeta…",
            "Escolher pasta…",
            "Ordner wählen…",
            "Mappa kiválasztása…",
        ],
    ),
    (
        "Port {} is busy (another program, or colibri still stopping). corbul answers on {}; programs that look on {} will not see it.",
        [
            "Le port {} est occupé (autre programme, ou colibri s'arrête encore). corbul répond sur {} ; les programmes qui cherchent sur {} ne le verront pas.",
            "La porta {} è occupata (un altro programma, o colibri si sta ancora fermando). corbul risponde su {}; i programmi che cercano su {} non lo vedranno.",
            "El puerto {} está ocupado (otro programa, o colibri aún se está deteniendo). corbul responde en {}; los programas que buscan en {} no lo verán.",
            "A porta {} está ocupada (outro programa, ou o colibri ainda está a parar). O corbul responde em {}; os programas que procuram em {} não o verão.",
            "Port {} ist belegt (anderes Programm oder colibri wird noch beendet). corbul antwortet auf {}; Programme, die auf {} suchen, sehen es nicht.",
            "A(z) {} port foglalt (másik program, vagy a colibri még leáll). A corbul a(z) {} porton válaszol; a(z) {} porton kereső programok nem látják.",
        ],
    ),
    (
        "Folder:",
        [
            "Dossier :",
            "Cartella:",
            "Carpeta:",
            "Pasta:",
            "Ordner:",
            "Mappa:",
        ],
    ),
    (
        "Download to the models folder",
        [
            "Télécharger dans le dossier des modèles",
            "Scarica nella cartella dei modelli",
            "Descargar en la carpeta de modelos",
            "Transferir para a pasta de modelos",
            "In den Modellordner herunterladen",
            "Letöltés a modellmappába",
        ],
    ),
    (
        "Downloaded",
        [
            "Téléchargé",
            "Scaricato",
            "Descargado",
            "Transferido",
            "Heruntergeladen",
            "Letöltve",
        ],
    ),
    (
        "Stop the download",
        [
            "Arrêter le téléchargement",
            "Interrompi il download",
            "Detener la descarga",
            "Parar a transferência",
            "Download stoppen",
            "Letöltés leállítása",
        ],
    ),
    (
        "The download was stopped. You can resume it; it continues where it left off.",
        [
            "Le téléchargement a été arrêté. Vous pouvez le reprendre ; il continue là où il s'est arrêté.",
            "Il download è stato interrotto. Puoi riprenderlo: continua da dove si era fermato.",
            "La descarga se detuvo. Puedes reanudarla; continúa donde se quedó.",
            "A transferência foi interrompida. Pode retomá-la; continua onde parou.",
            "Der Download wurde gestoppt. Sie können ihn fortsetzen; er macht dort weiter, wo er aufgehört hat.",
            "A letöltés leállt. Folytathatod, ott folytatódik, ahol abbamaradt.",
        ],
    ),
    (
        "The model is downloaded. You can start it with corbul.",
        [
            "Le modèle est téléchargé. Vous pouvez le démarrer avec corbul.",
            "Il modello è stato scaricato. Puoi avviarlo con corbul.",
            "El modelo está descargado. Puedes iniciarlo con corbul.",
            "O modelo foi transferido. Pode iniciá-lo com o corbul.",
            "Das Modell ist heruntergeladen. Sie können es mit corbul starten.",
            "A modell letöltve. Elindíthatod a corbullal.",
        ],
    ),
    (
        "Could not start the download",
        [
            "Impossible de démarrer le téléchargement",
            "Impossibile avviare il download",
            "No se pudo iniciar la descarga",
            "Não foi possível iniciar a transferência",
            "Der Download konnte nicht gestartet werden",
            "A letöltést nem sikerült elindítani",
        ],
    ),
    (
        "Not enough room: the model is {} GB, the disk has {} GB free.",
        [
            "Pas assez de place : le modèle fait {} Go, le disque a {} Go libres.",
            "Spazio insufficiente: il modello è di {} GB, il disco ha {} GB liberi.",
            "No hay espacio suficiente: el modelo ocupa {} GB y el disco tiene {} GB libres.",
            "Não há espaço suficiente: o modelo tem {} GB e o disco tem {} GB livres.",
            "Nicht genug Platz: Das Modell hat {} GB, auf dem Datenträger sind {} GB frei.",
            "Nincs elég hely: a modell {} GB, a lemezen {} GB szabad.",
        ],
    ),
    (
        "Downloading needs Python 3.10 or newer, which was not found.",
        [
            "Le téléchargement nécessite Python 3.10 ou plus récent, introuvable.",
            "Il download richiede Python 3.10 o successivo, che non è stato trovato.",
            "La descarga necesita Python 3.10 o posterior, que no se encontró.",
            "A transferência precisa de Python 3.10 ou mais recente, que não foi encontrado.",
            "Für den Download wird Python 3.10 oder neuer benötigt, das nicht gefunden wurde.",
            "A letöltéshez Python 3.10 vagy újabb kell, de nem található.",
        ],
    ),
    (
        "I do not know which folder to download to: set “Models” in Settings.",
        [
            "Je ne sais pas dans quel dossier télécharger : définissez « Modèles » dans les Réglages.",
            "Non so in quale cartella scaricare: imposta «Modelli» nelle Impostazioni.",
            "No sé a qué carpeta descargar: indica «Modelos» en Ajustes.",
            "Não sei para que pasta transferir: defina «Modelos» nas Definições.",
            "Ich weiß nicht, in welchen Ordner ich laden soll: Legen Sie „Modelle“ in den Einstellungen fest.",
            "Nem tudom, melyik mappába töltsek: add meg a „Modellek” mappát a Beállításokban.",
        ],
    ),
    (
        "Close",
        [
            "Fermer",
            "Chiudi",
            "Cerrar",
            "Fechar",
            "Schließen",
            "Bezárás",
        ],
    ),
    (
        "Usage for this answer",
        [
            "Consommation pour cette réponse",
            "Consumo per questa risposta",
            "Consumo de esta respuesta",
            "Consumo desta resposta",
            "Verbrauch für diese Antwort",
            "Ennek a válasznak a fogyasztása",
        ],
    ),
    (
        "Time elapsed",
        [
            "Temps écoulé",
            "Tempo trascorso",
            "Tiempo transcurrido",
            "Tempo decorrido",
            "Verstrichene Zeit",
            "Eltelt idő",
        ],
    ),
    (
        "First token after",
        [
            "Premier jeton après",
            "Primo token dopo",
            "Primer token tras",
            "Primeiro token após",
            "Erstes Token nach",
            "Az első token ennyi idő után",
        ],
    ),
    (
        "Tokens in (question and context)",
        [
            "Jetons en entrée (question et contexte)",
            "Token in ingresso (domanda e contesto)",
            "Tokens de entrada (pregunta y contexto)",
            "Tokens de entrada (pergunta e contexto)",
            "Eingabe-Tokens (Frage und Kontext)",
            "Bemeneti tokenek (kérdés és kontextus)",
        ],
    ),
    (
        "Tokens out",
        [
            "Jetons produits",
            "Token prodotti",
            "Tokens producidos",
            "Tokens produzidos",
            "Erzeugte Tokens",
            "Előállított tokenek",
        ],
    ),
    (
        "Speed now",
        [
            "Vitesse actuelle",
            "Velocità attuale",
            "Velocidad actual",
            "Velocidade atual",
            "Aktuelle Geschwindigkeit",
            "Jelenlegi sebesség",
        ],
    ),
    (
        "Average speed",
        [
            "Vitesse moyenne",
            "Velocità media",
            "Velocidad media",
            "Velocidade média",
            "Durchschnittsgeschwindigkeit",
            "Átlagos sebesség",
        ],
    ),
    (
        "Peak speed",
        [
            "Vitesse maximale",
            "Velocità massima",
            "Velocidad máxima",
            "Velocidade máxima",
            "Höchstgeschwindigkeit",
            "Csúcssebesség",
        ],
    ),
    (
        "Share of the text that is thinking",
        [
            "Part du texte qui est de la réflexion",
            "Quota del testo che è ragionamento",
            "Parte del texto que es razonamiento",
            "Parte do texto que é raciocínio",
            "Anteil des Textes, der auf das Nachdenken entfällt",
            "A szövegből a gondolkodás aránya",
        ],
    ),
    (
        "Context used",
        [
            "Contexte utilisé",
            "Contesto usato",
            "Contexto usado",
            "Contexto usado",
            "Genutzter Kontext",
            "Felhasznált kontextus",
        ],
    ),
    (
        "Speed over time (tokens/s)",
        [
            "Vitesse dans le temps (jetons/s)",
            "Velocità nel tempo (token/s)",
            "Velocidad en el tiempo (tokens/s)",
            "Velocidade ao longo do tempo (tokens/s)",
            "Geschwindigkeit im Zeitverlauf (Tokens/s)",
            "Sebesség az időben (token/s)",
        ],
    ),
    (
        "The machine while writing",
        [
            "L'ordinateur pendant l'écriture",
            "Il computer durante la scrittura",
            "El ordenador mientras escribe",
            "O computador durante a escrita",
            "Der Rechner während des Schreibens",
            "A gép az írás közben",
        ],
    ),
    (
        "Engine processor now (cores busy)",
        [
            "Processeur du moteur maintenant (cœurs occupés)",
            "Processore del motore ora (core occupati)",
            "Procesador del motor ahora (núcleos ocupados)",
            "Processador do motor agora (núcleos ocupados)",
            "Prozessor des Motors jetzt (Kerne ausgelastet)",
            "A motor processzora most (foglalt magok)",
        ],
    ),
    (
        "Memory used now",
        [
            "Mémoire utilisée maintenant",
            "Memoria usata ora",
            "Memoria usada ahora",
            "Memória usada agora",
            "Aktuell genutzter Speicher",
            "Jelenleg használt memória",
        ],
    ),
    (
        "Processor, whole machine (average / peak)",
        [
            "Processeur, tout l'ordinateur (moyenne / pic)",
            "Processore, tutto il computer (media / picco)",
            "Procesador, todo el ordenador (media / pico)",
            "Processador, todo o computador (média / pico)",
            "Prozessor, ganzer Rechner (Mittel / Spitze)",
            "Processzor, az egész gép (átlag / csúcs)",
        ],
    ),
    (
        "Engine processor, peak (cores)",
        [
            "Processeur du moteur, pic (cœurs)",
            "Processore del motore, picco (core)",
            "Procesador del motor, pico (núcleos)",
            "Processador do motor, pico (núcleos)",
            "Prozessor des Motors, Spitze (Kerne)",
            "A motor processzora, csúcs (magok)",
        ],
    ),
    (
        "Engine memory, peak",
        [
            "Mémoire du moteur, pic",
            "Memoria del motore, picco",
            "Memoria del motor, pico",
            "Memória do motor, pico",
            "Speicher des Motors, Spitze",
            "A motor memóriája, csúcs",
        ],
    ),
    (
        "Memory used, peak",
        [
            "Mémoire utilisée, pic",
            "Memoria usata, picco",
            "Memoria usada, pico",
            "Memória usada, pico",
            "Genutzter Speicher, Spitze",
            "Használt memória, csúcs",
        ],
    ),
    (
        "Swap used, peak",
        [
            "Swap utilisé, pic",
            "Swap usato, picco",
            "Swap usado, pico",
            "Swap usado, pico",
            "Genutzter Swap, Spitze",
            "Használt swap, csúcs",
        ],
    ),
    (
        "Graphics card (average / peak)",
        [
            "Carte graphique (moyenne / pic)",
            "Scheda video (media / picco)",
            "Tarjeta gráfica (media / pico)",
            "Placa gráfica (média / pico)",
            "Grafikkarte (Mittel / Spitze)",
            "Videókártya (átlag / csúcs)",
        ],
    ),
    (
        "Graphics memory, peak",
        [
            "Mémoire graphique, pic",
            "Memoria video, picco",
            "Memoria gráfica, pico",
            "Memória gráfica, pico",
            "Grafikspeicher, Spitze",
            "Videomemória, csúcs",
        ],
    ),
    (
        "The machine's load is read here once a second, only for a server on this computer; the engine's own share shows only for an engine this app started. A server on another computer is measured by speed and tokens only.",
        [
            "La charge de l'ordinateur est lue ici une fois par seconde, seulement pour un serveur sur cet ordinateur ; la part du moteur ne s'affiche que pour un moteur démarré par cette application. Un serveur sur un autre ordinateur n'est mesuré que par la vitesse et les jetons.",
            "Il carico del computer viene letto qui una volta al secondo, solo per un server su questo computer; la quota del motore compare solo per un motore avviato da questa app. Un server su un altro computer è misurato solo da velocità e token.",
            "La carga del ordenador se lee aquí una vez por segundo, solo para un servidor en este ordenador; la parte del motor solo aparece para un motor que haya iniciado esta aplicación. Un servidor en otro ordenador solo se mide por velocidad y tokens.",
            "A carga do computador é lida aqui uma vez por segundo, só para um servidor neste computador; a parte do motor só aparece para um motor iniciado por esta aplicação. Um servidor noutro computador só é medido pela velocidade e pelos tokens.",
            "Die Last des Rechners wird hier einmal pro Sekunde gelesen, nur für einen Server auf diesem Rechner; der Anteil des Motors erscheint nur für einen Motor, den diese App gestartet hat. Ein Server auf einem anderen Rechner wird nur über Geschwindigkeit und Tokens gemessen.",
            "A gép terhelését itt másodpercenként egyszer olvassuk ki, csak az ezen a számítógépen futó szervernél; a motor saját részesedése csak az alkalmazás által indított motornál látszik. Másik számítógépen futó szervert csak sebességgel és tokenekkel mérünk.",
        ],
    ),
    (
        "Figures with ≈ are estimated from the pieces received; the server did not report them.",
        [
            "Les chiffres avec ≈ sont estimés d'après les morceaux reçus ; le serveur ne les a pas communiqués.",
            "Le cifre con ≈ sono stimate dai pezzi ricevuti; il server non le ha comunicate.",
            "Las cifras con ≈ se estiman a partir de los fragmentos recibidos; el servidor no las informó.",
            "Os números com ≈ são estimados a partir dos pedaços recebidos; o servidor não os comunicou.",
            "Zahlen mit ≈ sind aus den empfangenen Stücken geschätzt; der Server hat sie nicht gemeldet.",
            "A ≈ jelű számok a kapott darabokból becsültek; a szerver nem jelentette őket.",
        ],
    ),
    (
        "Usage",
        [
            "Consommation",
            "Consumo",
            "Consumo",
            "Consumo",
            "Verbrauch",
            "Fogyasztás",
        ],
    ),
    (
        "Bibliography",
        [
            "Bibliographie",
            "Bibliografia",
            "Bibliografía",
            "Bibliografia",
            "Literaturverzeichnis",
            "Irodalomjegyzék",
        ],
    ),
    (
        "Paste a bibliography (BibTeX, RIS or CSL JSON) to convert it or print it as a reference list. Nothing leaves your computer. Fields it does not understand are counted, not guessed.",
        [
            "Colle une bibliographie (BibTeX, RIS ou CSL JSON) pour la convertir ou l'afficher comme liste de références. Rien ne quitte ton ordinateur. Les champs qu'il ne comprend pas sont comptés, pas devinés.",
            "Incolla una bibliografia (BibTeX, RIS o CSL JSON) per convertirla o stamparla come elenco di riferimenti. Niente lascia il tuo computer. I campi che non capisce vengono contati, non indovinati.",
            "Pega una bibliografía (BibTeX, RIS o CSL JSON) para convertirla o imprimirla como lista de referencias. Nada sale de tu ordenador. Los campos que no entiende se cuentan, no se adivinan.",
            "Cola uma bibliografia (BibTeX, RIS ou CSL JSON) para a converter ou a imprimir como lista de referências. Nada sai do teu computador. Os campos que não percebe são contados, não adivinhados.",
            "Füge ein Literaturverzeichnis (BibTeX, RIS oder CSL JSON) ein, um es umzuwandeln oder als Literaturliste auszugeben. Nichts verlässt deinen Rechner. Felder, die es nicht versteht, werden gezählt, nicht geraten.",
            "Illessz be egy irodalomjegyzéket (BibTeX, RIS vagy CSL JSON), hogy átalakítsd, vagy hivatkozási listaként kiírd. Semmi sem hagyja el a gépedet. Amit nem ért meg, azt megszámolja, nem találgatja.",
        ],
    ),
    (
        "Paste the bibliography here",
        [
            "Colle la bibliographie ici",
            "Incolla qui la bibliografia",
            "Pega aquí la bibliografía",
            "Cola aqui a bibliografia",
            "Füge das Literaturverzeichnis hier ein",
            "Illeszd be ide az irodalomjegyzéket",
        ],
    ),
    (
        "Read entries",
        [
            "Lire les entrées",
            "Leggi le voci",
            "Leer las entradas",
            "Ler as entradas",
            "Einträge lesen",
            "Bejegyzések beolvasása",
        ],
    ),
    (
        "Entries read: {}; warnings: {}",
        [
            "Entrées lues : {} ; avertissements : {}",
            "Voci lette: {}; avvisi: {}",
            "Entradas leídas: {}; avisos: {}",
            "Entradas lidas: {}; avisos: {}",
            "Gelesene Einträge: {}; Warnungen: {}",
            "Beolvasott bejegyzés: {}; figyelmeztetés: {}",
        ],
    ),
    (
        "Copy as {}",
        [
            "Copier en {}",
            "Copia come {}",
            "Copiar como {}",
            "Copiar como {}",
            "Als {} kopieren",
            "Másolás {} formátumban",
        ],
    ),
    (
        "First steps",
        [
            "Premiers pas",
            "Primi passi",
            "Primeros pasos",
            "Primeiros passos",
            "Erste Schritte",
            "Első lépések",
        ],
    ),
    (
        "Your work",
        [
            "Ton travail",
            "Il tuo lavoro",
            "Tu trabajo",
            "O teu trabalho",
            "Deine Arbeit",
            "A munkád",
        ],
    ),
    (
        "Connections",
        [
            "Connexions",
            "Connessioni",
            "Conexiones",
            "Ligações",
            "Verbindungen",
            "Kapcsolatok",
        ],
    ),
    (
        "Information",
        [
            "Informations",
            "Informazioni",
            "Información",
            "Informações",
            "Informationen",
            "Tudnivalók",
        ],
    ),
    (
        "Check citations",
        [
            "Vérifier les citations",
            "Verifica le citazioni",
            "Comprobar citas",
            "Verificar citações",
            "Zitate prüfen",
            "Hivatkozások ellenőrzése",
        ],
    ),
    (
        "Paste a text whose sentences cite the documents in this collection, like [@file, p. 3], and see whether the cited passage backs the sentence. It compares words and figures, not meaning: “supported” points to where to look and is not proof.",
        [
            "Colle un texte dont les phrases citent les documents de cette collection, comme [@fichier, p. 3], et vois si le passage cité appuie la phrase. Il compare des mots et des chiffres, pas le sens : « soutenu » indique où regarder, ce n'est pas une preuve.",
            "Incolla un testo le cui frasi citano i documenti di questa raccolta, come [@file, p. 3], e vedi se il passaggio citato sostiene la frase. Confronta parole e cifre, non il significato: «sostenuto» indica dove guardare, non è una prova.",
            "Pega un texto cuyas frases citen los documentos de esta colección, como [@archivo, p. 3], y comprueba si el pasaje citado respalda la frase. Compara palabras y cifras, no el sentido: «respaldado» indica dónde mirar, no es una prueba.",
            "Cola um texto cujas frases citam os documentos desta coleção, como [@ficheiro, p. 3], e vê se a passagem citada sustenta a frase. Compara palavras e números, não o sentido: «sustentado» indica onde olhar, não é uma prova.",
            "Füge einen Text ein, dessen Sätze die Dokumente dieser Sammlung zitieren, etwa [@datei, S. 3], und sieh, ob die zitierte Passage den Satz stützt. Verglichen werden Wörter und Zahlen, nicht der Sinn: „gestützt“ zeigt, wo du nachsehen sollst, und ist kein Beweis.",
            "Illessz be egy szöveget, amelynek mondatai az ebben a gyűjteményben lévő dokumentumokra hivatkoznak, például [@fájl, p. 3], és nézd meg, alátámasztja-e az idézett részlet a mondatot. Szavakat és számokat hasonlít össze, nem a jelentést: az „alátámasztott” csak azt mutatja, hol nézz utána, nem bizonyíték.",
        ],
    ),
    (
        "Check",
        [
            "Vérifier",
            "Verifica",
            "Comprobar",
            "Verificar",
            "Prüfen",
            "Ellenőrzés",
        ],
    ),
    (
        "Copy report",
        [
            "Copier le rapport",
            "Copia il rapporto",
            "Copiar el informe",
            "Copiar o relatório",
            "Bericht kopieren",
            "Jelentés másolása",
        ],
    ),
    (
        "No citation like [@file, p. 3] and no quotation was found.",
        [
            "Aucune citation de la forme [@fichier, p. 3] ni aucune citation entre guillemets n'a été trouvée.",
            "Non è stata trovata alcuna citazione del tipo [@file, p. 3] né alcuna citazione tra virgolette.",
            "No se encontró ninguna cita como [@archivo, p. 3] ni ninguna cita textual.",
            "Não foi encontrada nenhuma citação como [@ficheiro, p. 3] nem nenhuma citação entre aspas.",
            "Es wurde weder ein Verweis wie [@datei, S. 3] noch ein wörtliches Zitat gefunden.",
            "Nem találtam [@fájl, p. 3] alakú hivatkozást, sem idézőjeles idézetet.",
        ],
    ),
    (
        "checked",
        [
            "vérifiées",
            "verificate",
            "comprobadas",
            "verificadas",
            "geprüft",
            "ellenőrizve",
        ],
    ),
    (
        "to read",
        [
            "à lire",
            "da leggere",
            "por leer",
            "a ler",
            "zu lesen",
            "elolvasandó",
        ],
    ),
    (
        "Incomplete report: a limit was reached, so not all of the text was checked.",
        [
            "Rapport incomplet : une limite a été atteinte, donc tout le texte n'a pas été vérifié.",
            "Rapporto incompleto: è stato raggiunto un limite, quindi non tutto il testo è stato verificato.",
            "Informe incompleto: se alcanzó un límite, así que no se comprobó todo el texto.",
            "Relatório incompleto: foi atingido um limite, por isso nem todo o texto foi verificado.",
            "Unvollständiger Bericht: Ein Limit wurde erreicht, daher wurde nicht der ganze Text geprüft.",
            "Hiányos jelentés: elértünk egy korlátot, ezért nem az egész szöveget ellenőriztük.",
        ],
    ),
    (
        "supported",
        [
            "soutenu",
            "sostenuto",
            "respaldado",
            "sustentado",
            "gestützt",
            "alátámasztott",
        ],
    ),
    (
        "weak",
        [
            "faible",
            "debole",
            "débil",
            "fraco",
            "schwach",
            "gyenge",
        ],
    ),
    (
        "unsupported",
        [
            "non soutenu",
            "non sostenuto",
            "sin respaldo",
            "não sustentado",
            "nicht gestützt",
            "alá nem támasztott",
        ],
    ),
    (
        "wrong page",
        [
            "mauvaise page",
            "pagina sbagliata",
            "página equivocada",
            "página errada",
            "falsche Seite",
            "rossz oldal",
        ],
    ),
    (
        "number differs",
        [
            "chiffre différent",
            "cifra diversa",
            "cifra distinta",
            "número diferente",
            "Zahl weicht ab",
            "eltérő szám",
        ],
    ),
    (
        "unknown source",
        [
            "source inconnue",
            "fonte sconosciuta",
            "fuente desconocida",
            "fonte desconhecida",
            "unbekannte Quelle",
            "ismeretlen forrás",
        ],
    ),
    (
        "page does not exist",
        [
            "la page n'existe pas",
            "la pagina non esiste",
            "la página no existe",
            "a página não existe",
            "Seite existiert nicht",
            "az oldal nem létezik",
        ],
    ),
    (
        "bad page range",
        [
            "intervalle de pages incorrect",
            "intervallo di pagine errato",
            "intervalo de páginas erróneo",
            "intervalo de páginas errado",
            "falscher Seitenbereich",
            "hibás oldaltartomány",
        ],
    ),
    (
        "no citation",
        [
            "sans citation",
            "senza citazione",
            "sin cita",
            "sem citação",
            "ohne Beleg",
            "hivatkozás nélkül",
        ],
    ),
    (
        "exact quotation",
        [
            "citation exacte",
            "citazione esatta",
            "cita textual exacta",
            "citação exata",
            "wörtliches Zitat",
            "pontos idézet",
        ],
    ),
    (
        "quotation from another source",
        [
            "citation d'une autre source",
            "citazione da un'altra fonte",
            "cita de otra fuente",
            "citação de outra fonte",
            "Zitat aus anderer Quelle",
            "idézet másik forrásból",
        ],
    ),
    (
        "quotation not found",
        [
            "citation introuvable",
            "citazione non trovata",
            "cita no encontrada",
            "citação não encontrada",
            "Zitat nicht gefunden",
            "az idézet nem található",
        ],
    ),
    (
        "contradicted",
        [
            "contredit",
            "contraddetto",
            "contradicho",
            "contrariado",
            "widerlegt",
            "ellentmond",
        ],
    ),
    (
        "Light models for your memory",
        [
            "Modèles légers pour ta mémoire",
            "Modelli leggeri per la tua memoria",
            "Modelos ligeros para tu memoria",
            "Modelos leves para a tua memória",
            "Leichte Modelle für deinen Speicher",
            "Könnyű modellek a géped memóriájához",
        ],
    ),
    (
        "Small models that fit comfortably in this computer's memory. Download them without Ollama and run them with corbul, or use a server such as Ollama (its address goes in Settings).",
        [
            "Petits modèles qui tiennent confortablement dans la mémoire de cet ordinateur. Télécharge-les sans Ollama et lance-les avec corbul, ou utilise un serveur comme Ollama (son adresse va dans les Réglages).",
            "Modelli piccoli che stanno comodamente nella memoria di questo computer. Scaricali senza Ollama ed eseguili con corbul, oppure usa un server come Ollama (il suo indirizzo va nelle Impostazioni).",
            "Modelos pequeños que caben cómodamente en la memoria de este ordenador. Descárgalos sin Ollama y ejecútalos con corbul, o usa un servidor como Ollama (su dirección se indica en Ajustes).",
            "Modelos pequenos que cabem confortavelmente na memória deste computador. Transfere-os sem o Ollama e executa-os com o corbul, ou usa um servidor como o Ollama (o endereço dele indica-se nas Definições).",
            "Kleine Modelle, die bequem in den Speicher dieses Computers passen. Lade sie ohne Ollama herunter und starte sie mit corbul, oder nutze einen Server wie Ollama (seine Adresse steht in den Einstellungen).",
            "Kis modellek, amelyek kényelmesen elférnek ennek a számítógépnek a memóriájában. Töltsd le őket Ollama nélkül és futtasd corbullal, vagy használj Ollama-szerű szervert (a címét a Beállításokban add meg).",
        ],
    ),
    (
        "Memory tier used:",
        [
            "Palier de mémoire utilisé :",
            "Fascia di memoria usata:",
            "Nivel de memoria usado:",
            "Nível de memória usado:",
            "Verwendete Speicherstufe:",
            "Használt memóriaszint:",
        ],
    ),
    (
        "Only models with documented tool calling (for local agents)",
        [
            "Seulement les modèles avec appel d'outils documenté (pour agents locaux)",
            "Solo modelli con chiamata di strumenti documentata (per agenti locali)",
            "Solo modelos con llamada a herramientas documentada (para agentes locales)",
            "Só modelos com chamada de ferramentas documentada (para agentes locais)",
            "Nur Modelle mit dokumentiertem Tool-Aufruf (für lokale Agenten)",
            "Csak dokumentált eszközhívású modellek (helyi ügynökökhöz)",
        ],
    ),
    (
        "No light model in the catalogue fits this memory tier.",
        [
            "Aucun modèle léger du catalogue ne convient à ce palier de mémoire.",
            "Nessun modello leggero del catalogo si adatta a questa fascia di memoria.",
            "Ningún modelo ligero del catálogo cabe en este nivel de memoria.",
            "Nenhum modelo leve do catálogo cabe neste nível de memória.",
            "Kein leichtes Modell im Katalog passt zu dieser Speicherstufe.",
            "A katalógus egyik könnyű modellje sem fér el ezen a memóriaszinten.",
        ],
    ),
    (
        "The licence is not a standard permissive one: read it before use.",
        [
            "La licence n'est pas une licence permissive standard : lis-la avant d'utiliser le modèle.",
            "La licenza non è una normale licenza permissiva: leggila prima di usare il modello.",
            "La licencia no es una licencia permisiva habitual: léela antes de usar el modelo.",
            "A licença não é uma licença permissiva habitual: lê-a antes de usar o modelo.",
            "Die Lizenz ist keine übliche freizügige Lizenz: Lies sie, bevor du das Modell nutzt.",
            "A licenc nem szokásos megengedő licenc: használat előtt olvasd el.",
        ],
    ),
    (
        "Copy start command",
        [
            "Copier la commande de démarrage",
            "Copia il comando di avvio",
            "Copiar el comando de inicio",
            "Copiar o comando de arranque",
            "Startbefehl kopieren",
            "Indítóparancs másolása",
        ],
    ),
    (
        "Command copied. Run it in a terminal, then point the app to the server in Settings.",
        [
            "Commande copiée. Lance-la dans un terminal, puis indique le serveur dans les Réglages.",
            "Comando copiato. Eseguilo in un terminale, poi indica il server nelle Impostazioni.",
            "Comando copiado. Ejecútalo en un terminal y luego indica el servidor en Ajustes.",
            "Comando copiado. Executa-o num terminal e depois indica o servidor nas Definições.",
            "Befehl kopiert. Führe ihn in einem Terminal aus und gib dann den Server in den Einstellungen an.",
            "A parancs másolva. Futtasd egy terminálban, majd add meg a szervert a Beállításokban.",
        ],
    ),
    (
        "Source",
        [
            "Source",
            "Fonte",
            "Fuente",
            "Fonte",
            "Quelle",
            "Forrás",
        ],
    ),
    (
        "Figures were read from the vendors' own pages on",
        [
            "Les chiffres ont été lus sur les pages des éditeurs le",
            "Le cifre sono state lette dalle pagine dei produttori il",
            "Las cifras se leyeron en las páginas de los proveedores el",
            "Os números foram lidos nas páginas dos fornecedores em",
            "Die Zahlen wurden auf den Seiten der Hersteller gelesen am",
            "Az adatokat a gyártók saját oldalairól olvastuk ki ekkor:",
        ],
    ),
    (
        "Nothing here was run in this app, and a tools badge does not make a small model reliable.",
        [
            "Rien ici n'a été exécuté dans cette application, et un badge d'outils ne rend pas fiable un petit modèle.",
            "Niente di questo è stato eseguito in questa app, e un badge degli strumenti non rende affidabile un modello piccolo.",
            "Nada de esto se ha ejecutado en esta aplicación, y una insignia de herramientas no hace fiable a un modelo pequeño.",
            "Nada disto foi executado nesta aplicação, e um selo de ferramentas não torna fiável um modelo pequeno.",
            "Nichts davon wurde in dieser App ausgeführt, und ein Tool-Abzeichen macht ein kleines Modell nicht zuverlässig.",
            "Ebből semmit sem futtattunk ebben az alkalmazásban, és az eszköz-jelvény még nem teszi megbízhatóvá a kis modellt.",
        ],
    ),
    (
        "That folder doesn't look like colibri (c/coli is missing). Pick the folder that contains «c», «docs» and «README.md».",
        [
            "Ce dossier ne ressemble pas à colibri (c/coli est introuvable). Choisis le dossier qui contient « c », « docs » et « README.md ».",
            "Questa cartella non sembra contenere colibri (manca c/coli). Scegli la cartella che contiene «c», «docs» e «README.md».",
            "Esa carpeta no parece contener colibri (falta c/coli). Elige la carpeta que contiene «c», «docs» y «README.md».",
            "Esta pasta não parece conter o colibri (falta c/coli). Escolhe a pasta que contém «c», «docs» e «README.md».",
            "Dieser Ordner scheint nicht colibri zu enthalten (c/coli fehlt). Wähle den Ordner, der «c», «docs» und «README.md» enthält.",
            "Ez a mappa nem tűnik colibrit tartalmazónak (hiányzik a c/coli). Válaszd ki azt a mappát, amelyik a «c», a «docs» és a «README.md» elemeket tartalmazza.",
        ],
    ),
    (
        "The download was paused. You can resume it any time.",
        [
            "Le téléchargement a été mis en pause. Tu peux le reprendre à tout moment.",
            "Il download è in pausa. Puoi riprenderlo in qualsiasi momento.",
            "La descarga está en pausa. Puedes reanudarla cuando quieras.",
            "A transferência foi colocada em pausa. Podes retomá-la quando quiseres.",
            "Der Download wurde pausiert. Du kannst ihn jederzeit fortsetzen.",
            "A letöltés szünetel. Bármikor folytathatod.",
        ],
    ),
    (
        "Starting the server…",
        [
            "Démarrage du serveur…",
            "Avvio del server…",
            "Iniciando el servidor…",
            "A iniciar o servidor…",
            "Server wird gestartet…",
            "A szerver indítása…",
        ],
    ),
    (
        "Stopping the server…",
        [
            "Arrêt du serveur…",
            "Arresto del server…",
            "Deteniendo el servidor…",
            "A parar o servidor…",
            "Server wird beendet…",
            "A szerver leállítása…",
        ],
    ),
    (
        "Could not save the conversation",
        [
            "Impossible d'enregistrer la conversation",
            "Impossibile salvare la conversazione",
            "No se pudo guardar la conversación",
            "Não foi possível guardar a conversa",
            "Die Unterhaltung konnte nicht gespeichert werden",
            "Nem sikerült elmenteni a beszélgetést",
        ],
    ),
    (
        "The download failed",
        [
            "Le téléchargement a échoué",
            "Il download non è riuscito",
            "La descarga falló",
            "A transferência falhou",
            "Der Download ist fehlgeschlagen",
            "A letöltés nem sikerült",
        ],
    ),
    (
        "Could not start the setup",
        [
            "Impossible de lancer l'installation",
            "Impossibile avviare l'installazione",
            "No se pudo iniciar la instalación",
            "Não foi possível iniciar a instalação",
            "Die Einrichtung konnte nicht gestartet werden",
            "Nem sikerült elindítani a telepítést",
        ],
    ),
    (
        "Copy conversation (Markdown)",
        [
            "Copier la conversation (Markdown)",
            "Copia la conversazione (Markdown)",
            "Copiar la conversación (Markdown)",
            "Copiar a conversa (Markdown)",
            "Unterhaltung kopieren (Markdown)",
            "Beszélgetés másolása (Markdown)",
        ],
    ),
    ("Me", ["Moi", "Io", "Yo", "Eu", "Ich", "Én"]),
    (
        "Conversation copied",
        [
            "Conversation copiée",
            "Conversazione copiata",
            "Conversación copiada",
            "Conversa copiada",
            "Unterhaltung kopiert",
            "Beszélgetés kimásolva",
        ],
    ),
    (
        "+ New conversation",
        [
            "+ Nouvelle conversation",
            "+ Nuova conversazione",
            "+ Nueva conversación",
            "+ Nova conversa",
            "+ Neue Unterhaltung",
            "+ Új beszélgetés",
        ],
    ),
    (
        "Your conversations",
        [
            "Tes conversations",
            "Le tue conversazioni",
            "Tus conversaciones",
            "As tuas conversas",
            "Deine Unterhaltungen",
            "A te beszélgetéseid",
        ],
    ),
    (
        "Saved conversations will show up here.",
        [
            "Les conversations enregistrées apparaîtront ici.",
            "Le conversazioni salvate compariranno qui.",
            "Las conversaciones guardadas aparecerán aquí.",
            "As conversas guardadas aparecerão aqui.",
            "Gespeicherte Unterhaltungen erscheinen hier.",
            "A mentett beszélgetések itt jelennek meg.",
        ],
    ),
    (
        "(untitled)",
        [
            "(sans titre)",
            "(senza titolo)",
            "(sin título)",
            "(sem título)",
            "(ohne Titel)",
            "(cím nélkül)",
        ],
    ),
    (
        "Sure?",
        [
            "Sûr ?",
            "Sicuro?",
            "¿Seguro?",
            "Tens a certeza?",
            "Sicher?",
            "Biztos?",
        ],
    ),
    (
        "Press again to delete",
        [
            "Appuie encore pour supprimer",
            "Premi ancora per eliminare",
            "Pulsa otra vez para borrar",
            "Carrega outra vez para apagar",
            "Zum Löschen noch einmal drücken",
            "Nyomd meg újra a törléshez",
        ],
    ),
    (
        "Delete conversation",
        [
            "Supprimer la conversation",
            "Elimina la conversazione",
            "Borrar conversación",
            "Apagar conversa",
            "Unterhaltung löschen",
            "Beszélgetés törlése",
        ],
    ),
    (
        "How can I help today?",
        [
            "Comment puis-je t'aider aujourd'hui ?",
            "Come posso aiutarti oggi?",
            "¿En qué puedo ayudarte hoy?",
            "Como posso ajudar-te hoje?",
            "Wobei kann ich dir heute helfen?",
            "Miben segíthetek ma?",
        ],
    ),
    (
        "Type below or pick an idea. Everything stays on your computer.",
        [
            "Écris ci-dessous ou choisis une idée. Tout reste sur ton ordinateur.",
            "Scrivi qui sotto o scegli un'idea. Tutto resta sul tuo computer.",
            "Escribe abajo o elige una idea. Todo permanece en tu ordenador.",
            "Escreve abaixo ou escolhe uma ideia. Tudo fica no teu computador.",
            "Schreibe unten oder wähle eine Idee. Alles bleibt auf deinem Computer.",
            "Írj alább, vagy válassz egy ötletet. Minden a te számítógépeden marad.",
        ],
    ),
    (
        "Explain something simply",
        [
            "Expliquer simplement",
            "Spiegami qualcosa in modo semplice",
            "Explícame algo de forma sencilla",
            "Explica-me algo de forma simples",
            "Erkläre mir etwas einfach",
            "Magyarázz el valamit egyszerűen",
        ],
    ),
    (
        "Explain to me, like I'm 10, how the internet works.",
        [
            "Explique-moi, comme si j'avais 10 ans, comment fonctionne Internet.",
            "Spiegami, come se avessi 10 anni, come funziona internet.",
            "Explícame, como si tuviera 10 años, cómo funciona internet.",
            "Explica-me, como se eu tivesse 10 anos, como funciona a internet.",
            "Erkläre mir, als wäre ich 10, wie das Internet funktioniert.",
            "Magyarázd el úgy, mintha 10 éves lennék, hogyan működik az internet.",
        ],
    ),
    (
        "Help me with an email",
        [
            "M'aider avec un e-mail",
            "Aiutami con un'e-mail",
            "Ayúdame con un correo",
            "Ajuda-me com um e-mail",
            "Hilf mir bei einer E-Mail",
            "Segíts egy e-mailben",
        ],
    ),
    (
        "Help me write a polite email asking for a deadline extension.",
        [
            "Aide-moi à écrire un e-mail poli pour demander un délai supplémentaire.",
            "Aiutami a scrivere un'e-mail cortese per chiedere una proroga.",
            "Ayúdame a escribir un correo educado pidiendo una prórroga de plazo.",
            "Ajuda-me a escrever um e-mail educado a pedir o adiamento de um prazo.",
            "Hilf mir, eine höfliche E-Mail zu schreiben, in der ich um eine Fristverlängerung bitte.",
            "Segíts írni egy udvarias e-mailt, amelyben határidő-hosszabbítást kérek.",
        ],
    ),
    (
        "Summarise and clarify",
        [
            "Résumer et clarifier",
            "Riassumi e chiarisci",
            "Resume y aclara",
            "Resumir e clarificar",
            "Zusammenfassen und klären",
            "Összegzés és tisztázás",
        ],
    ),
    (
        "I'll paste a text; summarise it in 5 points and tell me what's unclear.",
        [
            "Je vais coller un texte ; résume-le en 5 points et dis-moi ce qui n'est pas clair.",
            "Incollerò un testo: riassumilo in 5 punti e dimmi cosa non è chiaro.",
            "Voy a pegar un texto; resúmelo en 5 puntos y dime qué no está claro.",
            "Vou colar um texto; resume-o em 5 pontos e diz-me o que não está claro.",
            "Ich füge gleich einen Text ein; fasse ihn in 5 Punkten zusammen und sag mir, was unklar ist.",
            "Be fogok illeszteni egy szöveget; foglald össze 5 pontban, és mondd meg, mi nem világos.",
        ],
    ),
    (
        "Ideas for an evening",
        [
            "Idées pour une soirée",
            "Idee per una serata",
            "Ideas para una tarde-noche",
            "Ideias para uma noite",
            "Ideen für einen Abend",
            "Ötletek egy estére",
        ],
    ),
    (
        "Give me 5 ideas for quiet evenings at home, without screens.",
        [
            "Donne-moi 5 idées de soirées tranquilles à la maison, sans écrans.",
            "Dammi 5 idee per serate tranquille a casa, senza schermi.",
            "Dame 5 ideas de veladas tranquilas en casa, sin pantallas.",
            "Dá-me 5 ideias para noites tranquilas em casa, sem ecrãs.",
            "Gib mir 5 Ideen für ruhige Abende zu Hause, ohne Bildschirme.",
            "Adj 5 ötletet nyugodt otthoni estékhez, képernyők nélkül.",
        ],
    ),
    (
        "Copied to the clipboard",
        [
            "Copié dans le presse-papiers",
            "Copiato negli appunti",
            "Copiado al portapapeles",
            "Copiado para a área de transferência",
            "In die Zwischenablage kopiert",
            "A vágólapra másolva",
        ],
    ),
    (
        "Try again",
        [
            "Réessayer",
            "Riprova",
            "Reintentar",
            "Tentar de novo",
            "Erneut versuchen",
            "Újra",
        ],
    ),
    (
        "Dismiss",
        [
            "Fermer",
            "Chiudi",
            "Cerrar",
            "Fechar",
            "Schließen",
            "Bezárás",
        ],
    ),
    (
        "The model is loading…",
        [
            "Le modèle se charge…",
            "Il modello si sta caricando…",
            "El modelo se está cargando…",
            "O modelo está a carregar…",
            "Das Modell wird geladen…",
            "A modell betöltődik…",
        ],
    ),
    (
        "The model isn't running, so you can only read your conversations.",
        [
            "Le modèle ne tourne pas : tu peux seulement relire tes conversations.",
            "Il modello non è in esecuzione, quindi puoi solo rileggere le conversazioni.",
            "El modelo no está en marcha, por lo que solo puedes leer tus conversaciones.",
            "O modelo não está em execução, por isso só podes ler as tuas conversas.",
            "Das Modell läuft nicht; Du kannst daher nur deine Unterhaltungen lesen.",
            "A modell nem fut, így csak a beszélgetéseidet olvashatod.",
        ],
    ),
    (
        "Start the model",
        [
            "Démarrer le modèle",
            "Avvia il modello",
            "Iniciar el modelo",
            "Iniciar o modelo",
            "Modell starten",
            "Modell indítása",
        ],
    ),
    (
        "Back",
        ["Retour", "Indietro", "Atrás", "Voltar", "Zurück", "Vissza"],
    ),
    (
        "Type here…  (Enter sends · Shift+Enter new line)",
        [
            "Écris ici…  (Entrée envoie · Maj+Entrée saut de ligne)",
            "Scrivi qui…  (Invio manda · Maiusc+Invio va a capo)",
            "Escribe aquí…  (Intro envía · Mayús+Intro nueva línea)",
            "Escreve aqui…  (Enter envia · Shift+Enter nova linha)",
            "Hier schreiben…  (Enter sendet · Umschalt+Enter neue Zeile)",
            "Írj ide…  (Enter küld · Shift+Enter új sor)",
        ],
    ),
    (
        "Stop",
        ["Arrêter", "Ferma", "Detener", "Parar", "Stopp", "Leállítás"],
    ),
    (
        "Send",
        ["Envoyer", "Invia", "Enviar", "Enviar", "Senden", "Küldés"],
    ),
    (
        "Style:",
        [
            "Style :", "Stile:", "Estilo:", "Estilo:", "Stil:", "Stílus:",
        ],
    ),
    (
        "Thinking:",
        [
            "Réflexion :",
            "Ragionamento:",
            "Razonamiento:",
            "Raciocínio:",
            "Denken:",
            "Gondolkodás:",
        ],
    ),
    (
        "I can't reach the server. Start the model and try again.",
        [
            "Je n'arrive pas à joindre le serveur. Démarre le modèle et réessaie.",
            "Non riesco a raggiungere il server. Avvia il modello e riprova.",
            "No puedo conectar con el servidor. Inicia el modelo e inténtalo de nuevo.",
            "Não consigo contactar o servidor. Inicia o modelo e tenta de novo.",
            "Ich kann den Server nicht erreichen. Starte das Modell und versuche es erneut.",
            "A szerver nem érhető el. Indítsd el a modellt, és próbáld újra.",
        ],
    ),
    (
        "The server is busy or still loading. Try again in a few seconds.",
        [
            "Le serveur est occupé ou en cours de chargement. Réessaie dans quelques secondes.",
            "Il server è occupato o ancora in caricamento. Riprova tra qualche secondo.",
            "El servidor está ocupado o aún se está cargando. Inténtalo de nuevo en unos segundos.",
            "O servidor está ocupado ou ainda a carregar. Tenta de novo dentro de alguns segundos.",
            "Der Server ist ausgelastet oder lädt noch. Versuche es in ein paar Sekunden erneut.",
            "A szerver foglalt, vagy még töltődik. Próbáld újra néhány másodperc múlva.",
        ],
    ),
    (
        "The server wants an API key. Add it in Settings → Server.",
        [
            "Le serveur demande une clé API. Ajoute-la dans Réglages → Serveur.",
            "Il server richiede una chiave API. Aggiungila in Impostazioni → Server.",
            "El servidor pide una clave de API. Añádela en Ajustes → Servidor.",
            "O servidor pede uma chave de API. Adiciona-a em Definições → Servidor.",
            "Der Server verlangt einen API-Schlüssel. Trage ihn unter Einstellungen → Server ein.",
            "A szerver API-kulcsot kér. Add meg a Beállítások → Szerver alatt.",
        ],
    ),
    (
        "This conversation got too long for the model. Start a new one (top left).",
        [
            "Cette conversation est trop longue pour le modèle. Commences-en une nouvelle (en haut à gauche).",
            "Questa conversazione è diventata troppo lunga per il modello. Iniziane una nuova (in alto a sinistra).",
            "Esta conversación se ha hecho demasiado larga para el modelo. Empieza una nueva (arriba a la izquierda).",
            "Esta conversa ficou demasiado longa para o modelo. Começa uma nova (no canto superior esquerdo).",
            "Diese Unterhaltung ist für das Modell zu lang geworden. Beginne eine neue (oben links).",
            "Ez a beszélgetés túl hosszú lett a modellnek. Kezdj újat (bal felül).",
        ],
    ),
    (
        "The server answered with an error.",
        [
            "Le serveur a répondu par une erreur.",
            "Il server ha risposto con un errore.",
            "El servidor respondió con un error.",
            "O servidor respondeu com um erro.",
            "Der Server hat mit einem Fehler geantwortet.",
            "A szerver hibával válaszolt.",
        ],
    ),
    (
        "Step",
        ["Étape", "Passo", "Paso", "Passo", "Schritt", "Lépés"],
    ),
    (
        "Looking at what this computer has…",
        [
            "Analyse de cet ordinateur…",
            "Controllo cosa c'è su questo computer…",
            "Revisando qué tiene este ordenador…",
            "A ver o que este computador tem…",
            "Ich sehe nach, was dieser Computer hat…",
            "Megnézem, mi van ezen a számítógépen…",
        ],
    ),
    (
        "I want to connect to a server that's already running",
        [
            "Je veux me connecter à un serveur déjà en marche",
            "Voglio collegarmi a un server già in esecuzione",
            "Quiero conectarme a un servidor que ya está en marcha",
            "Quero ligar-me a um servidor que já está a funcionar",
            "Ich möchte mich mit einem bereits laufenden Server verbinden",
            "Egy már futó szerverhez szeretnék csatlakozni",
        ],
    ),
    (
        "First, you need Python",
        [
            "D'abord, il te faut Python",
            "Prima serve Python",
            "Primero necesitas Python",
            "Primeiro, precisas de Python",
            "Zuerst benötigst du Python",
            "Először Pythonra van szüksége",
        ],
    ),
    (
        "colibri uses Python 3.10 or newer to set itself up. I couldn't find it on this computer.",
        [
            "colibri utilise Python 3.10 ou plus récent pour s'installer. Je ne l'ai pas trouvé sur cet ordinateur.",
            "colibri usa Python 3.10 o successivo per configurarsi. Non l'ho trovato su questo computer.",
            "colibri usa Python 3.10 o posterior para configurarse. No lo he encontrado en este ordenador.",
            "O colibri usa Python 3.10 ou superior para se configurar. Não o encontrei neste computador.",
            "colibri benötigt Python 3.10 oder neuer, um sich einzurichten. Ich habe es auf diesem Computer nicht gefunden.",
            "A colibri a beállításához Python 3.10-et vagy újabbat használ. Nem találtam meg ezen a számítógépen.",
        ],
    ),
    (
        "1. Download and install Python (free).",
        [
            "1. Télécharge et installe Python (gratuit).",
            "1. Scarica e installa Python (gratuito).",
            "1. Descarga e instala Python (gratis).",
            "1. Transfere e instala o Python (grátis).",
            "1. Lade Python herunter und installiere es (kostenlos).",
            "1. Töltsd le és telepítsd a Pythont (ingyenes).",
        ],
    ),
    (
        "2. On Windows, tick “Add python.exe to PATH” in the installer.",
        [
            "2. Sous Windows, coche « Add python.exe to PATH » dans l'installateur.",
            "2. Su Windows, spunta «Add python.exe to PATH» nel programma di installazione.",
            "2. En Windows, marca «Add python.exe to PATH» en el instalador.",
            "2. No Windows, assinala «Add python.exe to PATH» no instalador.",
            "2. Hake unter Windows im Installer „Add python.exe to PATH“ an.",
            "2. Windowson jelöld be a telepítőben az „Add python.exe to PATH” opciót.",
        ],
    ),
    (
        "3. Come back here and press “Check again”.",
        [
            "3. Reviens ici et appuie sur « Vérifier à nouveau ».",
            "3. Torna qui e premi «Controlla di nuovo».",
            "3. Vuelve aquí y pulsa «Comprobar de nuevo».",
            "3. Volta aqui e carrega em «Verificar de novo».",
            "3. Komm hierher zurück und drücke „Erneut prüfen“.",
            "3. Térj vissza ide, és nyomd meg az „Újra ellenőrzés” gombot.",
        ],
    ),
    (
        "Open the Python page",
        [
            "Ouvrir la page de Python",
            "Apri la pagina di Python",
            "Abrir la página de Python",
            "Abrir a página do Python",
            "Python-Seite öffnen",
            "A Python oldalának megnyitása",
        ],
    ),
    (
        "Check again",
        [
            "Vérifier à nouveau",
            "Controlla di nuovo",
            "Comprobar de nuevo",
            "Verificar de novo",
            "Erneut prüfen",
            "Újra ellenőrzés",
        ],
    ),
    (
        "Python is installed once. You never have to type a command.",
        [
            "Python s'installe une seule fois. Tu n'as jamais à taper de commande.",
            "Python si installa una volta sola. Non devi mai scrivere comandi.",
            "Python se instala una sola vez. Nunca tienes que escribir comandos.",
            "O Python instala-se uma só vez. Nunca precisas de escrever comandos.",
            "Python wird nur einmal installiert. Du musst nie einen Befehl eingeben.",
            "A Pythont csak egyszer kell telepíteni. Soha nem kell parancsot gépelnie.",
        ],
    ),
    (
        "Where is colibri?",
        [
            "Où est colibri ?",
            "Dov'è colibri?",
            "¿Dónde está colibri?",
            "Onde está o colibri?",
            "Wo ist colibri?",
            "Hol van a colibri?",
        ],
    ),
    (
        "colibri is the engine that runs models on your computer. I can download it for you, or you can point me to it.",
        [
            "colibri est le moteur qui fait tourner les modèles sur ton ordinateur. Je peux le télécharger pour toi, ou tu m'indiques où il se trouve.",
            "colibri è il motore che esegue i modelli sul tuo computer. Posso scaricarlo io, oppure puoi indicarmi dove si trova.",
            "colibri es el motor que ejecuta modelos en tu ordenador. Puedo descargarlo por ti, o puedes indicarme dónde se encuentra.",
            "O colibri é o motor que executa modelos no teu computador. Posso transferi-lo por ti, ou podes indicar-me onde se encontra.",
            "colibri ist die Engine, die Modelle auf deinem Computer ausführt. Ich kann sie für dich herunterladen, oder du zeigst mir, wo sie liegt.",
            "A colibri az a motor, amely a modelleket a te számítógépeden futtatja. Letölthetem helyetted, vagy megmutathatod, hol található.",
        ],
    ),
    (
        "The easy way",
        [
            "La voie facile",
            "La via facile",
            "La vía fácil",
            "A via fácil",
            "Der einfache Weg",
            "A könnyű út",
        ],
    ),
    (
        "I download colibri from GitHub into your home folder (~/colibri). It's small.",
        [
            "Je télécharge colibri depuis GitHub dans ton dossier personnel (~/colibri). Il est léger.",
            "Scarico colibri da GitHub nella tua cartella personale (~/colibri). È leggero.",
            "Descargo colibri de GitHub en tu carpeta personal (~/colibri). Ocupa poco espacio.",
            "Transfiro o colibri do GitHub para a tua pasta pessoal (~/colibri). Ocupa pouco espaço.",
            "Ich lade colibri von GitHub in deinen Home-Ordner (~/colibri) herunter. Der Download ist klein.",
            "Letöltöm a colibrit a GitHubról a saját mappádba (~/colibri). Kicsi.",
        ],
    ),
    (
        "Download colibri for me",
        [
            "Télécharger colibri pour moi",
            "Scarica colibri per me",
            "Descargar colibri por mí",
            "Transferir o colibri por mim",
            "colibri für mich herunterladen",
            "Töltsd le nekem a colibrit",
        ],
    ),
    (
        "I can't find the “git” program, so grab the ZIP from your browser, unzip it, then drag the folder into this window.",
        [
            "Je ne trouve pas le programme « git » : récupère le ZIP depuis ton navigateur, décompresse-le, puis glisse le dossier dans cette fenêtre.",
            "Non trovo il programma «git»: scarica lo ZIP dal browser, decomprimilo e trascina la cartella in questa finestra.",
            "No encuentro el programa «git»: descarga el ZIP desde tu navegador, descomprímelo y arrastra la carpeta a esta ventana.",
            "Não encontro o programa «git»: obtém o ZIP no navegador, descompacta-o e arrasta a pasta para esta janela.",
            "Das Programm „git“ wurde nicht gefunden. Lade die ZIP-Datei im Browser herunter, entpacke sie und ziehe den Ordner in dieses Fenster.",
            "A „git” program nem található, ezért töltsd le a ZIP-et a böngészőből, csomagold ki, és húzd a mappát ebbe az ablakba.",
        ],
    ),
    (
        "Open the ZIP download",
        [
            "Ouvrir le téléchargement ZIP",
            "Apri il download ZIP",
            "Abrir la descarga del ZIP",
            "Abrir a transferência do ZIP",
            "ZIP-Download öffnen",
            "A ZIP letöltésének megnyitása",
        ],
    ),
    (
        "I already have it",
        [
            "Je l'ai déjà",
            "Ce l'ho già",
            "Ya lo tengo",
            "Já o tenho",
            "Ich habe es schon",
            "Már megvan",
        ],
    ),
    (
        "Drag the colibri folder into this window, or paste its path.",
        [
            "Glisse le dossier colibri dans cette fenêtre, ou colle son chemin.",
            "Trascina la cartella colibri in questa finestra oppure incolla il suo percorso.",
            "Arrastra la carpeta de colibri a esta ventana o pega su ruta.",
            "Arrasta a pasta do colibri para esta janela ou cola o respetivo caminho.",
            "Ziehe den colibri-Ordner in dieses Fenster oder füge seinen Pfad ein.",
            "Húzd a colibri mappát ebbe az ablakba, vagy illeszd be az elérési útját.",
        ],
    ),
    (
        "Use this folder",
        [
            "Utiliser ce dossier",
            "Usa questa cartella",
            "Usar esta carpeta",
            "Usar esta pasta",
            "Diesen Ordner verwenden",
            "Ennek a mappának a használata",
        ],
    ),
    (
        "Search again automatically",
        [
            "Chercher à nouveau automatiquement",
            "Cerca di nuovo automaticamente",
            "Buscar de nuevo automáticamente",
            "Procurar de novo automaticamente",
            "Automatisch erneut suchen",
            "Automatikus újrakeresés",
        ],
    ),
    (
        "colibri is a separate project (Apache-2.0) by JustVugg. This app never changes its code: it only runs it and talks to it.",
        [
            "colibri est un projet distinct (Apache-2.0) de JustVugg. Cette application ne modifie jamais son code : elle le lance et dialogue avec lui.",
            "colibri è un progetto separato (Apache-2.0) di JustVugg. Questa app non ne modifica mai il codice: lo esegue e ci dialoga.",
            "colibri es un proyecto aparte (Apache-2.0) de JustVugg. Esta aplicación nunca cambia su código: solo lo ejecuta y se comunica con él.",
            "O colibri é um projeto separado (Apache-2.0) de JustVugg. Esta aplicação nunca altera o seu código: apenas o executa e comunica com ele.",
            "colibri ist ein eigenständiges Projekt (Apache-2.0) von JustVugg. Diese App ändert nie dessen Code: Sie führt es nur aus und spricht mit ihm.",
            "A colibri JustVugg különálló projektje (Apache-2.0). Ez az alkalmazás soha nem módosítja a kódját: csak futtatja, és kommunikál vele.",
        ],
    ),
    (
        "Choose a model",
        [
            "Choisir un modèle",
            "Scegli un modello",
            "Elige un modelo",
            "Escolhe um modelo",
            "Modell wählen",
            "Modell kiválasztása",
        ],
    ),
    (
        "A model is the “brain” that answers. I've marked what suits this computer.",
        [
            "Un modèle est le « cerveau » qui répond. J'ai marqué ce qui convient à cet ordinateur.",
            "Un modello è il «cervello» che risponde. Ho segnato quelli adatti a questo computer.",
            "Un modelo es el «cerebro» que responde. He marcado lo que encaja con este ordenador.",
            "Um modelo é o «cérebro» que responde. Marquei o que se adequa a este computador.",
            "Ein Modell ist das „Gehirn“, das antwortet. Ich habe markiert, was zu diesem Computer passt.",
            "A modell az „agy”, amely válaszol. Megjelöltem, mi illik ehhez a számítógéphez.",
        ],
    ),
    (
        "no dedicated graphics card",
        [
            "pas de carte graphique dédiée",
            "nessuna scheda grafica dedicata",
            "sin tarjeta gráfica dedicada",
            "sem placa gráfica dedicada",
            "keine dedizierte Grafikkarte",
            "nincs dedikált videókártya",
        ],
    ),
    (
        "Your computer",
        [
            "Ton ordinateur",
            "Il tuo computer",
            "Tu ordenador",
            "O teu computador",
            "Dein Computer",
            "A te számítógéped",
        ],
    ),
    ("CPU", ["Processeur", "CPU", "CPU", "CPU", "CPU", "CPU"]),
    (
        "free",
        ["libres", "liberi", "libres", "livres", "frei", "szabad"],
    ),
    (
        "Disk",
        ["Disque", "Disco", "Disco", "Disco", "Festplatte", "Lemez"],
    ),
    (
        "Measuring your computer…",
        [
            "Analyse de ton ordinateur…",
            "Analisi del tuo computer in corso…",
            "Analizando tu ordenador…",
            "A analisar o teu computador…",
            "Dein Computer wird analysiert…",
            "A számítógép felmérése…",
        ],
    ),
    (
        "Reading the model list…",
        [
            "Lecture de la liste des modèles…",
            "Lettura dell'elenco dei modelli…",
            "Leyendo la lista de modelos…",
            "A ler a lista de modelos…",
            "Modellliste wird gelesen…",
            "A modelllista beolvasása…",
        ],
    ),
    (
        "I couldn't read the model list.",
        [
            "Je n'ai pas pu lire la liste des modèles.",
            "Non sono riuscito a leggere l'elenco dei modelli.",
            "No pude leer la lista de modelos.",
            "Não consegui ler a lista de modelos.",
            "Ich konnte die Modellliste nicht lesen.",
            "Nem tudtam beolvasni a modelllistát.",
        ],
    ),
    (
        "No model fits right now.",
        [
            "Aucun modèle ne convient pour l'instant.",
            "Al momento nessun modello è adatto.",
            "Ningún modelo encaja ahora mismo.",
            "Nenhum modelo serve neste momento.",
            "Im Moment passt kein Modell.",
            "Jelenleg egyetlen modell sem fér el.",
        ],
    ),
    (
        "Free some disk space or close memory-hungry programs, then measure again. Below you can see why each one doesn't fit.",
        [
            "Libère de l'espace disque ou ferme des programmes gourmands en mémoire, puis mesure à nouveau. Ci-dessous, tu vois pourquoi chacun ne convient pas.",
            "Libera spazio su disco o chiudi i programmi che usano molta memoria, poi misura di nuovo. Qui sotto vedi perché ciascuno non va bene.",
            "Libera espacio en disco o cierra programas que consuman mucha memoria y vuelve a medir. Abajo puedes ver por qué no encaja cada modelo.",
            "Liberta espaço em disco ou fecha programas que consumam muita memória e mede de novo. Abaixo podes ver porque é que cada modelo não serve.",
            "Gib Speicherplatz frei oder schließe speicherintensive Programme und miss dann erneut. Unten siehst du, warum die einzelnen Modelle nicht passen.",
            "Szabadíts fel lemezterületet, vagy zárj be memóriaigényes programokat, majd mérj újra. Lent látható, miért nem fér el az egyes modell.",
        ],
    ),
    (
        "Models that don't fit right now",
        [
            "Modèles qui ne conviennent pas pour l'instant",
            "Modelli non adatti al momento",
            "Modelos que no encajan ahora mismo",
            "Modelos que não servem neste momento",
            "Modelle, die gerade nicht passen",
            "Jelenleg nem elférő modellek",
        ],
    ),
    (
        "Measure again",
        [
            "Mesurer à nouveau",
            "Misura di nuovo",
            "Medir de nuevo",
            "Medir de novo",
            "Erneut messen",
            "Mérés újra",
        ],
    ),
    (
        "Back to the installed model",
        [
            "Retour au modèle installé",
            "Torna al modello installato",
            "Volver al modelo instalado",
            "Voltar ao modelo instalado",
            "Zurück zum installierten Modell",
            "Vissza a telepített modellhez",
        ],
    ),
    (
        "Recommended for you",
        [
            "Recommandé pour toi",
            "Consigliato per te",
            "Recomendado para ti",
            "Recomendado para ti",
            "Für dich empfohlen",
            "Neked ajánlott",
        ],
    ),
    (
        "Download:",
        [
            "Téléchargement :",
            "Download:",
            "Descarga:",
            "Transferência:",
            "Download:",
            "Letöltés:",
        ],
    ),
    (
        "min",
        [
            "minimum",
            "minimo",
            "mínimo",
            "mínimo",
            "mindestens",
            "minimum",
        ],
    ),
    (
        "recommended",
        [
            "recommandé",
            "consigliato",
            "recomendado",
            "recomendado",
            "empfohlen",
            "ajánlott",
        ],
    ),
    (
        "Licence:",
        [
            "Licence :",
            "Licenza:",
            "Licencia:",
            "Licença:",
            "Lizenz:",
            "Licenc:",
        ],
    ),
    (
        "This model makes pictures; this app is for conversation.",
        [
            "Ce modèle crée des images ; cette application sert à converser.",
            "Questo modello crea immagini; questa app serve per conversare.",
            "Este modelo crea imágenes; esta aplicación es para conversar.",
            "Este modelo cria imagens; esta aplicação serve para conversar.",
            "Dieses Modell erzeugt Bilder; diese App ist für Unterhaltungen gedacht.",
            "Ez a modell képeket készít; ez az alkalmazás beszélgetésre való.",
        ],
    ),
    (
        "Choose this model",
        [
            "Choisir ce modèle",
            "Scegli questo modello",
            "Elegir este modelo",
            "Escolher este modelo",
            "Dieses Modell wählen",
            "Ennek a modellnek a kiválasztása",
        ],
    ),
    (
        "Will download",
        [
            "Va télécharger",
            "Scaricherà",
            "Descargará",
            "Vai transferir",
            "Lädt herunter:",
            "Letöltendő:",
        ],
    ),
    ("into", ["dans", "in", "en", "para", "nach", "ide:"]),
    (
        "Not enough free disk space for this model.",
        [
            "Pas assez d'espace disque libre pour ce modèle.",
            "Spazio libero su disco insufficiente per questo modello.",
            "No hay espacio libre en disco suficiente para este modelo.",
            "Não há espaço livre em disco suficiente para este modelo.",
            "Nicht genug freier Speicherplatz für dieses Modell.",
            "Nincs elég szabad lemezterület ehhez a modellhez.",
        ],
    ),
    (
        "You can pause and resume at any time; it keeps going even if you close this window.",
        [
            "Tu peux mettre en pause et reprendre à tout moment ; le téléchargement continue même si tu fermes cette fenêtre.",
            "Puoi mettere in pausa e riprendere in qualsiasi momento; il processo continua anche se chiudi questa finestra.",
            "Puedes pausar y reanudar cuando lo desees; el proceso continúa aunque cierres esta ventana.",
            "Podes pausar e retomar quando quiseres; o processo continua mesmo que fechares esta janela.",
            "Du kannst jederzeit pausieren und fortsetzen; der Vorgang läuft weiter, auch wenn du dieses Fenster schließt.",
            "Bármikor szüneteltetheted és folytathatod; az ablak bezárása után is tovább megy.",
        ],
    ),
    (
        "The model comes from Hugging Face and has its own licence.",
        [
            "Le modèle vient de Hugging Face et a sa propre licence.",
            "Il modello proviene da Hugging Face e ha una sua licenza.",
            "El modelo viene de Hugging Face y tiene su propia licencia.",
            "O modelo vem do Hugging Face e tem a sua própria licença.",
            "Das Modell stammt von Hugging Face und hat eine eigene Lizenz.",
            "A modell a Hugging Face-ről származik, és saját licence van.",
        ],
    ),
    (
        "See the model page",
        [
            "Voir la page du modèle",
            "Vedi la pagina del modello",
            "Ver la página del modelo",
            "Ver a página do modelo",
            "Modellseite ansehen",
            "A modell oldalának megtekintése",
        ],
    ),
    (
        "I've seen the model's licence and agree to it",
        [
            "J'ai lu la licence du modèle et je l'accepte",
            "Ho letto la licenza del modello e l'accetto",
            "He visto la licencia del modelo y la acepto",
            "Vi a licença do modelo e aceito-a",
            "Ich habe die Lizenz des Modells gelesen und stimme zu",
            "Láttam a modell licencét, és elfogadom",
        ],
    ),
    (
        "Download and install",
        [
            "Télécharger et installer",
            "Scarica e installa",
            "Descargar e instalar",
            "Transferir e instalar",
            "Herunterladen und installieren",
            "Letöltés és telepítés",
        ],
    ),
    (
        "Cancel",
        [
            "Annuler",
            "Annulla",
            "Cancelar",
            "Cancelar",
            "Abbrechen",
            "Mégse",
        ],
    ),
    (
        "Runs well",
        [
            "Fonctionne bien",
            "Funziona bene",
            "Funciona bien",
            "Funciona bem",
            "Läuft gut",
            "Jól fut",
        ],
    ),
    (
        "Runs, but tight",
        [
            "Fonctionne, mais juste",
            "Funziona, ma al limite",
            "Funciona, pero justo",
            "Funciona, mas ao limite",
            "Läuft, aber knapp",
            "Fut, de épphogy",
        ],
    ),
    (
        "Not enough RAM",
        [
            "Pas assez de RAM",
            "RAM insufficiente",
            "RAM insuficiente",
            "RAM insuficiente",
            "Nicht genug RAM",
            "Nincs elég RAM",
        ],
    ),
    (
        "Not enough disk space",
        [
            "Pas assez d'espace disque",
            "Spazio su disco insufficiente",
            "Espacio en disco insuficiente",
            "Espaço em disco insuficiente",
            "Nicht genug Speicherplatz",
            "Nincs elég lemezterület",
        ],
    ),
    (
        "Not supported here",
        [
            "Non pris en charge ici",
            "Non supportato qui",
            "No compatible aquí",
            "Não suportado aqui",
            "Hier nicht unterstützt",
            "Itt nem támogatott",
        ],
    ),
    (
        "Reads parts of the model from your SSD: slower, but very capable. A fast SSD helps a lot.",
        [
            "Lit des parties du modèle sur ton SSD : plus lent, mais très capable. Un SSD rapide aide beaucoup.",
            "Legge parti del modello dal tuo SSD: più lento, ma molto capace. Un SSD veloce aiuta in modo significativo.",
            "Lee partes del modelo desde tu SSD: más lento, pero muy capaz. Un SSD rápido ayuda considerablemente.",
            "Lê partes do modelo a partir do teu SSD: mais lento, mas muito capaz. Um SSD rápido ajuda bastante.",
            "Liest Teile des Modells von deiner SSD: langsamer, aber sehr leistungsfähig. Eine schnelle SSD hilft erheblich.",
            "A modell egyes részeit az SSD-ről olvassa: lassabb, de nagyon teljesítőképes. Egy gyors SSD sokat segít.",
        ],
    ),
    (
        "Runs from RAM: faster answers.",
        [
            "Fonctionne depuis la RAM : réponses plus rapides.",
            "Funziona dalla RAM: risposte più rapide.",
            "Funciona desde la RAM: respuestas más rápidas.",
            "Funciona a partir da RAM: respostas mais rápidas.",
            "Läuft aus dem RAM: schnellere Antworten.",
            "A RAM-ból fut: gyorsabb válaszok.",
        ],
    ),
    (
        "General conversation with thinking and tools. A good place to start.",
        [
            "Conversation générale avec réflexion et outils. Un bon point de départ.",
            "Conversazione generale con ragionamento e strumenti. Un buon punto di partenza.",
            "Conversación general con razonamiento y herramientas. Un buen punto de partida.",
            "Conversa geral com raciocínio e ferramentas. Um bom ponto de partida.",
            "Allgemeine Unterhaltung mit Denken und Werkzeugen. Ein guter Einstieg.",
            "Általános beszélgetés gondolkodással és eszközökkel. Jó kiindulópont.",
        ],
    ),
    (
        "Specialised in code and tools, without the “thinking” step. Handles everyday questions too.",
        [
            "Spécialisé dans le code et les outils, sans étape de « réflexion ». Répond aussi aux questions courantes.",
            "Specializzato in codice e strumenti, senza il passaggio di «ragionamento». Risponde anche alle domande di tutti i giorni.",
            "Especializado en código y herramientas, sin el paso de «razonamiento». También resuelve preguntas cotidianas.",
            "Especializado em código e ferramentas, sem o passo de «raciocínio». Também responde às perguntas do dia a dia.",
            "Spezialisiert auf Code und Werkzeuge, ohne den „Denk“-Schritt. Beantwortet auch Alltagsfragen.",
            "Kódra és eszközökre specializálva, „gondolkodási” lépés nélkül. A mindennapi kérdésekre is válaszol.",
        ],
    ),
    (
        "Getting everything ready",
        [
            "Tout se prépare",
            "Preparazione in corso",
            "Preparándolo todo",
            "A preparar tudo",
            "Alles wird vorbereitet",
            "Minden előkészítése",
        ],
    ),
    (
        "Preparing the engine for your computer…",
        [
            "Préparation du moteur pour ton ordinateur…",
            "Preparo il motore per il tuo computer…",
            "Preparando el motor para tu ordenador…",
            "A preparar o motor para o teu computador…",
            "Die Engine wird für deinen Computer vorbereitet…",
            "A motor előkészítése a számítógépedhez…",
        ],
    ),
    (
        "Downloading the model…",
        [
            "Téléchargement du modèle…",
            "Download del modello…",
            "Descargando el modelo…",
            "A transferir o modelo…",
            "Modell wird heruntergeladen…",
            "A modell letöltése…",
        ],
    ),
    (
        "Starting…",
        [
            "Démarrage…",
            "Avvio…",
            "Iniciando…",
            "A iniciar…",
            "Startet…",
            "Indítás…",
        ],
    ),
    (
        "Working…",
        [
            "En cours…",
            "In corso…",
            "Trabajando…",
            "A trabalhar…",
            "Wird bearbeitet…",
            "Dolgozom…",
        ],
    ),
    ("of", ["sur", "di", "de", "de", "von", "/"]),
    (
        "Feel free to do something else. If you close this window, the download keeps going in the background.",
        [
            "Fais autre chose si tu veux. Si tu fermes cette fenêtre, le téléchargement continue en arrière-plan.",
            "Nel frattempo puoi fare altro. Se chiudi questa finestra, il download continua in background.",
            "Haz otra cosa si quieres. Si cierras esta ventana, la descarga sigue en segundo plano.",
            "Fica à vontade para fazer outra coisa. Se fechares esta janela, a transferência continua em segundo plano.",
            "Du kannst in der Zwischenzeit etwas anderes tun. Wenn du dieses Fenster schließt, läuft der Download im Hintergrund weiter.",
            "Közben nyugodtan végezhetsz más munkát. Ha bezárod ezt az ablakot, a letöltés a háttérben folytatódik.",
        ],
    ),
    (
        "Pause",
        ["Pause", "Pausa", "Pausar", "Pausar", "Pause", "Szünet"],
    ),
    (
        "An optional package would make this faster",
        [
            "Un paquet facultatif rendrait tout plus rapide",
            "Un pacchetto facoltativo renderebbe tutto più veloce",
            "Un paquete opcional lo haría más rápido",
            "Um pacote opcional tornaria tudo mais rápido",
            "Ein optionales Paket würde alles schneller machen",
            "Egy opcionális csomag mindent gyorsabbá tenne",
        ],
    ),
    (
        "To use your graphics card, run this command in a terminal (I never install system packages myself), then press “Resume”.",
        [
            "Pour utiliser ta carte graphique, exécute cette commande dans un terminal (je n'installe jamais de paquets système moi-même), puis appuie sur « Reprendre ».",
            "Per usare la scheda grafica, esegui questo comando in un terminale (non installo mai pacchetti di sistema da solo), poi premi «Riprendi».",
            "Para usar tu tarjeta gráfica, ejecuta este comando en un terminal (yo nunca instalo paquetes del sistema) y luego pulsa «Reanudar».",
            "Para usar a placa gráfica, executa este comando num terminal (eu nunca instalo pacotes do sistema), e depois carrega em «Retomar».",
            "Um deine Grafikkarte zu nutzen, führe diesen Befehl in einem Terminal aus (ich installiere nie selbst Systempakete) und klicke dann auf „Fortsetzen“.",
            "A videókártya használatához futtasd ezt a parancsot egy terminálban (rendszercsomagokat soha nem telepítek magam), majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "Added file «{}»",
        [
            "Fichier « {} » ajouté",
            "File «{}» aggiunto",
            "Archivo «{}» añadido",
            "Ficheiro «{}» adicionado",
            "Datei «{}» hinzugefügt",
            "A(z) «{}» fájl hozzáadva",
        ],
    ),
    (
        "«{}» is not a text file or is too large (max 256 KB)",
        [
            "« {} » n'est pas un fichier texte ou est trop volumineux (max 256 Ko)",
            "«{}» non è un file di testo o è troppo grande (max 256 KB)",
            "«{}» no es un archivo de texto o es demasiado grande (máx. 256 KB)",
            "«{}» não é um ficheiro de texto ou é demasiado grande (máx. 256 KB)",
            "«{}» ist keine Textdatei oder zu groß (max. 256 KB)",
            "A(z) «{}» nem szövegfájl, vagy túl nagy (legfeljebb 256 KB)",
        ],
    ),
    (
        "Saved to {}",
        [
            "Enregistré dans {}",
            "Salvato in {}",
            "Guardado en {}",
            "Guardado em {}",
            "Gespeichert unter {}",
            "Mentve ide: {}",
        ],
    ),
    (
        "Could not save the file",
        [
            "Impossible d'enregistrer le fichier",
            "Impossibile salvare il file",
            "No se pudo guardar el archivo",
            "Não foi possível guardar o ficheiro",
            "Die Datei konnte nicht gespeichert werden",
            "A fájl mentése nem sikerült",
        ],
    ),
    (
        "Save as file",
        [
            "Enregistrer",
            "Salva",
            "Guardar",
            "Guardar",
            "Speichern",
            "Mentés",
        ],
    ),
    (
        "Save the conversation as a .md file in Downloads",
        [
            "Enregistrer la conversation en fichier .md dans Téléchargements",
            "Salva la conversazione come file .md in Download",
            "Guardar la conversación como archivo .md en Descargas",
            "Guardar a conversa como ficheiro .md em Transferências",
            "Unterhaltung als .md-Datei im Downloads-Ordner speichern",
            "A beszélgetés mentése .md fájlként a Letöltések mappába",
        ],
    ),
    (
        "Search… (Ctrl+K)",
        [
            "Rechercher… (Ctrl+K)",
            "Cerca… (Ctrl+K)",
            "Buscar… (Ctrl+K)",
            "Pesquisar… (Ctrl+K)",
            "Suchen… (Strg+K)",
            "Keresés… (Ctrl+K)",
        ],
    ),
    (
        "No conversations match.",
        [
            "Aucune conversation ne correspond.",
            "Nessuna conversazione corrisponde.",
            "Ninguna conversación coincide.",
            "Nenhuma conversa corresponde.",
            "Keine Unterhaltung passt.",
            "Nincs egyező beszélgetés.",
        ],
    ),
    (
        "Rename",
        [
            "Renommer",
            "Rinomina",
            "Renombrar",
            "Mudar o nome",
            "Umbenennen",
            "Átnevezés",
        ],
    ),
    (
        "New name",
        [
            "Nouveau nom",
            "Nuovo nome",
            "Nuevo nombre",
            "Novo nome",
            "Neuer Name",
            "Új név",
        ],
    ),
    (
        "Edit",
        [
            "Modifier",
            "Modifica",
            "Editar",
            "Editar",
            "Bearbeiten",
            "Szerkesztés",
        ],
    ),
    (
        "Copy",
        ["Copier", "Copia", "Copiar", "Copiar", "Kopieren", "Másolás"],
    ),
    (
        "Copied",
        [
            "Copié",
            "Copiato",
            "Copiado",
            "Copiado",
            "Kopiert",
            "Kimásolva",
        ],
    ),
    (
        "Technical details",
        [
            "Détails techniques",
            "Dettagli tecnici",
            "Detalles técnicos",
            "Detalhes técnicos",
            "Technische Details",
            "Műszaki részletek",
        ],
    ),
    (
        "The setup is paused",
        [
            "L'installation est en pause",
            "L'installazione è in pausa",
            "La instalación está en pausa",
            "A instalação está em pausa",
            "Die Einrichtung ist pausiert",
            "A telepítés szünetel",
        ],
    ),
    (
        "The setup stopped",
        [
            "L'installation s'est arrêtée",
            "L'installazione si è fermata",
            "La instalación se detuvo",
            "A instalação parou",
            "Die Einrichtung wurde angehalten",
            "A telepítés megállt",
        ],
    ),
    (
        "Nothing is lost: resuming continues where it stopped.",
        [
            "Rien n'est perdu : la reprise continue là où elle s'est arrêtée.",
            "Non si è perso nulla: riprendendo si continua da dove si era fermata.",
            "No se ha perdido nada: al reanudar continúa donde se quedó.",
            "Nada se perdeu: ao retomar, continua de onde parou.",
            "Nichts geht verloren: Beim Fortsetzen geht es dort weiter, wo es aufgehört hat.",
            "Semmi sem veszett el: a folytatás ott megy tovább, ahol abbamaradt.",
        ],
    ),
    (
        "Resume",
        [
            "Reprendre",
            "Riprendi",
            "Reanudar",
            "Retomar",
            "Fortsetzen",
            "Folytatás",
        ],
    ),
    (
        "Choose another model",
        [
            "Choisir un autre modèle",
            "Scegli un altro modello",
            "Elegir otro modelo",
            "Escolher outro modelo",
            "Anderes Modell wählen",
            "Másik modell kiválasztása",
        ],
    ),
    (
        "Debug log",
        [
            "Journal de débogage",
            "Registro di debug",
            "Registro de depuración",
            "Registo de depuração",
            "Debug-Protokoll",
            "Hibakeresési napló",
        ],
    ),
    (
        "Shows what the engine is doing now: loading the model, every question, reading time and speed. It updates by itself; you can copy it and send it.",
        [
            "Montre ce que fait le moteur maintenant : chargement du modèle, chaque question, temps de lecture et vitesse. Il se met à jour tout seul ; vous pouvez le copier et l’envoyer.",
            "Mostra cosa sta facendo il motore ora: caricamento del modello, ogni domanda, tempo di lettura e velocità. Si aggiorna da solo; puoi copiarlo e inviarlo.",
            "Muestra lo que hace el motor ahora: carga del modelo, cada pregunta, tiempo de lectura y velocidad. Se actualiza solo; puedes copiarlo y enviarlo.",
            "Mostra o que o motor está a fazer agora: carregamento do modelo, cada pergunta, tempo de leitura e velocidade. Atualiza-se sozinho; pode copiá-lo e enviá-lo.",
            "Zeigt, was die Engine gerade tut: Laden des Modells, jede Frage, Lesezeit und Geschwindigkeit. Es aktualisiert sich selbst; du kannst es kopieren und senden.",
            "Megmutatja, mit csinál most a motor: a modell betöltését, minden kérdést, az olvasási időt és a sebességet. Magától frissül; kimásolhatod és elküldheted.",
        ],
    ),
    (
        "Show the log",
        [
            "Afficher le journal",
            "Mostra il registro",
            "Mostrar el registro",
            "Mostrar o registo",
            "Protokoll anzeigen",
            "Napló megjelenítése",
        ],
    ),
    (
        "Everything is installed",
        [
            "Tout est installé",
            "Tutto è installato",
            "Todo está instalado",
            "Está tudo instalado",
            "Alles ist installiert",
            "Minden telepítve van",
        ],
    ),
    (
        "The model has to be loaded into memory before your first chat. Big models can take a few minutes.",
        [
            "Le modèle doit être chargé en mémoire avant ta première conversation. Les gros modèles peuvent prendre quelques minutes.",
            "Il modello va caricato in memoria prima della prima chat. I modelli grandi possono richiedere qualche minuto.",
            "El modelo debe cargarse en memoria antes de tu primera conversación. Los modelos grandes pueden tardar unos minutos.",
            "O modelo tem de ser carregado em memória antes da tua primeira conversa. Os modelos grandes podem demorar alguns minutos.",
            "Das Modell muss vor deinem ersten Chat in den Speicher geladen werden. Große Modelle können einige Minuten benötigen.",
            "A modellt be kell tölteni a memóriába az első csevegés előtt. A nagy modellek néhány percig is eltarthatnak.",
        ],
    ),
    (
        "Start by itself next time",
        [
            "Démarrer tout seul la prochaine fois",
            "Avvia da solo la prossima volta",
            "Iniciar solo la próxima vez",
            "Iniciar sozinho da próxima vez",
            "Nächstes Mal selbst starten",
            "Legközelebb induljon el magától",
        ],
    ),
    (
        "See saved conversations",
        [
            "Voir les conversations enregistrées",
            "Vedi le conversazioni salvate",
            "Ver conversaciones guardadas",
            "Ver conversas guardadas",
            "Gespeicherte Unterhaltungen ansehen",
            "Mentett beszélgetések megtekintése",
        ],
    ),
    (
        "Loading the model",
        [
            "Chargement du modèle",
            "Caricamento del modello",
            "Cargando el modelo",
            "A carregar o modelo",
            "Modell wird geladen",
            "A modell betöltése",
        ],
    ),
    (
        "Loading… for",
        [
            "Chargement depuis",
            "Caricamento da",
            "Cargando desde hace",
            "A carregar há",
            "Lädt seit",
            "Betöltés…",
        ],
    ),
    (
        "The model is being read from disk into memory. The first start can take longer. The chat opens by itself as soon as it's ready.",
        [
            "Le modèle est lu depuis le disque vers la mémoire. Le premier démarrage peut être plus long. La conversation s'ouvre toute seule dès que c'est prêt.",
            "Il modello viene letto dal disco in memoria. Il primo avvio può richiedere più tempo. La chat si apre da sola appena è pronto.",
            "El modelo se está leyendo del disco a la memoria. El primer inicio puede tardar más. El chat se abre solo en cuanto esté listo.",
            "O modelo está a ser lido do disco para a memória. O primeiro arranque pode demorar mais. A conversa abre sozinha assim que estiver pronto.",
            "Das Modell wird von der Festplatte in den Speicher gelesen. Der erste Start kann länger dauern. Der Chat öffnet sich von selbst, sobald es fertig ist.",
            "A modellt a lemezről olvassa be a memóriába. Az első indítás tovább tarthat. A csevegés magától megnyílik, amint kész.",
        ],
    ),
    (
        "Meanwhile, see saved conversations",
        [
            "En attendant, voir les conversations enregistrées",
            "Intanto, vedi le conversazioni salvate",
            "Mientras tanto, ver conversaciones guardadas",
            "Entretanto, ver conversas guardadas",
            "Sieh dir in der Zwischenzeit gespeicherte Unterhaltungen an",
            "Addig tekintsd meg a mentett beszélgetéseket",
        ],
    ),
    (
        "About",
        [
            "À propos",
            "Informazioni",
            "Acerca de",
            "Acerca de",
            "Über",
            "Névjegy",
        ],
    ),
    (
        "Settings",
        [
            "Réglages",
            "Impostazioni",
            "Ajustes",
            "Definições",
            "Einstellungen",
            "Beállítások",
        ],
    ),
    (
        "Stop the model",
        [
            "Arrêter le modèle",
            "Ferma il modello",
            "Detener el modelo",
            "Parar o modelo",
            "Modell beenden",
            "Modell leállítása",
        ],
    ),
    (
        "Another model",
        [
            "Autre modèle",
            "Altro modello",
            "Otro modelo",
            "Outro modelo",
            "Anderes Modell",
            "Másik modell",
        ],
    ),
    (
        "Demo (no real model)",
        [
            "Démo (sans vrai modèle)",
            "Demo (senza modello reale)",
            "Demo (sin modelo real)",
            "Demonstração (sem modelo real)",
            "Demo (kein echtes Modell)",
            "Demó (valódi modell nélkül)",
        ],
    ),
    (
        "Ready",
        ["Prêt", "Pronto", "Listo", "Pronto", "Bereit", "Kész"],
    ),
    (
        "Loading the model…",
        [
            "Chargement du modèle…",
            "Caricamento del modello…",
            "Cargando el modelo…",
            "A carregar o modelo…",
            "Modell wird geladen…",
            "A modell betöltése…",
        ],
    ),
    (
        "Installing…",
        [
            "Installation…",
            "Installazione…",
            "Instalando…",
            "A instalar…",
            "Wird installiert…",
            "Telepítés…",
        ],
    ),
    (
        "Model not running",
        [
            "Modèle arrêté",
            "Modello non in esecuzione",
            "Modelo detenido",
            "Modelo parado",
            "Modell läuft nicht",
            "A modell nem fut",
        ],
    ),
    (
        "Everything stays on this computer",
        [
            "Tout reste sur cet ordinateur",
            "Tutto resta su questo computer",
            "Todo se queda en este ordenador",
            "Tudo fica neste computador",
            "Alles bleibt auf diesem Computer",
            "Minden ezen a számítógépen marad",
        ],
    ),
    (
        "Remote server",
        [
            "Serveur distant",
            "Server remoto",
            "Servidor remoto",
            "Servidor remoto",
            "Entfernter Server",
            "Távoli szerver",
        ],
    ),
    (
        "context",
        [
            "contexte",
            "contesto",
            "contexto",
            "contexto",
            "Kontext",
            "kontextus",
        ],
    ),
    (
        "tokens",
        ["jetons", "token", "tokens", "tokens", "Tokens", "token"],
    ),
    (
        "Language",
        ["Langue", "Lingua", "Idioma", "Idioma", "Sprache", "Nyelv"],
    ),
    (
        "Appearance",
        [
            "Apparence",
            "Aspetto",
            "Apariencia",
            "Aspeto",
            "Darstellung",
            "Megjelenés",
        ],
    ),
    (
        "Light",
        ["Clair", "Chiaro", "Claro", "Claro", "Hell", "Világos"],
    ),
    (
        "Dark",
        ["Sombre", "Scuro", "Oscuro", "Escuro", "Dunkel", "Sötét"],
    ),
    (
        "High contrast",
        [
            "Contraste élevé",
            "Alto contrasto",
            "Alto contraste",
            "Contraste elevado",
            "Hoher Kontrast",
            "Nagy kontraszt",
        ],
    ),
    (
        "Text size",
        [
            "Taille du texte",
            "Dimensione del testo",
            "Tamaño del texto",
            "Tamanho do texto",
            "Textgröße",
            "Szövegméret",
        ],
    ),
    (
        "Reset",
        [
            "Réinitialiser",
            "Ripristina",
            "Restablecer",
            "Repor",
            "Zurücksetzen",
            "Visszaállítás",
        ],
    ),
    (
        "How the model answers",
        [
            "Comment le modèle répond",
            "Come risponde il modello",
            "Cómo responde el modelo",
            "Como o modelo responde",
            "Wie das Modell antwortet",
            "Hogyan válaszol a modell",
        ],
    ),
    (
        "Show the model's “thinking”, when there is any",
        [
            "Afficher la « réflexion » du modèle, quand il y en a",
            "Mostra il «ragionamento» del modello, quando c'è",
            "Mostrar el «razonamiento» del modelo, cuando lo haya",
            "Mostrar o «raciocínio» do modelo, quando existir",
            "„Denkprozess“ des Modells anzeigen, falls vorhanden",
            "A modell „gondolkodásának” megjelenítése, ha van",
        ],
    ),
    (
        "Standing instructions (optional), e.g. “Answer briefly”:",
        [
            "Instructions permanentes (facultatif), p. ex. « Réponds brièvement » :",
            "Istruzioni permanenti (facoltative), ad es. «Rispondi in modo breve»:",
            "Instrucciones permanentes (opcional), p. ej. «Responde brevemente»:",
            "Instruções permanentes (opcional), p. ex. «Responde de forma breve»:",
            "Dauerhafte Anweisungen (optional), z. B. „Antworte kurz“:",
            "Állandó utasítások (nem kötelező), pl. „Válaszolj röviden”:",
        ],
    ),
    (
        "Limit the length of an answer",
        [
            "Limiter la longueur d'une réponse",
            "Limita la lunghezza di una risposta",
            "Limitar la longitud de una respuesta",
            "Limitar o tamanho de uma resposta",
            "Länge einer Antwort begrenzen",
            "A válasz hosszának korlátozása",
        ],
    ),
    (
        "Server",
        [
            "Serveur", "Server", "Servidor", "Servidor", "Server", "Szerver",
        ],
    ),
    (
        "Leave the default to use the colibri installed from here. Change it for any OpenAI-compatible server (http:// only).",
        [
            "Laisse la valeur par défaut pour utiliser le colibri installé ici. Modifie-la pour tout serveur compatible OpenAI (http:// uniquement).",
            "Lascia il valore predefinito per usare il colibri installato da qui. Cambialo per qualsiasi server compatibile con OpenAI (solo http://).",
            "Deja el valor por defecto para usar el colibri instalado desde aquí. Cámbialo para cualquier servidor compatible con OpenAI (solo http://).",
            "Mantém o valor predefinido para usar o colibri instalado a partir daqui. Altera-o para qualquer servidor compatível com OpenAI (apenas http://).",
            "Lass den Standardwert, um das von hier installierte colibri zu nutzen. Ändere ihn für jeden OpenAI-kompatiblen Server (nur http://).",
            "Hagyd az alapértéket az innen telepített colibri használatához. Módosítsd bármely OpenAI-kompatibilis szerverhez (csak http://).",
        ],
    ),
    (
        "Address",
        [
            "Adresse",
            "Indirizzo",
            "Dirección",
            "Endereço",
            "Adresse",
            "Cím",
        ],
    ),
    (
        "API key",
        [
            "Clé API",
            "Chiave API",
            "Clave de API",
            "Chave de API",
            "API-Schlüssel",
            "API-kulcs",
        ],
    ),
    (
        "(optional)",
        [
            "(facultatif)",
            "(facoltativa)",
            "(opcional)",
            "(opcional)",
            "(optional)",
            "(nem kötelező)",
        ],
    ),
    (
        "✔ Connected",
        [
            "✔ Connecté",
            "✔ Connesso",
            "✔ Conectado",
            "✔ Ligado",
            "✔ Verbunden",
            "✔ Csatlakoztatva",
        ],
    ),
    (
        "The server answers but is still loading",
        [
            "Le serveur répond mais se charge encore",
            "Il server risponde ma si sta ancora caricando",
            "El servidor responde pero aún se está cargando",
            "O servidor responde, mas ainda está a carregar",
            "Der Server antwortet, lädt aber noch",
            "A szerver válaszol, de még töltődik",
        ],
    ),
    (
        "Nothing answers at this address",
        [
            "Rien ne répond à cette adresse",
            "Nessuna risposta a questo indirizzo",
            "Nada responde en esta dirección",
            "Nada responde neste endereço",
            "Unter dieser Adresse antwortet nichts",
            "Ezen a címen semmi nem válaszol",
        ],
    ),
    (
        "Start the model automatically when the app opens",
        [
            "Démarrer le modèle automatiquement à l'ouverture de l'application",
            "Avvia il modello automaticamente all'apertura dell'app",
            "Iniciar el modelo automáticamente al abrir la aplicación",
            "Iniciar o modelo automaticamente ao abrir a aplicação",
            "Modell beim Öffnen der App automatisch starten",
            "A modell automatikus indítása az alkalmazás megnyitásakor",
        ],
    ),
    (
        "Folders",
        [
            "Dossiers", "Cartelle", "Carpetas", "Pastas", "Ordner", "Mappák",
        ],
    ),
    (
        "(found automatically)",
        [
            "(trouvé automatiquement)",
            "(trovata automaticamente)",
            "(encontrada automáticamente)",
            "(encontrada automaticamente)",
            "(automatisch gefunden)",
            "(automatikusan megtalálva)",
        ],
    ),
    (
        "Search again",
        [
            "Chercher à nouveau",
            "Cerca di nuovo",
            "Buscar de nuevo",
            "Procurar de novo",
            "Erneut suchen",
            "Keresés újra",
        ],
    ),
    (
        "Models",
        [
            "Modèles", "Modelli", "Modelos", "Modelos", "Modelle", "Modellek",
        ],
    ),
    (
        "Open the conversations folder",
        [
            "Ouvrir le dossier des conversations",
            "Apri la cartella delle conversazioni",
            "Abrir la carpeta de conversaciones",
            "Abrir a pasta das conversas",
            "Ordner der Unterhaltungen öffnen",
            "A beszélgetések mappájának megnyitása",
        ],
    ),
    (
        "About Colibri Companion",
        [
            "À propos de Colibri Companion",
            "Informazioni su Colibri Companion",
            "Acerca de Colibri Companion",
            "Acerca do Colibri Companion",
            "Über Colibri Companion",
            "A Colibri Companionról",
        ],
    ),
    (
        "A friendly, unofficial interface for the colibri engine. It is not made, supported or endorsed by colibri's authors.",
        [
            "Une interface conviviale et non officielle pour le moteur colibri. Elle n'est ni conçue, ni soutenue, ni approuvée par les auteurs de colibri.",
            "Un'interfaccia amichevole e non ufficiale per il motore colibri. Non è creata, supportata né approvata dagli autori di colibri.",
            "Una interfaz amigable y no oficial para el motor colibri. No está creada, respaldada ni aprobada por los autores de colibri.",
            "Uma interface amigável e não oficial para o motor colibri. Não é criada, apoiada nem aprovada pelos autores do colibri.",
            "Eine freundliche, inoffizielle Oberfläche für die colibri-Engine. Sie wird von den colibri-Autoren weder entwickelt noch unterstützt oder empfohlen.",
            "Barátságos, nem hivatalos felület a colibri motorhoz. A colibri szerzői nem készítették, nem támogatják és nem hagyták jóvá.",
        ],
    ),
    (
        "Licences",
        [
            "Licences",
            "Licenze",
            "Licencias",
            "Licenças",
            "Lizenzen",
            "Licencek",
        ],
    ),
    (
        "• This app: Apache License 2.0 (see LICENSE and NOTICE).\n• colibri (a separate project): Apache License 2.0. This app contains and modifies none of its code; it runs it and talks to its public API.\n• Models carry their own licences, shown before download.\n• The libraries used are listed below.",
        [
            "• Cette application : licence Apache 2.0 (voir LICENSE et NOTICE).\n• colibri (projet distinct) : licence Apache 2.0. Cette application n'en contient ni n'en modifie aucun code ; elle le lance et dialogue avec son API publique.\n• Les modèles ont leurs propres licences, affichées avant le téléchargement.\n• Les bibliothèques utilisées sont listées ci-dessous.",
            "• Questa app: Apache License 2.0 (vedi LICENSE e NOTICE).\n• colibri (progetto separato): Apache License 2.0. Questa app non contiene né modifica alcun suo codice: lo esegue e dialoga con la sua API pubblica.\n• I modelli hanno licenze proprie, mostrate prima del download.\n• Le librerie usate sono elencate qui sotto.",
            "• Esta aplicación: Apache License 2.0 (ver LICENSE y NOTICE).\n• colibri (proyecto aparte): Apache License 2.0. Esta aplicación no contiene ni modifica nada de su código: lo ejecuta y se comunica con su API pública.\n• Los modelos tienen sus propias licencias, que se muestran antes de descargar.\n• Las bibliotecas usadas se enumeran abajo.",
            "• Esta aplicação: Apache License 2.0 (ver LICENSE e NOTICE).\n• colibri (projeto separado): Apache License 2.0. Esta aplicação não contém nem altera nenhum código seu: executa-o e comunica com a sua API pública.\n• Os modelos têm licenças próprias, mostradas antes da transferência.\n• As bibliotecas utilizadas estão listadas abaixo.",
            "• Diese App: Apache License 2.0 (siehe LICENSE und NOTICE).\n• colibri (eigenständiges Projekt): Apache License 2.0. Diese App enthält und verändert keinen seiner Codes: Sie führt es aus und spricht mit seiner öffentlichen API.\n• Modelle haben eigene Lizenzen, die vor dem Download angezeigt werden.\n• Die verwendeten Bibliotheken sind unten aufgelistet.",
            "• Ez az alkalmazás: Apache License 2.0 (lásd: LICENSE és NOTICE).\n• colibri (különálló projekt): Apache License 2.0. Ez az alkalmazás semmit nem tartalmaz és nem módosít a kódjából: futtatja, és a nyilvános API-jával kommunikál.\n• A modelleknek saját licencük van, amelyet letöltés előtt megjelenítünk.\n• A felhasznált könyvtárak lent vannak felsorolva.",
        ],
    ),
    (
        "Third-party libraries",
        [
            "Bibliothèques tierces",
            "Librerie di terze parti",
            "Bibliotecas de terceros",
            "Bibliotecas de terceiros",
            "Bibliotheken von Drittanbietern",
            "Harmadik féltől származó könyvtárak",
        ],
    ),
    (
        "Log",
        [
            "Journal",
            "Registro",
            "Registro",
            "Registo",
            "Protokoll",
            "Napló",
        ],
    ),
    (
        "Precise",
        [
            "Précis", "Preciso", "Preciso", "Preciso", "Präzise", "Pontos",
        ],
    ),
    (
        "Balanced",
        [
            "Équilibré",
            "Equilibrato",
            "Equilibrado",
            "Equilibrado",
            "Ausgewogen",
            "Kiegyensúlyozott",
        ],
    ),
    (
        "Creative",
        [
            "Créatif", "Creativo", "Creativo", "Criativo", "Kreativ", "Kreatív",
        ],
    ),
    (
        "Auto",
        [
            "Auto",
            "Automatico",
            "Automático",
            "Automático",
            "Auto",
            "Automatikus",
        ],
    ),
    (
        "On",
        ["Activée", "Attivo", "Activado", "Ativado", "An", "Be"],
    ),
    (
        "Off",
        [
            "Désactivée",
            "Disattivato",
            "Desactivado",
            "Desativado",
            "Aus",
            "Ki",
        ],
    ),
    (
        "~{} left",
        [
            "encore ~{}",
            "ancora ~{}",
            "faltan ~{}",
            "faltam ~{}",
            "noch ~{}",
            "még ~{}",
        ],
    ),
    (
        "Thinking…",
        [
            "Réflexion…",
            "Sta ragionando…",
            "Pensando…",
            "A pensar…",
            "Denkt nach…",
            "Gondolkodik…",
        ],
    ),
    (
        "How it thought",
        [
            "Comment il a réfléchi",
            "Come ha ragionato",
            "Cómo razonó",
            "Como pensou",
            "Wie es gedacht hat",
            "Hogyan gondolkodott",
        ],
    ),
    (
        "Reading your message… {} s",
        [
            "Lecture de ton message… {} s",
            "Sto leggendo il messaggio… {} s",
            "Leyendo tu mensaje… {} s",
            "A ler a tua mensagem… {} s",
            "Deine Nachricht wird gelesen… {} s",
            "Az üzenet olvasása… {} s",
        ],
    ),
    (
        "(stopped before the end)",
        [
            "(arrêté avant la fin)",
            "(fermato prima della fine)",
            "(detenido antes del final)",
            "(parado antes do fim)",
            "(vor dem Ende gestoppt)",
            "(a vége előtt leállítva)",
        ],
    ),
    (
        "Regenerate",
        [
            "Régénérer",
            "Rigenera",
            "Regenerar",
            "Regenerar",
            "Neu generieren",
            "Újragenerálás",
        ],
    ),
    (
        "colibri on GitHub",
        [
            "colibri sur GitHub",
            "colibri su GitHub",
            "colibri en GitHub",
            "colibri no GitHub",
            "colibri auf GitHub",
            "colibri a GitHubon",
        ],
    ),
    (
        "Bundled fonts: Inter and JetBrains Mono, under the SIL Open Font License 1.1.",
        [
            "Polices incluses : Inter et JetBrains Mono, sous licence SIL Open Font License 1.1.",
            "Caratteri inclusi: Inter e JetBrains Mono, con licenza SIL Open Font License 1.1.",
            "Fuentes incluidas: Inter y JetBrains Mono, con licencia SIL Open Font License 1.1.",
            "Tipos de letra incluídos: Inter e JetBrains Mono, sob a licença SIL Open Font License 1.1.",
            "Enthaltene Schriften: Inter und JetBrains Mono, unter der SIL Open Font License 1.1.",
            "Beépített betűtípusok: Inter és JetBrains Mono, SIL Open Font License 1.1 alatt.",
        ],
    ),
    (
        "(empty)",
        [
            "(vide)", "(vuoto)", "(vacío)", "(vazio)", "(leer)", "(üres)",
        ],
    ),
    (
        "colibri engine",
        [
            "moteur colibri",
            "motore colibri",
            "motor colibri",
            "motor colibri",
            "colibri-Engine",
            "colibri motor",
        ],
    ),
    (
        "colibri setup",
        [
            "installation colibri",
            "installazione colibri",
            "instalación de colibri",
            "instalação do colibri",
            "colibri-Einrichtung",
            "colibri telepítés",
        ],
    ),
    (
        "colibri is up to date. Check the model list: there may be new models.",
        [
            "colibri est à jour. Regarde la liste des modèles : il peut y en avoir de nouveaux.",
            "colibri è aggiornato. Controlla l'elenco dei modelli: potrebbero essercene di nuovi.",
            "colibri está al día. Revisa la lista de modelos: puede haber modelos nuevos.",
            "O colibri está atualizado. Vê a lista de modelos: pode haver modelos novos.",
            "colibri ist auf dem neuesten Stand. Prüfe die Modellliste: Möglicherweise gibt es neue Modelle.",
            "A colibri naprakész. Tekintsd meg a modellek listáját: lehetnek új modellek.",
        ],
    ),
    (
        "The update failed",
        [
            "La mise à jour a échoué",
            "L'aggiornamento non è riuscito",
            "La actualización falló",
            "A atualização falhou",
            "Das Update ist fehlgeschlagen",
            "A frissítés nem sikerült",
        ],
    ),
    (
        "Deleted “{}”",
        [
            "« {} » supprimé",
            "«{}» eliminato",
            "«{}» eliminado",
            "«{}» eliminado",
            "„{}“ gelöscht",
            "„{}” törölve",
        ],
    ),
    (
        "Could not delete the model",
        [
            "Impossible de supprimer le modèle",
            "Impossibile eliminare il modello",
            "No se pudo eliminar el modelo",
            "Não foi possível eliminar o modelo",
            "Das Modell konnte nicht gelöscht werden",
            "A modellt nem sikerült törölni",
        ],
    ),
    (
        "I download colibri from GitHub into your home folder (~/colibri), no git needed. It's small.",
        [
            "Je télécharge colibri depuis GitHub dans ton dossier personnel (~/colibri), sans avoir besoin de git. C'est léger.",
            "Scarico colibri da GitHub nella tua cartella personale (~/colibri), senza bisogno di git. Occupa poco spazio.",
            "Descargo colibri de GitHub en tu carpeta personal (~/colibri), sin necesidad de git. Ocupa poco espacio.",
            "Transfiro o colibri do GitHub para a tua pasta pessoal (~/colibri), sem necessidade de git. Ocupa pouco espaço.",
            "Ich lade colibri von GitHub in deinen Home-Ordner (~/colibri) herunter, ganz ohne git. Der Download ist klein.",
            "Letöltöm a colibrit a GitHubról a saját mappádba (~/colibri), git nélkül. Kicsi.",
        ],
    ),
    (
        "Unpacking…",
        [
            "Décompression…",
            "Decompressione…",
            "Descomprimiendo…",
            "A descompactar…",
            "Entpacken…",
            "Kicsomagolás…",
        ],
    ),
    (
        "Not working?",
        [
            "Ça ne marche pas ?",
            "Non funziona?",
            "¿No funciona?",
            "Não funciona?",
            "Klappt es nicht?",
            "Nem működik?",
        ],
    ),
    (
        "Open the ZIP download in your browser",
        [
            "Ouvrir le téléchargement ZIP dans le navigateur",
            "Apri il download ZIP nel browser",
            "Abrir la descarga ZIP en el navegador",
            "Abrir a transferência ZIP no navegador",
            "ZIP-Download im Browser öffnen",
            "A ZIP letöltés megnyitása a böngészőben",
        ],
    ),
    (
        "Resources",
        [
            "Ressources",
            "Risorse",
            "Recursos",
            "Recursos",
            "Ressourcen",
            "Erőforrások",
        ],
    ),
    (
        "See the resources in use and the proof that nothing leaves your computer",
        [
            "Voir les ressources utilisées et la preuve que rien ne quitte ton ordinateur",
            "Vedi le risorse in uso e la prova che nulla esce dal tuo computer",
            "Ver los recursos en uso y la prueba de que nada sale de tu ordenador",
            "Ver os recursos em uso e a prova de que nada sai do teu computador",
            "Genutzte Ressourcen und den Nachweis ansehen, dass nichts deinen Computer verlässt",
            "A használt erőforrások és a bizonyíték, hogy semmi sem hagyja el a számítógépedet",
        ],
    ),
    (
        "Also check automatically, once a day (off by default)",
        [
            "Vérifier aussi automatiquement, une fois par jour (désactivé par défaut)",
            "Controlla anche automaticamente, una volta al giorno (disattivato per impostazione predefinita)",
            "Comprobar también automáticamente, una vez al día (desactivado por defecto)",
            "Verificar também automaticamente, uma vez por dia (desativado por omissão)",
            "Auch automatisch einmal täglich prüfen (standardmäßig aus)",
            "Naponta egyszer automatikusan is ellenőrizzen (alapból kikapcsolva)",
        ],
    ),
    (
        "Check for a new version",
        [
            "Chercher une nouvelle version",
            "Cerca una nuova versione",
            "Buscar versión nueva",
            "Procurar nova versão",
            "Nach neuer Version suchen",
            "Új verzió keresése",
        ],
    ),
    (
        "This contacts api.github.com, which sees your IP address. Nothing is downloaded or installed.",
        [
            "Ceci contacte api.github.com, qui voit ton adresse IP. Rien n'est téléchargé ni installé.",
            "Contatta api.github.com, che vede il tuo indirizzo IP. Non viene scaricato né installato nulla.",
            "Contacta con api.github.com, que ve tu dirección IP. No se descarga ni se instala nada.",
            "Isto contacta api.github.com, que vê o teu endereço IP. Nada é descarregado nem instalado.",
            "Dabei wird api.github.com kontaktiert, das deine IP-Adresse sieht. Nichts wird heruntergeladen oder installiert.",
            "Ez az api.github.com címmel veszi fel a kapcsolatot, amely látja az IP-címedet. Semmit nem tölt le és nem telepít.",
        ],
    ),
    (
        "Python was not found, and the check needs it.",
        [
            "Python est introuvable, et la vérification en a besoin.",
            "Python non è stato trovato e il controllo ne ha bisogno.",
            "No se encontró Python y la comprobación lo necesita.",
            "O Python não foi encontrado e a verificação precisa dele.",
            "Python wurde nicht gefunden, und die Prüfung braucht es.",
            "A Python nem található, pedig az ellenőrzéshez szükség van rá.",
        ],
    ),
    (
        "Could not check (no internet, or GitHub did not answer): {}",
        [
            "Impossible de vérifier (pas d'internet, ou GitHub n'a pas répondu) : {}",
            "Impossibile controllare (niente internet o GitHub non ha risposto): {}",
            "No se pudo comprobar (sin internet o GitHub no respondió): {}",
            "Não foi possível verificar (sem internet ou o GitHub não respondeu): {}",
            "Prüfung nicht möglich (kein Internet oder GitHub hat nicht geantwortet): {}",
            "Nem sikerült ellenőrizni (nincs internet, vagy a GitHub nem válaszolt): {}",
        ],
    ),
    (
        "Version {} is available:",
        [
            "La version {} est disponible :",
            "È disponibile la versione {}:",
            "La versión {} está disponible:",
            "A versão {} está disponível:",
            "Version {} ist verfügbar:",
            "Elérhető a(z) {} verzió:",
        ],
    ),
    (
        "You have the newest version ({}).",
        [
            "Tu as la version la plus récente ({}).",
            "Hai la versione più recente ({}).",
            "Tienes la versión más reciente ({}).",
            "Tens a versão mais recente ({}).",
            "Du hast die neueste Version ({}).",
            "A legújabb verziót használod ({}).",
        ],
    ),
    (
        "colibri has a new version: start the update from the bar at the top.",
        [
            "colibri a une nouvelle version : lance la mise à jour depuis la barre en haut.",
            "colibri ha una nuova versione: avvia l'aggiornamento dalla barra in alto.",
            "colibri tiene una versión nueva: inicia la actualización desde la barra superior.",
            "O colibri tem uma versão nova: inicia a atualização na barra no topo.",
            "colibri hat eine neue Version: Starte das Update über die Leiste oben.",
            "A colibrinek új verziója van: a frissítést a felső sávból indíthatod.",
        ],
    ),
    (
        "Could not check colibri: {}",
        [
            "Impossible de vérifier colibri : {}",
            "Impossibile controllare colibri: {}",
            "No se pudo comprobar colibri: {}",
            "Não foi possível verificar o colibri: {}",
            "colibri konnte nicht geprüft werden: {}",
            "A colibri ellenőrzése nem sikerült: {}",
        ],
    ),
    (
        "My models",
        [
            "Mes modèles",
            "I miei modelli",
            "Mis modelos",
            "Os meus modelos",
            "Meine Modelle",
            "Saját modellek",
        ],
    ),
    (
        "You can keep several models on this computer and switch between them any time. Only one runs at a time, so memory isn't overloaded.",
        [
            "Tu peux garder plusieurs modèles sur cet ordinateur et passer de l'un à l'autre à tout moment. Un seul fonctionne à la fois, pour ne pas saturer la mémoire.",
            "Puoi tenere più modelli su questo computer e passare dall'uno all'altro in qualsiasi momento. Ne funziona uno solo alla volta, così la memoria non si sovraccarica.",
            "Puedes tener varios modelos en este ordenador y cambiar entre ellos cuando lo desee. Solo uno funciona a la vez, para no sobrecargar la memoria.",
            "Podes ter vários modelos neste computador e alternar entre eles quando quiseres. Só um funciona de cada vez, para não sobrecarregar a memória.",
            "Du kannst mehrere Modelle auf diesem Computer behalten und jederzeit zwischen ihnen wechseln. Es läuft immer nur eines, damit der Speicher nicht überlastet wird.",
            "Több modellt is tarthatsz ezen a számítógépen, és bármikor válthatsz közöttük. Egyszerre csak egy fut, hogy a memória ne terhelődjön túl.",
        ],
    ),
    (
        "A model is installing right now. Follow its progress in the main window.",
        [
            "Un modèle est en cours d'installation. Suis sa progression dans la fenêtre principale.",
            "Un modello si sta installando ora. Segui l'avanzamento nella finestra principale.",
            "Se está instalando un modelo ahora mismo. Sigue su progreso en la ventana principal.",
            "Está a ser instalado um modelo neste momento. Acompanha o progresso na janela principal.",
            "Gerade wird ein Modell installiert. Den Fortschritt siehst du im Hauptfenster.",
            "Éppen telepítés zajlik. A folyamatot a főablakban követheted.",
        ],
    ),
    (
        "Installed on this computer",
        [
            "Installés sur cet ordinateur",
            "Installati su questo computer",
            "Instalados en este ordenador",
            "Instalados neste computador",
            "Auf diesem Computer installiert",
            "Telepítve ezen a számítógépen",
        ],
    ),
    (
        "I haven't found any downloaded model yet.",
        [
            "Je n'ai encore trouvé aucun modèle téléchargé.",
            "Non ho ancora trovato nessun modello scaricato.",
            "Todavía no he encontrado ningún modelo descargado.",
            "Ainda não encontrei nenhum modelo transferido.",
            "Ich habe noch kein heruntergeladenes Modell gefunden.",
            "Még nem találtam letöltött modellt.",
        ],
    ),
    (
        "Add another model",
        [
            "Ajouter un autre modèle",
            "Aggiungi un altro modello",
            "Añadir otro modelo",
            "Adicionar outro modelo",
            "Weiteres Modell hinzufügen",
            "Újabb modell hozzáadása",
        ],
    ),
    (
        "You already have every chat model on the list.",
        [
            "Tu as déjà tous les modèles de conversation de la liste.",
            "Hai già tutti i modelli di conversazione dell'elenco.",
            "Ya tienes todos los modelos de conversación de la lista.",
            "Já tens todos os modelos de conversa da lista.",
            "Du hast bereits alle Chat-Modelle der Liste.",
            "A lista összes csevegőmodellje megvan már.",
        ],
    ),
    (
        "Models come from Hugging Face and each has its own licence.",
        [
            "Les modèles viennent de Hugging Face et chacun a sa propre licence.",
            "I modelli provengono da Hugging Face e ognuno ha la propria licenza.",
            "Los modelos vienen de Hugging Face y cada uno tiene su propia licencia.",
            "Os modelos vêm do Hugging Face e cada um tem a sua própria licença.",
            "Die Modelle stammen von Hugging Face und haben jeweils eine eigene Lizenz.",
            "A modellek a Hugging Face-ről származnak, és mindegyiknek saját licence van.",
        ],
    ),
    (
        "Running now",
        [
            "En cours d'exécution",
            "In esecuzione",
            "En ejecución",
            "Em execução",
            "Läuft gerade",
            "Most fut",
        ],
    ),
    (
        "Selected",
        [
            "Sélectionné",
            "Selezionato",
            "Seleccionado",
            "Selecionado",
            "Ausgewählt",
            "Kiválasztva",
        ],
    ),
    (
        "Unfinished download",
        [
            "Téléchargement inachevé",
            "Download incompleto",
            "Descarga sin terminar",
            "Transferência por terminar",
            "Unvollständiger Download",
            "Befejezetlen letöltés",
        ],
    ),
    (
        "Delete “{}”? This frees {}. You can download it again any time.",
        [
            "Supprimer « {} » ? Cela libère {}. Tu pourras le télécharger de nouveau à tout moment.",
            "Eliminare «{}»? Libera {}. Potrai scaricarlo di nuovo quando vuoi.",
            "¿Eliminar «{}»? Se liberan {}. Podrás descargarlo de nuevo cuando quieras.",
            "Eliminar «{}»? Liberta {}. Podes transferi-lo de novo quando quiseres.",
            "„{}“ löschen? Dadurch werden {} frei. Du kannst es jederzeit erneut herunterladen.",
            "Törlöd a(z) „{}” modellt? Ez {} helyet szabadít fel. Bármikor újra letöltheted.",
        ],
    ),
    (
        "Yes, delete",
        [
            "Oui, supprimer",
            "Sì, elimina",
            "Sí, eliminar",
            "Sim, eliminar",
            "Ja, löschen",
            "Igen, törlöm",
        ],
    ),
    (
        "Resume the download",
        [
            "Reprendre le téléchargement",
            "Riprendi il download",
            "Reanudar la descarga",
            "Retomar a transferência",
            "Download fortsetzen",
            "Letöltés folytatása",
        ],
    ),
    (
        "Start this model",
        [
            "Démarrer ce modèle",
            "Avvia questo modello",
            "Iniciar este modelo",
            "Iniciar este modelo",
            "Dieses Modell starten",
            "A modell indítása",
        ],
    ),
    (
        "Use this model",
        [
            "Utiliser ce modèle",
            "Usa questo modello",
            "Usar este modelo",
            "Usar este modelo",
            "Dieses Modell verwenden",
            "Ennek a modellnek a használata",
        ],
    ),
    (
        "Delete",
        [
            "Supprimer",
            "Elimina",
            "Eliminar",
            "Eliminar",
            "Löschen",
            "Törlés",
        ],
    ),
    (
        "Open folder",
        [
            "Ouvrir le dossier",
            "Apri la cartella",
            "Abrir la carpeta",
            "Abrir a pasta",
            "Ordner öffnen",
            "Mappa megnyitása",
        ],
    ),
    (
        "Install this model",
        [
            "Installer ce modèle",
            "Installa questo modello",
            "Instalar este modelo",
            "Instalar este modelo",
            "Dieses Modell installieren",
            "A modell telepítése",
        ],
    ),
    (
        "The model that is running now will stop while this one downloads. It stays installed and you can switch back any time.",
        [
            "Le modèle en cours s'arrêtera pendant le téléchargement de celui-ci. Il reste installé et tu pourras y revenir à tout moment.",
            "Il modello in esecuzione si fermerà mentre questo viene scaricato. Resta installato e potrai tornarci in qualsiasi momento.",
            "El modelo que está en marcha se detendrá mientras se descarga este. Sigue instalado y podrás volver a él cuando quieras.",
            "O modelo em execução será parado enquanto este é transferido. Continua instalado e podes voltar a ele quando quiseres.",
            "Das laufende Modell wird angehalten, solange dieses heruntergeladen wird. Es bleibt installiert, und du kannst jederzeit zurückwechseln.",
            "A most futó modell leáll, amíg ez letöltődik. Telepítve marad, és bármikor visszaválthatsz rá.",
        ],
    ),
    (
        "The model has its own licence.",
        [
            "Le modèle a sa propre licence.",
            "Il modello ha una propria licenza.",
            "El modelo tiene su propia licencia.",
            "O modelo tem a sua própria licença.",
            "Das Modell hat eine eigene Lizenz.",
            "A modellnek saját licence van.",
        ],
    ),
    (
        "Download and use",
        [
            "Télécharger et utiliser",
            "Scarica e usa",
            "Descargar y usar",
            "Descarregar e usar",
            "Herunterladen und verwenden",
            "Letöltés és használat",
        ],
    ),
    (
        "NVIDIA graphics card found:",
        [
            "Carte graphique NVIDIA trouvée :",
            "Scheda grafica NVIDIA trovata:",
            "Tarjeta gráfica NVIDIA encontrada:",
            "Placa gráfica NVIDIA encontrada:",
            "NVIDIA-Grafikkarte gefunden:",
            "NVIDIA videokártya található:",
        ],
    ),
    (
        "I use it to the fullest with CUDA",
        [
            "je l'utilise au maximum avec CUDA",
            "la sfrutto al massimo con CUDA",
            "la aprovecho al máximo con CUDA",
            "uso-a ao máximo com CUDA",
            "ich nutze sie mit CUDA voll aus",
            "CUDA-val teljes mértékben kihasználom",
        ],
    ),
    (
        "Graphics chip found:",
        [
            "Puce graphique trouvée :",
            "Chip grafico trovato:",
            "Chip gráfico encontrado:",
            "Chip gráfico encontrado:",
            "Grafikchip gefunden:",
            "Grafikus chip található:",
        ],
    ),
    (
        "I use it through Vulkan for acceleration",
        [
            "je l'utilise via Vulkan pour accélérer",
            "lo uso tramite Vulkan per accelerare",
            "lo uso mediante Vulkan para acelerar",
            "uso-o através do Vulkan para acelerar",
            "ich nutze ihn über Vulkan zur Beschleunigung",
            "Vulkanon keresztül használom a gyorsításhoz",
        ],
    ),
    (
        "No graphics card with compute support found: the model runs on the processor. That works, just more slowly.",
        [
            "Aucune carte graphique compatible avec le calcul : le modèle s'exécute sur le processeur. Cela fonctionne, mais plus lentement.",
            "Nessuna scheda grafica con supporto al calcolo: il modello gira sul processore. Funziona, solo più lentamente.",
            "No se encontró ninguna tarjeta gráfica con soporte de cálculo: el modelo se ejecuta en el procesador. Funciona, solo que más lento.",
            "Não foi encontrada nenhuma placa gráfica com suporte de cálculo: o modelo corre no processador. Funciona, só que mais devagar.",
            "Keine Grafikkarte mit Rechenunterstützung gefunden: Das Modell läuft auf dem Prozessor. Das funktioniert, nur langsamer.",
            "Nem található számításra képes videokártya: a modell a processzoron fut. Működik, csak lassabban.",
        ],
    ),
    (
        "Speed and acceleration",
        [
            "Vitesse et accélération",
            "Velocità e accelerazione",
            "Velocidad y aceleración",
            "Velocidade e aceleração",
            "Geschwindigkeit und Beschleunigung",
            "Sebesség és gyorsítás",
        ],
    ),
    (
        "How the model runs:",
        [
            "Comment le modèle s'exécute :",
            "Come gira il modello:",
            "Cómo se ejecuta el modelo:",
            "Como o modelo corre:",
            "Wie das Modell läuft:",
            "Hogyan fut a modell:",
        ],
    ),
    (
        "Automatic (best available)",
        [
            "Automatique (le meilleur disponible)",
            "Automatico (il migliore disponibile)",
            "Automático (el mejor disponible)",
            "Automático (o melhor disponível)",
            "Automatisch (das Beste, was verfügbar ist)",
            "Automatikus (a legjobb elérhető)",
        ],
    ),
    (
        "NVIDIA CUDA",
        [
            "NVIDIA CUDA",
            "NVIDIA CUDA",
            "NVIDIA CUDA",
            "NVIDIA CUDA",
            "NVIDIA CUDA",
            "NVIDIA CUDA",
        ],
    ),
    (
        "Vulkan (AMD, Intel, NVIDIA)",
        [
            "Vulkan (AMD, Intel, NVIDIA)",
            "Vulkan (AMD, Intel, NVIDIA)",
            "Vulkan (AMD, Intel, NVIDIA)",
            "Vulkan (AMD, Intel, NVIDIA)",
            "Vulkan (AMD, Intel, NVIDIA)",
            "Vulkan (AMD, Intel, NVIDIA)",
        ],
    ),
    (
        "Processor only",
        [
            "Processeur uniquement",
            "Solo processore",
            "Solo procesador",
            "Só processador",
            "Nur Prozessor",
            "Csak processzor",
        ],
    ),
    (
        "“Automatic” picks CUDA for an NVIDIA card, otherwise Vulkan, otherwise the processor, and rebuilds the engine if you add a graphics card later. A change applies the next time you install or switch a model.",
        [
            "« Automatique » choisit CUDA pour une carte NVIDIA, sinon Vulkan, sinon le processeur, et reconstruit le moteur si tu ajoutes une carte graphique plus tard. Un changement s'applique à la prochaine installation ou au prochain changement de modèle.",
            "«Automatico» sceglie CUDA per una scheda NVIDIA, altrimenti Vulkan, altrimenti il processore, e ricostruisce il motore se aggiungi una scheda grafica in seguito. Una modifica vale dalla prossima installazione o dal prossimo cambio di modello.",
            "«Automático» elige CUDA para una tarjeta NVIDIA, si no Vulkan, si no el procesador, y reconstruye el motor si añade una tarjeta gráfica más adelante. Un cambio se aplica en la próxima instalación o cambio de modelo.",
            "«Automático» escolhe CUDA para uma placa NVIDIA, senão Vulkan, senão o processador, e reconstrói o motor se adicionar uma placa gráfica mais tarde. Uma alteração aplica-se na próxima instalação ou troca de modelo.",
            "„Automatisch“ wählt CUDA für eine NVIDIA-Karte, sonst Vulkan, sonst den Prozessor, und baut die Engine neu, wenn du später eine Grafikkarte einbaust. Eine Änderung gilt ab der nächsten Installation oder dem nächsten Modellwechsel.",
            "Az „Automatikus” NVIDIA kártyához CUDA-t, egyébként Vulkant, egyébként a processzort választja, és újraépíti a motort, ha később videokártyát építesz be. A módosítás a következő telepítéskor vagy modellváltáskor lép életbe.",
        ],
    ),
    (
        "Dedicated AI chips (NPUs) are only experimental in colibri and stay off; this app doesn't switch them on behind your back.",
        [
            "Les puces d'IA dédiées (NPU) ne sont qu'expérimentales dans colibri et restent désactivées ; cette application ne les active pas en cachette.",
            "I chip dedicati all'IA (NPU) in colibri sono solo sperimentali e restano spenti; questa app non li attiva di nascosto.",
            "Los chips de IA dedicados (NPU) son solo experimentales en colibri y permanecen apagados; esta aplicación no los activa a escondidas.",
            "Os chips de IA dedicados (NPU) são apenas experimentais no colibri e ficam desligados; esta aplicação não os liga às escondidas.",
            "Dedizierte KI-Chips (NPUs) sind in colibri nur experimentell und bleiben aus; diese App schaltet sie nicht heimlich ein.",
            "A dedikált MI-chipek (NPU) a colibriban csak kísérleti jellegűek, és kikapcsolva maradnak; ez az alkalmazás nem kapcsolja be őket a tudtod nélkül.",
        ],
    ),
    (
        "Apply now to the current model",
        [
            "Appliquer maintenant au modèle actuel",
            "Applica ora al modello attuale",
            "Aplicar ahora al modelo actual",
            "Aplicar agora ao modelo atual",
            "Jetzt auf das aktuelle Modell anwenden",
            "Alkalmazás most az aktuális modellre",
        ],
    ),
    (
        "★ The most capable model for this computer",
        [
            "★ Le modèle le plus capable pour cet ordinateur",
            "★ Il modello più capace per questo computer",
            "★ El modelo más capaz para este ordenador",
            "★ O modelo mais capaz para este computador",
            "★ Das leistungsfähigste Modell für diesen Computer",
            "★ A legkapacitásosabb modell ehhez a számítógéphez",
        ],
    ),
    (
        "Your computer has little memory, yet this model still runs: the small, dense part stays in RAM and the rest is read from the SSD as needed. It answers more slowly than a small model, but it is the most capable one you can use. You need a fast SSD (NVMe) and free disk space.",
        [
            "Ton ordinateur a peu de mémoire, mais ce modèle fonctionne quand même : la petite partie dense reste en RAM et le reste est lu depuis le SSD au fur et à mesure. Il répond plus lentement qu'un petit modèle, mais c'est le plus capable que tu puisses utiliser. Il faut un SSD rapide (NVMe) et de l'espace disque libre.",
            "Il tuo computer ha poca memoria, ma questo modello funziona comunque: la parte piccola e densa resta nella RAM e il resto viene letto dall'SSD quando serve. Risponde più lentamente di un modello piccolo, ma è il più capace che puoi utilizzare. Servono un SSD veloce (NVMe) e spazio libero sul disco.",
            "Tu ordenador tiene poca memoria, pero este modelo funciona igualmente: la parte pequeña y densa permanece en la RAM y el resto se lee del SSD según se necesita. Responde más despacio que un modelo pequeño, pero es el más capaz que puedes usar. Necesitas un SSD rápido (NVMe) y espacio libre en disco.",
            "O teu computador tem pouca memória, mas este modelo funciona na mesma: a parte pequena e densa fica na RAM e o resto é lido do SSD conforme necessário. Responde mais devagar do que um modelo pequeno, mas é o mais capaz que podes usar. Precisas de um SSD rápido (NVMe) e de espaço livre em disco.",
            "Dein Computer hat wenig Speicher, doch dieses Modell läuft trotzdem: Der kleine, dichte Teil bleibt im RAM, der Rest wird bei Bedarf von der SSD gelesen. Es antwortet langsamer als ein kleines Modell, ist aber das leistungsfähigste, das du nutzen kannst. Du benötigst eine schnelle SSD (NVMe) und freien Speicherplatz.",
            "A számítógép memóriája kevés, mégis fut ez a modell: a kicsi, sűrű rész a RAM-ban marad, a többit szükség szerint az SSD-ről olvassa. Lassabban válaszol, mint egy kis modell, de ez a legteljesítőképesebb, amelyet használhatsz. Gyors SSD-re (NVMe) és szabad lemezterületre van szükség.",
        ],
    ),
    (
        "This model keeps its dense part in RAM and reads the rest from the SSD as needed; a fast NVMe drive helps a lot.",
        [
            "Ce modèle garde sa partie dense en RAM et lit le reste depuis le SSD au besoin ; un SSD NVMe rapide aide beaucoup.",
            "Questo modello tiene la parte densa nella RAM e legge il resto dall'SSD quando serve; un NVMe veloce aiuta molto.",
            "Este modelo mantiene su parte densa en la RAM y lee el resto del SSD según hace falta; un NVMe rápido ayuda mucho.",
            "Este modelo mantém a parte densa na RAM e lê o resto do SSD conforme é preciso; um NVMe rápido ajuda muito.",
            "Dieses Modell hält den dichten Teil im RAM und liest den Rest bei Bedarf von der SSD; eine schnelle NVMe-SSD hilft sehr.",
            "Ez a modell a sűrű részét a RAM-ban tartja, a többit szükség szerint az SSD-ről olvassa; egy gyors NVMe sokat segít.",
        ],
    ),
    (
        "It fits in this computer's memory, so it will answer quickly.",
        [
            "Il tient dans la mémoire de cet ordinateur, donc il répondra vite.",
            "Sta nella memoria di questo computer, quindi risponderà in fretta.",
            "Cabe en la memoria de este ordenador, así que responderá rápido.",
            "Cabe na memória deste computador, por isso responderá depressa.",
            "Es passt in den Speicher dieses Computers und antwortet daher schnell.",
            "Elfér a számítógép memóriájában, így gyorsan válaszol.",
        ],
    ),
    (
        "Resources and privacy",
        [
            "Ressources et confidentialité",
            "Risorse e privacy",
            "Recursos y privacidad",
            "Recursos e privacidade",
            "Ressourcen und Datenschutz",
            "Erőforrások és adatvédelem",
        ],
    ),
    (
        "Measuring…",
        [
            "Mesure en cours…",
            "Misurazione…",
            "Midiendo…",
            "A medir…",
            "Messe…",
            "Mérés…",
        ],
    ),
    (
        "What your computer is using now",
        [
            "Ce que ton ordinateur utilise en ce moment",
            "Cosa sta utilizzando ora il tuo computer",
            "Qué está usando ahora tu ordenador",
            "O que o teu computador está a usar agora",
            "Was dein Computer gerade nutzt",
            "Mit használ most a számítógéped",
        ],
    ),
    (
        "Processor",
        [
            "Processeur",
            "Processore",
            "Procesador",
            "Processador",
            "Prozessor",
            "Processzor",
        ],
    ),
    (
        "cores",
        ["cœurs", "core", "núcleos", "núcleos", "Kerne", "mag"],
    ),
    (
        "Graphics card: its load can't be read (no NVIDIA card or no nvidia-smi). The model may still use a graphics chip through Vulkan.",
        [
            "Carte graphique : sa charge n'est pas lisible (pas de carte NVIDIA ou pas de nvidia-smi). Le modèle peut quand même utiliser une puce graphique via Vulkan.",
            "Scheda grafica: non riesco a leggerne il carico (nessuna scheda NVIDIA o nessun nvidia-smi). Il modello può comunque usare un chip grafico tramite Vulkan.",
            "Tarjeta gráfica: no puedo leer su carga (sin tarjeta NVIDIA o sin nvidia-smi). El modelo aún puede usar un chip gráfico mediante Vulkan.",
            "Placa gráfica: não consigo ler a sua carga (sem placa NVIDIA ou sem nvidia-smi). O modelo pode na mesma usar um chip gráfico através do Vulkan.",
            "Grafikkarte: Die Auslastung lässt sich nicht lesen (keine NVIDIA-Karte oder kein nvidia-smi). Das Modell kann trotzdem einen Grafikchip über Vulkan nutzen.",
            "Videokártya: a terhelése nem olvasható (nincs NVIDIA kártya vagy nvidia-smi). A modell ettől még használhat grafikus chipet Vulkanon keresztül.",
        ],
    ),
    (
        "Disk (models): free",
        [
            "Disque (modèles) : libre",
            "Disco (modelli): libero",
            "Disco (modelos): libre",
            "Disco (modelos): livre",
            "Festplatte (Modelle): frei",
            "Lemez (modellek): szabad",
        ],
    ),
    (
        "Who is using it",
        [
            "Qui les utilise",
            "Chi le usa",
            "Quién las usa",
            "Quem as usa",
            "Wer sie nutzt",
            "Ki használja",
        ],
    ),
    (
        "of a core",
        [
            "d'un cœur",
            "di un core",
            "de un núcleo",
            "de um núcleo",
            "eines Kerns",
            "egy magból",
        ],
    ),
    (
        "processes",
        [
            "processus",
            "processi",
            "procesos",
            "processos",
            "Prozesse",
            "folyamat",
        ],
    ),
    (
        "The colibri engine isn't running now, so it uses nothing.",
        [
            "Le moteur colibri ne tourne pas en ce moment, il ne consomme donc rien.",
            "Il motore colibri non è in esecuzione ora, quindi non consuma nulla.",
            "El motor colibri no está en marcha ahora, así que no consume nada.",
            "O motor colibri não está em execução agora, por isso não consome nada.",
            "Die colibri-Engine läuft gerade nicht und verbraucht daher nichts.",
            "A colibri motor most nem fut, ezért nem fogyaszt semmit.",
        ],
    ),
    (
        "I can't read the system's connections right now.",
        [
            "Je ne peux pas lire les connexions du système pour le moment.",
            "Al momento non riesco a leggere le connessioni del sistema.",
            "Ahora mismo no puedo leer las conexiones del sistema.",
            "Neste momento não consigo ler as ligações do sistema.",
            "Ich kann die Verbindungen des Systems gerade nicht lesen.",
            "Most nem tudom kiolvasni a rendszer kapcsolatait.",
        ],
    ),
    (
        "✔ No connection leaves this computer right now",
        [
            "✔ Aucune connexion ne quitte cet ordinateur en ce moment",
            "✔ Nessuna connessione esce da questo computer in questo momento",
            "✔ Ninguna conexión sale de este ordenador ahora mismo",
            "✔ Nenhuma ligação sai deste computador neste momento",
            "✔ Im Moment verlässt keine Verbindung diesen Computer",
            "✔ Jelenleg egyetlen kapcsolat sem hagyja el ezt a számítógépet",
        ],
    ),
    (
        "The app and the colibri engine only talk to each other, inside your computer. Your conversations are not sent anywhere.",
        [
            "L'application et le moteur colibri ne communiquent qu'entre eux, à l'intérieur de ton ordinateur. Tes conversations ne sont envoyées nulle part.",
            "L'app e il motore colibri comunicano solo tra loro, all'interno del tuo computer. Le tue conversazioni non vengono inviate da nessuna parte.",
            "La aplicación y el motor colibri solo se comunican entre sí, dentro de tu ordenador. Tus conversaciones no se envían a ninguna parte.",
            "A aplicação e o motor colibri comunicam apenas entre si, dentro do teu computador. As tuas conversas não são enviadas para parte alguma.",
            "Die App und die colibri-Engine kommunizieren nur miteinander, innerhalb deines Computers. Deine Unterhaltungen werden nirgendwohin gesendet.",
            "Az alkalmazás és a colibri motor csak egymással kommunikál, a te számítógépeden belül. A beszélgetéseid sehová sem kerülnek elküldésre.",
        ],
    ),
    (
        "You are using a remote server",
        [
            "Tu utilises un serveur distant",
            "Stai usando un server remoto",
            "Estás usando un servidor remoto",
            "Estás a usar um servidor remoto",
            "Du verwendest einen entfernten Server",
            "Távoli szervert használsz",
        ],
    ),
    (
        "Your messages are sent to:",
        [
            "Tes messages sont envoyés à :",
            "I tuoi messaggi vengono inviati a:",
            "Tus mensajes se envían a:",
            "As tuas mensagens são enviadas para:",
            "Deine Nachrichten werden gesendet an:",
            "Az üzenetei ide mennek:",
        ],
    ),
    (
        "You chose this in Settings. Go back to the local address (http://127.0.0.1:8000) to keep everything on this computer.",
        [
            "Tu l'as choisi dans les Réglages. Reviens à l'adresse locale (http://127.0.0.1:8000) pour que tout reste sur cet ordinateur.",
            "L'hai scelto nelle Impostazioni. Torna all'indirizzo locale (http://127.0.0.1:8000) per tenere tutto su questo computer.",
            "Lo elegiste en Ajustes. Vuelve a la dirección local (http://127.0.0.1:8000) para que todo se quede en este ordenador.",
            "Escolheste isto nas Definições. Volta ao endereço local (http://127.0.0.1:8000) para que tudo fique neste computador.",
            "Das hast du in den Einstellungen so gewählt. Kehre zur lokalen Adresse (http://127.0.0.1:8000) zurück, damit alles auf diesem Computer bleibt.",
            "Ezt a Beállításokban választottad. Térj vissza a helyi címre (http://127.0.0.1:8000), hogy minden ezen a számítógépen maradjon.",
        ],
    ),
    (
        "Something is downloading, because you asked for it",
        [
            "Un téléchargement est en cours, car tu l'as demandé",
            "Un download è in corso, perché l'hai richiesto",
            "Hay una descarga en curso, porque la pediste",
            "Há uma transferência em curso, porque a pediste",
            "Es wird etwas heruntergeladen, weil du es angefordert hast",
            "Valami letöltődik, mert te kérted",
        ],
    ),
    (
        "Heads up: a connection to the outside",
        [
            "Attention : une connexion vers l'extérieur",
            "Attenzione: una connessione verso l'esterno",
            "Atención: una conexión hacia el exterior",
            "Atenção: uma ligação para o exterior",
            "Achtung: eine Verbindung nach außen",
            "Figyelem: kapcsolat a külvilág felé",
        ],
    ),
    (
        "Downloading a model or colibri needs the internet. It stops by itself when done.",
        [
            "Télécharger un modèle ou colibri nécessite Internet. Cela s'arrête tout seul à la fin.",
            "Scaricare un modello o colibri richiede internet. Si ferma da solo al termine.",
            "Descargar un modelo o colibri necesita internet. Se detiene solo al terminar.",
            "Descarregar um modelo ou o colibri precisa de internet. Para sozinho quando termina.",
            "Das Herunterladen eines Modells oder von colibri braucht das Internet. Es endet von selbst.",
            "Egy modell vagy a colibri letöltéséhez internet kell. Magától leáll, ha kész.",
        ],
    ),
    (
        "A server is also listening for other computers on your network",
        [
            "Un serveur écoute aussi les autres ordinateurs de ton réseau",
            "Un server è in ascolto anche per gli altri computer della tua rete",
            "Un servidor también acepta conexiones de otros ordenadores de tu red",
            "Um servidor também aceita ligações de outros computadores da tua rede",
            "Ein Server ist auch für andere Computer in deinem Netzwerk erreichbar",
            "Egy szerver a te hálózatod más számítógépeire is figyel",
        ],
    ),
    (
        "Since it started, the app opened {} connections, all to this computer.",
        [
            "Depuis son démarrage, l'application a ouvert {} connexions, toutes vers cet ordinateur.",
            "Dall'avvio l'app ha aperto {} connessioni, tutte verso questo computer.",
            "Desde que arrancó, la aplicación abrió {} conexiones, todas hacia este ordenador.",
            "Desde que arrancou, a aplicação abriu {} ligações, todas para este computador.",
            "Seit dem Start hat die App {} Verbindungen geöffnet, alle zu diesem Computer.",
            "Az indulás óta az alkalmazás {} kapcsolatot nyitott, mind ehhez a számítógéphez.",
        ],
    ),
    (
        "Since it started, the app opened {} connections; {} to other addresses:",
        [
            "Depuis son démarrage, l'application a ouvert {} connexions ; {} vers d'autres adresses :",
            "Dall'avvio l'app ha aperto {} connessioni; {} verso altri indirizzi:",
            "Desde que arrancó, la aplicación abrió {} conexiones; {} hacia otras direcciones:",
            "Desde que arrancou, a aplicação abriu {} ligações; {} para outros endereços:",
            "Seit dem Start hat die App {} Verbindungen geöffnet; {} zu anderen Adressen:",
            "Az indulás óta az alkalmazás {} kapcsolatot nyitott; ebből {} más címekre:",
        ],
    ),
    (
        "Show the evidence (every connection)",
        [
            "Afficher la preuve (toutes les connexions)",
            "Mostra la prova (tutte le connessioni)",
            "Mostrar la prueba (todas las conexiones)",
            "Mostrar a prova (todas as ligações)",
            "Beweis anzeigen (alle Verbindungen)",
            "A bizonyíték mutatása (minden kapcsolat)",
        ],
    ),
    (
        "These processes have no open sockets.",
        [
            "Ces processus n'ont aucun socket ouvert.",
            "Questi processi non hanno socket aperti.",
            "Estos procesos no tienen sockets abiertos.",
            "Estes processos não têm sockets abertos.",
            "Diese Prozesse haben keine offenen Sockets.",
            "Ezeknek a folyamatoknak nincs nyitott socketje.",
        ],
    ),
    (
        "Process",
        [
            "Processus",
            "Processo",
            "Proceso",
            "Processo",
            "Prozess",
            "Folyamat",
        ],
    ),
    ("Kind", ["Type", "Tipo", "Tipo", "Tipo", "Art", "Típus"]),
    (
        "Local",
        ["Local", "Locale", "Local", "Local", "Lokal", "Helyi"],
    ),
    ("To", ["Vers", "Verso", "Hacia", "Para", "Nach", "Cél"]),
    (
        "listening",
        [
            "en écoute",
            "in ascolto",
            "escuchando",
            "à escuta",
            "wartet",
            "figyel",
        ],
    ),
    (
        "external",
        [
            "externe", "esterna", "externa", "externa", "extern", "külső",
        ],
    ),
    (
        "local",
        ["locale", "locale", "local", "local", "lokal", "helyi"],
    ),
    (
        "You can also check for yourself with your system's own tools, without relying on this app:",
        [
            "Tu peux aussi vérifier toi-même avec les outils de ton système, sans te fier à cette application :",
            "Puoi anche verificarlo personalmente con gli strumenti del tuo sistema, senza fidarti di questa app:",
            "También puedes comprobarlo tú mismo con las herramientas de tu sistema, sin depender de esta aplicación:",
            "Também podes verificar por ti próprio com as ferramentas do teu sistema, sem depender desta aplicação:",
            "Du kannst es auch selbst mit den Werkzeugen deines Systems prüfen, ohne sich auf diese App zu verlassen:",
            "Magad is ellenőrizheted a rendszered saját eszközeivel, anélkül, hogy erre az alkalmazásra hagyatkoznál:",
        ],
    ),
    (
        "This is a snapshot of right now. The only times the internet is used are the ones you ask for: downloading colibri, downloading a model, or checking for updates.",
        [
            "Ceci est un instantané du moment présent. Internet n'est utilisé que lorsque tu le demandes : télécharger colibri, télécharger un modèle ou chercher des mises à jour.",
            "Questa è un'istantanea del momento. Internet viene usato solo quando lo chiedi tu: scaricare colibri, scaricare un modello o cercare aggiornamenti.",
            "Esto es una instantánea del momento actual. Internet solo se usa cuando tú lo pides: descargar colibri, descargar un modelo o buscar actualizaciones.",
            "Esta é uma captura do momento atual. A internet só é usada quando o solicita: transferir o colibri, transferir um modelo ou procurar atualizações.",
            "Dies ist eine Momentaufnahme. Das Internet wird nur genutzt, wenn du es verlangst: colibri herunterladen, ein Modell herunterladen oder nach Updates suchen.",
            "Ez a pillanatnyi állapot. Az internetet csak akkor használja, amikor te kéred: a colibri letöltése, egy modell letöltése vagy a frissítések keresése.",
        ],
    ),
    (
        "colibri has a new version ({}). Updating brings speed-ups and new models.",
        [
            "colibri a une nouvelle version ({}). La mise à jour apporte de la vitesse et de nouveaux modèles.",
            "colibri ha una nuova versione ({}). L'aggiornamento porta più velocità e nuovi modelli.",
            "colibri tiene una versión nueva ({}). Actualizar trae más velocidad y modelos nuevos.",
            "O colibri tem uma versão nova ({}). Atualizar traz mais velocidade e modelos novos.",
            "colibri hat eine neue Version ({}). Das Update bringt mehr Tempo und neue Modelle.",
            "A colibrinek új verziója van ({}). A frissítés gyorsabbá tesz, és új modelleket hoz.",
        ],
    ),
    (
        "Stop the model and update",
        [
            "Arrêter le modèle et mettre à jour",
            "Ferma il modello e aggiorna",
            "Detener el modelo y actualizar",
            "Parar o modelo e atualizar",
            "Modell stoppen und aktualisieren",
            "Modell leállítása és frissítés",
        ],
    ),
    (
        "Update colibri",
        [
            "Mettre à jour colibri",
            "Aggiorna colibri",
            "Actualizar colibri",
            "Atualizar o colibri",
            "colibri aktualisieren",
            "A colibri frissítése",
        ],
    ),
    (
        "Colibri Companion {} is available.",
        [
            "Colibri Companion {} est disponible.",
            "Colibri Companion {} è disponibile.",
            "Colibri Companion {} está disponible.",
            "O Colibri Companion {} está disponível.",
            "Colibri Companion {} ist verfügbar.",
            "A Colibri Companion {} elérhető.",
        ],
    ),
    (
        "See the download",
        [
            "Voir le téléchargement",
            "Vedi il download",
            "Ver la descarga",
            "Ver a transferência",
            "Download ansehen",
            "Letöltés megtekintése",
        ],
    ),
    (
        "Later",
        [
            "Plus tard",
            "Più tardi",
            "Más tarde",
            "Mais tarde",
            "Später",
            "Később",
        ],
    ),
    (
        "At most 3 pictures at a time",
        [
            "3 images au maximum à la fois",
            "Al massimo 3 immagini alla volta",
            "Máximo 3 imágenes a la vez",
            "No máximo 3 imagens de cada vez",
            "Höchstens 3 Bilder auf einmal",
            "Egyszerre legfeljebb 3 kép",
        ],
    ),
    (
        "Picture «{}» goes with your message. It only works with models that can see pictures.",
        [
            "L'image « {} » part avec ton message. Cela ne marche qu'avec les modèles qui voient les images.",
            "L'immagine «{}» parte con il messaggio. Funziona solo con i modelli che vedono le immagini.",
            "La imagen «{}» se envía con tu mensaje. Solo funciona con modelos que ven imágenes.",
            "A imagem «{}» vai com a tua mensagem. Só funciona com modelos que veem imagens.",
            "Das Bild «{}» geht mit deiner Nachricht mit. Das klappt nur mit Modellen, die Bilder sehen können.",
            "A(z) «{}» kép az üzenettel együtt megy. Csak olyan modellekkel működik, amelyek látnak képeket.",
        ],
    ),
    (
        "Reading «{}»…",
        [
            "Lecture de « {} »…",
            "Leggo «{}»…",
            "Leyendo «{}»…",
            "A ler «{}»…",
            "«{}» wird gelesen…",
            "«{}» olvasása…",
        ],
    ),
    (
        "I can't read the file",
        [
            "je ne peux pas lire le fichier",
            "non riesco a leggere il file",
            "no puedo leer el archivo",
            "não consigo ler o ficheiro",
            "ich kann die Datei nicht lesen",
            "nem tudom olvasni a fájlt",
        ],
    ),
    (
        "it is too large",
        [
            "il est trop volumineux",
            "è troppo grande",
            "es demasiado grande",
            "é demasiado grande",
            "sie ist zu groß",
            "túl nagy",
        ],
    ),
    (
        "it is not text or a picture I can read",
        [
            "ce n'est ni du texte ni une image que je sais lire",
            "non è testo né un'immagine che so leggere",
            "no es texto ni una imagen que sepa leer",
            "não é texto nem uma imagem que eu saiba ler",
            "es ist weder Text noch ein Bild, das ich lesen kann",
            "nem szöveg, sem olyan kép, amit el tudok olvasni",
        ],
    ),
    (
        "I need {} to read it",
        [
            "il me faut {} pour le lire",
            "mi serve {} per leggerlo",
            "necesito {} para leerlo",
            "preciso de {} para o ler",
            "ich brauche {}, um sie zu lesen",
            "{} kell az olvasásához",
        ],
    ),
    (
        "it failed",
        [
            "échec",
            "non è riuscito",
            "no ha funcionado",
            "falhou",
            "es hat nicht geklappt",
            "nem sikerült",
        ],
    ),
    (
        "Added «{}» (the long text was cut)",
        [
            "« {} » ajouté (le long texte a été coupé)",
            "Aggiunto «{}» (il testo lungo è stato tagliato)",
            "Añadido «{}» (el texto largo se ha recortado)",
            "«{}» adicionado (o texto longo foi cortado)",
            "«{}» hinzugefügt (der lange Text wurde gekürzt)",
            "«{}» hozzáadva (a hosszú szöveg le lett vágva)",
        ],
    ),
    (
        "Could not open the preview",
        [
            "Impossible d'ouvrir l'aperçu",
            "Impossibile aprire l'anteprima",
            "No se pudo abrir la vista previa",
            "Não foi possível abrir a pré-visualização",
            "Die Vorschau konnte nicht geöffnet werden",
            "Nem sikerült megnyitni az előnézetet",
        ],
    ),
    (
        "Code",
        ["Code", "Codice", "Código", "Código", "Code", "Kód"],
    ),
    (
        "Preview",
        [
            "Aperçu",
            "Anteprima",
            "Vista previa",
            "Pré-visualização",
            "Vorschau",
            "Előnézet",
        ],
    ),
    (
        "The page opens in your browser and may run scripts the model wrote. Open it only if you trust what you see above.",
        [
            "La page s'ouvre dans ton navigateur et peut exécuter des scripts écrits par le modèle. N'ouvre que si tu fais confiance à ce que tu vois ci-dessus.",
            "La pagina si apre nel browser e può eseguire script scritti dal modello. Aprila solo se ti fidi di ciò che vedi sopra.",
            "La página se abre en tu navegador y puede ejecutar scripts escritos por el modelo. Ábrela solo si confías en lo que ves arriba.",
            "A página abre no navegador e pode executar scripts escritos pelo modelo. Abre-a apenas se confiares no que vês acima.",
            "Die Seite öffnet sich im Browser und kann vom Modell geschriebene Skripte ausführen. Öffne sie nur, wenn du dem oben Gezeigten vertraust.",
            "Az oldal a böngészőben nyílik meg, és futtathat a modell írta szkripteket. Csak akkor nyisd meg, ha megbízol a fentiekben.",
        ],
    ),
    (
        "Open anyway",
        [
            "Ouvrir quand même",
            "Apri comunque",
            "Abrir de todos modos",
            "Abrir mesmo assim",
            "Trotzdem öffnen",
            "Megnyitás mégis",
        ],
    ),
    (
        "I couldn't find colibri on this computer, so I'm downloading it now.",
        [
            "Je n'ai pas trouvé colibri sur cet ordinateur, je le télécharge donc maintenant.",
            "Non ho trovato colibri su questo computer, quindi lo sto scaricando ora.",
            "No encontré colibri en este ordenador, así que lo estoy descargando ahora.",
            "Não encontrei o colibri neste computador, por isso estou a transferi-lo agora.",
            "Ich habe colibri auf diesem Computer nicht gefunden und lade es jetzt herunter.",
            "Nem találtam colibrit ezen a gépen, ezért most letöltöm.",
        ],
    ),
    (
        "Apple Silicon Mac: I use the Mac's graphics chip through Metal (unified memory).",
        [
            "Mac Apple Silicon : j'utilise la puce graphique du Mac via Metal (mémoire unifiée).",
            "Mac Apple Silicon: uso il chip grafico del Mac tramite Metal (memoria unificata).",
            "Mac con Apple Silicon: uso el chip gráfico del Mac mediante Metal (memoria unificada).",
            "Mac com Apple Silicon: uso o chip gráfico do Mac através do Metal (memória unificada).",
            "Apple-Silicon-Mac: Ich nutze den Grafikchip des Mac über Metal (einheitlicher Speicher).",
            "Apple Silicon Mac: a Mac grafikus chipjét használom Metalon keresztül (egységes memória).",
        ],
    ),
    (
        "Use the Mac's graphics chip (Metal, experimental in colibri)",
        [
            "Utiliser la puce graphique du Mac (Metal, expérimental dans colibri)",
            "Usa il chip grafico del Mac (Metal, sperimentale in colibri)",
            "Usar el chip gráfico del Mac (Metal, experimental en colibri)",
            "Usar o chip gráfico do Mac (Metal, experimental no colibri)",
            "Grafikchip des Mac nutzen (Metal, in colibri experimentell)",
            "A Mac grafikus chipjének használata (Metal, a colibriben kísérleti)",
        ],
    ),
    (
        "AI chip found:",
        [
            "Puce d'IA trouvée :",
            "Chip di IA trovato:",
            "Chip de IA encontrado:",
            "Chip de IA encontrado:",
            "KI-Chip gefunden:",
            "MI-chip találva:",
        ],
    ),
    (
        "Use the AI chip (NPU), experimental: reduced precision, answers may differ",
        [
            "Utiliser la puce d'IA (NPU), expérimental : précision réduite, les réponses peuvent différer",
            "Usa il chip di IA (NPU), sperimentale: precisione ridotta, le risposte possono differire",
            "Usar el chip de IA (NPU), experimental: precisión reducida, las respuestas pueden variar",
            "Usar o chip de IA (NPU), experimental: precisão reduzida, as respostas podem diferir",
            "KI-Chip (NPU) nutzen, experimentell: geringere Genauigkeit, Antworten können abweichen",
            "Az MI-chip (NPU) használata, kísérleti: csökkentett pontosság, a válaszok eltérhetnek",
        ],
    ),
    (
        "It only works with GLM models and needs colibri's XDNA package; if it isn't usable, colibri carries on the normal way.",
        [
            "Cela ne marche qu'avec les modèles GLM et demande le paquet XDNA de colibri ; s'il n'est pas utilisable, colibri continue normalement.",
            "Funziona solo con i modelli GLM e richiede il pacchetto XDNA di colibri; se non è utilizzabile, colibri prosegue normalmente.",
            "Solo funciona con modelos GLM y necesita el paquete XDNA de colibri; si no se puede usar, colibri sigue de la forma habitual.",
            "Só funciona com modelos GLM e precisa do pacote XDNA do colibri; se não for utilizável, o colibri segue pelo caminho normal.",
            "Es funktioniert nur mit GLM-Modellen und braucht das XDNA-Paket von colibri; ist es nicht nutzbar, läuft colibri normal weiter.",
            "Csak GLM modellekkel működik, és a colibri XDNA csomagját igényli; ha nem használható, a colibri a megszokott módon megy tovább.",
        ],
    ),
    (
        "colibri can't use this chip yet; the model runs on the processor or the graphics card.",
        [
            "colibri ne peut pas encore utiliser cette puce ; le modèle tourne sur le processeur ou la carte graphique.",
            "colibri non può ancora usare questo chip; il modello gira sul processore o sulla scheda video.",
            "colibri aún no puede usar este chip; el modelo se ejecuta en el procesador o la tarjeta gráfica.",
            "O colibri ainda não pode usar este chip; o modelo corre no processador ou na placa gráfica.",
            "colibri kann diesen Chip noch nicht nutzen; das Modell läuft auf dem Prozessor oder der Grafikkarte.",
            "A colibri még nem tudja használni ezt a chipet; a modell a processzoron vagy a videokártyán fut.",
        ],
    ),
    (
        "No dedicated AI chip (NPU) found. If there is one, colibri only supports it experimentally, and this app doesn't switch it on behind your back.",
        [
            "Aucune puce d'IA dédiée (NPU) trouvée. S'il y en a une, colibri ne la gère qu'à titre expérimental, et cette application ne l'active pas en cachette.",
            "Nessun chip di IA dedicato (NPU) trovato. Se c'è, colibri lo supporta solo in modo sperimentale e questa app non lo attiva di nascosto.",
            "No se encontró ningún chip de IA dedicado (NPU). Si lo hay, colibri solo lo admite de forma experimental y esta aplicación no lo activa a escondidas.",
            "Não foi encontrado nenhum chip de IA dedicado (NPU). Se existir, o colibri só o suporta de forma experimental e esta aplicação não o liga às escondidas.",
            "Kein dedizierter KI-Chip (NPU) gefunden. Falls es einen gibt, unterstützt colibri ihn nur experimentell, und diese App schaltet ihn nicht heimlich ein.",
            "Nem találtam dedikált MI-chipet (NPU). Ha van, a colibri csak kísérleti jelleggel támogatja, és ez az alkalmazás nem kapcsolja be a háttérben.",
        ],
    ),
    (
        "Checked just now: {} processes (the app and the colibri engine), {} open sockets.",
        [
            "Vérifié à l'instant : {} processus (l'application et le moteur colibri), {} connexions ouvertes.",
            "Controllato ora: {} processi (l'app e il motore colibri), {} socket aperti.",
            "Comprobado ahora: {} procesos (la aplicación y el motor colibri), {} sockets abiertos.",
            "Verificado agora: {} processos (a aplicação e o motor colibri), {} sockets abertos.",
            "Gerade geprüft: {} Prozesse (die App und die colibri-Engine), {} offene Sockets.",
            "Az imént ellenőrizve: {} folyamat (az alkalmazás és a colibri motor), {} nyitott socket.",
        ],
    ),
    (
        "Legal",
        [
            "Mentions légales",
            "Note legali",
            "Legal",
            "Legal",
            "Rechtliches",
            "Jogi tudnivalók",
        ],
    ),
    (
        "Tips",
        [
            "Conseils", "Consigli", "Consejos", "Dicas", "Tipps", "Tippek",
        ],
    ),
    (
        "Explore",
        [
            "Explorer",
            "Esplora",
            "Explorar",
            "Explorar",
            "Entdecken",
            "Felfedezés",
        ],
    ),
    (
        "Bold",
        [
            "Gras",
            "Grassetto",
            "Negrita",
            "Negrito",
            "Fett",
            "Félkövér",
        ],
    ),
    (
        "Italic",
        [
            "Italique", "Corsivo", "Cursiva", "Itálico", "Kursiv", "Dőlt",
        ],
    ),
    (
        "Superscript",
        [
            "Exposant",
            "Apice",
            "Superíndice",
            "Expoente",
            "Hochgestellt",
            "Felső index",
        ],
    ),
    (
        "Subscript",
        [
            "Indice",
            "Pedice",
            "Subíndice",
            "Índice inferior",
            "Tiefgestellt",
            "Alsó index",
        ],
    ),
    (
        "Inline code",
        [
            "Code en ligne",
            "Codice in linea",
            "Código en línea",
            "Código em linha",
            "Inline-Code",
            "Soron belüli kód",
        ],
    ),
    (
        "Code block",
        [
            "Bloc de code",
            "Blocco di codice",
            "Bloque de código",
            "Bloco de código",
            "Codeblock",
            "Kódblokk",
        ],
    ),
    (
        "Heading 1",
        [
            "Titre 1",
            "Titolo 1",
            "Título 1",
            "Título 1",
            "Überschrift 1",
            "1. címsor",
        ],
    ),
    (
        "Heading 2",
        [
            "Titre 2",
            "Titolo 2",
            "Título 2",
            "Título 2",
            "Überschrift 2",
            "2. címsor",
        ],
    ),
    (
        "Heading 3",
        [
            "Titre 3",
            "Titolo 3",
            "Título 3",
            "Título 3",
            "Überschrift 3",
            "3. címsor",
        ],
    ),
    (
        "Bulleted list",
        [
            "Liste à puces",
            "Elenco puntato",
            "Lista con viñetas",
            "Lista com marcadores",
            "Aufzählung",
            "Felsorolás",
        ],
    ),
    (
        "Numbered list",
        [
            "Liste numérotée",
            "Elenco numerato",
            "Lista numerada",
            "Lista numerada",
            "Nummerierte Liste",
            "Számozott lista",
        ],
    ),
    (
        "Checkbox list",
        [
            "Liste à cocher",
            "Elenco con caselle",
            "Lista de casillas",
            "Lista de verificação",
            "Checkliste",
            "Jelölőnégyzetes lista",
        ],
    ),
    (
        "Quote",
        [
            "Citation",
            "Citazione",
            "Cita",
            "Citação",
            "Zitat",
            "Idézet",
        ],
    ),
    (
        "Dash line",
        [
            "Ligne de séparation",
            "Linea di separazione",
            "Línea separadora",
            "Linha separadora",
            "Trennlinie",
            "Elválasztó vonal",
        ],
    ),
    (
        "Link",
        [
            "Lien",
            "Collegamento",
            "Enlace",
            "Ligação",
            "Link",
            "Hivatkozás",
        ],
    ),
    (
        "Table",
        [
            "Tableau",
            "Tabella",
            "Tabla",
            "Tabela",
            "Tabelle",
            "Táblázat",
        ],
    ),
    (
        "Math",
        [
            "Formule mathématique",
            "Formula matematica",
            "Fórmula matemática",
            "Fórmula matemática",
            "Mathe-Formel",
            "Matematikai képlet",
        ],
    ),
    (
        "Emoji",
        ["Émoji", "Emoji", "Emoji", "Emoji", "Emoji", "Emoji"],
    ),
    (
        "File",
        ["Fichier", "File", "Archivo", "Ficheiro", "Datei", "Fájl"],
    ),
    (
        "Table size:",
        [
            "Taille du tableau :",
            "Dimensione tabella:",
            "Tamaño de la tabla:",
            "Tamanho da tabela:",
            "Tabellengröße:",
            "Táblázat mérete:",
        ],
    ),
    (
        "Drop a file on the window, or type its path:",
        [
            "Dépose un fichier sur la fenêtre ou saisis son chemin :",
            "Trascina un file sulla finestra o scrivi il suo percorso:",
            "Suelta un archivo en la ventana o escribe su ruta:",
            "Larga um ficheiro na janela ou escreve o respetivo caminho:",
            "Ziehe eine Datei auf das Fenster oder gib ihren Pfad ein:",
            "Húzz egy fájlt az ablakra, vagy írd be az útvonalát:",
        ],
    ),
    (
        "Add",
        [
            "Ajouter",
            "Aggiungi",
            "Añadir",
            "Adicionar",
            "Hinzufügen",
            "Hozzáadás",
        ],
    ),
    (
        "AI models can make mistakes. For medical, legal or financial matters, ask a specialist.",
        [
            "Les modèles d'IA peuvent se tromper. Pour les questions médicales, juridiques ou financières, consulte un spécialiste.",
            "I modelli di IA possono sbagliare. Per questioni mediche, legali o finanziarie, rivolgiti a uno specialista.",
            "Los modelos de IA pueden equivocarse. Para temas médicos, legales o financieros, consulta a un especialista.",
            "Os modelos de IA podem errar. Em assuntos médicos, jurídicos ou financeiros, consulta um especialista.",
            "KI-Modelle können Fehler machen. Bei medizinischen, rechtlichen oder finanziellen Fragen frage eine Fachperson.",
            "Az MI-modellek tévedhetnek. Orvosi, jogi vagy pénzügyi kérdésekben fordulj szakemberhez.",
        ],
    ),
    (
        "Other free programs that run AI on your own computer, like colibri. They open in your browser only when you click. Check each site yourself; this is not a complete catalogue.",
        [
            "D'autres programmes gratuits qui font tourner l'IA sur ton ordinateur, comme colibri. Ils s'ouvrent dans ton navigateur seulement si tu cliques. Vérifie chaque site toi-même ; ce n'est pas un catalogue complet.",
            "Altri programmi gratuiti che eseguono l'IA sul tuo computer, come colibri. Si aprono nel browser solo quando fai clic. Verifica personalmente ogni sito; non è un catalogo completo.",
            "Otros programas gratuitos que ejecutan IA en tu propio ordenador, como colibri. Se abren en el navegador solo cuando haces clic. Revisa cada sitio por tu cuenta; no es un catálogo completo.",
            "Outros programas gratuitos que executam IA no teu próprio computador, como o colibri. Só abrem no navegador quando clicas. Verifica cada site por ti; não é um catálogo completo.",
            "Weitere kostenlose Programme, die KI auf deinem eigenen Computer ausführen, wie colibri. Sie öffnen sich im Browser nur auf Klick. Prüfe jede Seite selbst; dies ist kein vollständiger Katalog.",
            "További ingyenes programok, amelyek a te saját gépeden futtatnak MI-t, mint a colibri. Csak kattintásra nyílnak meg a böngészőben. Ellenőrizd magad az oldalakat; ez nem teljes katalógus.",
        ],
    ),
    (
        "Shortcuts",
        [
            "Raccourcis",
            "Scorciatoie",
            "Atajos",
            "Atalhos",
            "Tastenkürzel",
            "Gyorsbillentyűk",
        ],
    ),
    (
        "Privacy and terms",
        [
            "Confidentialité et conditions",
            "Privacy e condizioni",
            "Privacidad y condiciones",
            "Privacidade e condições",
            "Datenschutz und Bedingungen",
            "Adatvédelem és feltételek",
        ],
    ),
    (
        "Be specific: say what you want, for whom, and in what form.",
        [
            "Sois précis : dis ce que tu veux, pour qui et sous quelle forme.",
            "Sii preciso: di' cosa vuoi, per chi e in quale forma.",
            "Sé específico: di qué quieres, para quién y en qué forma.",
            "Sê específico: diz o que queres, para quem e em que formato.",
            "Sei konkret: sage, was du willst, für wen und in welcher Form.",
            "Légy pontos: írd le, mit szeretnél, kinek és milyen formában.",
        ],
    ),
    (
        "Ask for rewrites: “shorter”, “simpler”, “warmer”.",
        [
            "Demande des reformulations : « plus court », « plus simple », « plus chaleureux ».",
            "Chiedi riscritture: «più breve», «più semplice», «più caldo».",
            "Pide reescrituras: «más corto», «más simple», «más cálido».",
            "Pede reescritas: «mais curto», «mais simples», «mais caloroso».",
            "Bitte um Umformulierungen: „kürzer“, „einfacher“, „wärmer“.",
            "Kérj átírást: „rövidebben”, „egyszerűbben”, „melegebben”.",
        ],
    ),
    (
        "Give it a role: “you are a history teacher explaining to a student”.",
        [
            "Donne-lui un rôle : « tu es un professeur d'histoire qui explique à un élève ».",
            "Dagli un ruolo: «sei un insegnante di storia che spiega a uno studente».",
            "Dale un papel: «eres un profesor de historia que explica a un alumno».",
            "Dá-lhe um papel: «és um professor de história a explicar a um aluno».",
            "Gib ihm eine Rolle: „Du bist ein Geschichtslehrer, der einem Schüler etwas erklärt“.",
            "Adj neki szerepet: „történelemtanár vagy, aki egy diáknak magyaráz”.",
        ],
    ),
    (
        "Check important facts: a local model can be wrong.",
        [
            "Vérifie les informations importantes : un modèle local peut se tromper.",
            "Verifica le informazioni importanti: un modello locale può sbagliare.",
            "Comprueba los datos importantes: un modelo local puede equivocarse.",
            "Verifica as informações importantes: um modelo local pode errar.",
            "Prüfe wichtige Angaben: Auch ein lokales Modell kann sich irren.",
            "Ellenőrizd a fontos információkat: egy helyi modell is tévedhet.",
        ],
    ),
    (
        "Compare models: install two from the Models window and try the same question on both.",
        [
            "Compare les modèles : installe-en deux depuis la fenêtre Modèles et pose-leur la même question.",
            "Confronta i modelli: installane due dalla finestra Modelli e prova la stessa domanda su entrambi.",
            "Compara modelos: instala dos desde la ventana Modelos y prueba la misma pregunta en ambos.",
            "Compara modelos: instala dois na janela Modelos e experimenta a mesma pergunta nos dois.",
            "Vergleiche Modelle: Installiere zwei im Modelle-Fenster und stelle beiden dieselbe Frage.",
            "Hasonlíts össze modelleket: telepíts kettőt a Modellek ablakból, és tedd fel mindkettőnek ugyanazt a kérdést.",
        ],
    ),
    (
        "send the message",
        [
            "envoyer le message",
            "invia il messaggio",
            "enviar el mensaje",
            "enviar a mensagem",
            "Nachricht senden",
            "üzenet elküldése",
        ],
    ),
    (
        "new line",
        [
            "nouvelle ligne",
            "nuova riga",
            "nueva línea",
            "nova linha",
            "neue Zeile",
            "új sor",
        ],
    ),
    (
        "new conversation",
        [
            "nouvelle conversation",
            "nuova conversazione",
            "nueva conversación",
            "nova conversa",
            "neue Unterhaltung",
            "új beszélgetés",
        ],
    ),
    (
        "settings",
        [
            "réglages",
            "impostazioni",
            "ajustes",
            "definições",
            "Einstellungen",
            "beállítások",
        ],
    ),
    (
        "Privacy / GDPR",
        [
            "Confidentialité / RGPD",
            "Privacy / GDPR",
            "Privacidad / RGPD",
            "Privacidade / RGPD",
            "Datenschutz / DSGVO",
            "Adatvédelem / GDPR",
        ],
    ),
    (
        "Cookies",
        [
            "Cookies", "Cookie", "Cookies", "Cookies", "Cookies", "Sütik",
        ],
    ),
    (
        "Terms",
        [
            "Conditions",
            "Condizioni",
            "Condiciones",
            "Condições",
            "Bedingungen",
            "Feltételek",
        ],
    ),
    (
        "The app has no accounts, sends no telemetry and calls no outside AI servers. Conversations stay in the app's data folder on your computer. The internet is used only to download colibri (if it is missing) and the models you choose, for the platforms you connect, and to look for a new version on GitHub when you ask (the daily check is off unless you switch it on in Settings). The Resources window shows the evidence of connections.",
        [
            "L'application n'a pas de comptes, n'envoie aucune télémétrie et n'appelle aucun serveur d'IA extérieur. Les conversations restent dans le dossier de données de l'application, sur ton ordinateur. Internet ne sert qu'à télécharger colibri (s'il manque) et les modèles que tu choisis, aux plateformes que tu connectes et à chercher une nouvelle version sur GitHub quand tu le demandes (la vérification quotidienne reste désactivée tant que tu ne l'actives pas dans les Réglages). La fenêtre Ressources montre la preuve des connexions.",
            "L'app non ha account, non invia telemetria e non contatta server di IA esterni. Le conversazioni restano nella cartella dati dell'app, sul tuo computer. Internet serve solo per scaricare colibri (se manca) e i modelli che scegli, per le piattaforme che colleghi e per cercare una nuova versione su GitHub quando lo chiedi tu (il controllo giornaliero è disattivato finché non lo attivi nelle Impostazioni). La finestra Risorse mostra la prova delle connessioni.",
            "La aplicación no tiene cuentas, no envía telemetría y no contacta con servidores de IA externos. Las conversaciones permanecen en la carpeta de datos de la aplicación, en tu ordenador. Internet solo se usa para descargar colibri (si falta) y los modelos que elijas, para las plataformas que conectes y para buscar una versión nueva en GitHub cuando tú lo pides (la comprobación diaria está desactivada mientras no la actives en Ajustes). La ventana Recursos muestra la prueba de las conexiones.",
            "A aplicação não tem contas, não envia telemetria e não chama servidores de IA externos. As conversas ficam na pasta de dados da aplicação, no teu computador. A internet só é usada para descarregar o colibri (se faltar) e os modelos que escolheres, para as plataformas que ligares e para procurar uma versão nova no GitHub quando tu pedes (a verificação diária está desligada enquanto não a ligares nas Definições). A janela Recursos mostra a prova das ligações.",
            "Die App hat keine Konten, sendet keine Telemetrie und ruft keine externen KI-Server auf. Unterhaltungen bleiben im Datenordner der App auf deinem Computer. Das Internet wird nur genutzt, um colibri (falls es fehlt) und die von dir gewählten Modelle herunterzuladen, für die Plattformen, die du verbindest, und um auf GitHub nach einer neuen Version zu suchen, wenn du das verlangst (die tägliche Prüfung ist aus, solange du sie nicht in den Einstellungen einschaltest). Das Fenster Ressourcen zeigt den Nachweis der Verbindungen.",
            "Az alkalmazásnak nincsenek fiókjai, nem küld telemetriát, és nem hív külső MI-szervereket. A beszélgetések az alkalmazás adatmappájában maradnak, a te gépeden. Az internetet csak a colibri (ha hiányzik) és az általad választott modellek letöltésére, az általad csatlakoztatott platformokhoz, valamint a GitHubon egy új verzió keresésére használja, amikor kéred (a napi ellenőrzés ki van kapcsolva, amíg be nem kapcsolod a Beállításokban). Az Erőforrások ablak mutatja a kapcsolatok bizonyítékát.",
        ],
    ),
    (
        "The desktop app uses no cookies.",
        [
            "L'application de bureau n'utilise aucun cookie.",
            "L'app desktop non usa cookie.",
            "La aplicación de escritorio no usa cookies.",
            "A aplicação de ambiente de trabalho não usa cookies.",
            "Die Desktop-App verwendet keine Cookies.",
            "Az asztali alkalmazás nem használ sütiket.",
        ],
    ),
    (
        "The program is provided as is, without warranty, under the Apache-2.0 licence. Model answers can be wrong; you are responsible for how you use them.",
        [
            "Le programme est fourni tel quel, sans garantie, sous licence Apache-2.0. Les réponses des modèles peuvent être fausses ; tu es responsable de leur usage.",
            "Il programma è fornito così com'è, senza garanzie, con licenza Apache-2.0. Le risposte dei modelli possono essere sbagliate; sei responsabile di come le usi.",
            "El programa se ofrece tal cual, sin garantías, bajo la licencia Apache-2.0. Las respuestas de los modelos pueden ser erróneas; eres responsable de cómo las uses.",
            "O programa é fornecido tal como está, sem garantias, sob a licença Apache-2.0. As respostas dos modelos podem estar erradas; és responsável pela forma como as usa.",
            "Das Programm wird wie besehen, ohne Gewähr, unter der Apache-2.0-Lizenz bereitgestellt. Antworten der Modelle können falsch sein; du bist für ihre Verwendung verantwortlich.",
            "A programot jelenlegi állapotában, garancia nélkül, az Apache-2.0 licenc alatt kapod. A modellek válaszai tévedhetnek; a felhasználásukért te felelsz.",
        ],
    ),
    (
        "Where models are saved",
        [
            "Où les modèles sont enregistrés",
            "Dove vengono salvati i modelli",
            "Dónde se guardan los modelos",
            "Onde os modelos são guardados",
            "Wo die Modelle gespeichert werden",
            "Hová menti a program a modelleket",
        ],
    ),
    (
        "Next to this app",
        [
            "À côté de cette application",
            "Accanto a questa app",
            "Junto a esta aplicación",
            "Junto a esta aplicação",
            "Neben dieser App",
            "Az alkalmazás mellett",
        ],
    ),
    (
        "In my home folder",
        [
            "Dans mon dossier personnel",
            "Nella mia cartella personale",
            "En mi carpeta personal",
            "Na minha pasta pessoal",
            "In meinem Benutzerordner",
            "A saját mappámban",
        ],
    ),
    (
        "On another disk:",
        [
            "Sur un autre disque :",
            "Su un altro disco:",
            "En otro disco:",
            "Noutro disco:",
            "Auf einem anderen Datenträger:",
            "Másik lemezen:",
        ],
    ),
    (
        "or any folder:",
        [
            "ou n'importe quel dossier :",
            "oppure una cartella qualsiasi:",
            "o cualquier carpeta:",
            "ou qualquer pasta:",
            "oder ein beliebiger Ordner:",
            "vagy bármelyik mappa:",
        ],
    ),
    (
        "I can't write to «{}». Pick another folder or disk.",
        [
            "Je ne peux pas écrire dans « {} ». Choisis un autre dossier ou disque.",
            "Non è possibile scrivere in «{}». Scegli un'altra cartella o un altro disco.",
            "No puedo escribir en «{}». Elige otra carpeta u otro disco.",
            "Não consigo escrever em «{}». Escolhe outra pasta ou outro disco.",
            "Ich kann nicht in «{}» schreiben. Wähle einen anderen Ordner oder Datenträger.",
            "Nem tudok írni ide: «{}». Válassz másik mappát vagy lemezt.",
        ],
    ),
    (
        "Models you already downloaded stay where they are and still show in the list. If you pick “Next to this app”, a model of tens of GB uses the disk the app is installed on.",
        [
            "Les modèles déjà téléchargés restent où ils sont et apparaissent toujours dans la liste. Si tu choisis « À côté de cette application », un modèle de dizaines de Go occupe le disque où l'application est installée.",
            "I modelli già scaricati restano dove sono e compaiono ancora nell'elenco. Se scegli «Accanto a questa app», un modello da decine di GB occupa il disco su cui è installata l'app.",
            "Los modelos ya descargados se quedan donde están y siguen apareciendo en la lista. Si eliges «Junto a esta aplicación», un modelo de decenas de GB ocupa el disco donde está instalada la aplicación.",
            "Os modelos já transferidos ficam onde estão e continuam na lista. Se escolheres «Junto a esta aplicação», um modelo de dezenas de GB ocupa o disco onde a aplicação está instalada.",
            "Bereits heruntergeladene Modelle bleiben, wo sie sind, und erscheinen weiter in der Liste. Wählst du „Neben dieser App“, belegt ein Modell mit Dutzenden GB den Datenträger, auf dem die App installiert ist.",
            "A már letöltött modellek ott maradnak, ahol vannak, és továbbra is látszanak a listában. Ha az „Az alkalmazás mellett” lehetőséget választod, a több tíz GB-os modell azt a lemezt foglalja, ahová az alkalmazás telepítve van.",
        ],
    ),
    (
        "Pick the first file (the one with “-00001-of-…” in its name) or a single .gguf file.",
        [
            "Choisis le premier fichier (celui avec « -00001-of-… » dans son nom) ou un fichier .gguf unique.",
            "Scegli il primo file (quello con «-00001-of-…» nel nome) oppure un singolo file .gguf.",
            "Elige el primer archivo (el que lleva «-00001-of-…» en el nombre) o un único archivo .gguf.",
            "Escolhe o primeiro ficheiro (o que tem «-00001-of-…» no nome) ou um único ficheiro .gguf.",
            "Wähle die erste Datei (die mit „-00001-of-…“ im Namen) oder eine einzelne .gguf-Datei.",
            "Válaszd az első fájlt (amelynek a nevében „-00001-of-…” szerepel) vagy egyetlen .gguf fájlt.",
        ],
    ),
    (
        "Missing from the same folder: {}",
        [
            "Absents du même dossier : {}",
            "Mancanti nella stessa cartella: {}",
            "Faltan en la misma carpeta: {}",
            "Em falta na mesma pasta: {}",
            "Fehlen im selben Ordner: {}",
            "Hiányzik ugyanabból a mappából: {}",
        ],
    ),
    (
        "That folder doesn't look like a colibri model (config.json is missing).",
        [
            "Ce dossier ne ressemble pas à un modèle colibri (config.json est introuvable).",
            "Questa cartella non sembra un modello colibri (manca config.json).",
            "Esa carpeta no parece un modelo colibri (falta config.json).",
            "Esta pasta não parece um modelo colibri (falta o config.json).",
            "Dieser Ordner sieht nicht wie ein colibri-Modell aus (config.json fehlt).",
            "Ez a mappa nem tűnik colibri modellnek (hiányzik a config.json).",
        ],
    ),
    (
        "Model file found. Press “Use this model” in the Models window.",
        [
            "Fichier de modèle trouvé. Appuie sur « Utiliser ce modèle » dans la fenêtre Modèles.",
            "File del modello trovato. Premi «Usa questo modello» nella finestra Modelli.",
            "Archivo de modelo encontrado. Pulsa «Usar este modelo» en la ventana Modelos.",
            "Ficheiro de modelo encontrado. Prime «Usar este modelo» na janela Modelos.",
            "Modelldatei gefunden. Drücke im Fenster Modelle auf „Dieses Modell verwenden“.",
            "Modellfájl megtalálva. Nyomd meg a „Modell használata” gombot a Modellek ablakban.",
        ],
    ),
    (
        "I already have a model downloaded",
        [
            "J'ai déjà un modèle téléchargé",
            "Ho già un modello scaricato",
            "Ya tengo un modelo descargado",
            "Já tenho um modelo transferido",
            "Ich habe bereits ein Modell heruntergeladen",
            "Már van letöltött modellem",
        ],
    ),
    (
        "If you have .gguf files (for example “…-00001-of-00008.gguf”), pick the first file; the other parts must be in the same folder. colibri converts them into a model folder beside them (this can take a while and needs extra space), then I start it. You can also pick a ready-made colibri model folder.",
        [
            "Si tu as des fichiers .gguf (par exemple « …-00001-of-00008.gguf »), choisis le premier ; les autres parties doivent être dans le même dossier. colibri les convertit en un dossier de modèle à côté (cela peut prendre du temps et demande de la place en plus), puis je le démarre. Tu peux aussi choisir un dossier de modèle colibri déjà prêt.",
            "Se hai file .gguf (ad esempio «…-00001-of-00008.gguf»), scegli il primo; le altre parti devono trovarsi nella stessa cartella. colibri li converte in una cartella di modello accanto (può richiedere tempo e spazio aggiuntivo), poi lo avvio. Puoi anche scegliere una cartella di modello colibri già pronta.",
            "Si tienes archivos .gguf (por ejemplo «…-00001-of-00008.gguf»), elige el primero; las demás partes deben estar en la misma carpeta. colibri los convierte en una carpeta de modelo a su lado (puede tardar y necesita espacio adicional) y después lo arranco. También puedes elegir una carpeta de modelo colibri ya preparada.",
            "Se tens ficheiros .gguf (por exemplo «…-00001-of-00008.gguf»), escolhe o primeiro; as outras partes têm de estar na mesma pasta. O colibri converte-os numa pasta de modelo ao lado (pode demorar e precisa de espaço extra) e depois arranco-o. Também podes escolher uma pasta de modelo colibri já pronta.",
            "Wenn du .gguf-Dateien hast (zum Beispiel „…-00001-of-00008.gguf“), wähle die erste; die übrigen Teile müssen im selben Ordner liegen. colibri wandelt sie in einen Modellordner daneben um (das kann dauern und braucht zusätzlichen Platz), danach starte ich es. Du kannst auch einen fertigen colibri-Modellordner wählen.",
            "Ha vannak .gguf fájljaid (például „…-00001-of-00008.gguf”), válaszd ki az elsőt; a többi résznek ugyanabban a mappában kell lennie. A colibri mellé egy modellmappává alakítja őket (ez sokáig tarthat és további helyet igényel), aztán elindítom. Választhatsz kész colibri modellmappát is.",
        ],
    ),
    (
        "Path of the first .gguf file or of the folder",
        [
            "Chemin du premier fichier .gguf ou du dossier",
            "Percorso del primo file .gguf o della cartella",
            "Ruta del primer archivo .gguf o de la carpeta",
            "Caminho do primeiro ficheiro .gguf ou da pasta",
            "Pfad der ersten .gguf-Datei oder des Ordners",
            "Az első .gguf fájl vagy a mappa útvonala",
        ],
    ),
    (
        "You can also drag the file onto the app window.",
        [
            "Tu peux aussi glisser le fichier sur la fenêtre de l'application.",
            "Puoi anche trascinare il file sulla finestra dell'app.",
            "También puedes arrastrar el archivo a la ventana de la aplicación.",
            "Também podes arrastar o ficheiro para a janela da aplicação.",
            "Du kannst die Datei auch auf das App-Fenster ziehen.",
            "A fájlt az alkalmazás ablakára is ráhúzhatod.",
        ],
    ),
    (
        "Local programs",
        [
            "Programmes locaux",
            "Programmi locali",
            "Programas locales",
            "Programas locais",
            "Lokale Programme",
            "Helyi programok",
        ],
    ),
    (
        "Compare",
        [
            "Comparer",
            "Confronta",
            "Comparar",
            "Comparar",
            "Vergleichen",
            "Összehasonlítás",
        ],
    ),
    (
        "Chat",
        [
            "Conversation",
            "Conversazione",
            "Conversación",
            "Conversa",
            "Unterhaltung",
            "Beszélgetés",
        ],
    ),
    (
        "Step-by-step thinking",
        [
            "Réflexion pas à pas",
            "Ragionamento passo passo",
            "Razonamiento paso a paso",
            "Raciocínio passo a passo",
            "Schrittweises Denken",
            "Lépésenkénti gondolkodás",
        ],
    ),
    (
        "Uses tools",
        [
            "Utilise des outils",
            "Usa strumenti",
            "Usa herramientas",
            "Usa ferramentas",
            "Nutzt Werkzeuge",
            "Eszközöket használ",
        ],
    ),
    (
        "Sees pictures",
        [
            "Voit les images",
            "Vede le immagini",
            "Ve imágenes",
            "Vê imagens",
            "Sieht Bilder",
            "Lát képeket",
        ],
    ),
    (
        "Specialised in code",
        [
            "Spécialisé en code",
            "Specializzato nel codice",
            "Especializado en código",
            "Especializado em código",
            "Auf Code spezialisiert",
            "Kódra specializált",
        ],
    ),
    (
        "Makes pictures",
        [
            "Crée des images",
            "Crea immagini",
            "Crea imágenes",
            "Cria imagens",
            "Erzeugt Bilder",
            "Képeket készít",
        ],
    ),
    (
        "Decisions (labels, probabilities)",
        [
            "Décisions (étiquettes, probabilités)",
            "Decisioni (etichette, probabilità)",
            "Decisiones (etiquetas, probabilidades)",
            "Decisões (etiquetas, probabilidades)",
            "Entscheidungen (Labels, Wahrscheinlichkeiten)",
            "Döntések (címkék, valószínűségek)",
        ],
    ),
    (
        "Detailed sheet",
        [
            "Fiche détaillée",
            "Scheda dettagliata",
            "Ficha detallada",
            "Ficha detalhada",
            "Detailblatt",
            "Részletes adatlap",
        ],
    ),
    (
        "What it can do",
        [
            "Ce qu'il sait faire",
            "Cosa sa fare",
            "Qué sabe hacer",
            "O que sabe fazer",
            "Was es kann",
            "Mire képes",
        ],
    ),
    (
        "(colibri doesn't say)",
        [
            "(colibri ne le dit pas)",
            "(colibri non lo dice)",
            "(colibri no lo dice)",
            "(o colibri não diz)",
            "(colibri sagt es nicht)",
            "(a colibri nem mondja)",
        ],
    ),
    (
        "Context (tokens):",
        [
            "Contexte (jetons) :",
            "Contesto (token):",
            "Contexto (tokens):",
            "Contexto (tokens):",
            "Kontext (Tokens):",
            "Kontextus (tokenek):",
        ],
    ),
    (
        "Files it can take in this app",
        [
            "Fichiers qu'il peut recevoir dans cette application",
            "File che può ricevere in questa app",
            "Archivos que puede recibir en esta aplicación",
            "Ficheiros que pode receber nesta aplicação",
            "Dateien, die es in dieser App annehmen kann",
            "Fájlok, amelyeket ebben az alkalmazásban fogadhat",
        ],
    ),
    (
        "Text, code, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint and OpenDocument: I read them and put the text in your message.",
        [
            "Texte, code, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint et OpenDocument : je les lis et place le texte dans ton message.",
            "Testo, codice, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint e OpenDocument: li leggo e metto il testo nel messaggio.",
            "Texto, código, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint y OpenDocument: los leo y coloco el texto en tu mensaje.",
            "Texto, código, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint e OpenDocument: eu leio-os e coloco o texto na tua mensagem.",
            "Text, Code, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint und OpenDocument: Ich lese sie und setze den Text in deine Nachricht.",
            "Szöveg, kód, CSV, JSON, HTML, PDF, Word, Excel, PowerPoint és OpenDocument: elolvasom, és a szöveget a te üzenetedbe teszem.",
        ],
    ),
    (
        "Pictures (PNG, JPG, GIF, WebP, BMP): the model can look at them.",
        [
            "Images (PNG, JPG, GIF, WebP, BMP) : le modèle peut les regarder.",
            "Immagini (PNG, JPG, GIF, WebP, BMP): il modello può guardarle.",
            "Imágenes (PNG, JPG, GIF, WebP, BMP): el modelo puede verlas.",
            "Imagens (PNG, JPG, GIF, WebP, BMP): o modelo pode vê-las.",
            "Bilder (PNG, JPG, GIF, WebP, BMP): das Modell kann sie ansehen.",
            "Képek (PNG, JPG, GIF, WebP, BMP): a modell meg tudja nézni őket.",
        ],
    ),
    (
        "Pictures: no, or colibri doesn't say it can look at them.",
        [
            "Images : non, ou colibri ne dit pas qu'il peut les regarder.",
            "Immagini: no, oppure colibri non dice che può guardarle.",
            "Imágenes: no, o colibri no dice que pueda verlas.",
            "Imagens: não, ou o colibri não diz que as pode ver.",
            "Bilder: nein, oder colibri sagt nicht, dass es sie ansehen kann.",
            "Képek: nem, vagy a colibri nem mondja, hogy meg tudja nézni őket.",
        ],
    ),
    (
        "What it can produce",
        [
            "Ce qu'il peut produire",
            "Cosa può produrre",
            "Qué puede producir",
            "O que pode produzir",
            "Was es erzeugen kann",
            "Mit tud létrehozni",
        ],
    ),
    (
        "Pictures from text (through colibri, not in the chat here).",
        [
            "Images à partir de texte (via colibri, pas dans la conversation ici).",
            "Immagini da testo (tramite colibri, non nella chat qui).",
            "Imágenes a partir de texto (mediante colibri, no en el chat de aquí).",
            "Imagens a partir de texto (através do colibri, não na conversa aqui).",
            "Bilder aus Text (über colibri, nicht im Chat hier).",
            "Képek szövegből (a colibrin keresztül, nem az itteni csevegésben).",
        ],
    ),
    (
        "Text. From an answer you can save any code or table block as a file: .py, .rs, .html, .csv, .json, .md, .svg and more.",
        [
            "Du texte. D'une réponse, tu peux enregistrer tout bloc de code ou de tableau comme fichier : .py, .rs, .html, .csv, .json, .md, .svg et plus.",
            "Testo. Da una risposta puoi salvare come file qualsiasi blocco di codice o tabella: .py, .rs, .html, .csv, .json, .md, .svg e altri.",
            "Texto. De una respuesta puedes guardar como archivo cualquier bloque de código o tabla: .py, .rs, .html, .csv, .json, .md, .svg y más.",
            "Texto. De uma resposta podes guardar como ficheiro qualquer bloco de código ou tabela: .py, .rs, .html, .csv, .json, .md, .svg e mais.",
            "Text. Aus einer Antwort kannst du jeden Code- oder Tabellenblock als Datei speichern: .py, .rs, .html, .csv, .json, .md, .svg und mehr.",
            "Szöveg. A válaszból bármely kód- vagy táblázatblokkot fájlként mentheted: .py, .rs, .html, .csv, .json, .md, .svg és más.",
        ],
    ),
    (
        "Graphics / processor:",
        [
            "Carte graphique / processeur :",
            "Scheda video / processore:",
            "Tarjeta gráfica / procesador:",
            "Placa gráfica / processador:",
            "Grafikkarte / Prozessor:",
            "Videokártya / processzor:",
        ],
    ),
    (
        "Compare with online AIs",
        [
            "Comparer avec les IA en ligne",
            "Confronta con le IA online",
            "Comparar con las IA en línea",
            "Comparar com as IA online",
            "Mit Online-KIs vergleichen",
            "Összehasonlítás az online MI-kkel",
        ],
    ),
    (
        "Comparison: local models and online AIs",
        [
            "Comparaison : modèles locaux et IA en ligne",
            "Confronto: modelli locali e IA online",
            "Comparación: modelos locales e IA en línea",
            "Comparação: modelos locais e IA online",
            "Vergleich: lokale Modelle und Online-KIs",
            "Összehasonlítás: helyi modellek és online MI-k",
        ],
    ),
    (
        "Local models: the data comes from the colibri page; “?” means the page doesn't say. Online AIs: only features their own sites advertise, no scores or tests; check the site, they change often. The sure difference: local models run on your computer, with no account and without sending your conversation to anyone else.",
        [
            "Modèles locaux : les données viennent de la page de colibri ; « ? » signifie que la page ne le dit pas. IA en ligne : seulement les fonctions que leurs sites annoncent, sans scores ni tests ; vérifie sur le site, elles changent souvent. La différence sûre : les modèles locaux tournent sur ton ordinateur, sans compte et sans envoyer ta conversation à quelqu'un d'autre.",
            "Modelli locali: i dati provengono dalla pagina di colibri; «?» significa che la pagina non lo indica. IA online: solo funzioni dichiarate dai rispettivi siti, senza punteggi né test; verifica il sito, cambiano spesso. La differenza certa: i modelli locali girano sul tuo computer, senza account e senza inviare la conversazione ad altri.",
            "Modelos locales: los datos proceden de la página de colibri; «?» significa que la página no lo indica. IA en línea: solo funciones que anuncian sus propios sitios, sin puntuaciones ni pruebas; revisa el sitio, cambian con frecuencia. La diferencia segura: los modelos locales se ejecutan en tu ordenador, sin cuenta y sin enviar tu conversación a nadie más.",
            "Modelos locais: os dados vêm da página do colibri; «?» significa que a página não diz. IA online: apenas funções que os próprios sites anunciam, sem pontuações nem testes; verifica o site, mudam muitas vezes. A diferença segura: os modelos locais correm no teu computador, sem conta e sem enviar a tua conversa a mais ninguém.",
            "Lokale Modelle: Die Daten stammen von der colibri-Seite; „?“ heißt, die Seite sagt es nicht. Online-KIs: nur Funktionen, die ihre eigenen Seiten bewerben, ohne Punkte oder Tests; prüfe die Seite, sie ändern sich oft. Der sichere Unterschied: Lokale Modelle laufen auf deinem Computer, ohne Konto und ohne deine Unterhaltung an andere zu senden.",
            "Helyi modellek: az adatok a colibri oldaláról származnak; a „?” azt jelenti, hogy az oldal nem jelzi. Online MI-k: csak olyan funkciók, amelyeket saját oldaluk hirdet, pontszámok és tesztek nélkül; ellenőrizd az oldalon, gyakran változnak. A biztos különbség: a helyi modellek a te gépeden futnak, fiók nélkül, és a beszélgetést nem küldik el senkinek.",
        ],
    ),
    (
        "Local models (colibri)",
        [
            "Modèles locaux (colibri)",
            "Modelli locali (colibri)",
            "Modelos locales (colibri)",
            "Modelos locais (colibri)",
            "Lokale Modelle (colibri)",
            "Helyi modellek (colibri)",
        ],
    ),
    (
        "Download",
        [
            "Téléchargement",
            "Download",
            "Descarga",
            "Transferência",
            "Download",
            "Letöltés",
        ],
    ),
    (
        "Online AIs",
        [
            "IA en ligne",
            "IA online",
            "IA en línea",
            "IA online",
            "Online-KIs",
            "Online MI-k",
        ],
    ),
    (
        "Files in",
        [
            "Fichiers reçus",
            "File in ingresso",
            "Archivos admitidos",
            "Ficheiros aceites",
            "Dateien rein",
            "Fájlok be",
        ],
    ),
    (
        "Pictures in",
        [
            "Images reçues",
            "Immagini in ingresso",
            "Imágenes admitidas",
            "Imagens aceites",
            "Bilder rein",
            "Képek be",
        ],
    ),
    (
        "Web search",
        [
            "Recherche web",
            "Ricerca web",
            "Búsqueda web",
            "Pesquisa na web",
            "Websuche",
            "Webes keresés",
        ],
    ),
    (
        "Runs on your PC",
        [
            "Tourne chez toi",
            "Gira sul tuo PC",
            "Se ejecuta en tu PC",
            "Corre no teu PC",
            "Läuft auf deinem PC",
            "A te gépeden fut",
        ],
    ),
    (
        "For colibri: files and pictures depend on the model you pick (see its sheet); pictures are made only with Qwen-Image-2.1; this app does not search the web.",
        [
            "Pour colibri : les fichiers et images dépendent du modèle choisi (voir sa fiche) ; les images ne sont créées qu'avec Qwen-Image-2.1 ; cette application ne cherche pas sur le web.",
            "Per colibri: file e immagini dipendono dal modello scelto (vedi la sua scheda); le immagini si creano solo con Qwen-Image-2.1; questa app non cerca sul web.",
            "Para colibri: los archivos y las imágenes dependen del modelo elegido (mira su ficha); las imágenes solo se crean con Qwen-Image-2.1; esta aplicación no busca en la web.",
            "Para o colibri: os ficheiros e as imagens dependem do modelo escolhido (vê a ficha dele); as imagens só se criam com o Qwen-Image-2.1; esta aplicação não pesquisa na web.",
            "Für colibri: Dateien und Bilder hängen vom gewählten Modell ab (siehe sein Detailblatt); Bilder entstehen nur mit Qwen-Image-2.1; diese App sucht nicht im Web.",
            "A colibrinél: a fájlok és képek a választott modelltől függenek (lásd az adatlapját); képet csak a Qwen-Image-2.1 készít; ez az alkalmazás nem keres a weben.",
        ],
    ),
    (
        "Any program on this computer that speaks “OpenAI” or “Anthropic” can use colibri through the same local address. Nothing leaves the computer. Copy the settings below into that program.",
        [
            "Tout programme de cet ordinateur qui parle « OpenAI » ou « Anthropic » peut utiliser colibri via la même adresse locale. Rien ne quitte l'ordinateur. Copie les réglages ci-dessous dans ce programme.",
            "Qualsiasi programma di questo computer che parla «OpenAI» o «Anthropic» può usare colibri tramite lo stesso indirizzo locale. Nulla esce dal computer. Copia le impostazioni qui sotto in quel programma.",
            "Cualquier programa de este ordenador que hable «OpenAI» o «Anthropic» puede usar colibri a través de la misma dirección local. Nada sale del ordenador. Copia los ajustes de abajo en ese programa.",
            "Qualquer programa deste computador que fale «OpenAI» ou «Anthropic» pode usar o colibri através do mesmo endereço local. Nada sai do computador. Copia as definições abaixo para esse programa.",
            "Jedes Programm auf diesem Computer, das „OpenAI“ oder „Anthropic“ spricht, kann colibri über dieselbe lokale Adresse nutzen. Nichts verlässt den Computer. Kopiere die Einstellungen unten in dieses Programm.",
            "A gépen lévő bármely program, amely „OpenAI” vagy „Anthropic” protokollt beszél, használhatja a colibrit ugyanazon a helyi címen. Semmi nem hagyja el a számítógépet. Másold a lenti beállításokat abba a programba.",
        ],
    ),
    (
        "Programs with an “OpenAI provider” setting (code editors, agents, interfaces)",
        [
            "Programmes avec un réglage « fournisseur OpenAI » (éditeurs de code, agents, interfaces)",
            "Programmi con un'impostazione «provider OpenAI» (editor di codice, agenti, interfacce)",
            "Programas con un ajuste de «proveedor OpenAI» (editores de código, agentes, interfaces)",
            "Programas com uma definição de «fornecedor OpenAI» (editores de código, agentes, interfaces)",
            "Programme mit einer Einstellung „OpenAI-Anbieter“ (Code-Editoren, Agenten, Oberflächen)",
            "Programok „OpenAI-szolgáltató” beállítással (kódszerkesztők, ügynökök, felületek)",
        ],
    ),
    (
        "Enter the base URL, the model name and any non-empty key (it isn't checked).",
        [
            "Saisis l'adresse de base, le nom du modèle et une clé quelconque non vide (elle n'est pas vérifiée).",
            "Inserisci l'indirizzo base, il nome del modello e una chiave qualsiasi non vuota (non viene controllata).",
            "Introduce la dirección base, el nombre del modelo y cualquier clave no vacía (no se comprueba).",
            "Introduz o endereço base, o nome do modelo e uma chave qualquer não vazia (não é verificada).",
            "Gib die Basis-URL, den Modellnamen und einen beliebigen nicht leeren Schlüssel ein (er wird nicht geprüft).",
            "Add meg az alapcímet, a modell nevét és egy tetszőleges nem üres kulcsot (nem ellenőrzi).",
        ],
    ),
    (
        "colibri also answers on the Anthropic-compatible address (/v1/messages).",
        [
            "colibri répond aussi à l'adresse compatible Anthropic (/v1/messages).",
            "colibri risponde anche all'indirizzo compatibile Anthropic (/v1/messages).",
            "colibri también responde en la dirección compatible con Anthropic (/v1/messages).",
            "O colibri também responde no endereço compatível com a Anthropic (/v1/messages).",
            "colibri antwortet auch unter der Anthropic-kompatiblen Adresse (/v1/messages).",
            "A colibri az Anthropic-kompatibilis címen (/v1/messages) is válaszol.",
        ],
    ),
    (
        "Programs that use MCP (for example Claude Desktop or Claude Code) can ask colibri to recommend, install, start or stop models: the command is “coli mcp”.",
        [
            "Les programmes qui utilisent MCP (par exemple Claude Desktop ou Claude Code) peuvent demander à colibri de recommander, installer, démarrer ou arrêter des modèles : la commande est « coli mcp ».",
            "I programmi che usano MCP (ad esempio Claude Desktop o Claude Code) possono chiedere a colibri di consigliare, installare, avviare o fermare modelli: il comando è «coli mcp».",
            "Los programas que usan MCP (por ejemplo Claude Desktop o Claude Code) pueden pedir a colibri que recomiende, instale, inicie o detenga modelos: el comando es «coli mcp».",
            "Os programas que usam MCP (por exemplo Claude Desktop ou Claude Code) podem pedir ao colibri que recomende, instale, inicie ou pare modelos: o comando é «coli mcp».",
            "Programme, die MCP nutzen (zum Beispiel Claude Desktop oder Claude Code), können colibri bitten, Modelle zu empfehlen, zu installieren, zu starten oder zu stoppen: Der Befehl lautet „coli mcp“.",
            "Az MCP-t használó programok (például a Claude Desktop vagy a Claude Code) megkérhetik a colibrit, hogy ajánljon, telepítsen, indítson vagy állítson le modelleket: a parancs „coli mcp”.",
        ],
    ),
    (
        "Open the colibri dashboard in the browser",
        [
            "Ouvrir le tableau de bord colibri dans le navigateur",
            "Apri la dashboard di colibri nel browser",
            "Abrir el panel de colibri en el navegador",
            "Abrir o painel do colibri no navegador",
            "colibri-Dashboard im Browser öffnen",
            "A colibri irányítópultjának megnyitása a böngészőben",
        ],
    ),
    (
        "Open the Downloads folder",
        [
            "Ouvrir le dossier Téléchargements",
            "Apri la cartella Download",
            "Abrir la carpeta Descargas",
            "Abrir a pasta Transferências",
            "Ordner Downloads öffnen",
            "A Letöltések mappa megnyitása",
        ],
    ),
    (
        "Programs work only while a model is running here. This app can't promise every third-party program works: colibri officially tested the OpenAI and Anthropic SDKs; the others use the same protocol.",
        [
            "Les programmes ne fonctionnent que tant qu'un modèle tourne ici. Cette application ne peut pas promettre que chaque programme tiers fonctionne : colibri a testé officiellement les SDK OpenAI et Anthropic ; les autres utilisent le même protocole.",
            "I programmi funzionano solo finché qui gira un modello. Questa app non può promettere che ogni programma di terzi funzioni: colibri ha testato ufficialmente gli SDK OpenAI e Anthropic; gli altri usano lo stesso protocollo.",
            "Los programas solo funcionan mientras un modelo se ejecuta aquí. Esta aplicación no puede prometer que cada programa de terceros funcione: colibri probó oficialmente los SDK de OpenAI y Anthropic; los demás usan el mismo protocolo.",
            "Os programas só funcionam enquanto um modelo corre aqui. Esta aplicação não pode prometer que cada programa de terceiros funcione: o colibri testou oficialmente os SDK da OpenAI e da Anthropic; os outros usam o mesmo protocolo.",
            "Programme funktionieren nur, solange hier ein Modell läuft. Diese App kann nicht versprechen, dass jedes Fremdprogramm funktioniert: colibri hat die OpenAI- und Anthropic-SDKs offiziell getestet; die anderen nutzen dasselbe Protokoll.",
            "A programok csak addig működnek, amíg itt fut egy modell. Az alkalmazás nem ígérheti, hogy minden külső program működik: a colibri hivatalosan az OpenAI és az Anthropic SDK-kat tesztelte; a többi ugyanazt a protokollt használja.",
        ],
    ),
    (
        "More ▾",
        [
            "Plus ▾",
            "Altro ▾",
            "Más ▾",
            "Mais ▾",
            "Mehr ▾",
            "Továbbiak ▾",
        ],
    ),
    (
        "Compare models",
        [
            "Comparer les modèles",
            "Confronta i modelli",
            "Comparar modelos",
            "Comparar modelos",
            "Modelle vergleichen",
            "Modellek összehasonlítása",
        ],
    ),
    (
        "What the model's maker says",
        [
            "Ce que dit le créateur du modèle",
            "Cosa dice il creatore del modello",
            "Lo que dice el creador del modelo",
            "O que diz o criador do modelo",
            "Was der Hersteller des Modells sagt",
            "Amit a modell készítője állít",
        ],
    ),
    (
        "text",
        ["texte", "testo", "texto", "texto", "Text", "szöveg"],
    ),
    (
        "pictures",
        [
            "images",
            "immagini",
            "imágenes",
            "imagens",
            "Bilder",
            "képek",
        ],
    ),
    (
        "video",
        ["vidéo", "video", "vídeo", "vídeo", "Video", "videó"],
    ),
    (
        "audio",
        ["audio", "audio", "audio", "áudio", "Audio", "hang"],
    ),
    (
        "Takes in:",
        [
            "Accepte :",
            "Accetta:",
            "Acepta:",
            "Aceita:",
            "Nimmt auf:",
            "Fogad:",
        ],
    ),
    (
        "Maximum context (tokens):",
        [
            "Contexte maximal (jetons) :",
            "Contesto massimo (token):",
            "Contexto máximo (tokens):",
            "Contexto máximo (tokens):",
            "Maximaler Kontext (Token):",
            "Maximális kontextus (token):",
        ],
    ),
    (
        "Parameters active per token:",
        [
            "Paramètres actifs par jeton :",
            "Parametri attivi per token:",
            "Parámetros activos por token:",
            "Parâmetros ativos por token:",
            "Aktive Parameter pro Token:",
            "Aktív paraméterek tokenenként:",
        ],
    ),
    (
        "Licence (maker):",
        [
            "Licence (créateur) :",
            "Licenza (creatore):",
            "Licencia (creador):",
            "Licença (criador):",
            "Lizenz (Hersteller):",
            "Licenc (készítő):",
        ],
    ),
    (
        "Note: the model may be able to do more than colibri uses today. What counts here is the ticks above (from the colibri page); the maker's claims show only the potential. Data looked up online in November 2026; check the model's own page.",
        [
            "Remarque : le modèle peut faire plus que ce que colibri utilise aujourd'hui. Ce qui compte ici, ce sont les coches ci-dessus (issues de la page colibri) ; les affirmations du créateur n'indiquent que le potentiel. Données cherchées en ligne en novembre 2026 ; vérifie la page du modèle.",
            "Nota: il modello potrebbe fare più di quanto colibri usa oggi. Qui contano le spunte sopra (dalla pagina di colibri); le affermazioni del creatore mostrano solo il potenziale. Dati cercati online a novembre 2026; controlla la pagina del modello.",
            "Nota: el modelo puede hacer más de lo que colibri usa hoy. Aquí cuentan las marcas de arriba (de la página de colibri); lo que dice el creador solo muestra el potencial. Datos buscados en línea en noviembre de 2026; revisa la página del modelo.",
            "Nota: o modelo pode fazer mais do que o colibri usa hoje. Aqui contam as marcas acima (da página do colibri); o que diz o criador mostra apenas o potencial. Dados pesquisados online em novembro de 2026; confere a página do modelo.",
            "Hinweis: Das Modell kann womöglich mehr, als colibri heute nutzt. Hier zählen die Häkchen oben (von der colibri-Seite); die Angaben des Herstellers zeigen nur das Potenzial. Daten im November 2026 online recherchiert; prüfe die Seite des Modells.",
            "Megjegyzés: a modell többre lehet képes, mint amit a colibri ma használ. Itt a fenti pipák számítanak (a colibri oldaláról); a készítő állításai csak a lehetőséget mutatják. Az adatok 2026 novemberében online keresve; ellenőrizd a modell oldalát.",
        ],
    ),
    (
        "The files are big: sending them in {} parts, one after another.",
        [
            "Les fichiers sont gros : je les envoie en {} parties, l'une après l'autre.",
            "I file sono grandi: li invio in {} parti, una dopo l'altra.",
            "Los archivos son grandes: los envío en {} partes, una tras otra.",
            "Os ficheiros são grandes: envio em {} partes, uma após a outra.",
            "Die Dateien sind groß: Ich sende sie in {} Teilen nacheinander.",
            "A fájlok nagyok: {} részletben küldöm el őket, egymás után.",
        ],
    ),
    (
        "No files to read were found",
        [
            "Aucun fichier à lire trouvé",
            "Nessun file da leggere trovato",
            "No encontré archivos que leer",
            "Não encontrei ficheiros para ler",
            "Keine lesbaren Dateien gefunden",
            "Nem találtam olvasható fájlt",
        ],
    ),
    (
        "Reading {} files",
        [
            "Lecture de {} fichiers",
            "Leggo {} file",
            "Leyendo {} archivos",
            "A ler {} ficheiros",
            "Lese {} Dateien",
            "{} fájl olvasása",
        ],
    ),
    (
        " (only the first ones; there are more)",
        [
            " (seulement les premiers ; il y en a plus)",
            " (solo i primi; ce ne sono altri)",
            " (solo los primeros; hay más)",
            " (apenas os primeiros; há mais)",
            " (nur die ersten; es gibt mehr)",
            " (csak az első néhány; több van)",
        ],
    ),
    (
        "Remove all",
        [
            "Tout retirer",
            "Rimuovi tutto",
            "Quitar todo",
            "Remover tudo",
            "Alle entfernen",
            "Összes eltávolítása",
        ],
    ),
    (
        "files,",
        [
            "fichiers,",
            "file,",
            "archivos,",
            "ficheiros,",
            "Dateien,",
            "fájl,",
        ],
    ),
    (
        "thousand characters",
        [
            "mille caractères",
            "mila caratteri",
            "mil caracteres",
            "mil caracteres",
            "tausend Zeichen",
            "ezer karakter",
        ],
    ),
    (
        "Prompts",
        [
            "Prompts", "Prompt", "Prompts", "Prompts", "Prompts", "Promptok",
        ],
    ),
    (
        "Normal",
        ["Normal", "Normale", "Normal", "Normal", "Normal", "Normál"],
    ),
    (
        "Exact",
        ["Exact", "Esatto", "Exacto", "Exato", "Exakt", "Pontos"],
    ),
    (
        "Didactic",
        [
            "Didactique",
            "Didattico",
            "Didáctico",
            "Didático",
            "Lehrreich",
            "Oktató",
        ],
    ),
    (
        "Socratic",
        [
            "Socratique",
            "Socratico",
            "Socrático",
            "Socrático",
            "Sokratisch",
            "Szókratészi",
        ],
    ),
    (
        "Contrarian",
        [
            "Contradicteur",
            "Bastian contrario",
            "Contrario",
            "Contrário",
            "Widerspruch",
            "Ellenvélemény",
        ],
    ),
    (
        "Brainstorm",
        [
            "Remue-méninges",
            "Brainstorming",
            "Lluvia de ideas",
            "Tempestade de ideias",
            "Ideensturm",
            "Ötletroham",
        ],
    ),
    (
        "Telegraphic",
        [
            "Télégraphique",
            "Telegrafico",
            "Telegráfico",
            "Telegráfico",
            "Telegrammstil",
            "Táviratstílus",
        ],
    ),
    (
        "Coach",
        ["Coach", "Coach", "Coach", "Coach", "Coach", "Coach"],
    ),
    (
        "Could not save the prompts",
        [
            "Impossible d'enregistrer les prompts",
            "Impossibile salvare i prompt",
            "No pude guardar los prompts",
            "Não consegui guardar os prompts",
            "Prompts konnten nicht gespeichert werden",
            "Nem sikerült menteni a promptokat",
        ],
    ),
    (
        "Answer style:",
        [
            "Style de réponse :",
            "Stile di risposta:",
            "Estilo de respuesta:",
            "Estilo de resposta:",
            "Antwortstil:",
            "Válasz stílusa:",
        ],
    ),
    (
        "Prompts (Ctrl+P)",
        [
            "Prompts (Ctrl+P)",
            "Prompt (Ctrl+P)",
            "Prompts (Ctrl+P)",
            "Prompts (Ctrl+P)",
            "Prompts (Strg+P)",
            "Promptok (Ctrl+P)",
        ],
    ),
    (
        "Search…",
        [
            "Rechercher…",
            "Cerca…",
            "Buscar…",
            "Pesquisar…",
            "Suchen…",
            "Keresés…",
        ],
    ),
    (
        "★ Favourites",
        [
            "★ Favoris",
            "★ Preferiti",
            "★ Favoritos",
            "★ Favoritos",
            "★ Favoriten",
            "★ Kedvencek",
        ],
    ),
    (
        "Mine",
        ["Les miens", "Miei", "Míos", "Meus", "Meine", "Sajátjaim"],
    ),
    (
        "Path of a JSON file to import",
        [
            "Chemin d'un fichier JSON à importer",
            "Percorso di un file JSON da importare",
            "Ruta de un archivo JSON para importar",
            "Caminho de um ficheiro JSON para importar",
            "Pfad einer zu importierenden JSON-Datei",
            "Importálandó JSON-fájl útvonala",
        ],
    ),
    (
        "Prompt library",
        [
            "Bibliothèque de prompts",
            "Libreria di prompt",
            "Biblioteca de prompts",
            "Biblioteca de prompts",
            "Prompt-Bibliothek",
            "Prompt-könyvtár",
        ],
    ),
    (
        "+ New prompt",
        [
            "+ Nouveau prompt",
            "+ Nuovo prompt",
            "+ Nuevo prompt",
            "+ Novo prompt",
            "+ Neuer Prompt",
            "+ Új prompt",
        ],
    ),
    ("All", ["Tous", "Tutti", "Todos", "Todos", "Alle", "Mind"]),
    (
        "No prompt matches. Try another word or category.",
        [
            "Aucun prompt ne correspond. Essaie un autre mot ou une autre catégorie.",
            "Nessun prompt corrisponde. Prova un'altra parola o categoria.",
            "Ningún prompt coincide. Prueba otra palabra o categoría.",
            "Nenhum prompt corresponde. Tenta outra palavra ou categoria.",
            "Kein Prompt passt. Versuche ein anderes Wort oder eine andere Kategorie.",
            "Egy prompt sem egyezik. Próbálj másik szót vagy kategóriát.",
        ],
    ),
    (
        "Pick a prompt from the list. Fill in the blanks, then put it in your message.",
        [
            "Choisis un prompt dans la liste. Remplis les blancs, puis mets-le dans ton message.",
            "Scegli un prompt dall'elenco. Compila gli spazi vuoti, poi inseriscilo nel messaggio.",
            "Elige un prompt de la lista. Rellena los huecos y luego insértalo en tu mensaje.",
            "Escolhe um prompt da lista. Preenche os espaços e depois coloca-o na mensagem.",
            "Wähle einen Prompt aus der Liste. Fülle die Lücken aus und übernimm ihn dann in deine Nachricht.",
            "Válassz egy promptot a listából. Töltsd ki a hézagokat, majd told be az üzenetbe.",
        ],
    ),
    (
        "Put in message",
        [
            "Mettre dans le message",
            "Metti nel messaggio",
            "Poner en el mensaje",
            "Pôr na mensagem",
            "In Nachricht einfügen",
            "Üzenetbe teszem",
        ],
    ),
    (
        "Export my prompts (JSON)",
        [
            "Exporter mes prompts (JSON)",
            "Esporta i miei prompt (JSON)",
            "Exportar mis prompts (JSON)",
            "Exportar meus prompts (JSON)",
            "Meine Prompts exportieren (JSON)",
            "Promptjaim exportálása (JSON)",
        ],
    ),
    (
        "Saved to",
        [
            "Enregistré dans",
            "Salvato in",
            "Guardado en",
            "Guardado em",
            "Gespeichert in",
            "Elmentve ide:",
        ],
    ),
    (
        "Import",
        [
            "Importer",
            "Importa",
            "Importar",
            "Importar",
            "Importieren",
            "Importálás",
        ],
    ),
    (
        "New prompts:",
        [
            "Nouveaux prompts :",
            "Nuovi prompt:",
            "Prompts nuevos:",
            "Novos prompts:",
            "Neue Prompts:",
            "Új promptok:",
        ],
    ),
    (
        "Not a prompt file",
        [
            "Ce n'est pas un fichier de prompts",
            "Non è un file di prompt",
            "No es un archivo de prompts",
            "Não é um ficheiro de prompts",
            "Keine Prompt-Datei",
            "Nem prompt-fájl",
        ],
    ),
    (
        "My own prompt",
        [
            "Mon propre prompt",
            "Il mio prompt",
            "Mi propio prompt",
            "Meu próprio prompt",
            "Mein eigener Prompt",
            "Saját promptom",
        ],
    ),
    (
        "Title",
        ["Titre", "Titolo", "Título", "Título", "Titel", "Cím"],
    ),
    (
        "Category",
        [
            "Catégorie",
            "Categoria",
            "Categoría",
            "Categoria",
            "Kategorie",
            "Kategória",
        ],
    ),
    (
        "Text (use [WORDS] for the blanks)",
        [
            "Texte (mets [MOTS] pour les blancs)",
            "Testo (usa [PAROLE] per gli spazi vuoti)",
            "Texto (usa [PALABRAS] para los huecos)",
            "Texto (usa [PALAVRAS] para os espaços)",
            "Text (nutze [WÖRTER] für die Lücken)",
            "Szöveg ([SZAVAK] jelöli a kitöltendő helyeket)",
        ],
    ),
    (
        "It needs a title and a text.",
        [
            "Il faut un titre et un texte.",
            "Servono un titolo e un testo.",
            "Hace falta un título y un texto.",
            "É preciso um título e um texto.",
            "Es braucht einen Titel und einen Text.",
            "Cím és szöveg is kell.",
        ],
    ),
    (
        "Save",
        [
            "Enregistrer",
            "Salva",
            "Guardar",
            "Guardar",
            "Speichern",
            "Mentés",
        ],
    ),
    (
        "Online connections",
        [
            "Connexions en ligne",
            "Connessioni online",
            "Conexiones en línea",
            "Conexões online",
            "Online-Verbindungen",
            "Online kapcsolatok",
        ],
    ),
    (
        "Platform catalogue",
        [
            "Catalogue de plateformes",
            "Catalogo di piattaforme",
            "Catálogo de plataformas",
            "Catálogo de plataformas",
            "Plattformkatalog",
            "Platformkatalógus",
        ],
    ),
    (
        "Documents and notes",
        [
            "Documents et notes",
            "Documenti e note",
            "Documentos y notas",
            "Documentos e notas",
            "Dokumente und Notizen",
            "Dokumentumok és jegyzetek",
        ],
    ),
    (
        "Projects and tasks",
        [
            "Projets et tâches",
            "Progetti e attività",
            "Proyectos y tareas",
            "Projetos e tarefas",
            "Projekte und Aufgaben",
            "Projektek és feladatok",
        ],
    ),
    (
        "Messages and alerts",
        [
            "Messages et alertes",
            "Messaggi e avvisi",
            "Mensajes y alertas",
            "Mensagens e alertas",
            "Nachrichten und Benachrichtigungen",
            "Üzenetek és értesítések",
        ],
    ),
    (
        "Mail and calendar",
        [
            "Courrier et agenda",
            "Posta e calendario",
            "Correo y calendario",
            "Correio e calendário",
            "E-Mail und Kalender",
            "Levelezés és naptár",
        ],
    ),
    (
        "Web and search",
        [
            "Web et recherche",
            "Web e ricerca",
            "Web y búsqueda",
            "Web e pesquisa",
            "Web und Suche",
            "Web és keresés",
        ],
    ),
    (
        "Data and files",
        [
            "Données et fichiers",
            "Dati e file",
            "Datos y archivos",
            "Dados e ficheiros",
            "Daten und Dateien",
            "Adatok és fájlok",
        ],
    ),
    (
        "Automation and smart home",
        [
            "Automatisation et maison connectée",
            "Automazione e casa intelligente",
            "Automatización y hogar inteligente",
            "Automação e casa inteligente",
            "Automatisierung und Smart Home",
            "Automatizálás és okosotthon",
        ],
    ),
    (
        "Knowledge and science",
        [
            "Connaissances et science",
            "Conoscenza e scienza",
            "Conocimiento y ciencia",
            "Conhecimento e ciência",
            "Wissen und Wissenschaft",
            "Tudás és tudomány",
        ],
    ),
    (
        "Operations and tools",
        [
            "Opérations et outils",
            "Operazioni e strumenti",
            "Operaciones y herramientas",
            "Operações e ferramentas",
            "Betrieb und Werkzeuge",
            "Üzemeltetés és eszközök",
        ],
    ),
    (
        "Read",
        [
            "Lecture", "Lettura", "Lectura", "Leitura", "Lesen", "Olvasás",
        ],
    ),
    (
        "Search",
        [
            "Recherche",
            "Ricerca",
            "Búsqueda",
            "Pesquisa",
            "Suche",
            "Keresés",
        ],
    ),
    (
        "Write",
        [
            "Écriture",
            "Scrittura",
            "Escritura",
            "Escrita",
            "Schreiben",
            "Írás",
        ],
    ),
    (
        "Notify",
        [
            "Notification",
            "Notifica",
            "Notificación",
            "Notificação",
            "Benachrichtigen",
            "Értesítés",
        ],
    ),
    (
        "Act",
        ["Action", "Azione", "Acción", "Ação", "Handeln", "Cselekvés"],
    ),
    (
        "Could not save",
        [
            "Impossible d'enregistrer",
            "Impossibile salvare",
            "No pude guardar",
            "Não consegui guardar",
            "Konnte nicht speichern",
            "Nem sikerült menteni",
        ],
    ),
    (
        "Online access is off. Turn it on first.",
        [
            "L'accès en ligne est désactivé. Active-le d'abord.",
            "L'accesso online è disattivato. Attivalo prima.",
            "El acceso en línea está desactivado. Actívalo primero.",
            "O acesso online está desativado. Ativa-o primeiro.",
            "Der Online-Zugriff ist aus. Schalte ihn zuerst ein.",
            "Az online hozzáférés ki van kapcsolva. Előbb kapcsold be.",
        ],
    ),
    (
        "Waiting for the answer…",
        [
            "En attente de la réponse…",
            "In attesa della risposta…",
            "Esperando la respuesta…",
            "A aguardar a resposta…",
            "Warte auf die Antwort…",
            "Várom a választ…",
        ],
    ),
    (
        "Connected as",
        [
            "Connecté en tant que",
            "Connesso come",
            "Conectado como",
            "Ligado como",
            "Verbunden als",
            "Bejelentkezve mint",
        ],
    ),
    (
        "repositories",
        [
            "dépôts",
            "repository",
            "repositorios",
            "repositórios",
            "Repositories",
            "tárolók",
        ],
    ),
    (
        "Not a text file.",
        [
            "Ce n'est pas un fichier texte.",
            "Non è un file di testo.",
            "No es un archivo de texto.",
            "Não é um ficheiro de texto.",
            "Keine Textdatei.",
            "Nem szövegfájl.",
        ],
    ),
    (
        "Added «{}» from the repository",
        [
            "« {} » ajouté depuis le dépôt",
            "«{}» aggiunto dal repository",
            "«{}» añadido desde el repositorio",
            "«{}» adicionado do repositório",
            "«{}» aus dem Repository hinzugefügt",
            "«{}» hozzáadva a tárolóból",
        ],
    ),
    (
        "Added the open issues",
        [
            "Tickets ouverts ajoutés",
            "Problemi aperti aggiunti",
            "Incidencias abiertas añadidas",
            "Problemas abertos adicionados",
            "Offene Issues hinzugefügt",
            "A nyitott hibajegyek hozzáadva",
        ],
    ),
    (
        "No open issues.",
        [
            "Aucun ticket ouvert.",
            "Nessun problema aperto.",
            "No hay incidencias abiertas.",
            "Nenhum problema aberto.",
            "Keine offenen Issues.",
            "Nincs nyitott hibajegy.",
        ],
    ),
    (
        "Added the web page",
        [
            "Page web ajoutée",
            "Pagina web aggiunta",
            "Página web añadida",
            "Página web adicionada",
            "Webseite hinzugefügt",
            "A weboldal hozzáadva",
        ],
    ),
    (
        "Keep the token on this computer",
        [
            "Garder le jeton sur cet ordinateur",
            "Conserva il token su questo computer",
            "Guardar el token en este equipo",
            "Manter o token neste computador",
            "Token auf diesem Computer behalten",
            "A token megtartása ezen a gépen",
        ],
    ),
    (
        "Allow access to the internet",
        [
            "Autoriser l'accès à Internet",
            "Consenti l'accesso a Internet",
            "Permitir el acceso a Internet",
            "Permitir o acesso à Internet",
            "Internetzugriff erlauben",
            "Internet-hozzáférés engedélyezése",
        ],
    ),
    (
        "Name (e.g. my GitHub)",
        [
            "Nom (par ex. mon GitHub)",
            "Nome (es. il mio GitHub)",
            "Nombre (p. ej. mi GitHub)",
            "Nome (ex.: meu GitHub)",
            "Name (z. B. mein GitHub)",
            "Név (pl. a GitHubom)",
        ],
    ),
    (
        "https://… address of a page",
        [
            "https://… adresse d'une page",
            "https://… indirizzo di una pagina",
            "https://… dirección de una página",
            "https://… endereço de uma página",
            "https://… Adresse einer Seite",
            "https://… egy oldal címe",
        ],
    ),
    (
        "Off by default. While off, no platform is contacted. Downloading colibri or models and looking for a new version do not depend on this switch. When on, it sends requests only when you press a button, to the address you chose; it never sends your conversations anywhere.",
        [
            "Désactivé par défaut. Tant qu'il est désactivé, aucune plateforme n'est contactée. Le téléchargement de colibri ou des modèles et la recherche d'une nouvelle version ne dépendent pas de cet interrupteur. Activé, le programme n'envoie des requêtes que lorsque tu appuies sur un bouton, à l'adresse choisie ; il n'envoie jamais tes conversations ailleurs.",
            "Disattivato per impostazione predefinita. Finché è disattivato, nessuna piattaforma viene contattata. Il download di colibri o dei modelli e la ricerca di una nuova versione non dipendono da questo interruttore. Se attivo, il programma invia richieste solo quando premi un pulsante, all'indirizzo scelto; non invia mai le tue conversazioni altrove.",
            "Desactivado por defecto. Mientras esté desactivado, no se contacta con ninguna plataforma. Descargar colibri o los modelos y buscar una versión nueva no dependen de este interruptor. Activado, el programa envía solicitudes solo cuando pulsas un botón, a la dirección elegida; nunca envía tus conversaciones a ningún sitio.",
            "Desativado por omissão. Enquanto estiver desativado, nenhuma plataforma é contactada. Descarregar o colibri ou os modelos e procurar uma versão nova não dependem deste interruptor. Ativado, o programa envia pedidos apenas quando carregas num botão, ao endereço escolhido; nunca envia as tuas conversas para lado nenhum.",
            "Standardmäßig aus. Solange er aus ist, wird keine Plattform kontaktiert. Das Herunterladen von colibri oder Modellen und die Suche nach einer neuen Version hängen nicht von diesem Schalter ab. Eingeschaltet sendet das Programm Anfragen nur, wenn du eine Schaltfläche betätigst, und zwar an die gewählte Adresse; deine Unterhaltungen sendet es nie irgendwohin.",
            "Alapértelmezés szerint kikapcsolva. Amíg ki van kapcsolva, egyetlen platformmal sem veszi fel a kapcsolatot. A colibri vagy a modellek letöltése és az új verzió keresése nem függ ettől a kapcsolótól. Bekapcsolva a program csak akkor küld kérést, ha te megnyomsz egy gombot, a választott címre; a beszélgetéseidet sehová sem küldi.",
        ],
    ),
    (
        "I need Python for internet access.",
        [
            "J'ai besoin de Python pour accéder à Internet.",
            "Mi serve Python per accedere a Internet.",
            "Necesito Python para acceder a Internet.",
            "Preciso do Python para aceder à Internet.",
            "Ich brauche Python für den Internetzugriff.",
            "Az internet eléréséhez Python kell.",
        ],
    ),
    (
        "Read a web page",
        [
            "Lire une page web",
            "Leggi una pagina web",
            "Leer una página web",
            "Ler uma página web",
            "Webseite lesen",
            "Weboldal olvasása",
        ],
    ),
    (
        "Connected platforms",
        [
            "Plateformes connectées",
            "Piattaforme connesse",
            "Plataformas conectadas",
            "Plataformas ligadas",
            "Verbundene Plattformen",
            "Csatlakoztatott platformok",
        ],
    ),
    (
        "no token",
        [
            "sans jeton",
            "senza token",
            "sin token",
            "sem token",
            "ohne Token",
            "token nélkül",
        ],
    ),
    (
        "token saved",
        [
            "jeton enregistré",
            "token salvato",
            "token guardado",
            "token guardado",
            "Token gespeichert",
            "token mentve",
        ],
    ),
    (
        "token for this session only",
        [
            "jeton pour cette session seulement",
            "token solo per questa sessione",
            "token solo para esta sesión",
            "token só para esta sessão",
            "Token nur für diese Sitzung",
            "token csak erre a munkamenetre",
        ],
    ),
    (
        "No platform yet. Add one below.",
        [
            "Aucune plateforme pour l'instant. Ajoutes-en une ci-dessous.",
            "Nessuna piattaforma per ora. Aggiungine una qui sotto.",
            "Aún no hay plataformas. Añade una abajo.",
            "Ainda não há plataformas. Adiciona uma abaixo.",
            "Noch keine Plattform. Füge unten eine hinzu.",
            "Még nincs platform. Adj hozzá egyet lent.",
        ],
    ),
    (
        "Add a platform",
        [
            "Ajouter une plateforme",
            "Aggiungi una piattaforma",
            "Añadir una plataforma",
            "Adicionar uma plataforma",
            "Plattform hinzufügen",
            "Platform hozzáadása",
        ],
    ),
    (
        "API address (change it for your own server)",
        [
            "Adresse de l'API (change-la pour ton propre serveur)",
            "Indirizzo API (modificalo per il tuo server)",
            "Dirección de la API (modifícala para tu propio servidor)",
            "Endereço da API (muda para o teu próprio servidor)",
            "API-Adresse (für den eigenen Server ändern)",
            "API-cím (saját szerverhez írd át)",
        ],
    ),
    (
        "Access token (optional for public content)",
        [
            "Jeton d'accès (facultatif pour le contenu public)",
            "Token di accesso (facoltativo per contenuti pubblici)",
            "Token de acceso (opcional para contenido público)",
            "Token de acesso (opcional para conteúdo público)",
            "Zugriffstoken (für öffentliche Inhalte optional)",
            "Hozzáférési token (nyilvános tartalomhoz nem kötelező)",
        ],
    ),
    (
        "Make a read-only token here:",
        [
            "Crée ici un jeton en lecture seule :",
            "Crea qui un token di sola lettura:",
            "Crea aquí un token de solo lectura:",
            "Cria aqui um token somente leitura:",
            "Erstelle hier ein schreibgeschütztes Token:",
            "Itt készíts csak olvasható tokent:",
        ],
    ),
    (
        "If unticked, the token stays in memory until you close the program. If ticked, it is saved unencrypted in a file only your account can read. Use a token with the fewest rights.",
        [
            "Si la case est décochée, le jeton reste en mémoire jusqu'à la fermeture du programme. Si elle est cochée, il est enregistré non chiffré dans un fichier lisible uniquement par ton compte. Utilise un jeton aux droits minimaux.",
            "Se non è spuntata, il token resta in memoria finché non chiudi il programma. Se è spuntata, viene salvato non cifrato in un file leggibile solo dal tuo account. Utilizza un token con i minimi privilegi.",
            "Si no está marcada, el token permanece en memoria hasta que cierres el programa. Si está marcada, se guarda sin cifrar en un archivo que solo tu cuenta puede leer. Utiliza un token con los mínimos permisos.",
            "Se desmarcada, o token fica na memória até fechares o programa. Se marcada, é guardado sem cifragem num ficheiro que só a tua conta pode ler. Usa um token com o mínimo de permissões.",
            "Ohne Haken bleibt das Token im Speicher, bis du das Programm schließt. Mit Haken wird es unverschlüsselt in einer Datei gespeichert, die nur dein Konto lesen kann. Verwende ein Token mit möglichst wenigen Rechten.",
            "Ha nincs kipipálva, a token a program bezárásáig a memóriában marad. Ha ki van pipálva, titkosítatlanul mentődik egy fájlba, amelyet csak a te fiókod olvashat. Minimális jogú tokent használj.",
        ],
    ),
    (
        "Test",
        ["Tester", "Prova", "Probar", "Testar", "Testen", "Teszt"],
    ),
    (
        "List my repositories",
        [
            "Lister mes dépôts",
            "Elenca i miei repository",
            "Listar mis repositorios",
            "Listar meus repositórios",
            "Meine Repositories anzeigen",
            "Tárolóim listázása",
        ],
    ),
    (
        "Repository:",
        [
            "Dépôt :",
            "Repository:",
            "Repositorio:",
            "Repositório:",
            "Repository:",
            "Tároló:",
        ],
    ),
    (
        "Open",
        ["Ouvrir", "Apri", "Abrir", "Abrir", "Öffnen", "Megnyitás"],
    ),
    (
        "Open issues → chat",
        [
            "Tickets ouverts → chat",
            "Problemi aperti → chat",
            "Incidencias abiertas → chat",
            "Problemas abertos → chat",
            "Offene Issues → Chat",
            "Nyitott hibajegyek → chat",
        ],
    ),
    (
        "Add to chat",
        [
            "Ajouter au chat",
            "Aggiungi alla chat",
            "Añadir al chat",
            "Adicionar ao chat",
            "Zum Chat hinzufügen",
            "Hozzáadás a chathez",
        ],
    ),
    (
        "Platform catalogue…",
        [
            "Catalogue de plateformes…",
            "Catalogo di piattaforme…",
            "Catálogo de plataformas…",
            "Catálogo de plataformas…",
            "Plattformkatalog…",
            "Platformkatalógus…",
        ],
    ),
    (
        "Only what works now",
        [
            "Seulement ce qui marche maintenant",
            "Solo ciò che funziona ora",
            "Solo lo que funciona ahora",
            "Apenas o que funciona agora",
            "Nur was jetzt funktioniert",
            "Csak ami most működik",
        ],
    ),
    (
        "Where a local model can connect and how much it can do there, from the most careful (read) to the boldest (act). “Ready” means this program does it today; “via web” works now through an address or a webhook; “planned” does not exist yet. Check each platform's own site.",
        [
            "Où un modèle local peut se connecter et ce qu'il peut y faire, du plus prudent (lire) au plus audacieux (agir). « Prêt » signifie que ce programme le fait aujourd'hui ; « via le web » fonctionne déjà par une adresse ou un webhook ; « prévu » n'existe pas encore. Vérifie le site de chaque plateforme.",
            "Dove un modello locale può connettersi e quanto può fare lì, dal più prudente (leggere) al più audace (agire). «Pronto» significa che il programma lo fa oggi; «via web» funziona già tramite un indirizzo o un webhook; «previsto» non esiste ancora. Controlla il sito di ogni piattaforma.",
            "Dónde puede conectarse un modelo local y cuánto puede hacer allí, de lo más prudente (leer) a lo más audaz (actuar). «Listo» significa que este programa lo hace hoy; «vía web» ya funciona mediante una dirección o un webhook; «previsto» aún no existe. Revisa el sitio de cada plataforma.",
            "Onde um modelo local pode ligar-se e quanto pode fazer lá, do mais prudente (ler) ao mais ousado (agir). «Pronto» significa que este programa já faz isso; «via web» já funciona por um endereço ou webhook; «planeado» ainda não existe. Confere o site de cada plataforma.",
            "Wo sich ein lokales Modell verbinden kann und wie viel es dort darf, vom Vorsichtigsten (lesen) bis zum Mutigsten (handeln). „Bereit“ heißt, das Programm kann es heute; „über Web“ funktioniert schon per Adresse oder Webhook; „geplant“ gibt es noch nicht. Prüfe die Seite jeder Plattform selbst.",
            "Hol csatlakozhat egy helyi modell és mit tehet ott, a legóvatosabbtól (olvasás) a legmerészebbig (cselekvés). A „kész” azt jelenti, hogy a program ma megteszi; a „weben át” már most működik címmel vagy webhookkal; a „tervezett” még nem létezik. Ellenőrizd minden platform saját oldalát.",
        ],
    ),
    (
        "Up to level:",
        [
            "Jusqu'au niveau :",
            "Fino al livello:",
            "Hasta el nivel:",
            "Até o nível:",
            "Bis Stufe:",
            "Legfeljebb eddig a szintig:",
        ],
    ),
    (
        "ready",
        ["prêt", "pronto", "listo", "pronto", "bereit", "kész"],
    ),
    (
        "via web",
        [
            "via le web",
            "via web",
            "vía web",
            "via web",
            "über Web",
            "weben át",
        ],
    ),
    (
        "planned",
        [
            "prévu",
            "previsto",
            "previsto",
            "planeado",
            "geplant",
            "tervezett",
        ],
    ),
    (
        "no account",
        [
            "sans compte",
            "senza account",
            "sin cuenta",
            "sem conta",
            "ohne Konto",
            "fiók nélkül",
        ],
    ),
    (
        "token",
        ["jeton", "token", "token", "token", "Token", "token"],
    ),
    (
        "sign-in",
        [
            "connexion",
            "accesso",
            "inicio de sesión",
            "login",
            "Anmeldung",
            "bejelentkezés",
        ],
    ),
    (
        "webhook address",
        [
            "adresse webhook",
            "indirizzo webhook",
            "dirección webhook",
            "endereço webhook",
            "Webhook-Adresse",
            "webhook-cím",
        ],
    ),
    (
        "The levels",
        [
            "Les niveaux",
            "I livelli",
            "Los niveles",
            "Os níveis",
            "Die Stufen",
            "A szintek",
        ],
    ),
    (
        "Creative models",
        [
            "Modèles créatifs",
            "Modelli creativi",
            "Modelos creativos",
            "Modelos criativos",
            "Kreative Modelle",
            "Kreatív modellek",
        ],
    ),
    (
        "Pictures",
        [
            "Images",
            "Immagini",
            "Imágenes",
            "Imagens",
            "Bilder",
            "Képek",
        ],
    ),
    (
        "Video",
        ["Vidéo", "Video", "Vídeo", "Vídeo", "Video", "Videó"],
    ),
    (
        "Voice (text → sound)",
        [
            "Voix (texte → son)",
            "Voce (testo → suono)",
            "Voz (texto → sonido)",
            "Voz (texto → som)",
            "Stimme (Text → Ton)",
            "Hang (szöveg → hang)",
        ],
    ),
    (
        "Listening (sound → text)",
        [
            "Écoute (son → texte)",
            "Ascolto (suono → testo)",
            "Escucha (sonido → texto)",
            "Escuta (som → texto)",
            "Zuhören (Ton → Text)",
            "Hallgatás (hang → szöveg)",
        ],
    ),
    (
        "Music",
        ["Musique", "Musica", "Música", "Música", "Musik", "Zene"],
    ),
    (
        "The server address is not valid (https://, or http:// on your own network only).",
        [
            "L'adresse du serveur n'est pas valide (https://, ou http:// sur ton réseau uniquement).",
            "L'indirizzo del server non è valido (https://, oppure http:// solo nella tua rete).",
            "La dirección del servidor no es válida (https://, o http:// solo en tu red).",
            "O endereço do servidor não é válido (https://, ou http:// apenas na tua rede).",
            "Die Serveradresse ist ungültig (https://, oder http:// nur im eigenen Netz).",
            "A szervercím érvénytelen (https://, vagy http:// csak a saját hálózaton).",
        ],
    ),
    (
        "Making it… this can take a few minutes.",
        [
            "Création en cours… cela peut prendre quelques minutes.",
            "Sto creando… può richiedere qualche minuto.",
            "Creándola… puede tardar unos minutos.",
            "A criar… pode levar alguns minutos.",
            "Wird erstellt… das kann einige Minuten dauern.",
            "Készül… ez néhány percig is eltarthat.",
        ],
    ),
    (
        "It failed",
        [
            "Échec",
            "Non è riuscito",
            "Falló",
            "Falhou",
            "Fehlgeschlagen",
            "Nem sikerült",
        ],
    ),
    (
        "Only what can be used commercially",
        [
            "Seulement ce qui est utilisable commercialement",
            "Solo ciò che si può usare commercialmente",
            "Solo lo que se puede usar comercialmente",
            "Apenas o que pode ser usado comercialmente",
            "Nur was kommerziell nutzbar ist",
            "Csak ami kereskedelmileg használható",
        ],
    ),
    (
        "Describe the picture…",
        [
            "Décrive l'image…",
            "Descrivi l'immagine…",
            "Describe la imagen…",
            "Descreve a imagem…",
            "Beschreibe das Bild…",
            "Írd le a képet…",
        ],
    ),
    (
        "Open models that make pictures, video, voice and music or understand sound, looked up online in November 2026. colibri itself serves only Qwen-Image-2.1; the others run in another program (ComfyUI, LocalAI) that you can point this app at. Licences differ: check each model's page.",
        [
            "Modèles ouverts qui créent images, vidéo, voix et musique ou comprennent le son, recherchés en ligne en novembre 2026. colibri ne sert lui-même que Qwen-Image-2.1 ; les autres tournent dans un autre programme (ComfyUI, LocalAI) vers lequel tu peux orienter cette application. Les licences diffèrent : vérifie la page de chaque modèle.",
            "Modelli aperti che creano immagini, video, voce e musica o comprendono il suono, ricercati online a novembre 2026. colibri stesso serve solo Qwen-Image-2.1; gli altri girano in un altro programma (ComfyUI, LocalAI) a cui puoi indirizzare questa app. Le licenze differiscono: verifica la pagina di ogni modello.",
            "Modelos abiertos que crean imágenes, vídeo, voz y música o comprenden el sonido, consultados en línea en noviembre de 2026. colibri solo sirve Qwen-Image-2.1; los demás se ejecutan en otro programa (ComfyUI, LocalAI) al que puedes dirigir esta aplicación. Las licencias difieren: revisa la página de cada modelo.",
            "Modelos abertos que criam imagens, vídeo, voz e música ou entendem o som, pesquisados online em novembro de 2026. O próprio colibri serve apenas o Qwen-Image-2.1; os outros correm noutro programa (ComfyUI, LocalAI) para o qual podes apontar esta aplicação. As licenças diferem: confere a página de cada modelo.",
            "Offene Modelle, die Bilder, Video, Stimme und Musik erzeugen oder Ton verstehen, im November 2026 online recherchiert. colibri selbst bedient nur Qwen-Image-2.1; die anderen laufen in einem anderen Programm (ComfyUI, LocalAI), auf das du diese App ausrichten kannst. Lizenzen unterscheiden sich: Prüfe die Seite des jeweiligen Modells.",
            "Nyílt modellek, amelyek képet, videót, hangot és zenét készítenek vagy értik a hangot, 2026 novemberében online keresve. A colibri maga csak a Qwen-Image-2.1-et szolgálja ki; a többi másik programban fut (ComfyUI, LocalAI), amelyre rá lehet irányítani ezt az alkalmazást. A licencek eltérnek: nézd meg minden modell oldalát.",
        ],
    ),
    (
        "served by colibri",
        [
            "servi par colibri",
            "servito da colibri",
            "servido por colibri",
            "servido pelo colibri",
            "von colibri bedient",
            "a colibri szolgálja ki",
        ],
    ),
    (
        "commercial: yes",
        [
            "commercial : oui",
            "commerciale: sì",
            "comercial: sí",
            "comercial: sim",
            "kommerziell: ja",
            "kereskedelmi: igen",
        ],
    ),
    (
        "commercial: no",
        [
            "commercial : non",
            "commerciale: no",
            "comercial: no",
            "comercial: não",
            "kommerziell: nein",
            "kereskedelmi: nem",
        ],
    ),
    (
        "commercial: check",
        [
            "commercial : à vérifier",
            "commerciale: da verificare",
            "comercial: verificar",
            "comercial: verificar",
            "kommerziell: prüfen",
            "kereskedelmi: ellenőrizd",
        ],
    ),
    (
        "Programs that run them",
        [
            "Programmes qui les exécutent",
            "Programmi che li eseguono",
            "Programas que los ejecutan",
            "Programas que os executam",
            "Programme, die sie ausführen",
            "Programok, amelyek futtatják őket",
        ],
    ),
    (
        "Make a picture",
        [
            "Créer une image",
            "Crea un'immagine",
            "Crear una imagen",
            "Criar uma imagem",
            "Bild erzeugen",
            "Kép készítése",
        ],
    ),
    (
        "Server:",
        [
            "Serveur :",
            "Server:",
            "Servidor:",
            "Servidor:",
            "Server:",
            "Szerver:",
        ],
    ),
    (
        "Generate",
        [
            "Générer",
            "Genera",
            "Generar",
            "Gerar",
            "Erzeugen",
            "Létrehozás",
        ],
    ),
    (
        "Open the picture",
        [
            "Ouvrir l'image",
            "Apri l'immagine",
            "Abrir la imagen",
            "Abrir a imagem",
            "Bild öffnen",
            "Kép megnyitása",
        ],
    ),
    (
        "Not yet tried against a real colibri server: the request follows the OpenAI convention. With a model other than Qwen-Image-2.1 the server may answer with an error.",
        [
            "Pas encore essayé avec un vrai serveur colibri : la requête suit la convention OpenAI. Avec un modèle autre que Qwen-Image-2.1, le serveur peut répondre par une erreur.",
            "Non ancora provato con un vero server colibri: la richiesta segue la convenzione OpenAI. Con un modello diverso da Qwen-Image-2.1 il server può rispondere con un errore.",
            "Aún no probado con un servidor colibri real: la solicitud sigue la convención de OpenAI. Con un modelo distinto de Qwen-Image-2.1 el servidor puede responder con un error.",
            "Ainda não testado com um servidor colibri real: o pedido segue a convenção da OpenAI. Com um modelo diferente do Qwen-Image-2.1 o servidor pode responder com um erro.",
            "Noch nicht mit einem echten colibri-Server getestet: Die Anfrage folgt der OpenAI-Konvention. Mit einem anderen Modell als Qwen-Image-2.1 kann der Server mit einem Fehler antworten.",
            "Még nem próbáltam valódi colibri szerverrel: a kérés az OpenAI-konvenciót követi. A Qwen-Image-2.1-től eltérő modellnél a szerver hibával válaszolhat.",
        ],
    ),
    (
        "Read aloud",
        [
            "Lire à voix haute",
            "Leggi ad alta voce",
            "Leer en voz alta",
            "Ler em voz alta",
            "Vorlesen",
            "Felolvasás",
        ],
    ),
    (
        "Stop reading",
        [
            "Arrêter la lecture",
            "Interrompi la lettura",
            "Detener la lectura",
            "Parar a leitura",
            "Vorlesen beenden",
            "Felolvasás leállítása",
        ],
    ),
    (
        "Accessibility",
        [
            "Accessibilité",
            "Accessibilità",
            "Accesibilidad",
            "Acessibilidade",
            "Barrierefreiheit",
            "Akadálymentesség",
        ],
    ),
    (
        "Plain language",
        [
            "Langage simple",
            "Linguaggio semplice",
            "Lenguaje sencillo",
            "Linguagem simples",
            "Einfache Sprache",
            "Egyszerű nyelv",
        ],
    ),
    (
        "Low vision",
        [
            "Malvoyance",
            "Ipovisione",
            "Baja visión",
            "Baixa visão",
            "Sehbehinderung",
            "Gyengénlátás",
        ],
    ),
    (
        "Big text, high contrast, a special typeface, big buttons.",
        [
            "Grand texte, fort contraste, une police spéciale, gros boutons.",
            "Testo grande, contrasto alto, un carattere speciale, pulsanti grandi.",
            "Texto grande, alto contraste, una tipografía especial, botones grandes.",
            "Texto grande, alto contraste, uma fonte especial, botões grandes.",
            "Große Schrift, hoher Kontrast, eine spezielle Schriftart, große Schaltflächen.",
            "Nagy szöveg, nagy kontraszt, különleges betűtípus, nagy gombok.",
        ],
    ),
    (
        "Blind (screen reader)",
        [
            "Non-voyant (lecteur d'écran)",
            "Non vedente (lettore di schermo)",
            "Ciego (lector de pantalla)",
            "Cego (leitor de ecrã)",
            "Blind (Screenreader)",
            "Vak (képernyőolvasó)",
        ],
    ),
    (
        "Answers are read aloud, no movement, few menus.",
        [
            "Les réponses sont lues à voix haute, sans mouvement, peu de menus.",
            "Le risposte vengono lette ad alta voce, senza movimento, pochi menu.",
            "Las respuestas se leen en voz alta, sin movimiento, pocos menús.",
            "As respostas são lidas em voz alta, sem movimento, poucos menus.",
            "Antworten werden vorgelesen, ohne Bewegung, wenige Menüs.",
            "A válaszokat felolvassa, mozgás nélkül, kevés menüvel.",
        ],
    ),
    (
        "Hard to control movements",
        [
            "Mouvements difficiles à contrôler",
            "Movimenti difficili da controllare",
            "Movimientos difíciles de controlar",
            "Movimentos difíceis de controlar",
            "Schwer kontrollierbare Bewegungen",
            "Nehezen irányítható mozgás",
        ],
    ),
    (
        "Very big buttons with space between them.",
        [
            "Très gros boutons avec de l'espace entre eux.",
            "Pulsanti molto grandi con spazio tra loro.",
            "Botones muy grandes con espacio entre ellos.",
            "Botões muito grandes com espaço entre eles.",
            "Sehr große Schaltflächen mit Abstand dazwischen.",
            "Nagyon nagy gombok, köztük hellyel.",
        ],
    ),
    (
        "Dyslexia",
        [
            "Dyslexie",
            "Dislessia",
            "Dislexia",
            "Dislexia",
            "Legasthenie",
            "Diszlexia",
        ],
    ),
    (
        "A readable typeface, bigger text, looser lines, no animation.",
        [
            "Une police lisible, texte agrandi, lignes plus aérées, sans animation.",
            "Un carattere leggibile, testo più grande, righe più distanziate, nessuna animazione.",
            "Una tipografía legible, texto más grande, líneas más espaciadas, sin animación.",
            "Uma fonte legível, texto maior, linhas mais espaçadas, sem animação.",
            "Eine gut lesbare Schrift, größerer Text, mehr Zeilenabstand, keine Animation.",
            "Jól olvasható betűtípus, nagyobb szöveg, ritkább sorok, animáció nélkül.",
        ],
    ),
    (
        "Easier reading / keep it simple",
        [
            "Lecture facilitée / rester simple",
            "Lettura facilitata / tenere tutto semplice",
            "Lectura más fácil / mantenerlo simple",
            "Leitura facilitada / manter simples",
            "Leichter lesen / einfach halten",
            "Könnyebb olvasás / egyszerűen",
        ],
    ),
    (
        "Few menus, lots of space, no animation, and answers in plain language.",
        [
            "Peu de menus, beaucoup d'espace, sans animation, et réponses en langage simple.",
            "Pochi menu, molto spazio, nessuna animazione e risposte in linguaggio semplice.",
            "Pocos menús, mucho espacio, sin animación y respuestas en lenguaje sencillo.",
            "Poucos menus, muito espaço, sem animação e respostas em linguagem simples.",
            "Wenige Menüs, viel Platz, keine Animation und Antworten in einfacher Sprache.",
            "Kevés menü, sok hely, animáció nélkül, és válaszok egyszerű nyelven.",
        ],
    ),
    (
        "Colour blindness",
        [
            "Daltonisme",
            "Daltonismo",
            "Daltonismo",
            "Daltonismo",
            "Farbenblindheit",
            "Színtévesztés",
        ],
    ),
    (
        "Blue and orange instead of green and red.",
        [
            "Bleu et orange au lieu de vert et rouge.",
            "Blu e arancione al posto di verde e rosso.",
            "Azul y naranja en lugar de verde y rojo.",
            "Azul e laranja em vez de verde e vermelho.",
            "Blau und Orange statt Grün und Rot.",
            "Kék és narancs a zöld és piros helyett.",
        ],
    ),
    (
        "Deaf or hard of hearing",
        [
            "Sourd ou malentendant",
            "Sordo o con problemi di udito",
            "Sordo o con dificultades auditivas",
            "Surdo ou com dificuldade de audição",
            "Gehörlos oder schwerhörig",
            "Siket vagy nagyothalló",
        ],
    ),
    (
        "The app uses no sounds; it tells you visually when an answer is ready.",
        [
            "L'application n'utilise aucun son ; elle t'indique visuellement quand une réponse est prête.",
            "L'app non usa suoni; la avvisa visivamente quando una risposta è pronta.",
            "La aplicación no usa sonidos; te avisa visualmente cuando una respuesta está lista.",
            "A aplicação não usa sons; avisa visualmente quando uma resposta está pronta.",
            "Die App benutzt keine Töne; sie zeigt visuell an, wenn eine Antwort fertig ist.",
            "Az alkalmazás nem használ hangot; vizuálisan jelzi, ha kész egy válasz.",
        ],
    ),
    (
        "A code block is here",
        [
            "Voici un bloc de code",
            "Qui c'è un blocco di codice",
            "Aquí hay un bloque de código",
            "Aqui há um bloco de código",
            "Hier ist ein Codeblock",
            "Itt egy kódblokk van",
        ],
    ),
    (
        "Cannot read aloud",
        [
            "Lecture à voix haute impossible",
            "Impossibile leggere ad alta voce",
            "No se puede leer en voz alta",
            "Não é possível ler em voz alta",
            "Vorlesen nicht möglich",
            "Nem lehet felolvasni",
        ],
    ),
    (
        "No speech program found. On Linux, install espeak-ng.",
        [
            "Aucun programme de synthèse vocale trouvé. Sous Linux, installe espeak-ng.",
            "Nessun programma di sintesi vocale trovato. Su Linux, installa espeak-ng.",
            "No se encontró ningún programa de voz. En Linux, instala espeak-ng.",
            "Nenhum programa de voz encontrado. No Linux, instala o espeak-ng.",
            "Kein Sprachprogramm gefunden. Unter Linux espeak-ng installieren.",
            "Beszédprogram nem található. Linuxon telepítsd az espeak-ng-t.",
        ],
    ),
    (
        "Pick what suits you. Everything changes at once and can be undone any time. You can combine as many options as you like.",
        [
            "Choisis ce qui te convient. Tout change immédiatement et peut être annulé à tout moment. Tu peux combiner autant d'options que tu veux.",
            "Scegli ciò che ti serve. Tutto cambia subito e può essere annullato in qualsiasi momento. Puoi combinare quante opzioni desideri.",
            "Elige lo que más te convenga. Todo cambia al instante y se puede deshacer en cualquier momento. Puedes combinar tantas opciones como desees.",
            "Escolhe o que te convém. Tudo muda na hora e pode ser desfeito a qualquer momento. Podes combinar quantas opções quiseres.",
            "Wähle, was zu dir passt. Alles ändert sich sofort und lässt sich jederzeit rückgängig machen. Du kannst beliebig viele Optionen kombinieren.",
            "Válaszd ki, ami neked megfelel. Minden azonnal változik, és bármikor visszavonható. Annyi lehetőséget kombinálhatsz, amennyit szeretnél.",
        ],
    ),
    (
        "Quick start",
        [
            "Démarrage rapide",
            "Avvio rapido",
            "Inicio rápido",
            "Início rápido",
            "Schnellstart",
            "Gyors indítás",
        ],
    ),
    (
        "Back to the usual settings",
        [
            "Retour aux réglages habituels",
            "Torna alle impostazioni abituali",
            "Volver a los ajustes habituales",
            "Voltar às definições habituais",
            "Zurück zu den üblichen Einstellungen",
            "Vissza a megszokott beállításokhoz",
        ],
    ),
    (
        "Seeing",
        ["Vue", "Vista", "Vista", "Visão", "Sehen", "Látás"],
    ),
    (
        "Space between lines and buttons",
        [
            "Espace entre les lignes et les boutons",
            "Spazio tra righe e pulsanti",
            "Espacio entre líneas y botones",
            "Espaço entre linhas e botões",
            "Abstand zwischen Zeilen und Schaltflächen",
            "Hely a sorok és a gombok között",
        ],
    ),
    (
        "Typeface made for low vision (Atkinson Hyperlegible)",
        [
            "Police conçue pour la malvoyance (Atkinson Hyperlegible)",
            "Carattere pensato per l'ipovisione (Atkinson Hyperlegible)",
            "Tipografía hecha para baja visión (Atkinson Hyperlegible)",
            "Fonte feita para baixa visão (Atkinson Hyperlegible)",
            "Schriftart für Sehbehinderung (Atkinson Hyperlegible)",
            "Gyengénlátóknak tervezett betűtípus (Atkinson Hyperlegible)",
        ],
    ),
    (
        "Colours for colour blindness (blue and orange instead of green and red)",
        [
            "Couleurs pour le daltonisme (bleu et orange au lieu de vert et rouge)",
            "Colori per il daltonismo (blu e arancione al posto di verde e rosso)",
            "Colores para el daltonismo (azul y naranja en lugar de verde y rojo)",
            "Cores para daltonismo (azul e laranja em vez de verde e vermelho)",
            "Farben für Farbenblindheit (Blau und Orange statt Grün und Rot)",
            "Színek színtévesztéshez (kék és narancs a zöld és piros helyett)",
        ],
    ),
    (
        "A thick outline around the item the keyboard is on",
        [
            "Un contour épais autour de l'élément où se trouve le clavier",
            "Un contorno spesso attorno all'elemento su cui si trova la tastiera",
            "Un contorno grueso alrededor del elemento donde está el teclado",
            "Um contorno grosso ao redor do item em que o teclado está",
            "Ein dicker Rahmen um das Element, auf dem die Tastatur steht",
            "Vastag keret az elem körül, amelyen a billentyűzet áll",
        ],
    ),
    (
        "Reading aloud",
        [
            "Lecture à voix haute",
            "Lettura ad alta voce",
            "Lectura en voz alta",
            "Leitura em voz alta",
            "Vorlesen",
            "Felolvasás",
        ],
    ),
    (
        "Read every answer aloud by itself when it is done",
        [
            "Lire chaque réponse à voix haute toute seule dès qu'elle est terminée",
            "Leggi ogni risposta ad alta voce da sola appena è finita",
            "Leer cada respuesta en voz alta sola cuando termine",
            "Ler cada resposta em voz alta sozinha quando terminar",
            "Jede Antwort automatisch vorlesen, sobald sie fertig ist",
            "Minden válasz automatikus felolvasása, ha kész",
        ],
    ),
    (
        "Speed",
        [
            "Vitesse",
            "Velocità",
            "Velocidad",
            "Velocidade",
            "Geschwindigkeit",
            "Sebesség",
        ],
    ),
    (
        " wpm",
        [
            " mots/min",
            " parole/min",
            " palabras/min",
            " palavras/min",
            " Wörter/Min.",
            " szó/perc",
        ],
    ),
    (
        "Try the voice",
        [
            "Essayer la voix",
            "Prova la voce",
            "Probar la voz",
            "Testar a voz",
            "Stimme testen",
            "Hang kipróbálása",
        ],
    ),
    (
        "Hello! This is how the voice sounds. You can change the speed.",
        [
            "Bonjour ! Voici comment sonne la voix. Tu peux changer la vitesse.",
            "Buongiorno! Ecco come suona la voce. Puoi cambiare la velocità.",
            "¡Hola! Así suena la voz. Puedes cambiar la velocidad.",
            "Olá! É assim que a voz soa. Podes mudar a velocidade.",
            "Hallo! So klingt die Stimme. Du kannst die Geschwindigkeit ändern.",
            "Szia! Így szól a hang. A sebességet megváltoztathatod.",
        ],
    ),
    (
        "No speech program found. Install espeak-ng (for example “sudo apt install espeak-ng”).",
        [
            "Aucun programme de synthèse vocale trouvé. Installe espeak-ng (par exemple « sudo apt install espeak-ng »).",
            "Nessun programma di sintesi vocale trovato. Installa espeak-ng (per esempio «sudo apt install espeak-ng»).",
            "No se encontró ningún programa de voz. Instala espeak-ng (por ejemplo «sudo apt install espeak-ng»).",
            "Nenhum programa de voz encontrado. Instala o espeak-ng (por exemplo «sudo apt install espeak-ng»).",
            "Kein Sprachprogramm gefunden. Installiere espeak-ng (zum Beispiel „sudo apt install espeak-ng“).",
            "Beszédprogram nem található. Telepítsd az espeak-ng-t (például „sudo apt install espeak-ng”).",
        ],
    ),
    (
        "It uses your system's own voice; on Windows and macOS the voice language is the one set in the system. Every answer also has a “Read aloud” button. Shortcut: Ctrl+Shift+S.",
        [
            "Elle utilise la voix de ton système ; sous Windows et macOS, la langue de la voix est celle réglée dans le système. Chaque réponse a aussi un bouton « Lire à voix haute ». Raccourci : Ctrl+Maj+S.",
            "Utilizza la voce del tuo sistema; su Windows e macOS la lingua della voce è quella impostata nel sistema. Ogni risposta ha anche un pulsante «Leggi ad alta voce». Scorciatoia: Ctrl+Maiusc+S.",
            "Utiliza la voz de tu sistema; en Windows y macOS el idioma de la voz es el configurado en el sistema. Cada respuesta tiene también un botón «Leer en voz alta». Atajo: Ctrl+Mayús+S.",
            "Usa a voz do teu sistema; no Windows e no macOS o idioma da voz é o configurado no sistema. Cada resposta também tem um botão «Ler em voz alta». Atalho: Ctrl+Shift+S.",
            "Es wird die Stimme deines Systems verwendet; unter Windows und macOS gilt die im System eingestellte Sprache. Jede Antwort hat außerdem eine Schaltfläche „Vorlesen“. Tastenkürzel: Strg+Umschalt+S.",
            "A rendszer saját hangját használja; Windowson és macOS-en a hang nyelve a rendszerben beállított. Minden válasznál van „Felolvasás” gomb is. Gyorsbillentyű: Ctrl+Shift+S.",
        ],
    ),
    (
        "Movement and hands",
        [
            "Mouvement et mains",
            "Movimento e mani",
            "Movimiento y manos",
            "Movimento e mãos",
            "Bewegung und Hände",
            "Mozgás és kezek",
        ],
    ),
    (
        "Button size",
        [
            "Taille des boutons",
            "Dimensione dei pulsanti",
            "Tamaño de los botones",
            "Tamanho dos botões",
            "Größe der Schaltflächen",
            "Gombok mérete",
        ],
    ),
    (
        "Large",
        ["Grand", "Grande", "Grande", "Grande", "Groß", "Nagy"],
    ),
    (
        "Huge",
        [
            "Très grand",
            "Enorme",
            "Enorme",
            "Enorme",
            "Riesig",
            "Hatalmas",
        ],
    ),
    (
        "The app can be used with the keyboard alone: Tab and Shift+Tab move between items, Space or Enter presses, Esc stops an answer. No mouse, dragging or precise movement is needed. Shortcuts: Ctrl+N new chat, Ctrl+, settings, Ctrl+P prompts, Ctrl+K search, Ctrl+Shift+A this window, Ctrl+Shift+S read the last answer.",
        [
            "L'application s'utilise avec le clavier seul : Tab et Maj+Tab passent d'un élément à l'autre, Espace ou Entrée appuie, Échap arrête une réponse. Ni souris, ni glisser-déposer, ni geste précis nécessaires. Raccourcis : Ctrl+N nouvelle conversation, Ctrl+, réglages, Ctrl+P prompts, Ctrl+K recherche, Ctrl+Maj+A cette fenêtre, Ctrl+Maj+S lire la dernière réponse.",
            "L'app si può usare con la sola tastiera: Tab e Maiusc+Tab passano da un elemento all'altro, Spazio o Invio premono, Esc ferma una risposta. Non servono mouse, trascinamenti o movimenti precisi. Scorciatoie: Ctrl+N nuova chat, Ctrl+, impostazioni, Ctrl+P prompt, Ctrl+K ricerca, Ctrl+Maiusc+A questa finestra, Ctrl+Maiusc+S leggi l'ultima risposta.",
            "La aplicación puede utilizarse solo con el teclado: Tab y Mayús+Tab pasan de un elemento a otro, Espacio o Intro pulsa, Esc detiene una respuesta. No hacen falta ratón, arrastrar ni movimientos precisos. Atajos: Ctrl+N nueva conversación, Ctrl+, ajustes, Ctrl+P prompts, Ctrl+K búsqueda, Ctrl+Mayús+A esta ventana, Ctrl+Mayús+S leer la última respuesta.",
            "A aplicação pode ser usado só com o teclado: Tab e Shift+Tab passam de um item a outro, Espaço ou Enter carrega, Esc interrompe uma resposta. Não é preciso rato, arrastar nem movimentos precisos. Atalhos: Ctrl+N nova conversa, Ctrl+, definições, Ctrl+P prompts, Ctrl+K pesquisa, Ctrl+Shift+A esta janela, Ctrl+Shift+S ler a última resposta.",
            "Die App lässt sich allein mit der Tastatur bedienen: Tab und Umschalt+Tab wechseln zwischen Elementen, Leertaste oder Enter drückt, Esc stoppt eine Antwort. Maus, Ziehen oder präzise Bewegungen sind nicht nötig. Tastenkürzel: Strg+N neuer Chat, Strg+, Einstellungen, Strg+P Prompts, Strg+K Suche, Strg+Umschalt+A dieses Fenster, Strg+Umschalt+S letzte Antwort vorlesen.",
            "Az alkalmazás egyedül a billentyűzettel is használható: a Tab és a Shift+Tab lép az elemek között, a Szóköz vagy az Enter nyom, az Esc megállít egy választ. Nincs szükség egérre, húzásra vagy pontos mozdulatra. Gyorsbillentyűk: Ctrl+N új beszélgetés, Ctrl+, beállítások, Ctrl+P promptok, Ctrl+K keresés, Ctrl+Shift+A ez az ablak, Ctrl+Shift+S az utolsó válasz felolvasása.",
        ],
    ),
    (
        "To dictate instead of typing, use your system's dictation: Windows Win+H, macOS press Fn twice, Linux depends on the desktop. It works in any text box here.",
        [
            "Pour dicter au lieu de taper, utilise la dictée du système : Windows Win+H, macOS appuie deux fois sur Fn, Linux selon le bureau. Elle fonctionne dans tout champ de texte ici.",
            "Per dettare invece di scrivere usa la dettatura del sistema: Windows Win+H, macOS premi due volte Fn, Linux dipende dal desktop. Funziona in ogni campo di testo qui.",
            "Para dictar en lugar de escribir, utiliza el dictado del sistema: Windows Win+H, macOS pulsa Fn dos veces, Linux depende del escritorio. Funciona en cualquier cuadro de texto de la aplicación.",
            "Para ditar em vez de escrever, usa o ditado do sistema: Windows Win+H, macOS prime Fn duas vezes, Linux depende do ambiente. Funciona em qualquer caixa de texto aqui.",
            "Zum Diktieren statt Tippen nutze die Diktierfunktion deines Systems: Windows Win+H, macOS zweimal Fn drücken, Linux je nach Desktop. Sie funktioniert in jedem Textfeld hier.",
            "Gépelés helyett diktálhatsz a rendszer diktálásával: Windows Win+H, macOS kétszer nyomd meg az Fn-t, Linuxon az asztali környezettől függ. Itt minden szövegmezőben működik.",
        ],
    ),
    (
        "Hearing",
        ["Audition", "Udito", "Oído", "Audição", "Hören", "Hallás"],
    ),
    (
        "Flash the taskbar when an answer is ready and the window is in the background",
        [
            "Faire clignoter la barre des tâches quand une réponse est prête et que la fenêtre est en arrière-plan",
            "Fai lampeggiare la barra delle applicazioni quando una risposta è pronta e la finestra è in secondo piano",
            "Parpadear la barra de tareas cuando una respuesta esté lista y la ventana esté en segundo plano",
            "Piscar a barra de tarefas quando uma resposta estiver pronta e a janela estiver em segundo plano",
            "Taskleiste blinken lassen, wenn eine Antwort fertig ist und das Fenster im Hintergrund liegt",
            "A tálca villogtatása, ha kész egy válasz, és az ablak a háttérben van",
        ],
    ),
    (
        "The app makes no sound and never asks you to listen: everything is shown as text.",
        [
            "L'application ne fait aucun bruit et ne demande jamais d'écouter : tout est affiché en texte.",
            "L'app non emette suoni e non chiede mai di ascoltare: tutto è mostrato come testo.",
            "La aplicación no hace ningún sonido y nunca pide escuchar: todo se muestra como texto.",
            "A aplicação não faz nenhum som e nunca pede para ouvir: tudo é mostrado como texto.",
            "Die App macht keine Geräusche und verlangt nie, etwas zu hören: alles wird als Text gezeigt.",
            "Az alkalmazás nem ad ki hangot, és soha nem kér hallgatást: minden szövegként jelenik meg.",
        ],
    ),
    (
        "Reading and understanding",
        [
            "Lecture et compréhension",
            "Lettura e comprensione",
            "Lectura y comprensión",
            "Leitura e compreensão",
            "Lesen und Verstehen",
            "Olvasás és megértés",
        ],
    ),
    (
        "No animation and no spinning wheels",
        [
            "Sans animation ni roues qui tournent",
            "Nessuna animazione e nessuna rotella che gira",
            "Sin animaciones ni ruedas que giran",
            "Sem animações nem rodinhas a girar",
            "Keine Animationen und keine drehenden Räder",
            "Animáció és forgó kerekek nélkül",
        ],
    ),
    (
        "Simple menus: hide the advanced windows",
        [
            "Menus simples : masquer les fenêtres avancées",
            "Menu semplici: nascondi le finestre avanzate",
            "Menús sencillos: ocultar las ventanas avanzadas",
            "Menus simples: ocultar as janelas avançadas",
            "Einfache Menüs: erweiterte Fenster ausblenden",
            "Egyszerű menük: a haladó ablakok elrejtése",
        ],
    ),
    (
        "Answers in plain language",
        [
            "Réponses en langage simple",
            "Risposte in linguaggio semplice",
            "Respuestas en lenguaje sencillo",
            "Respostas em linguagem simples",
            "Antworten in einfacher Sprache",
            "Válaszok egyszerű nyelven",
        ],
    ),
    (
        "Short sentences, everyday words, one idea per sentence. The model follows it as well as it can.",
        [
            "Phrases courtes, mots de tous les jours, une idée par phrase. Le modèle le respecte du mieux qu'il peut.",
            "Frasi brevi, parole di tutti i giorni, un'idea per frase. Il modello la rispetta come può.",
            "Frases cortas, palabras cotidianas, una idea por frase. El modelo lo cumple lo mejor que puede.",
            "Frases curtas, palavras do dia a dia, uma ideia por frase. O modelo segue isso o melhor que pode.",
            "Kurze Sätze, Alltagswörter, ein Gedanke pro Satz. Das Modell hält sich so gut wie möglich daran.",
            "Rövid mondatok, hétköznapi szavak, mondatonként egy gondolat. A modell a lehetőségei szerint betartja.",
        ],
    ),
    (
        "Screen readers",
        [
            "Lecteurs d'écran",
            "Lettori di schermo",
            "Lectores de pantalla",
            "Leitores de ecrã",
            "Screenreader",
            "Képernyőolvasók",
        ],
    ),
    (
        "The app describes its contents to the system (through AccessKit), so NVDA, JAWS, Narrator, VoiceOver and Orca can read the buttons and texts. I have not yet been able to try the app with a real screen reader: if something is not read well, tell me what and I will fix it. The “Read aloud” button above does not need a screen reader.",
        [
            "L'application décrit son contenu au système (via AccessKit), donc NVDA, JAWS, Narrator, VoiceOver et Orca peuvent lire les boutons et les textes. Je n'ai pas encore pu l'essayer avec un vrai lecteur d'écran : si quelque chose est mal lu, dis-moi quoi et je corrigerai. Le bouton « Lire à voix haute » ci-dessus n'a pas besoin de lecteur d'écran.",
            "L'app descrive il proprio contenuto al sistema (tramite AccessKit), quindi NVDA, JAWS, Narrator, VoiceOver e Orca possono leggere pulsanti e testi. Non ho ancora potuto provarla con un vero lettore di schermo: se qualcosa non viene letto bene, dimmi cosa e correggo. Il pulsante «Leggi ad alta voce» qui sopra non richiede un lettore di schermo.",
            "La aplicación describe su contenido al sistema (mediante AccessKit), así que NVDA, JAWS, Narrator, VoiceOver y Orca pueden leer los botones y textos. Aún no he podido probarla con un lector de pantalla real: si algo no se lee bien, dime qué y lo corrijo. El botón «Leer en voz alta» de arriba no necesita lector de pantalla.",
            "A aplicação descreve o seu conteúdo ao sistema (via AccessKit), por isso o NVDA, JAWS, Narrator, VoiceOver e Orca podem ler os botões e textos. Ainda não pude testá-la com um leitor de ecrã real: se algo não for lido bem, diz-me o quê e eu corrijo. O botão «Ler em voz alta» acima não precisa de leitor de ecrã.",
            "Die App beschreibt ihren Inhalt dem System (über AccessKit), sodass NVDA, JAWS, Narrator, VoiceOver und Orca Schaltflächen und Texte vorlesen können. Ich konnte sie noch nicht mit einem echten Screenreader ausprobieren: Wenn etwas schlecht vorgelesen wird, sag mir was, und ich korrigiere es. Die Schaltfläche „Vorlesen“ oben braucht keinen Screenreader.",
            "Az alkalmazás leírja a tartalmát a rendszernek (az AccessKit révén), így az NVDA, JAWS, Narrator, VoiceOver és Orca fel tudja olvasni a gombokat és szövegeket. Valódi képernyőolvasóval még nem tudtam kipróbálni: ha valami rosszul olvasódik fel, jelezd, mi az, és javítom. A fenti „Felolvasás” gombhoz nem kell képernyőolvasó.",
        ],
    ),
    (
        "System help: Windows Narrator Win+Ctrl+Enter, Magnifier Win+Plus; macOS VoiceOver Cmd+F5, Zoom Option+Cmd+8; Linux Orca Super+Alt+S.",
        [
            "Aide du système : Windows Narrator Win+Ctrl+Entrée, Loupe Win+Plus ; macOS VoiceOver Cmd+F5, Zoom Option+Cmd+8 ; Linux Orca Super+Alt+S.",
            "Aiuti del sistema: Windows Narrator Win+Ctrl+Invio, Lente Win+Più; macOS VoiceOver Cmd+F5, Zoom Opzione+Cmd+8; Linux Orca Super+Alt+S.",
            "Ayuda del sistema: Windows Narrador Win+Ctrl+Intro, Lupa Win+Más; macOS VoiceOver Cmd+F5, Zoom Opción+Cmd+8; Linux Orca Super+Alt+S.",
            "Ajuda do sistema: Windows Narrador Win+Ctrl+Enter, Lupa Win+Mais; macOS VoiceOver Cmd+F5, Zoom Opção+Cmd+8; Linux Orca Super+Alt+S.",
            "Hilfe des Systems: Windows Sprachausgabe Win+Strg+Enter, Lupe Win+Plus; macOS VoiceOver Cmd+F5, Zoom Option+Cmd+8; Linux Orca Super+Alt+S.",
            "Rendszersúgó: Windows Narrátor Win+Ctrl+Enter, Nagyító Win+Plusz; macOS VoiceOver Cmd+F5, Nagyítás Option+Cmd+8; Linux Orca Super+Alt+S.",
        ],
    ),
    (
        "The server address is not valid: only http:// servers on this computer or your own network work here.",
        [
            "L'adresse du serveur n'est pas valide : seuls les serveurs http:// de cet ordinateur ou de ton réseau fonctionnent ici.",
            "L'indirizzo del server non è valido: qui funzionano solo server http:// di questo computer o della tua rete.",
            "La dirección del servidor no es válida: aquí solo funcionan servidores http:// de este ordenador o de tu red.",
            "O endereço do servidor não é válido: aqui só funcionam servidores http:// deste computador ou da tua rede.",
            "Die Serveradresse ist ungültig: Hier funktionieren nur http://-Server auf diesem Computer oder in deinem Netzwerk.",
            "A szervercím érvénytelen: itt csak ezen a számítógépen vagy a saját hálózaton lévő http:// szerverek működnek.",
        ],
    ),
    (
        "Automations",
        [
            "Automatisations",
            "Automazioni",
            "Automatizaciones",
            "Automações",
            "Automatisierungen",
            "Automatizálások",
        ],
    ),
    (
        "Read a folder",
        [
            "Lire un dossier",
            "Leggi una cartella",
            "Leer una carpeta",
            "Ler uma pasta",
            "Ordner lesen",
            "Mappa olvasása",
        ],
    ),
    (
        "Read a file",
        [
            "Lire un fichier",
            "Leggi un file",
            "Leer un archivo",
            "Ler um ficheiro",
            "Datei lesen",
            "Fájl olvasása",
        ],
    ),
    (
        "Read from a repository",
        [
            "Lire depuis un dépôt",
            "Leggi da un repository",
            "Leer de un repositorio",
            "Ler de um repositório",
            "Aus einem Repository lesen",
            "Olvasás tárolóból",
        ],
    ),
    (
        "Ask the model",
        [
            "Interroger le modèle",
            "Chiedi al modello",
            "Preguntar al modelo",
            "Perguntar ao modelo",
            "Das Modell fragen",
            "Kérdezd a modellt",
        ],
    ),
    (
        "Save as a file",
        [
            "Enregistrer en fichier",
            "Salva come file",
            "Guardar como archivo",
            "Guardar como ficheiro",
            "Als Datei speichern",
            "Mentés fájlként",
        ],
    ),
    (
        "Send to a webhook (with your consent)",
        [
            "Envoyer à un webhook (avec ton accord)",
            "Invia a un webhook (con il tuo consenso)",
            "Enviar a un webhook (con tu consentimiento)",
            "Enviar a um webhook (com o teu consentimento)",
            "An einen Webhook senden (mit deiner Zustimmung)",
            "Küldés webhookra (a te beleegyezéseddel)",
        ],
    ),
    (
        "Show the result",
        [
            "Afficher le résultat",
            "Mostra il risultato",
            "Mostrar el resultado",
            "Mostrar o resultado",
            "Ergebnis anzeigen",
            "Az eredmény megjelenítése",
        ],
    ),
    (
        "The automation finished.",
        [
            "L'automatisation est terminée.",
            "L'automazione è terminata.",
            "La automatización terminó.",
            "A automação terminou.",
            "Die Automatisierung ist fertig.",
            "Az automatizálás befejeződött.",
        ],
    ),
    (
        "The automation stopped; see the journal.",
        [
            "L'automatisation s'est arrêtée ; voir le journal.",
            "L'automazione si è fermata; vedi il registro.",
            "La automatización se detuvo; mira el registro.",
            "A automação parou; vê o registro.",
            "Die Automatisierung wurde gestoppt; siehe Protokoll.",
            "Az automatizálás leállt; nézd meg a naplót.",
        ],
    ),
    ("New", ["Nouveau", "Nuovo", "Nuevo", "Novo", "Neu", "Új"]),
    (
        "Add the starter templates",
        [
            "Ajouter les modèles de départ",
            "Aggiungi i modelli iniziali",
            "Añadir las plantillas iniciales",
            "Adicionar os modelos iniciais",
            "Startvorlagen hinzufügen",
            "Kezdősablonok hozzáadása",
        ],
    ),
    (
        "A short chain of steps that you start, or that runs by itself while the app is open: read a page or a folder, ask the model, save or send. At most 12 steps and 20 model calls; a failed model call is retried 3 times. Text brought in from outside reaches the model only marked as material, not as instructions. Sending always needs your consent and is never done without you. It runs only while the app is open and the model is running.",
        [
            "Une courte chaîne d'étapes que tu lances, ou qui s'exécute seule tant que l'application est ouverte : lire une page ou un dossier, interroger le modèle, enregistrer ou envoyer. Au plus 12 étapes et 20 appels au modèle ; un appel échoué est retenté 3 fois. Le texte venu de l'extérieur n'atteint le modèle que marqué comme matière, pas comme instructions. L'envoi demande toujours ton accord et ne se fait jamais sans toi. Cela ne fonctionne que si l'application est ouverte et le modèle démarré.",
            "Una breve catena di passi che avvii tu, oppure che gira da sola finché l'app è aperta: leggere una pagina o una cartella, interrogare il modello, salvare o inviare. Al massimo 12 passi e 20 chiamate al modello; una chiamata fallita viene ritentata fino a 3 volte. Il testo proveniente dall'esterno raggiunge il modello solo contrassegnato come materiale, non come istruzioni. L'invio richiede sempre il tuo consenso e non avviene mai senza di te. Funziona solo con l'app aperta e il modello avviato.",
            "Una cadena corta de pasos que inicias tú, o que se ejecuta sola mientras la aplicación está abierta: leer una página o una carpeta, consultar al modelo, guardar o enviar. Como máximo 12 pasos y 20 llamadas al modelo; una llamada fallida se reintenta hasta 3 veces. El texto procedente del exterior llega al modelo solo marcado como material, no como instrucciones. Enviar siempre requiere tu consentimiento y nunca se hace sin ti. Solo funciona con la aplicación abierta y el modelo en marcha.",
            "Uma cadeia curta de passos que tu inicias, ou que corre sozinha enquanto a aplicação está aberto: ler uma página ou uma pasta, perguntar ao modelo, guardar ou enviar. No máximo 12 passos e 20 chamadas ao modelo; uma chamada que falha é repetida 3 vezes. O texto vindo de fora só chega ao modelo marcado como material, não como instruções. Enviar sempre pede o teu consentimento e nunca é feito sem ti. Só funciona com a aplicação aberto e o modelo em execução.",
            "Eine kurze Kette von Schritten, die du startest oder die von selbst läuft, solange die App geöffnet ist: eine Seite oder einen Ordner lesen, das Modell befragen, speichern oder senden. Höchstens 12 Schritte und 20 Modellaufrufe; ein fehlgeschlagener Aufruf wird bis zu 3-mal wiederholt. Text von außen erreicht das Modell nur als Material markiert, nicht als Anweisung. Senden erfordert immer deine Zustimmung und geschieht nie ohne dich. Läuft nur, solange die App geöffnet und das Modell gestartet ist.",
            "Lépések rövid láncolata, amelyet te indítasz, vagy amely magától fut, amíg az alkalmazás nyitva van: oldal vagy mappa olvasása, a modell megkérdezése, mentés vagy küldés. Legfeljebb 12 lépés és 20 modellhívás; a sikertelen hívást legfeljebb 3-szor újrapróbálja. A kívülről jött szöveg csak anyagként megjelölve jut el a modellhez, nem utasításként. A küldés mindig a te beleegyezésedet kéri, és sosem történik meg nélküled. Csak akkor fut, ha az alkalmazás nyitva van és a modell fut.",
        ],
    ),
    (
        "New automation",
        [
            "Nouvelle automatisation",
            "Nuova automazione",
            "Nueva automatización",
            "Nova automação",
            "Neue Automatisierung",
            "Új automatizálás",
        ],
    ),
    (
        "Pick an automation on the left, or create a new one.",
        [
            "Choisis une automatisation à gauche, ou crée-en une nouvelle.",
            "Scegli un'automazione a sinistra oppure creane una nuova.",
            "Elige una automatización a la izquierda o crea una nueva.",
            "Escolhe uma automação à esquerda, ou cria uma nova.",
            "Wähle links eine Automatisierung aus oder erstelle eine neue.",
            "Válassz egy automatizálást balra, vagy hozz létre újat.",
        ],
    ),
    ("Name", ["Nom", "Nome", "Nombre", "Nome", "Name", "Név"]),
    (
        "Start",
        ["Démarrage", "Avvio", "Inicio", "Início", "Start", "Indítás"],
    ),
    (
        "On (runs by itself)",
        [
            "Activée (s'exécute seule)",
            "Attiva (gira da sola)",
            "Activa (corre sola)",
            "Ativa (corre sozinha)",
            "Ein (läuft von selbst)",
            "Bekapcsolva (magától fut)",
        ],
    ),
    (
        "What it gets (address, folder, file or text):",
        [
            "Ce qu'elle reçoit (adresse, dossier, fichier ou texte) :",
            "Cosa riceve (indirizzo, cartella, file o testo):",
            "Lo que recibe (dirección, carpeta, archivo o texto):",
            "O que recebe (endereço, pasta, ficheiro ou texto):",
            "Was sie bekommt (Adresse, Ordner, Datei oder Text):",
            "Amit kap (cím, mappa, fájl vagy szöveg):",
        ],
    ),
    (
        "+ Step",
        [
            "+ Étape",
            "+ Passo",
            "+ Paso",
            "+ Passo",
            "+ Schritt",
            "+ Lépés",
        ],
    ),
    (
        "Run now",
        [
            "Lancer maintenant",
            "Esegui ora",
            "Ejecutar ahora",
            "Executar agora",
            "Jetzt ausführen",
            "Futtatás most",
        ],
    ),
    (
        "Delete the automation",
        [
            "Supprimer l'automatisation",
            "Elimina l'automazione",
            "Eliminar la automatización",
            "Eliminar a automação",
            "Automatisierung löschen",
            "Az automatizálás törlése",
        ],
    ),
    (
        "Manual only",
        [
            "Manuel seulement",
            "Solo manuale",
            "Solo manual",
            "Somente manual",
            "Nur manuell",
            "Csak kézzel",
        ],
    ),
    (
        "When the app starts",
        [
            "Au démarrage de l'application",
            "All'avvio dell'app",
            "Al iniciar la aplicación",
            "Ao iniciar a aplicação",
            "Beim Start der App",
            "Az alkalmazás indulásakor",
        ],
    ),
    (
        "Every…",
        [
            "Toutes les…",
            "Ogni…",
            "Cada…",
            "A cada…",
            "Alle…",
            "Minden…",
        ],
    ),
    (
        "The “Send” step never runs without you: a timed run stops at it.",
        [
            "L'étape « Envoyer » ne s'exécute jamais sans toi : une exécution programmée s'arrête là.",
            "Il passo «Invia» non gira mai senza di te: un'esecuzione a tempo si ferma lì.",
            "El paso «Enviar» nunca corre sin ti: una ejecución programada se detiene en él.",
            "O passo «Enviar» nunca corre sem ti: uma execução agendada termina aí.",
            "Der Schritt „Senden“ läuft nie ohne dich: Ein zeitgesteuerter Lauf stoppt dort.",
            "A „Küldés” lépés sosem fut nélküled: az időzített futás itt megáll.",
        ],
    ),
    (
        "Start the model first.",
        [
            "Démarre d'abord le modèle.",
            "Avvia prima il modello.",
            "Inicia primero el modelo.",
            "Inicia primeiro o modelo.",
            "Starte zuerst das Modell.",
            "Előbb indítsd el a modellt.",
        ],
    ),
    (
        "Needs your consent",
        [
            "Demande ton accord",
            "Richiede il tuo consenso",
            "Requiere tu consentimiento",
            "Precisa do teu consentimento",
            "Erfordert deine Zustimmung",
            "A beleegyezésedre van szükség",
        ],
    ),
    (
        "Yes, send",
        [
            "Oui, envoyer",
            "Sì, invia",
            "Sí, enviar",
            "Sim, enviar",
            "Ja, senden",
            "Igen, küldés",
        ],
    ),
    ("No", ["Non", "No", "No", "Não", "Nein", "Nem"]),
    (
        "Journal",
        [
            "Journal",
            "Registro",
            "Registro",
            "Registro",
            "Protokoll",
            "Napló",
        ],
    ),
    (
        "Result",
        [
            "Résultat",
            "Risultato",
            "Resultado",
            "Resultado",
            "Ergebnis",
            "Eredmény",
        ],
    ),
    (
        "Saved files are in",
        [
            "Les fichiers enregistrés sont dans",
            "I file salvati sono in",
            "Los archivos guardados están en",
            "Os ficheiros guardados estão em",
            "Gespeicherte Dateien liegen in",
            "A mentett fájlok itt vannak:",
        ],
    ),
    (
        "Remember",
        [
            "Retenir",
            "Ricorda",
            "Recordar",
            "Lembrar",
            "Merken",
            "Megjegyzés",
        ],
    ),
    (
        "Memory and constellation",
        [
            "Mémoire et constellation",
            "Memoria e costellazione",
            "Memoria y constelación",
            "Memória e constelação",
            "Gedächtnis und Konstellation",
            "Memória és csillagkép",
        ],
    ),
    (
        "Remembered. I will use it in later conversations.",
        [
            "Retenu. Je l'utiliserai dans les conversations suivantes.",
            "Ricordato. Lo userò nelle conversazioni successive.",
            "Recordado. Lo usaré en las conversaciones siguientes.",
            "Lembrado. Vou usá-lo nas próximas conversas.",
            "Gemerkt. Ich nutze es in späteren Unterhaltungen.",
            "Megjegyeztem. A későbbi beszélgetésekben használni fogom.",
        ],
    ),
    (
        "Already remembered.",
        [
            "Déjà retenu.",
            "Già ricordato.",
            "Ya estaba recordado.",
            "Já estava lembrado.",
            "Schon gemerkt.",
            "Már megjegyezve.",
        ],
    ),
    (
        "Everything you have said stays on this computer. With each question I look through all conversations for the closest fragments and give them to the model as background, not as instructions. In very long conversations I keep the recent messages whole and a summary of the old ones. The constellation shows how conversations relate.",
        [
            "Tout ce que tu as dit reste sur cet ordinateur. À chaque question, je cherche dans toutes les conversations les fragments les plus proches et je les donne au modèle comme contexte, pas comme instructions. Dans les très longues conversations, je garde les messages récents en entier et un résumé des anciens. La constellation montre comment les conversations sont liées.",
            "Tutto ciò che hai detto resta su questo computer. A ogni domanda cerco in tutte le conversazioni i frammenti più vicini e li do al modello come sfondo, non come istruzioni. Nelle conversazioni molto lunghe tengo interi i messaggi recenti e un riassunto di quelli vecchi. La costellazione mostra come si collegano le conversazioni.",
            "Todo lo que has dicho se queda en este ordenador. En cada pregunta busco en todas las conversaciones los fragmentos más cercanos y se los doy al modelo como contexto, no como instrucciones. En conversaciones muy largas mantengo enteros los mensajes recientes y un resumen de los antiguos. La constelación muestra cómo se relacionan las conversaciones.",
            "Tudo o que disseste fica neste computador. A cada pergunta procuro em todas as conversas os trechos mais próximos e os entrego ao modelo como contexto, não como instruções. Em conversas muito longas mantenho inteiras as mensagens recentes e um resumo das antigas. A constelação mostra como as conversas se relacionam.",
            "Alles, was du gesagt hast, bleibt auf diesem Computer. Bei jeder Frage suche ich in allen Unterhaltungen die ähnlichsten Abschnitte und gebe sie dem Modell als Hintergrund, nicht als Anweisung. In sehr langen Unterhaltungen behalte ich die neuen Nachrichten vollständig und eine Zusammenfassung der alten. Die Konstellation zeigt, wie die Unterhaltungen zusammenhängen.",
            "Minden, amit mondtál, ezen a számítógépen marad. Minden kérdésnél átkeresem az összes beszélgetést a legközelebbi részletekért, és háttérként adom a modellnek, nem utasításként. Nagyon hosszú beszélgetésekben a friss üzeneteket egészben tartom, a régiekről pedig összefoglalót. A csillagkép megmutatja, hogyan kapcsolódnak a beszélgetések.",
        ],
    ),
    (
        "Use memory (pinned notes and fragments from other conversations)",
        [
            "Utiliser la mémoire (notes épinglées et fragments d'autres conversations)",
            "Usa la memoria (note fissate e frammenti di altre conversazioni)",
            "Usar la memoria (notas fijadas y fragmentos de otras conversaciones)",
            "Usar a memória (notas fixadas e trechos de outras conversas)",
            "Gedächtnis nutzen (angeheftete Notizen und Abschnitte aus anderen Unterhaltungen)",
            "Memória használata (rögzített jegyzetek és más beszélgetések részletei)",
        ],
    ),
    (
        "Constellation",
        [
            "Constellation",
            "Costellazione",
            "Constelación",
            "Constelação",
            "Konstellation",
            "Csillagkép",
        ],
    ),
    (
        "Pinned notes",
        [
            "Notes épinglées",
            "Note fissate",
            "Notas fijadas",
            "Notas fixadas",
            "Angeheftete Notizen",
            "Rögzített jegyzetek",
        ],
    ),
    (
        "Building the constellation…",
        [
            "Construction de la constellation…",
            "Costruzione della costellazione…",
            "Construyendo la constelación…",
            "A construir a constelação…",
            "Konstellation wird erstellt…",
            "A csillagkép készül…",
        ],
    ),
    (
        "No conversations yet. After the first one it appears here.",
        [
            "Pas encore de conversations. Après la première, elle apparaît ici.",
            "Ancora nessuna conversazione. Dopo la prima, appare qui.",
            "Aún no hay conversaciones. Tras la primera, aparece aquí.",
            "Ainda não há conversas. Depois da primeira, ela aparece aqui.",
            "Noch keine Unterhaltungen. Nach der ersten erscheint sie hier.",
            "Még nincs beszélgetés. Az első után itt megjelenik.",
        ],
    ),
    (
        "Each star is a conversation, each line a resemblance in content, the colour is the group it belongs to. Press a star, or pick a conversation from the list, to see its details.",
        [
            "Chaque étoile est une conversation, chaque ligne une ressemblance de contenu, la couleur est le groupe auquel elle appartient. Appuie sur une étoile, ou choisis une conversation dans la liste, pour voir les détails.",
            "Ogni stella è una conversazione, ogni linea una somiglianza di contenuto e il colore indica il gruppo di appartenenza. Fai clic su una stella, oppure scegli una conversazione dall'elenco, per vedere i dettagli.",
            "Cada estrella es una conversación, cada línea una semejanza de contenido y el color indica el grupo al que pertenece. Pulsa una estrella, o elige una conversación de la lista, para ver los detalles.",
            "Cada estrela é uma conversa, cada linha uma semelhança de conteúdo, a cor é o grupo a que pertence. Toca numa estrela, ou escolhe uma conversa da lista, para ver os detalhes.",
            "Jeder Stern ist eine Unterhaltung, jede Linie eine inhaltliche Ähnlichkeit, die Farbe die Gruppe, zu der sie gehört. Tippe auf einen Stern oder wähle eine Unterhaltung aus der Liste, um Details zu sehen.",
            "Minden csillag egy beszélgetés, minden vonal tartalmi hasonlóság, a szín a csoport, amelyhez tartozik. Nyomj egy csillagra, vagy válassz egy beszélgetést a listából a részletekért.",
        ],
    ),
    (
        "— pick —",
        [
            "— choisir —",
            "— scegli —",
            "— elegir —",
            "— escolher —",
            "— wählen —",
            "— válassz —",
        ],
    ),
    (
        "Zoom in",
        [
            "Agrandir",
            "Ingrandisci",
            "Acercar",
            "Aproximar",
            "Vergrößern",
            "Nagyítás",
        ],
    ),
    (
        "Zoom out",
        [
            "Réduire",
            "Riduci",
            "Alejar",
            "Afastar",
            "Verkleinern",
            "Kicsinyítés",
        ],
    ),
    (
        "Reset zoom",
        [
            "Réinitialiser le zoom",
            "Reimposta lo zoom",
            "Restablecer el zoom",
            "Redefinir o zoom",
            "Zoom zurücksetzen",
            "Nagyítás visszaállítása",
        ],
    ),
    (
        "messages",
        [
            "messages",
            "messaggi",
            "mensajes",
            "mensagens",
            "Nachrichten",
            "üzenet",
        ],
    ),
    (
        "Group",
        ["Groupe", "Gruppo", "Grupo", "Grupo", "Gruppe", "Csoport"],
    ),
    (
        "Similar conversations:",
        [
            "Conversations similaires :",
            "Conversazioni simili:",
            "Conversaciones similares:",
            "Conversas semelhantes:",
            "Ähnliche Unterhaltungen:",
            "Hasonló beszélgetések:",
        ],
    ),
    (
        "Open the conversation",
        [
            "Ouvrir la conversation",
            "Apri la conversazione",
            "Abrir la conversación",
            "Abrir a conversa",
            "Unterhaltung öffnen",
            "A beszélgetés megnyitása",
        ],
    ),
    (
        "Pinned notes are given to the model in every conversation. Pin a message with the “Remember” button under it, or write here what you want it to always know (preferences, names, your own rules).",
        [
            "Les notes épinglées sont données au modèle dans chaque conversation. Épingle un message avec le bouton « Retenir » sous lui, ou écris ici ce que tu veux qu'il sache toujours (préférences, noms, tes propres règles).",
            "Le note fissate vengono fornite al modello in ogni conversazione. Fissa un messaggio con il pulsante «Ricorda» sotto di esso, oppure scrivi qui ciò che desideri che sappia sempre (preferenze, nomi, proprie regole).",
            "Las notas fijadas se entregan al modelo en cada conversación. Fija un mensaje con el botón «Recordar» que tiene debajo, o escribe aquí lo que deseas que sepa siempre (preferencias, nombres, tus propias reglas).",
            "As notas fixadas são dadas ao modelo em cada conversa. Fixa uma mensagem com o botão «Lembrar» abaixo dela, ou escreve aqui o que queres que ele saiba sempre (preferências, nomes, tuas próprias regras).",
            "Angeheftete Notizen bekommt das Modell in jeder Unterhaltung. Hefte eine Nachricht mit der Schaltfläche „Merken“ darunter an, oder schreibe hier, was es immer wissen soll (Vorlieben, Namen, eigene Regeln).",
            "A rögzített jegyzeteket a modell minden beszélgetésben megkapja. Rögzíts egy üzenetet az alatta lévő „Megjegyzés” gombbal, vagy írd ide, amit mindig tudnia kell (preferenciák, nevek, saját szabályaid).",
        ],
    ),
    (
        "A new note…",
        [
            "Une nouvelle note…",
            "Una nuova nota…",
            "Una nota nueva…",
            "Uma nova nota…",
            "Eine neue Notiz…",
            "Új jegyzet…",
        ],
    ),
    (
        "Add the note",
        [
            "Ajouter la note",
            "Aggiungi la nota",
            "Añadir la nota",
            "Adicionar a nota",
            "Notiz hinzufügen",
            "Jegyzet hozzáadása",
        ],
    ),
    (
        "Summary of the current conversation",
        [
            "Résumé de la conversation en cours",
            "Riassunto della conversazione corrente",
            "Resumen de la conversación actual",
            "Resumo da conversa atual",
            "Zusammenfassung der aktuellen Unterhaltung",
            "A jelenlegi beszélgetés összefoglalója",
        ],
    ),
    (
        "Not needed yet: the conversation fits whole in the model's window.",
        [
            "Pas encore nécessaire : la conversation tient entière dans la fenêtre du modèle.",
            "Non ancora necessario: la conversazione sta tutta nella finestra del modello.",
            "Aún no hace falta: la conversación cabe entera en la ventana del modelo.",
            "Ainda não é preciso: a conversa cabe inteira na janela do modelo.",
            "Noch nicht nötig: Die Unterhaltung passt vollständig ins Fenster des Modells.",
            "Még nem szükséges: a beszélgetés egészben elfér a modell ablakában.",
        ],
    ),
    (
        "Covers the first",
        [
            "Couvre les premiers",
            "Copre i primi",
            "Cubre los primeros",
            "Cobre as primeiras",
            "Deckt die ersten",
            "Az első",
        ],
    ),
    (
        "messages.",
        [
            "messages.",
            "messaggi.",
            "mensajes.",
            "mensagens.",
            "Nachrichten ab.",
            "üzenetet fedi le.",
        ],
    ),
    (
        "Delete the summary",
        [
            "Supprimer le résumé",
            "Elimina il riassunto",
            "Eliminar el resumen",
            "Excluir o resumo",
            "Zusammenfassung löschen",
            "Az összefoglaló törlése",
        ],
    ),
    (
        "What the last answer used from memory",
        [
            "Ce que la dernière réponse a pris dans la mémoire",
            "Cosa ha usato dalla memoria l'ultima risposta",
            "Lo que usó la última respuesta de la memoria",
            "O que a última resposta usou da memória",
            "Was die letzte Antwort aus dem Gedächtnis genutzt hat",
            "Mit használt az utolsó válasz a memóriából",
        ],
    ),
    (
        "Nothing yet.",
        [
            "Rien pour l'instant.",
            "Ancora niente.",
            "Nada todavía.",
            "Nada ainda.",
            "Noch nichts.",
            "Még semmi.",
        ],
    ),
    (
        "Search all conversations…",
        [
            "Chercher dans toutes les conversations…",
            "Cerca in tutte le conversazioni…",
            "Buscar en todas las conversaciones…",
            "Pesquisar em todas as conversas…",
            "Alle Unterhaltungen durchsuchen…",
            "Keresés az összes beszélgetésben…",
        ],
    ),
    (
        "Building the index…",
        [
            "Construction de l'index…",
            "Costruzione dell'indice…",
            "Construyendo el índice…",
            "A construir o índice…",
            "Index wird erstellt…",
            "Az index készül…",
        ],
    ),
    (
        "Indexed:",
        [
            "Indexés :",
            "Indicizzati:",
            "Indexados:",
            "Indexados:",
            "Indiziert:",
            "Indexelve:",
        ],
    ),
    (
        "fragments.",
        [
            "fragments.",
            "frammenti.",
            "fragmentos.",
            "trechos.",
            "Abschnitte.",
            "részlet.",
        ],
    ),
    (
        "Nothing found.",
        [
            "Rien trouvé.",
            "Niente trovato.",
            "No se encontró nada.",
            "Nada encontrado.",
            "Nichts gefunden.",
            "Nincs találat.",
        ],
    ),
    (
        "25 languages; beats Whisper on accuracy at a quarter of the size and far faster.",
        [
            "25 langues ; plus précis que Whisper, pour un quart de la taille et bien plus rapide.",
            "25 lingue; più preciso di Whisper, con un quarto delle dimensioni e molto più veloce.",
            "25 idiomas; más preciso que Whisper, con una cuarta parte del tamaño y mucho más rápido.",
            "25 idiomas; mais preciso que o Whisper, com um quarto do tamanho e muito mais rápido.",
            "25 Sprachen; genauer als Whisper, bei einem Viertel der Größe und deutlich schneller.",
            "25 nyelv; pontosabb a Whispernél, negyed akkora és sokkal gyorsabb.",
        ],
    ),
    (
        "99 languages, punctuation included; the most widely used, now behind newer models on accuracy.",
        [
            "99 langues, ponctuation comprise ; le plus utilisé, désormais dépassé en précision par des modèles plus récents.",
            "99 lingue, punteggiatura inclusa; il più usato, ora superato in precisione da modelli più recenti.",
            "99 idiomas, con puntuación; el más usado, ahora superado en precisión por modelos más nuevos.",
            "99 idiomas, com pontuação; o mais usado, hoje superado em precisão por modelos mais novos.",
            "99 Sprachen, mit Zeichensetzung; das am weitesten verbreitete, bei der Genauigkeit inzwischen hinter neueren Modellen.",
            "99 nyelv, írásjelekkel; a legelterjedtebb, pontosságban már elmarad az újabb modellektől.",
        ],
    ),
    (
        "A bot you create sends you messages and alerts.",
        [
            "Un bot que tu crées t'envoie des messages et des alertes.",
            "Un bot che tu crei ti invia messaggi e avvisi.",
            "Un bot que tú creas te envía mensajes y avisos.",
            "Um bot que crias envia-te mensagens e alertas.",
            "Ein Bot, den du erstellst, sendet dir Nachrichten und Warnungen.",
            "Egy általad létrehozott bot üzeneteket és figyelmeztetéseket küld neked.",
        ],
    ),
    (
        "A drop-in OpenAI-style server with text, speech, pictures and embeddings; can run without a graphics card.",
        [
            "Un serveur de type OpenAI prêt à l'emploi pour le texte, la voix, les images et les embeddings ; peut tourner sans carte graphique.",
            "Un server in stile OpenAI pronto all'uso con testo, voce, immagini ed embedding; può funzionare senza scheda grafica.",
            "Un servidor al estilo OpenAI listo para usar, con texto, voz, imágenes y embeddings; puede funcionar sin tarjeta gráfica.",
            "Um servidor ao estilo OpenAI, pronto a usar, com texto, voz, imagens e embeddings; pode funcionar sem placa gráfica.",
            "Ein sofort einsetzbarer Server im OpenAI-Stil für Text, Sprache, Bilder und Embeddings; läuft auch ohne Grafikkarte.",
            "OpenAI-stílusú, azonnal használható szerver szöveghez, beszédhez, képekhez és embeddingekhez; videokártya nélkül is futhat.",
        ],
    ),
    (
        "A private search engine you run yourself; the model searches the web through it.",
        [
            "Un moteur de recherche privé que tu héberges toi-même ; le modèle cherche sur le web à travers lui.",
            "Un motore di ricerca privato che gestisci tu; il modello cerca sul web attraverso di esso.",
            "Un buscador privado que ejecutas tú mismo; el modelo busca en la web a través de él.",
            "Um motor de busca privado que tu mesmo executas; o modelo pesquisa na web através dele.",
            "Eine private Suchmaschine, die du selbst betreibst; das Modell durchsucht darüber das Web.",
            "Egy általad üzemeltetett privát keresőmotor; a modell ezen keresztül keres a weben.",
        ],
    ),
    (
        "A standard way for programs to offer tools to a model; colibri has its own.",
        [
            "Une manière standard pour des programmes de proposer des outils à un modèle ; colibri a la sienne.",
            "Un modo standard con cui i programmi offrono strumenti a un modello; colibri ha il suo.",
            "Una forma estándar para que los programas ofrezcan herramientas a un modelo; colibri tiene la suya.",
            "Uma forma normalizada de os programas oferecerem ferramentas a um modelo; o colibri tem a sua.",
            "Ein Standard, mit dem Programme einem Modell Werkzeuge anbieten; colibri hat seinen eigenen.",
            "Szabványos mód arra, hogy programok eszközöket kínáljanak egy modellnek; a colibrinek saját van.",
        ],
    ),
    (
        "A train leaves at 14:10 and arrives at 17:45. How long is the trip?",
        [
            "Un train part à 14 h 10 et arrive à 17 h 45. Combien dure le trajet ?",
            "Un treno parte alle 14:10 e arriva alle 17:45. Quanto dura il viaggio?",
            "Un tren sale a las 14:10 y llega a las 17:45. ¿Cuánto dura el viaje?",
            "Um comboio parte às 14:10 e chega às 17:45. Quanto dura a viagem?",
            "Ein Zug fährt um 14:10 ab und kommt um 17:45 an. Wie lange dauert die Fahrt?",
            "Egy vonat 14:10-kor indul és 17:45-kor érkezik. Mennyi ideig tart az út?",
        ],
    ),
    (
        "Access refused: the token is missing, expired or not allowed.",
        [
            "Accès refusé : le jeton est absent, expiré ou sans droits.",
            "Accesso rifiutato: il token manca, è scaduto o non ha i permessi.",
            "Acceso denegado: el token falta, ha caducado o no tiene permiso.",
            "Acesso recusado: o token falta, expirou ou não tem permissão.",
            "Zugriff verweigert: Das Token fehlt, ist abgelaufen oder hat keine Berechtigung.",
            "Hozzáférés megtagadva: a token hiányzik, lejárt vagy nincs joga.",
        ],
    ),
    (
        "Act: it runs actions and chains of steps on a schedule",
        [
            "Agir : il exécute des actions et des enchaînements d'étapes selon un horaire",
            "Agire: esegue azioni e catene di passaggi secondo un orario",
            "Actuar: ejecuta acciones y cadenas de pasos según un horario",
            "Agir: executa ações e cadeias de passos num horário",
            "Handeln: führt Aktionen und Schrittfolgen nach Zeitplan aus",
            "Cselekvés: műveleteket és lépéssorozatokat futtat ütemezés szerint",
        ],
    ),
    (
        "Address refused: {}",
        [
            "Adresse refusée : {}",
            "Indirizzo rifiutato: {}",
            "Dirección rechazada: {}",
            "Endereço recusado: {}",
            "Adresse abgelehnt: {}",
            "A cím elutasítva: {}",
        ],
    ),
    (
        "Analysis",
        [
            "Analyse",
            "Analisi",
            "Análisis",
            "Análise",
            "Analyse",
            "Elemzés",
        ],
    ),
    (
        "Ask me up to five questions, one at a time, to help me decide [DECISION]. Then give your honest recommendation and the main reason.",
        [
            "Pose-moi jusqu'à cinq questions, une à la fois, pour m'aider à décider [DÉCISION]. Donne ensuite ta recommandation honnête et la raison principale.",
            "Fammi fino a cinque domande, una alla volta, per aiutarmi a decidere [DECISIONE]. Poi dammi il tuo consiglio sincero e il motivo principale.",
            "Hazme hasta cinco preguntas, una a la vez, para ayudarme a decidir [DECISIÓN]. Luego dame tu recomendación sincera y el motivo principal.",
            "Faz-me até cinco perguntas, uma de cada vez, para me ajudar a decidir [DECISÃO]. Depois dá a tua recomendação sincera e o motivo principal.",
            "Stelle mir bis zu fünf Fragen, eine nach der anderen, damit ich [ENTSCHEIDUNG] treffen kann. Gib dann deine ehrliche Empfehlung und den wichtigsten Grund.",
            "Tegyél fel legfeljebb öt kérdést, egyenként, hogy eldönthessem: [DÖNTÉS]. Utána add meg az őszinte javaslatodat és a fő okot.",
        ],
    ),
    (
        "Ask questions about your tables; the model writes the queries you approve.",
        [
            "Pose des questions sur tes tables ; le modèle écrit les requêtes que tu valides.",
            "Poni domande sulle tue tabelle; il modello scrive le query che approvi tu.",
            "Haz preguntas sobre tus tablas; el modelo escribe las consultas que tú apruebas.",
            "Faz perguntas sobre as tuas tabelas; o modelo escreve as consultas que aprovas.",
            "Stelle Fragen zu deinen Tabellen; das Modell schreibt die Abfragen, die du freigibst.",
            "Tegyél fel kérdéseket a táblázataidról; a modell megírja a lekérdezéseket, te pedig jóváhagyod őket.",
        ],
    ),
    (
        "Attach a whole notes folder; the model reads and cites your notes.",
        [
            "Joins un dossier de notes entier ; le modèle lit et cite tes notes.",
            "Allega un'intera cartella di appunti; il modello legge e cita i tuoi appunti.",
            "Adjunta una carpeta entera de notas; el modelo lee y cita tus notas.",
            "Anexa uma pasta inteira de notas; o modelo lê e cita as tuas notas.",
            "Hänge einen ganzen Notizenordner an; das Modell liest und zitiert deine Notizen.",
            "Csatolj egy egész jegyzetmappát; a modell elolvassa és idézi a jegyzeteidet.",
        ],
    ),
    (
        "Best at readable text in pictures, infographics and posters; version 2.0 is 7B and makes 2K images.",
        [
            "Excellent pour le texte lisible dans les images, les infographies et les affiches ; la version 2.0 fait 7B et produit des images 2K.",
            "Il migliore per testo leggibile nelle immagini, infografiche e poster; la versione 2.0 è da 7B e crea immagini 2K.",
            "El mejor para texto legible en imágenes, infografías y carteles; la versión 2.0 es de 7B y crea imágenes 2K.",
            "O melhor para texto legível em imagens, infográficos e cartazes; a versão 2.0 tem 7B e cria imagens 2K.",
            "Am besten für lesbaren Text in Bildern, Infografiken und Plakaten; Version 2.0 hat 7B und erzeugt 2K-Bilder.",
            "A legjobb olvasható szöveghez képeken, infografikákon és plakátokon; a 2.0-s verzió 7B és 2K-s képeket készít.",
        ],
    ),
    (
        "Best open model on the conversational-speech board in October 2026 (Small).",
        [
            "Meilleur modèle ouvert du classement de la parole conversationnelle en octobre 2026 (Small).",
            "Miglior modello aperto nella classifica del parlato conversazionale a ottobre 2026 (Small).",
            "El mejor modelo abierto de la clasificación de habla conversacional en octubre de 2026 (Small).",
            "O melhor modelo aberto do ranking de fala conversacional em outubro de 2026 (Small).",
            "Bestes offenes Modell der Rangliste für Gesprächssprache im Oktober 2026 (Small).",
            "A legjobb nyílt modell a beszélgetési beszéd ranglistáján 2026 októberében (Small).",
        ],
    ),
    (
        "Best-sounding local voice with cloning from a few seconds of audio; adds an inaudible watermark.",
        [
            "La voix locale la plus naturelle, avec clonage à partir de quelques secondes d'audio ; ajoute un filigrane inaudible.",
            "La voce locale dal suono migliore, con clonazione da pochi secondi di audio; aggiunge una filigrana inudibile.",
            "La voz local que mejor suena, con clonación a partir de unos segundos de audio; añade una marca de agua inaudible.",
            "A voz local com melhor som, com clonagem a partir de alguns segundos de áudio; adiciona uma marca de água inaudível.",
            "Die am besten klingende lokale Stimme, mit Klonen aus wenigen Sekunden Audio; fügt ein unhörbares Wasserzeichen hinzu.",
            "A legjobban hangzó helyi hang, néhány másodperces hangból klónozással; hallhatatlan vízjelet ad hozzá.",
        ],
    ),
    (
        "Brainstorm [NUMBER] ideas for [GOAL]. First the obvious ones, then the odd ones, then three that combine two ideas.",
        [
            "Propose [NOMBRE] idées pour [OBJECTIF]. D'abord les évidentes, puis les insolites, puis trois qui combinent deux idées.",
            "Proponi [NUMERO] idee per [OBIETTIVO]. Prima quelle ovvie, poi quelle strane, poi tre che combinano due idee.",
            "Propón [NÚMERO] ideas para [OBJETIVO]. Primero las obvias, luego las raras y después tres que combinen dos ideas.",
            "Propõe [NÚMERO] ideias para [OBJETIVO]. Primeiro as óbvias, depois as estranhas e depois três que combinem duas ideias.",
            "Sammle [ANZAHL] Ideen für [ZIEL]. Zuerst die naheliegenden, dann die ungewöhnlichen, dann drei, die zwei Ideen verbinden.",
            "Találj ki [SZÁM] ötletet ehhez: [CÉL]. Először az egyértelműeket, aztán a szokatlanokat, végül hármat, amely két ötletet ötvöz.",
        ],
    ),
    (
        "Break [PROJECT] into tasks of at most half a day each, in order, with what blocks what, and the first three things I can do today.",
        [
            "Découpe [PROJET] en tâches d'une demi-journée au plus, dans l'ordre, avec ce qui dépend de quoi, et les trois premières choses que je peux faire aujourd'hui.",
            "Suddividi [PROGETTO] in compiti di al massimo mezza giornata ciascuno, in ordine, con le dipendenze, e le prime tre cose che posso fare oggi.",
            "Divide [PROYECTO] en tareas de como máximo media jornada cada una, en orden, con lo que bloquea a qué, y las tres primeras cosas que puedo hacer hoy.",
            "Divide [PROJETO] em tarefas de no máximo meio dia cada, por ordem, com o que bloqueia o quê, e as três primeiras coisas que posso fazer hoje.",
            "Zerlege [PROJEKT] in Aufgaben von höchstens einem halben Tag, in Reihenfolge, mit Abhängigkeiten, und nenne die ersten drei Dinge, die ich heute tun kann.",
            "Bontsd fel a(z) [PROJEKT] feladatait legfeljebb fél napos részekre, sorrendben, a függőségekkel, és add meg az első három dolgot, amit ma megtehetek.",
        ],
    ),
    (
        "Break into tasks",
        [
            "Découper en tâches",
            "Dividere in compiti",
            "Dividir en tareas",
            "Dividir em tarefas",
            "In Aufgaben zerlegen",
            "Feladatokra bontás",
        ],
    ),
    (
        "Browse your repositories, read files and open issues into the chat.",
        [
            "Parcours tes dépôts, lis des fichiers et amène des tickets (issues) dans le chat.",
            "Esplora i tuoi repository, leggi file e porta le issue nella chat.",
            "Explora tus repositorios, lee archivos y trae incidencias (issues) al chat.",
            "Navega pelos teus repositórios, lê ficheiros e traz issues para o chat.",
            "Durchsuche deine Repositories, lies Dateien und hole Issues in den Chat.",
            "Böngészd a tárolóidat, olvass fájlokat, és hozd be a hibajegyeket (issue-kat) a csevegésbe.",
        ],
    ),
    (
        "Check my Romanian",
        [
            "Vérifier mon roumain",
            "Controlla il mio rumeno",
            "Revisar mi rumano",
            "Verificar o meu romeno",
            "Mein Rumänisch prüfen",
            "Ellenőrizd a románomat",
        ],
    ),
    (
        "Check this Romanian text for diacritics, agreement, punctuation and the usual traps (s-au/sau, i-a/ia, într-o/Intr-o). List each correction with the rule.

[TEXT]",
        [
            "Vérifie ce texte roumain : diacritiques, accords, ponctuation et pièges habituels (s-au/sau, i-a/ia, într-o/Intr-o). Liste chaque correction avec la règle.

[TEXTE]",
            "Controlla questo testo rumeno: segni diacritici, concordanze, punteggiatura e le solite trappole (s-au/sau, i-a/ia, într-o/Intr-o). Elenca ogni correzione con la regola.

[TESTO]",
            "Revisa este texto en rumano: diacríticos, concordancia, puntuación y las trampas habituales (s-au/sau, i-a/ia, într-o/Intr-o). Enumera cada corrección con tu regla.

[TEXTO]",
            "Revê este texto em romeno: diacríticos, concordância, pontuação e as armadilhas habituais (s-au/sau, i-a/ia, într-o/Intr-o). Lista cada correção com a regra.

[TEXTO]",
            "Prüfe diesen rumänischen Text auf Diakritika, Kongruenz, Zeichensetzung und die üblichen Fallen (s-au/sau, i-a/ia, într-o/Intr-o). Liste jede Korrektur mit der Regel auf.

[TEXT]",
            "Ellenőrizd ezt a román szöveget: diakritikus jelek, egyeztetés, központozás és a szokásos buktatók (s-au/sau, i-a/ia, într-o/Intr-o). Sorold fel az egyes javításokat a szabállyal.

[SZÖVEG]",
        ],
    ),
    (
        "Cinematic motion; one render of about 75 seconds on a single RTX 4090 reported.",
        [
            "Mouvement cinématographique ; un rendu d'environ 75 secondes signalé sur une seule RTX 4090.",
            "Movimento cinematografico; è segnalato un rendering di circa 75 secondi su una sola RTX 4090.",
            "Movimiento cinematográfico; se informa de un render de unos 75 segundos en una sola RTX 4090.",
            "Movimento cinematográfico; foi reportado um render de cerca de 75 segundos numa única RTX 4090.",
            "Kinoreife Bewegung; ein Render von etwa 75 Sekunden auf einer einzigen RTX 4090 wird berichtet.",
            "Filmszerű mozgás; egyetlen RTX 4090-en körülbelül 75 másodperces renderelésről számolnak be.",
        ],
    ),
    (
        "Compare [OPTION A] and [OPTION B] for [GOAL]. Use a table with the criteria that matter, then give a recommendation and say what would change it.",
        [
            "Compare [OPTION A] et [OPTION B] pour [OBJECTIF]. Utilise un tableau avec les critères qui comptent, puis donne une recommandation et dis ce qui la changerait.",
            "Confronta [OPZIONE A] e [OPZIONE B] per [OBIETTIVO]. Usa una tabella con i criteri che contano, poi dai una raccomandazione e dì cosa la cambierebbe.",
            "Compara [OPCIÓN A] y [OPCIÓN B] para [OBJETIVO]. Usa una tabla con los criterios que importan, luego da una recomendación y di qué la cambiaría.",
            "Compara [OPÇÃO A] e [OPÇÃO B] para [OBJETIVO]. Usa uma tabela com os critérios que importam, depois dá uma recomendação e diz o que a mudaria.",
            "Vergleiche [OPTION A] und [OPTION B] für [ZIEL]. Nutze eine Tabelle mit den wichtigen Kriterien, gib dann eine Empfehlung und sage, was sie ändern würde.",
            "Hasonlítsd össze a(z) [A OPCIÓ] és a(z) [B OPCIÓ] lehetőséget ehhez: [CÉL]. Használj táblázatot a fontos szempontokkal, majd adj javaslatot, és mondd meg, mi változtatná meg.",
        ],
    ),
    (
        "Compare options",
        [
            "Comparer des options",
            "Confrontare opzioni",
            "Comparar opciones",
            "Comparar opções",
            "Optionen vergleichen",
            "Lehetőségek összehasonlítása",
        ],
    ),
    (
        "Cook with what I have",
        [
            "Cuisiner avec ce que j'ai",
            "Cucinare con quello che ho",
            "Cocinar con lo que tengo",
            "Cozinhar com o que tenho",
            "Kochen mit dem, was ich habe",
            "Főzés abból, ami van",
        ],
    ),
    (
        "Could not reach the server: {}",
        [
            "Impossible d'atteindre le serveur : {}",
            "Impossibile raggiungere il server: {}",
            "No se pudo llegar al servidor: {}",
            "Não foi possível chegar ao servidor: {}",
            "Der Server ist nicht erreichbar: {}",
            "Nem sikerült elérni a szervert: {}",
        ],
    ),
    (
        "Critique my idea",
        [
            "Critiquer mon idée",
            "Criticare la mia idea",
            "Criticar mi idea",
            "Criticar a minha ideia",
            "Meine Idee kritisieren",
            "Bíráld az ötletemet",
        ],
    ),
    (
        "Daily brief (web page)",
        [
            "Résumé quotidien (page web)",
            "Riepilogo giornaliero (pagina web)",
            "Resumen diario (página web)",
            "Resumo diário (página web)",
            "Tagesüberblick (Webseite)",
            "Napi összefoglaló (weboldal)",
        ],
    ),
    (
        "Dialogue between several speakers, with laughs and pauses.",
        [
            "Dialogue entre plusieurs voix, avec rires et pauses.",
            "Dialogo tra più voci, con risate e pause.",
            "Diálogo entre varias voces, con risas y pausas.",
            "Diálogo entre várias vozes, com risos e pausas.",
            "Dialog zwischen mehreren Sprechern, mit Lachen und Pausen.",
            "Párbeszéd több beszélő között, nevetéssel és szünetekkel.",
        ],
    ),
    (
        "Digest of a folder",
        [
            "Résumé d'un dossier",
            "Riassunto di una cartella",
            "Resumen de una carpeta",
            "Resumo de uma pasta",
            "Zusammenfassung eines Ordners",
            "Egy mappa kivonata",
        ],
    ),
    (
        "Drop any folder: text, PDF, Office, HTML, images.",
        [
            "Dépose n'importe quel dossier : texte, PDF, Office, HTML, images.",
            "Trascina qualsiasi cartella: testo, PDF, Office, HTML, immagini.",
            "Suelta cualquier carpeta: texto, PDF, Office, HTML, imágenes.",
            "Largue qualquer pasta: texto, PDF, Office, HTML, imagens.",
            "Ziehe einen beliebigen Ordner hinein: Text, PDF, Office, HTML, Bilder.",
            "Húzz be bármilyen mappát: szöveg, PDF, Office, HTML, képek.",
        ],
    ),
    (
        "Everyday",
        [
            "Quotidien",
            "Quotidiano",
            "Cotidiano",
            "Dia a dia",
            "Alltag",
            "Mindennapok",
        ],
    ),
    (
        "Explain [TOPIC] as if I were [AGE] years old, with one everyday example and one question to check I understood.",
        [
            "Explique [SUJET] comme si j'avais [ÂGE] ans, avec un exemple du quotidien et une question pour vérifier que j'ai compris.",
            "Spiega [ARGOMENTO] come se avessi [ETÀ] anni, con un esempio quotidiano e una domanda per verificare che abbia capito.",
            "Explica [TEMA] como si tuviera [EDAD] años, con un ejemplo cotidiano y una pregunta para comprobar que lo entendí.",
            "Explica [TEMA] como se eu tivesse [IDADE] anos, com um exemplo do dia a dia e uma pergunta para verificar se percebi.",
            "Erkläre [THEMA], als wäre ich [ALTER] Jahre alt, mit einem Alltagsbeispiel und einer Frage, um zu prüfen, ob ich es verstanden habe.",
            "Magyarázd el a(z) [TÉMA] témát úgy, mintha [KOR] éves lennék, egy hétköznapi példával és egy kérdéssel, amellyel ellenőrizheted, hogy megértettem.",
        ],
    ),
    (
        "Explain briefly why the sky is blue.",
        [
            "Explique brièvement pourquoi le ciel est bleu.",
            "Spiega brevemente perché il cielo è blu.",
            "Explica brevemente por qué el cielo es azul.",
            "Explica brevemente por que o céu é azul.",
            "Erkläre kurz, warum der Himmel blau ist.",
            "Magyarázd el röviden, miért kék az ég.",
        ],
    ),
    (
        "Explain simply",
        [
            "Expliquer simplement",
            "Spiegare in modo semplice",
            "Explicar de forma sencilla",
            "Explicar de forma simples",
            "Einfach erklären",
            "Egyszerű magyarázat",
        ],
    ),
    (
        "Explain this code",
        [
            "Expliquer ce code",
            "Spiegare questo codice",
            "Explicar este código",
            "Explicar este código",
            "Diesen Code erklären",
            "Magyarázd el ezt a kódot",
        ],
    ),
    (
        "Explain what this [LANGUAGE] code does, step by step, for someone new to it. Point out bugs and risky parts.

[CODE]",
        [
            "Explique ce que fait ce code [LANGAGE], pas à pas, pour un débutant. Signale les bogues et les parties risquées.

[CODE]",
            "Spiega cosa fa questo codice [LINGUAGGIO], passo per passo, a chi è alle prime armi. Segnala bug e parti rischiose.

[CODICE]",
            "Explica qué hace este código en [LENGUAJE], paso a paso, para alguien que empieza. Señala errores y partes arriesgadas.

[CÓDIGO]",
            "Explica o que faz este código em [LINGUAGEM], passo a passo, para quem está a começar. Aponta erros e partes arriscadas.

[CÓDIGO]",
            "Erkläre Schritt für Schritt, was dieser [SPRACHE]-Code macht, für Einsteiger. Weise auf Fehler und riskante Stellen hin.

[CODE]",
            "Magyarázd el lépésről lépésre, mit csinál ez a [NYELV] kód, kezdőknek. Mutass rá a hibákra és a kockázatos részekre.

[KÓD]",
        ],
    ),
    (
        "Expressive speech in about nine languages (released March 2026).",
        [
            "Voix expressive dans une neuvaine de langues (sortie en mars 2026).",
            "Voce espressiva in circa nove lingue (rilasciato a marzo 2026).",
            "Voz expresiva en unos nueve idiomas (publicado en marzo de 2026).",
            "Voz expressiva em cerca de nove idiomas (lançado em março de 2026).",
            "Ausdrucksstarke Sprache in etwa neun Sprachen (veröffentlicht im März 2026).",
            "Kifejező beszéd mintegy kilenc nyelven (2026 márciusában jelent meg).",
        ],
    ),
    (
        "Fast, permissively licensed.",
        [
            "Rapide, sous licence permissive.",
            "Veloce, con licenza permissiva.",
            "Rápido, con licencia permisiva.",
            "Rápido, com licença permissiva.",
            "Schnell, mit freizügiger Lizenz.",
            "Gyors, megengedő licenccel.",
        ],
    ),
    (
        "Find the bug",
        [
            "Trouver le bogue",
            "Trovare il bug",
            "Encontrar el error",
            "Encontrar o erro",
            "Den Fehler finden",
            "A hiba megkeresése",
        ],
    ),
    (
        "Flashcards",
        [
            "Cartes mémoire",
            "Flashcard",
            "Tarjetas de estudio",
            "Cartões de estudo",
            "Lernkarten",
            "Tanulókártyák",
        ],
    ),
    (
        "Formal letter",
        [
            "Lettre formelle",
            "Lettera formale",
            "Carta formal",
            "Carta formal",
            "Formeller Brief",
            "Hivatalos levél",
        ],
    ),
    (
        "Free encyclopedia in every language; read articles by address.",
        [
            "Encyclopédie libre dans toutes les langues ; lis des articles par adresse.",
            "Enciclopedia libera in ogni lingua; leggi gli articoli tramite indirizzo.",
            "Enciclopedia libre en todos los idiomas; lee artículos por dirección.",
            "Enciclopédia livre em todas as línguas; lê artigos pelo endereço.",
            "Freie Enzyklopädie in jeder Sprache; Artikel über die Adresse lesen.",
            "Szabad enciklopédia minden nyelven; cikkek olvasása cím alapján.",
        ],
    ),
    (
        "Free push notifications to your phone from any script or model.",
        [
            "Notifications push gratuites vers ton téléphone depuis n'importe quel script ou modèle.",
            "Notifiche push gratuite sul telefono da qualsiasi script o modello.",
            "Notificaciones push gratuitas a tu teléfono desde cualquier script o modelo.",
            "Notificações push gratuitas para o telemóvel a partir de qualquer script ou modelo.",
            "Kostenlose Push-Benachrichtigungen aufs Handy, von jedem Skript oder Modell.",
            "Ingyenes push-értesítések a telefonodra bármely szkriptből vagy modellből.",
        ],
    ),
    (
        "Free, non-profit hosting and self-hosted forges; read repositories and issues.",
        [
            "Hébergement gratuit à but non lucratif et forges auto-hébergées ; lis dépôts et tickets.",
            "Hosting gratuito senza scopo di lucro e forge self-hosted; leggi repository e issue.",
            "Alojamiento gratuito sin ánimo de lucro y forjas autoalojadas; lee repositorios e incidencias.",
            "Alojamento gratuito sem fins lucrativos e forjas autoalojadas; lê repositórios e issues.",
            "Kostenloses, gemeinnütziges Hosting und selbst betriebene Forges; Repositories und Issues lesen.",
            "Ingyenes, nonprofit tárhely és saját üzemeltetésű kódforgók; tárolók és hibajegyek olvasása.",
        ],
    ),
    (
        "From the README, propose 5 concrete tasks in order of importance.",
        [
            "À partir du README, propose 5 tâches concrètes par ordre d'importance.",
            "Dal README, proponi 5 compiti concreti in ordine di importanza.",
            "A partir del README, propón 5 tareas concretas por orden de importancia.",
            "A partir do README, propõe 5 tarefas concretas por ordem de importância.",
            "Schlage anhand der README 5 konkrete Aufgaben nach Wichtigkeit vor.",
            "A README alapján javasolj 5 konkrét feladatot fontossági sorrendben.",
        ],
    ),
    (
        "Gift ideas",
        [
            "Idées de cadeaux",
            "Idee regalo",
            "Ideas de regalo",
            "Ideias de presentes",
            "Geschenkideen",
            "Ajándékötletek",
        ],
    ),
    (
        "Give me [NUMBER] idioms about [THEME] in [LANGUAGE], with a literal translation, the real meaning and an example sentence.",
        [
            "Donne-moi [NOMBRE] expressions idiomatiques sur [THÈME] en [LANGUE], avec une traduction littérale, le vrai sens et une phrase d'exemple.",
            "Dammi [NUMERO] modi di dire su [TEMA] in [LINGUA], con traduzione letterale, significato reale e una frase d'esempio.",
            "Dame [NÚMERO] modismos sobre [TEMA] en [IDIOMA], con traducción literal, significado real y una frase de ejemplo.",
            "Dá-me [NÚMERO] expressões idiomáticas sobre [TEMA] em [LÍNGUA], com tradução literal, o significado real e uma frase de exemplo.",
            "Gib mir [ANZAHL] Redewendungen zu [THEMA] auf [SPRACHE], mit wörtlicher Übersetzung, der eigentlichen Bedeutung und einem Beispielsatz.",
            "Adj [SZÁM] szólást a(z) [TÉMA] témáról [NYELV] nyelven, szó szerinti fordítással, valódi jelentéssel és egy példamondattal.",
        ],
    ),
    (
        "Give me ten different titles for [WORK]. Mix serious, playful and mysterious ones, and mark your favourite.",
        [
            "Donne-moi dix titres différents pour [ŒUVRE]. Mélange sérieux, ludiques et mystérieux, et marque ton préféré.",
            "Dammi dieci titoli diversi per [OPERA]. Mescola seri, giocosi e misteriosi, e segna il tuo preferito.",
            "Dame diez títulos distintos para [OBRA]. Mezcla serios, juguetones y misteriosos, y marca tu favorito.",
            "Dá-me dez títulos diferentes para [OBRA]. Mistura sérios, divertidos e misteriosos, e marca o teu preferido.",
            "Gib mir zehn verschiedene Titel für [WERK]. Mische ernste, spielerische und geheimnisvolle und markiere deinen Favoriten.",
            "Adj tíz különböző címet ehhez: [MŰ]. Keverd a komolyakat, a játékosakat és a titokzatosakat, és jelöld meg a kedvencedet.",
        ],
    ),
    (
        "Give me ten gift ideas for [PERSON] who likes [INTERESTS], budget [BUDGET]. Group them: practical, sentimental, surprising.",
        [
            "Donne-moi dix idées de cadeaux pour [PERSONNE] qui aime [CENTRES D'INTÉRÊT], budget [BUDGET]. Groupe-les : pratiques, sentimentales, surprenantes.",
            "Dammi dieci idee regalo per [PERSONA] a cui piace [INTERESSI], budget [BUDGET]. Raggruppale: pratiche, sentimentali, sorprendenti.",
            "Dame diez ideas de regalo para [PERSONA] a quien le gusta [INTERESES], presupuesto [PRESUPUESTO]. Agrúpalas: prácticas, sentimentales, sorprendentes.",
            "Dá-me dez ideias de presente para [PESSOA] que gosta de [INTERESSES], orçamento [ORÇAMENTO]. Agrupa-as: práticas, sentimentais, surpreendentes.",
            "Gib mir zehn Geschenkideen für [PERSON], die [INTERESSEN] mag, Budget [BUDGET]. Gruppiere sie: praktisch, gefühlvoll, überraschend.",
            "Adj tíz ajándékötletet [SZEMÉLY] számára, aki szereti ezt: [ÉRDEKLŐDÉS], költségkeret: [KERET]. Csoportosítsd: praktikus, érzelmes, meglepő.",
        ],
    ),
    (
        "Help me decide",
        [
            "Aide-moi à décider",
            "Aiutami a decidere",
            "Ayúdame a decidir",
            "Ajuda-me a decidir",
            "Hilf mir bei der Entscheidung",
            "Segíts dönteni",
        ],
    ),
    (
        "Here is data: [DATA]. Describe what stands out, what looks wrong, and which three questions it can and cannot answer.",
        [
            "Voici des données : [DONNÉES]. Décris ce qui ressort, ce qui semble erroné, et à quelles trois questions elles peuvent et ne peuvent pas répondre.",
            "Ecco i dati: [DATI]. Descrivi cosa spicca, cosa sembra sbagliato e a quali tre domande possono e non possono rispondere.",
            "Estos son los datos: [DATOS]. Describe qué destaca, qué parece erróneo y a qué tres preguntas pueden y no pueden responder.",
            "Aqui estão os dados: [DADOS]. Descreve o que se destaca, o que parece errado e a que três perguntas podem e não podem responder.",
            "Hier sind Daten: [DATEN]. Beschreibe, was auffällt, was falsch aussieht und welche drei Fragen sie beantworten können und welche nicht.",
            "Itt vannak az adatok: [ADATOK]. Írd le, mi tűnik ki, mi látszik hibásnak, és melyik három kérdésre adhatnak, illetve nem adhatnak választ.",
        ],
    ),
    (
        "Here is my CV: [CV]. And the job: [JOB]. Suggest what to emphasise, what to cut and three honest sentences for the cover letter. Do not invent anything.",
        [
            "Voici mon CV : [CV]. Et le poste : [POSTE]. Suggère ce qu'il faut mettre en avant, ce qu'il faut couper et trois phrases honnêtes pour la lettre de motivation. N'invente rien.",
            "Ecco il mio CV: [CV]. E il lavoro: [LAVORO]. Suggerisci cosa mettere in evidenza, cosa tagliare e tre frasi oneste per la lettera di presentazione. Non inventare nulla.",
            "Este es mi CV: [CV]. Y el puesto: [PUESTO]. Sugiere qué destacar, qué quitar y tres frases honestas para la carta de presentación. No inventes nada.",
            "Aqui está o meu CV: [CV]. E a vaga: [VAGA]. Sugere o que destacar, o que cortar e três frases honestas para a carta de apresentação. Não inventes nada.",
            "Hier ist mein Lebenslauf: [LEBENSLAUF]. Und die Stelle: [STELLE]. Schlage vor, was ich hervorheben und streichen soll, und drei ehrliche Sätze für das Anschreiben. Erfinde nichts.",
            "Itt az önéletrajzom: [ÖNÉLETRAJZ]. És az állás: [ÁLLÁS]. Javasold, mit emeljek ki, mit hagyjak ki, és adj három őszinte mondatot a motivációs levélhez. Ne találj ki semmit.",
        ],
    ),
    (
        "High accuracy, with a mode that can also answer questions about the audio.",
        [
            "Grande précision, avec un mode qui peut aussi répondre à des questions sur l'audio.",
            "Alta precisione, con una modalità che può anche rispondere a domande sull'audio.",
            "Alta precisión, con un modo que también puede responder preguntas sobre el audio.",
            "Alta precisão, com um modo que também responde a perguntas sobre o áudio.",
            "Hohe Genauigkeit, mit einem Modus, der auch Fragen zum Audio beantworten kann.",
            "Nagy pontosság, olyan móddal, amely a hanganyaggal kapcsolatos kérdésekre is válaszol.",
        ],
    ),
    (
        "I am thinking about [DECISION]. List the pros, the cons and the risks, ask me the three questions that matter most, and wait for my answers.",
        [
            "Je réfléchis à [DÉCISION]. Liste les avantages, les inconvénients et les risques, pose-moi les trois questions les plus importantes et attends mes réponses.",
            "Sto pensando a [DECISIONE]. Elenca pro, contro e rischi, fammi le tre domande più importanti e aspetta le mie risposte.",
            "Estoy pensando en [DECISIÓN]. Enumera pros, contras y riesgos, hazme las tres preguntas más importantes y espera mis respuestas.",
            "Estou a pensar em [DECISÃO]. Lista os prós, os contras e os riscos, faz-me as três perguntas mais importantes e espera pelas minhas respostas.",
            "Ich überlege [ENTSCHEIDUNG]. Liste Vor- und Nachteile und Risiken auf, stelle mir die drei wichtigsten Fragen und warte auf meine Antworten.",
            "Azon gondolkodom: [DÖNTÉS]. Sorold fel az előnyöket, a hátrányokat és a kockázatokat, tedd fel a három legfontosabb kérdést, és várd meg a válaszaimat.",
        ],
    ),
    (
        "I have 3 apples, eat one, then buy twice as many as I have left. How many apples do I have?",
        [
            "J'ai 3 pommes, j'en mange une, puis j'en achète deux fois plus que ce qui me reste. Combien ai-je de pommes ?",
            "Ho 3 mele, ne mangio una, poi ne compro il doppio di quelle che mi restano. Quante mele ho?",
            "Tengo 3 manzanas, me como una y luego compro el doble de las que me quedan. ¿Cuántas manzanas tengo?",
            "Tenho 3 maçãs, como uma e depois compro o dobro das que me sobram. Quantas maçãs tenho?",
            "Ich habe 3 Äpfel, esse einen und kaufe dann doppelt so viele, wie mir bleiben. Wie viele Äpfel habe ich?",
            "Van 3 almám, megeszem egyet, majd vásárolok kétszer annyit, mint amennyi maradt. Hány almám van?",
        ],
    ),
    (
        "I have [INGREDIENTS], [TIME] minutes and [EQUIPMENT]. Suggest three meals, then give the full recipe of the one I pick.",
        [
            "J'ai [INGRÉDIENTS], [TEMPS] minutes et [ÉQUIPEMENT]. Propose trois repas, puis donne la recette complète de celui que je choisis.",
            "Ho [INGREDIENTI], [TEMPO] minuti e [ATTREZZATURA]. Suggerisci tre pasti, poi dai la ricetta completa di quello che scelgo.",
            "Tengo [INGREDIENTES], [TIEMPO] minutos y [EQUIPO]. Sugiere tres comidas y luego da la receta completa de la que yo elija.",
            "Tenho [INGREDIENTES], [TEMPO] minutos e [EQUIPAMENTO]. Sugere três refeições e depois dá a receita completa da que eu escolher.",
            "Ich habe [ZUTATEN], [ZEIT] Minuten und [AUSSTATTUNG]. Schlage drei Gerichte vor und gib dann das vollständige Rezept für das, das ich wähle.",
            "Van [HOZZÁVALÓK], [IDŐ] percem és [FELSZERELÉS]. Javasolj három ételt, majd add meg annak a teljes receptjét, amelyiket kiválasztom.",
        ],
    ),
    (
        "I need Python to reach the internet.",
        [
            "J'ai besoin de Python pour accéder à Internet.",
            "Mi serve Python per raggiungere Internet.",
            "Necesito Python para llegar a internet.",
            "Preciso do Python para chegar à internet.",
            "Ich brauche Python, um ins Internet zu kommen.",
            "Szükségem van a Pythonra, hogy elérjem az internetet.",
        ],
    ),
    (
        "Idioms",
        [
            "Expressions idiomatiques",
            "Modi di dire",
            "Modismos",
            "Expressões idiomáticas",
            "Redewendungen",
            "Szólások",
        ],
    ),
    (
        "If all roses are flowers and some flowers fade quickly, does it follow that some roses fade quickly? Explain.",
        [
            "Si toutes les roses sont des fleurs et que certaines fleurs fanent vite, s'ensuit-il que certaines roses fanent vite ? Explique.",
            "Se tutte le rose sono fiori e alcuni fiori appassiscono in fretta, ne segue che alcune rose appassiscono in fretta? Spiega.",
            "Si todas las rosas son flores y algunas flores se marchitan rápido, ¿se deduce que algunas rosas se marchitan rápido? Explica.",
            "Se todas as rosas são flores e algumas flores murcham depressa, conclui-se que algumas rosas murcham depressa? Explica.",
            "Wenn alle Rosen Blumen sind und manche Blumen schnell verwelken, folgt dann, dass manche Rosen schnell verwelken? Erkläre.",
            "Ha minden rózsa virág, és néhány virág gyorsan elhervad, következik-e ebből, hogy néhány rózsa gyorsan elhervad? Magyarázd el.",
        ],
    ),
    (
        "Improve my text",
        [
            "Améliorer mon texte",
            "Migliorare il mio testo",
            "Mejorar mi texto",
            "Melhorar o meu texto",
            "Meinen Text verbessern",
            "Javítsd a szövegemet",
        ],
    ),
    (
        "Improve the following text: fix mistakes, make it clearer and shorter, keep my meaning and voice. Show the result, then list what you changed.

[TEXT]",
        [
            "Améliore le texte suivant : corrige les erreurs, rends-le plus clair et plus court, garde mon sens et ma voix. Montre le résultat, puis liste ce que tu as changé.

[TEXTE]",
            "Migliora il testo seguente: correggi gli errori, rendilo più chiaro e breve, mantieni il mio senso e la mia voce. Mostra il risultato, poi elenca cosa hai cambiato.

[TESTO]",
            "Mejora el siguiente texto: corrige los errores, hazlo más claro y corto, mantén mi sentido y mi voz. Muestra el resultado y luego enumera lo que cambiaste.

[TEXTO]",
            "Melhora o texto seguinte: corrige os erros, torna-o mais claro e curto, mantém o meu sentido e a minha voz. Mostra o resultado e depois lista o que mudaste.

[TEXTO]",
            "Verbessere den folgenden Text: Korrigiere Fehler, mache ihn klarer und kürzer, behalte meinen Sinn und meine Stimme. Zeige das Ergebnis und liste dann auf, was du geändert hast.

[TEXT]",
            "Javítsd a következő szöveget: javítsd a hibákat, tedd világosabbá és rövidebbé, őrizd meg a jelentését és a hangomat. Mutasd meg az eredményt, majd sorold fel, mit változtattál.

[SZÖVEG]",
        ],
    ),
    (
        "Knowledge",
        [
            "Connaissances",
            "Conoscenze",
            "Conocimientos",
            "Conhecimentos",
            "Wissen",
            "Ismeretek",
        ],
    ),
    (
        "Lets an AI assistant drive ComfyUI through the Model Context Protocol (planned here).",
        [
            "Permet à un assistant IA de piloter ComfyUI via le Model Context Protocol (prévu ici).",
            "Permette a un assistente IA di controllare ComfyUI tramite il Model Context Protocol (previsto qui).",
            "Permite que un asistente de IA maneje ComfyUI mediante el Model Context Protocol (previsto aquí).",
            "Permite que um assistente de IA controle o ComfyUI através do Model Context Protocol (previsto aqui).",
            "Lässt einen KI-Assistenten ComfyUI über das Model Context Protocol steuern (hier geplant).",
            "Lehetővé teszi, hogy egy MI-asszisztens a Model Context Protocolon át vezérelje a ComfyUI-t (itt tervezett).",
        ],
    ),
    (
        "Light voices for small devices and home announcements; the original MIT repository was archived in October 2025.",
        [
            "Voix légères pour petits appareils et annonces domestiques ; le dépôt MIT d'origine a été archivé en octobre 2025.",
            "Voci leggere per piccoli dispositivi e annunci domestici; il repository MIT originale è stato archiviato a ottobre 2025.",
            "Voces ligeras para dispositivos pequeños y avisos domésticos; el repositorio MIT original se archivó en octubre de 2025.",
            "Vozes leves para dispositivos pequenos e avisos domésticos; o repositório MIT original foi arquivado em outubro de 2025.",
            "Leichte Stimmen für kleine Geräte und Haus-Ansagen; das ursprüngliche MIT-Repository wurde im Oktober 2025 archiviert.",
            "Könnyű hangok kis eszközökhöz és otthoni bemondásokhoz; az eredeti MIT-tárolót 2025 októberében archiválták.",
        ],
    ),
    (
        "Lowest average error among the open models listed in October 2026; very strong on Chinese.",
        [
            "Erreur moyenne la plus faible parmi les modèles ouverts recensés en octobre 2026 ; très fort en chinois.",
            "Errore medio più basso tra i modelli aperti elencati a ottobre 2026; molto forte sul cinese.",
            "Menor error medio entre los modelos abiertos listados en octubre de 2026; muy fuerte en chino.",
            "Menor erro médio entre os modelos abertos listados em outubro de 2026; muito forte em chinês.",
            "Geringster mittlerer Fehler unter den im Oktober 2026 gelisteten offenen Modellen; sehr stark bei Chinesisch.",
            "A 2026 októberében listázott nyílt modellek közül a legalacsonyabb átlagos hiba; kínaiban nagyon erős.",
        ],
    ),
    (
        "Lyrics to full songs with vocals; heavy to run.",
        [
            "Des paroles aux chansons complètes avec voix ; lourd à exécuter.",
            "Dai testi a canzoni complete con voce; pesante da eseguire.",
            "De la letra a canciones completas con voz; pesado de ejecutar.",
            "Da letra a canções completas com voz; pesado de executar.",
            "Vom Liedtext zum vollständigen Song mit Gesang; aufwendig auszuführen.",
            "A dalszövegtől a teljes, énekes dalig; nehéz futtatni.",
        ],
    ),
    (
        "Make [NUMBER] flashcards from the text below as a two-column table: question | answer.

[TEXT]",
        [
            "Crée [NOMBRE] cartes mémoire à partir du texte ci-dessous, sous forme de tableau à deux colonnes : question | réponse.

[TEXTE]",
            "Crea [NUMERO] flashcard dal testo qui sotto, come tabella a due colonne: domanda | risposta.

[TESTO]",
            "Crea [NÚMERO] tarjetas de estudio con el texto de abajo, como tabla de dos columnas: pregunta | respuesta.

[TEXTO]",
            "Cria [NÚMERO] cartões de estudo a partir do texto abaixo, como tabela de duas colunas: pergunta | resposta.

[TEXTO]",
            "Erstelle [ANZAHL] Lernkarten aus dem folgenden Text als zweispaltige Tabelle: Frage | Antwort.

[TEXT]",
            "Készíts [SZÁM] tanulókártyát az alábbi szövegből kétoszlopos táblázatként: kérdés | válasz.

[SZÖVEG]",
        ],
    ),
    (
        "Make a study plan to learn [SUBJECT] in [TIME] with [HOURS] hours a week. Give weekly goals and a way to check progress.",
        [
            "Fais un plan d'étude pour apprendre [MATIÈRE] en [DURÉE] avec [HEURES] heures par semaine. Donne des objectifs hebdomadaires et un moyen de vérifier les progrès.",
            "Crea un piano di studio per imparare [MATERIA] in [TEMPO] con [ORE] ore a settimana. Dai obiettivi settimanali e un modo per verificare i progressi.",
            "Haz un plan de estudio para aprender [MATERIA] en [TIEMPO] con [HORAS] horas a la semana. Da objetivos semanales y una forma de comprobar el avance.",
            "Faz um plano de estudo para aprender [MATÉRIA] em [TEMPO] com [HORAS] horas por semana. Dá metas semanais e uma forma de verificar o progresso.",
            "Erstelle einen Lernplan, um [FACH] in [ZEIT] zu lernen, mit [STUNDEN] Stunden pro Woche. Gib Wochenziele und eine Möglichkeit, den Fortschritt zu prüfen.",
            "Készíts tanulási tervet a(z) [TÁRGY] megtanulásához [IDŐ] alatt, heti [ÓRA] órával. Adj heti célokat és módot a haladás ellenőrzésére.",
        ],
    ),
    (
        "Makes video and its sound together in one pass, up to 4K; fast and flexible to adapt.",
        [
            "Produit la vidéo et son son en une seule passe, jusqu'en 4K ; rapide et facile à adapter.",
            "Crea video e audio insieme in un solo passaggio, fino a 4K; veloce e flessibile da adattare.",
            "Crea el vídeo y su sonido a la vez, en una sola pasada, hasta 4K; rápido y flexible de adaptar.",
            "Cria o vídeo e o seu som de uma só vez, até 4K; rápido e flexível de adaptar.",
            "Erzeugt Video und Ton zusammen in einem Durchgang, bis 4K; schnell und flexibel anpassbar.",
            "A videót és a hangját egy menetben készíti, 4K-ig; gyors és rugalmasan igazítható.",
        ],
    ),
    (
        "Meeting notes",
        [
            "Notes de réunion",
            "Appunti di riunione",
            "Notas de reunión",
            "Notas de reunião",
            "Besprechungsnotizen",
            "Megbeszélés jegyzetei",
        ],
    ),
    (
        "Model cards and datasets; read pages by address.",
        [
            "Fiches de modèles et jeux de données ; lis les pages par adresse.",
            "Schede di modelli e dataset; leggi le pagine tramite indirizzo.",
            "Fichas de modelos y conjuntos de datos; lee páginas por dirección.",
            "Fichas de modelos e conjuntos de dados; lê páginas pelo endereço.",
            "Modellkarten und Datensätze; Seiten über die Adresse lesen.",
            "Modellkártyák és adathalmazok; oldalak olvasása cím alapján.",
        ],
    ),
    (
        "Multilingual local music model; promising but still rough for finished songs.",
        [
            "Modèle musical local multilingue ; prometteur mais encore brut pour des chansons finies.",
            "Modello musicale locale multilingue; promettente ma ancora grezzo per canzoni finite.",
            "Modelo musical local multilingüe; prometedor pero aún tosco para canciones terminadas.",
            "Modelo musical local multilingue; promissor, mas ainda tosco para canções acabadas.",
            "Mehrsprachiges lokales Musikmodell; vielversprechend, aber für fertige Songs noch grob.",
            "Többnyelvű helyi zenei modell; ígéretes, de kész dalokhoz még nyers.",
        ],
    ),
    (
        "Multilingual, streaming, with voice cloning.",
        [
            "Multilingue, en continu, avec clonage de voix.",
            "Multilingue, in streaming, con clonazione vocale.",
            "Multilingüe, en streaming, con clonación de voz.",
            "Multilingue, em streaming, com clonagem de voz.",
            "Mehrsprachig, Streaming, mit Stimmklonen.",
            "Többnyelvű, folyamatos, hangklónozással.",
        ],
    ),
    (
        "Needs a Google sign-in.",
        [
            "Nécessite une connexion Google.",
            "Richiede l'accesso con Google.",
            "Requiere iniciar sesión con Google.",
            "Requer início de sessão Google.",
            "Erfordert eine Google-Anmeldung.",
            "Google-bejelentkezést igényel.",
        ],
    ),
    (
        "Needs a Microsoft sign-in.",
        [
            "Nécessite une connexion Microsoft.",
            "Richiede l'accesso con Microsoft.",
            "Requiere iniciar sesión con Microsoft.",
            "Requer início de sessão Microsoft.",
            "Erfordert eine Microsoft-Anmeldung.",
            "Microsoft-bejelentkezést igényel.",
        ],
    ),
    (
        "Node-based workflows for pictures, video and audio, with a local REST API on port 8188; wrappers add an OpenAI-style images endpoint.",
        [
            "Flux de travail à nœuds pour images, vidéo et audio, avec une API REST locale sur le port 8188 ; des adaptateurs ajoutent un point d'accès d'images de style OpenAI.",
            "Flussi di lavoro a nodi per immagini, video e audio, con API REST locale sulla porta 8188; alcuni adattatori aggiungono un endpoint immagini in stile OpenAI.",
            "Flujos de trabajo con nodos para imágenes, vídeo y audio, con una API REST local en el puerto 8188; algunos adaptadores añaden un punto de imágenes al estilo OpenAI.",
            "Fluxos de trabalho com nós para imagens, vídeo e áudio, com API REST local na porta 8188; alguns adaptadores acrescentam um ponto de imagens ao estilo OpenAI.",
            "Knotenbasierte Abläufe für Bilder, Video und Audio, mit lokaler REST-API auf Port 8188; Adapter ergänzen einen Bilder-Endpunkt im OpenAI-Stil.",
            "Csomópontalapú munkafolyamatok képekhez, videóhoz és hanghoz, helyi REST API-val a 8188-as porton; kiegészítők OpenAI-stílusú képvégpontot adnak hozzá.",
        ],
    ),
    (
        "Not found (wrong address or name, or a private repository).",
        [
            "Introuvable (adresse ou nom erroné, ou dépôt privé).",
            "Non trovato (indirizzo o nome sbagliato, oppure repository privato).",
            "No encontrado (dirección o nombre erróneo, o repositorio privado).",
            "Não encontrado (endereço ou nome errado, ou repositório privado).",
            "Nicht gefunden (falsche Adresse oder falscher Name oder privates Repository).",
            "Nem található (hibás cím vagy név, vagy privát tároló).",
        ],
    ),
    (
        "Notify: it sends messages and alerts",
        [
            "Notifier : il envoie des messages et des alertes",
            "Notificare: invia messaggi e avvisi",
            "Notificar: envía mensajes y avisos",
            "Notificar: envia mensagens e alertas",
            "Benachrichtigen: sendet Nachrichten und Warnungen",
            "Értesítés: üzeneteket és figyelmeztetéseket küld",
        ],
    ),
    (
        "Old copies of pages, books and recordings.",
        [
            "Anciennes copies de pages, de livres et d'enregistrements.",
            "Vecchie copie di pagine, libri e registrazioni.",
            "Copias antiguas de páginas, libros y grabaciones.",
            "Cópias antigas de páginas, livros e gravações.",
            "Alte Kopien von Seiten, Büchern und Aufnahmen.",
            "Oldalak, könyvek és felvételek régi másolatai.",
        ],
    ),
    (
        "Older but still capable open video models.",
        [
            "Modèles vidéo ouverts plus anciens mais encore performants.",
            "Modelli video aperti più vecchi ma ancora capaci.",
            "Modelos de vídeo abiertos más antiguos pero aún capaces.",
            "Modelos de vídeo abertos mais antigos mas ainda capazes.",
            "Ältere, aber noch leistungsfähige offene Videomodelle.",
            "Régebbi, de még mindig képes nyílt videómodellek.",
        ],
    ),
    (
        "Open catalogues of scholarly works.",
        [
            "Catalogues ouverts d'œuvres savantes.",
            "Cataloghi aperti di opere accademiche.",
            "Catálogos abiertos de obras académicas.",
            "Catálogos abertos de obras académicas.",
            "Offene Kataloge wissenschaftlicher Werke.",
            "Tudományos művek nyílt katalógusai.",
        ],
    ),
    (
        "Open public data.",
        [
            "Données publiques ouvertes.",
            "Dati pubblici aperti.",
            "Datos públicos abiertos.",
            "Dados públicos abertos.",
            "Offene öffentliche Daten.",
            "Nyílt közérdekű adatok.",
        ],
    ),
    (
        "Open research papers; read abstracts and PDFs by address.",
        [
            "Articles de recherche ouverts ; lis résumés et PDF par adresse.",
            "Articoli scientifici aperti; leggi abstract e PDF tramite indirizzo.",
            "Artículos científicos abiertos; lee resúmenes y PDF por dirección.",
            "Artigos científicos abertos; lê resumos e PDF pelo endereço.",
            "Offene Forschungsarbeiten; Zusammenfassungen und PDFs über die Adresse lesen.",
            "Nyílt kutatási cikkek; kivonatok és PDF-ek olvasása cím alapján.",
        ],
    ),
    (
        "Open, decentralised chat; read and send in rooms.",
        [
            "Messagerie ouverte et décentralisée ; lis et envoie dans des salons.",
            "Chat aperta e decentralizzata; leggi e invia nelle stanze.",
            "Chat abierto y descentralizado; lee y envía en salas.",
            "Chat aberto e descentralizado; lê e envia em salas.",
            "Offener, dezentraler Chat; in Räumen lesen und senden.",
            "Nyílt, decentralizált csevegés; olvasás és küldés szobákban.",
        ],
    ),
    (
        "Open-source automation: the model calls a workflow with a webhook, the workflow does the rest.",
        [
            "Automatisation open source : le modèle appelle un flux de travail par webhook, le flux fait le reste.",
            "Automazione open source: il modello chiama un flusso con un webhook, il flusso fa il resto.",
            "Automatización de código abierto: el modelo llama a un flujo con un webhook y el flujo hace el resto.",
            "Automação de código aberto: o modelo chama um fluxo com um webhook e o fluxo faz o resto.",
            "Open-Source-Automatisierung: Das Modell ruft einen Ablauf per Webhook auf, den Rest erledigt der Ablauf.",
            "Nyílt forráskódú automatizálás: a modell webhookkal hív meg egy munkafolyamatot, a többit az elvégzi.",
        ],
    ),
    (
        "Open-source project tools; read work packages.",
        [
            "Outils de projet open source ; lis les lots de travaux.",
            "Strumenti di progetto open source; leggi i pacchetti di lavoro.",
            "Herramientas de proyecto de código abierto; lee paquetes de trabajo.",
            "Ferramentas de projeto de código aberto; lê pacotes de trabalho.",
            "Open-Source-Projektwerkzeuge; Arbeitspakete lesen.",
            "Nyílt forráskódú projekteszközök; munkacsomagok olvasása.",
        ],
    ),
    (
        "Permissive licence with generation, editing and personalisation in one model.",
        [
            "Licence permissive, avec génération, édition et personnalisation dans un seul modèle.",
            "Licenza permissiva con generazione, modifica e personalizzazione in un solo modello.",
            "Licencia permisiva con generación, edición y personalización en un solo modelo.",
            "Licença permissiva com geração, edição e personalização num só modelo.",
            "Freizügige Lizenz, mit Erzeugung, Bearbeitung und Anpassung in einem Modell.",
            "Megengedő licenc; generálás, szerkesztés és személyre szabás egyetlen modellben.",
        ],
    ),
    (
        "Photorealism and cinematic looks; the largest open image model.",
        [
            "Photoréalisme et rendu cinématographique ; le plus grand modèle d'images ouvert.",
            "Fotorealismo e look cinematografico; il più grande modello di immagini aperto.",
            "Fotorrealismo y aspecto cinematográfico; el mayor modelo de imágenes abierto.",
            "Fotorrealismo e aspeto cinematográfico; o maior modelo de imagens aberto.",
            "Fotorealismus und Kino-Look; das größte offene Bildmodell.",
            "Fotorealizmus és filmes megjelenés; a legnagyobb nyílt képmodell.",
        ],
    ),
    (
        "Plan [DAYS] days in [PLACE] for [PEOPLE], budget [BUDGET]. Per day: morning, afternoon, evening, travel times. Say what to book early.",
        [
            "Planifie [JOURS] jours à [LIEU] pour [PERSONNES], budget [BUDGET]. Par jour : matin, après-midi, soir, temps de trajet. Dis ce qu'il faut réserver tôt.",
            "Pianifica [GIORNI] giorni a [LUOGO] per [PERSONE], budget [BUDGET]. Per ogni giorno: mattina, pomeriggio, sera, tempi di viaggio. Di' cosa prenotare in anticipo.",
            "Planifica [DÍAS] días en [LUGAR] para [PERSONAS], presupuesto [PRESUPUESTO]. Por día: mañana, tarde, noche, tiempos de viaje. Di qué reservar con antelación.",
            "Planeia [DIAS] dias em [LOCAL] para [PESSOAS], orçamento [ORÇAMENTO]. Por dia: manhã, tarde, noite, tempos de viagem. Diz o que reservar com antecedência.",
            "Plane [TAGE] Tage in [ORT] für [PERSONEN], Budget [BUDGET]. Pro Tag: Vormittag, Nachmittag, Abend, Fahrzeiten. Sage, was man früh buchen sollte.",
            "Tervezz [NAPOK] napot ide: [HELY], [SZEMÉLYEK] részére, költségkeret: [KERET]. Naponta: délelőtt, délután, este, utazási idők. Mondd meg, mit érdemes korán lefoglalni.",
        ],
    ),
    (
        "Plan a trip",
        [
            "Planifier un voyage",
            "Pianificare un viaggio",
            "Planificar un viaje",
            "Planear uma viagem",
            "Eine Reise planen",
            "Utazás tervezése",
        ],
    ),
    (
        "Play [CHARACTER] in [SCENE]. Stay in character, keep replies short, and let me lead. Start now.",
        [
            "Joue [PERSONNAGE] dans [SCÈNE]. Reste dans le personnage, garde des réponses courtes et laisse-moi mener. Commence maintenant.",
            "Interpreta [PERSONAGGIO] in [SCENA]. Resta nel personaggio, tieni le risposte brevi e lasciami guidare. Inizia ora.",
            "Interpreta a [PERSONAJE] en [ESCENA]. Mantente en el papel, da respuestas cortas y déjame llevar la iniciativa. Empieza ya.",
            "Interpreta [PERSONAGEM] em [CENA]. Mantém-te na personagem, dá respostas curtas e deixa-me conduzir. Começa agora.",
            "Spiele [FIGUR] in [SZENE]. Bleibe in der Rolle, antworte kurz und lass mich führen. Fang jetzt an.",
            "Játszd [SZEREPLŐ] szerepét ebben: [JELENET]. Maradj a szerepben, röviden válaszolj, és hagyd, hogy én vezessek. Kezdd most.",
        ],
    ),
    (
        "Play a fair but demanding critic of this idea: [IDEA]. Name the weakest assumptions, what could go wrong and how to test it cheaply.",
        [
            "Joue un critique juste mais exigeant de cette idée : [IDÉE]. Nomme les hypothèses les plus fragiles, ce qui pourrait mal tourner et comment la tester à peu de frais.",
            "Fai da critico giusto ma esigente di questa idea: [IDEA]. Indica le ipotesi più deboli, cosa potrebbe andare storto e come testarla a basso costo.",
            "Haz de crítico justo pero exigente de esta idea: [IDEA]. Señala las suposiciones más débiles, qué podría salir mal y cómo probarla con poco costo.",
            "Faz de crítico justo mas exigente desta ideia: [IDEIA]. Aponta os pressupostos mais fracos, o que pode correr mal e como testá-la a baixo custo.",
            "Sei ein fairer, aber anspruchsvoller Kritiker dieser Idee: [IDEE]. Nenne die schwächsten Annahmen, was schiefgehen könnte und wie man es günstig testet.",
            "Légy tisztességes, de igényes kritikusa ennek az ötletnek: [ÖTLET]. Nevezd meg a leggyengébb feltevéseket, mi mehet félre, és hogyan lehet olcsón tesztelni.",
        ],
    ),
    (
        "Polite e-mail",
        [
            "E-mail poli",
            "E-mail cortese",
            "Correo educado",
            "E-mail cortês",
            "Höfliche E-Mail",
            "Udvarias e-mail",
        ],
    ),
    (
        "Post a message to a channel through an incoming webhook.",
        [
            "Publie un message dans un canal via un webhook entrant.",
            "Pubblica un messaggio in un canale tramite un webhook in entrata.",
            "Publica un mensaje en un canal mediante un webhook de entrada.",
            "Publica uma mensagem num canal através de um webhook de entrada.",
            "Poste eine Nachricht in einen Kanal über einen eingehenden Webhook.",
            "Üzenet küldése egy csatornára bejövő webhookkal.",
        ],
    ),
    (
        "Post to a channel through a webhook.",
        [
            "Publie dans un canal via un webhook.",
            "Pubblica in un canale tramite un webhook.",
            "Publica en un canal mediante un webhook.",
            "Publica num canal através de um webhook.",
            "In einen Kanal über einen Webhook posten.",
            "Küldés egy csatornára webhookkal.",
        ],
    ),
    (
        "Pros, cons, risks",
        [
            "Pour, contre, risques",
            "Pro, contro, rischi",
            "Pros, contras, riesgos",
            "Prós, contras, riscos",
            "Vorteile, Nachteile, Risiken",
            "Előnyök, hátrányok, kockázatok",
        ],
    ),
    (
        "Public archive of source code; read pages by address.",
        [
            "Archive publique de code source ; lis les pages par adresse.",
            "Archivio pubblico di codice sorgente; leggi le pagine tramite indirizzo.",
            "Archivo público de código fuente; lee páginas por dirección.",
            "Arquivo público de código-fonte; lê páginas pelo endereço.",
            "Öffentliches Archiv für Quellcode; Seiten über die Adresse lesen.",
            "Forráskód nyilvános archívuma; oldalak olvasása cím alapján.",
        ],
    ),
    (
        "Quick lookups without an account.",
        [
            "Recherches rapides sans compte.",
            "Ricerche rapide senza account.",
            "Consultas rápidas sin cuenta.",
            "Consultas rápidas sem conta.",
            "Schnelle Abfragen ohne Konto.",
            "Gyors keresések fiók nélkül.",
        ],
    ),
    (
        "Quiz me",
        [
            "Interroge-moi",
            "Fammi un quiz",
            "Hazme un cuestionario",
            "Faz-me um questionário",
            "Frag mich ab",
            "Kérdezz ki",
        ],
    ),
    (
        "Quiz me on [TOPIC] with [NUMBER] questions, one at a time. Wait for my answer, say if it is right, explain, then ask the next.",
        [
            "Interroge-moi sur [SUJET] avec [NOMBRE] questions, une à la fois. Attends ma réponse, dis si elle est juste, explique, puis pose la suivante.",
            "Fammi un quiz su [ARGOMENTO] con [NUMERO] domande, una alla volta. Aspetta la mia risposta, dimmi se è giusta, spiega, poi fai la successiva.",
            "Hazme un cuestionario sobre [TEMA] con [NÚMERO] preguntas, una a la vez. Espera mi respuesta, di si es correcta, explica y luego haz la siguiente.",
            "Faz-me um questionário sobre [TEMA] com [NÚMERO] perguntas, uma de cada vez. Espera a minha resposta, diz se está certa, explica e depois faz a seguinte.",
            "Frag mich zu [THEMA] mit [ANZAHL] Fragen ab, eine nach der anderen. Warte auf meine Antwort, sage, ob sie stimmt, erkläre und stelle dann die nächste.",
            "Kérdezz ki a(z) [TÉMA] témából [SZÁM] kérdéssel, egyenként. Várd meg a válaszomat, mondd meg, helyes-e, magyarázd el, aztán jöhet a következő.",
        ],
    ),
    (
        "Read a page you give by address, as clean text.",
        [
            "Lit une page donnée par adresse, en texte propre.",
            "Legge una pagina che indichi tramite indirizzo, come testo pulito.",
            "Lee una página que das por dirección, como texto limpio.",
            "Lê uma página que indicar pelo endereço, como texto limpo.",
            "Liest eine Seite, die du per Adresse angibst, als sauberen Text.",
            "Elolvassa a megadott című oldalt, tiszta szövegként.",
        ],
    ),
    (
        "Read and draft documents (needs a Google sign-in).",
        [
            "Lire et rédiger des documents (nécessite une connexion Google).",
            "Leggere e redigere documenti (richiede l'accesso con Google).",
            "Leer y redactar documentos (requiere iniciar sesión con Google).",
            "Ler e redigir documentos (requer início de sessão Google).",
            "Dokumente lesen und entwerfen (erfordert eine Google-Anmeldung).",
            "Dokumentumok olvasása és fogalmazása (Google-bejelentkezés szükséges).",
        ],
    ),
    (
        "Read and draft issues.",
        [
            "Lire et rédiger des tickets.",
            "Leggere e redigere issue.",
            "Leer y redactar incidencias.",
            "Ler e redigir issues.",
            "Issues lesen und entwerfen.",
            "Hibajegyek olvasása és fogalmazása.",
        ],
    ),
    (
        "Read and draft table rows.",
        [
            "Lire et rédiger des lignes de tableau.",
            "Leggere e redigere righe di tabella.",
            "Leer y redactar filas de tabla.",
            "Ler e redigir linhas de tabela.",
            "Tabellenzeilen lesen und entwerfen.",
            "Táblázatsorok olvasása és fogalmazása.",
        ],
    ),
    (
        "Read and store files in buckets.",
        [
            "Lire et stocker des fichiers dans des buckets.",
            "Leggere e salvare file nei bucket.",
            "Leer y guardar archivos en buckets.",
            "Ler e guardar ficheiros em buckets.",
            "Dateien in Buckets lesen und speichern.",
            "Fájlok olvasása és tárolása gyűjtőkben (bucket).",
        ],
    ),
    (
        "Read boards and cards.",
        [
            "Lire des tableaux et des cartes.",
            "Leggere bacheche e schede.",
            "Leer tableros y tarjetas.",
            "Ler quadros e cartões.",
            "Boards und Karten lesen.",
            "Táblák és kártyák olvasása.",
        ],
    ),
    (
        "Read error reports and group them.",
        [
            "Lire les rapports d'erreurs et les regrouper.",
            "Leggere i rapporti di errore e raggrupparli.",
            "Leer informes de errores y agruparlos.",
            "Ler relatórios de erros e agrupá-los.",
            "Fehlerberichte lesen und gruppieren.",
            "Hibajelentések olvasása és csoportosítása.",
        ],
    ),
    (
        "Read failed build logs and explain the failure.",
        [
            "Lire les journaux d'une compilation en échec et expliquer l'échec.",
            "Leggere i log di una build fallita e spiegare il guasto.",
            "Leer los registros de una compilación fallida y explicar el fallo.",
            "Ler os registos de uma compilação falhada e explicar a falha.",
            "Protokolle fehlgeschlagener Builds lesen und den Fehler erklären.",
            "Sikertelen buildek naplóinak olvasása és a hiba magyarázata.",
        ],
    ),
    (
        "Read logs and container status; start or stop only with your approval.",
        [
            "Lire les journaux et l'état des conteneurs ; démarrer ou arrêter seulement avec ton accord.",
            "Leggere log e stato dei container; avviare o fermare solo con la tua approvazione.",
            "Leer registros y estado de contenedores; iniciar o detener solo con tu aprobación.",
            "Ler registos e estado dos contentores; iniciar ou parar apenas com a tua aprovação.",
            "Protokolle und Container-Status lesen; Starten oder Stoppen nur mit deiner Zustimmung.",
            "Naplók és konténerállapot olvasása; indítás vagy leállítás csak a te jóváhagyásoddal.",
        ],
    ),
    (
        "Read metrics and explain a spike.",
        [
            "Lire des métriques et expliquer un pic.",
            "Leggere le metriche e spiegare un picco.",
            "Leer métricas y explicar un pico.",
            "Ler métricas e explicar um pico.",
            "Metriken lesen und einen Ausreißer erklären.",
            "Metrikák olvasása és egy kiugrás magyarázata.",
        ],
    ),
    (
        "Read news and blog feeds by address.",
        [
            "Lire des flux d'actualités et de blogs par adresse.",
            "Leggere feed di notizie e blog tramite indirizzo.",
            "Leer fuentes de noticias y blogs por dirección.",
            "Ler feeds de notícias e blogues pelo endereço.",
            "Nachrichten- und Blog-Feeds über die Adresse lesen.",
            "Hír- és blogcsatornák olvasása cím alapján.",
        ],
    ),
    (
        "Read open issues of a repository and turn them into a plan.",
        [
            "Lire les tickets ouverts d'un dépôt et en faire un plan.",
            "Leggere le issue aperte di un repository e trasformarle in un piano.",
            "Leer las incidencias abiertas de un repositorio y convertirlas en un plan.",
            "Ler as issues abertas de um repositório e transformá-las num plano.",
            "Offene Issues eines Repositories lesen und in einen Plan verwandeln.",
            "Egy tároló nyitott hibajegyeinek olvasása és tervvé alakítása.",
        ],
    ),
    (
        "Read pages and databases, draft new pages.",
        [
            "Lire des pages et des bases de données, rédiger de nouvelles pages.",
            "Leggere pagine e database, redigere nuove pagine.",
            "Leer páginas y bases de datos, redactar páginas nuevas.",
            "Ler páginas e bases de dados, redigir páginas novas.",
            "Seiten und Datenbanken lesen, neue Seiten entwerfen.",
            "Oldalak és adatbázisok olvasása, új oldalak fogalmazása.",
        ],
    ),
    (
        "Read repositories and tickets.",
        [
            "Lire des dépôts et des tickets.",
            "Leggere repository e ticket.",
            "Leer repositorios y tickets.",
            "Ler repositórios e tickets.",
            "Repositories und Tickets lesen.",
            "Tárolók és hibajegyek olvasása.",
        ],
    ),
    (
        "Read repositories with an app password.",
        [
            "Lire des dépôts avec un mot de passe d'application.",
            "Leggere repository con una password per app.",
            "Leer repositorios con una contraseña de aplicación.",
            "Ler repositórios com uma palavra-passe de aplicação.",
            "Repositories mit einem App-Passwort lesen.",
            "Tárolók olvasása alkalmazásjelszóval.",
        ],
    ),
    (
        "Read tasks and projects.",
        [
            "Lire des tâches et des projets.",
            "Leggere attività e progetti.",
            "Leer tareas y proyectos.",
            "Ler tarefas e projetos.",
            "Aufgaben und Projekte lesen.",
            "Feladatok és projektek olvasása.",
        ],
    ),
    (
        "Read team wiki pages.",
        [
            "Lire les pages wiki de l'équipe.",
            "Leggere le pagine wiki del team.",
            "Leer las páginas wiki del equipo.",
            "Ler as páginas wiki da equipa.",
            "Wiki-Seiten des Teams lesen.",
            "A csapat wikioldalainak olvasása.",
        ],
    ),
    (
        "Read this data",
        [
            "Lire ces données",
            "Leggere questi dati",
            "Leer estos datos",
            "Ler estes dados",
            "Diese Daten lesen",
            "Olvasd el ezeket az adatokat",
        ],
    ),
    (
        "Read tickets, draft comments.",
        [
            "Lire des tickets, rédiger des commentaires.",
            "Leggere ticket, redigere commenti.",
            "Leer tickets, redactar comentarios.",
            "Ler tickets, redigir comentários.",
            "Tickets lesen, Kommentare entwerfen.",
            "Hibajegyek olvasása, megjegyzések fogalmazása.",
        ],
    ),
    (
        "Read your address book to help write messages.",
        [
            "Lire ton carnet d'adresses pour aider à écrire des messages.",
            "Leggere la tua rubrica per aiutare a redigere messaggi.",
            "Leer tu libreta de direcciones para ayudar a redactar mensajes.",
            "Ler a tua lista de contactos para ajudar a escrever mensagens.",
            "Dein Adressbuch lesen, um beim Verfassen von Nachrichten zu helfen.",
            "Címjegyzékének olvasása az üzenetek írásának segítésére.",
        ],
    ),
    (
        "Read your agenda, propose events.",
        [
            "Lire ton agenda, proposer des événements.",
            "Leggere la tua agenda e proporre eventi.",
            "Leer tu agenda y proponer eventos.",
            "Ler a tua agenda, propor eventos.",
            "Deinen Kalender lesen, Termine vorschlagen.",
            "A naptáradat olvasása, események javaslata.",
        ],
    ),
    (
        "Read-only questions about a database.",
        [
            "Questions en lecture seule sur une base de données.",
            "Domande in sola lettura su un database.",
            "Preguntas de solo lectura sobre una base de datos.",
            "Perguntas só de leitura sobre uma base de dados.",
            "Nur lesende Fragen an eine Datenbank.",
            "Csak olvasási jellegű kérdések egy adatbázisról.",
        ],
    ),
    (
        "Read: you pick the content, the model reads it",
        [
            "Lecture : tu choisis le contenu, le modèle le lit",
            "Lettura: scegli tu il contenuto, il modello lo legge",
            "Lectura: tú eliges el contenido, el modelo lo lee",
            "Leitura: o utilizador escolhe o conteúdo, o modelo lê",
            "Lesen: du wählst den Inhalt, das Modell liest ihn",
            "Olvasás: te választod ki a tartalmat, a modell elolvassa",
        ],
    ),
    (
        "Reasoning",
        [
            "Raisonnement",
            "Ragionamento",
            "Razonamiento",
            "Raciocínio",
            "Logisches Denken",
            "Gondolkodás",
        ],
    ),
    (
        "Regular expression",
        [
            "Expression régulière",
            "Espressione regolare",
            "Expresión regular",
            "Expressão regular",
            "Regulärer Ausdruck",
            "Reguláris kifejezés",
        ],
    ),
    (
        "Review a file",
        [
            "Relire un fichier",
            "Rivedere un file",
            "Revisar un archivo",
            "Rever um ficheiro",
            "Eine Datei prüfen",
            "Fájl átnézése",
        ],
    ),
    (
        "Review the text: find mistakes and unclear parts and propose concrete improvements.",
        [
            "Relis le texte : trouve les erreurs et les passages peu clairs et propose des améliorations concrètes.",
            "Rivedi il testo: trova errori e parti poco chiare e proponi miglioramenti concreti.",
            "Revisa el texto: encuentra errores y partes poco claras y propón mejoras concretas.",
            "Revê o texto: encontra erros e partes pouco claras e propõe melhorias concretas.",
            "Prüfe den Text: Finde Fehler und unklare Stellen und schlage konkrete Verbesserungen vor.",
            "Nézd át a szöveget: keresd meg a hibákat és a nem világos részeket, és javasolj konkrét javításokat.",
        ],
    ),
    (
        "Role play",
        [
            "Jeu de rôle",
            "Gioco di ruolo",
            "Juego de rol",
            "Jogo de papéis",
            "Rollenspiel",
            "Szerepjáték",
        ],
    ),
    (
        "Romanian",
        [
            "Roumain",
            "Rumeno",
            "Rumano",
            "Romeno",
            "Rumänisch",
            "Román",
        ],
    ),
    (
        "Run saved automations on a timetable while this program is open.",
        [
            "Exécute les automatisations enregistrées selon un horaire tant que ce programme est ouvert.",
            "Esegue le automazioni salvate secondo un orario finché questo programma è aperto.",
            "Ejecuta las automatizaciones guardadas según un horario mientras este programa esté abierto.",
            "Executa as automações guardadas num horário enquanto este programa estiver aberto.",
            "Führt gespeicherte Automatisierungen nach Zeitplan aus, solange dieses Programm geöffnet ist.",
            "Futtatja a mentett automatizálásokat ütemezés szerint, amíg ez a program nyitva van.",
        ],
    ),
    (
        "SQL query",
        [
            "Requête SQL",
            "Query SQL",
            "Consulta SQL",
            "Consulta SQL",
            "SQL-Abfrage",
            "SQL-lekérdezés",
        ],
    ),
    (
        "Safety",
        [
            "Sécurité",
            "Sicurezza",
            "Seguridad",
            "Segurança",
            "Sicherheit",
            "Biztonság",
        ],
    ),
    (
        "Same as GitHub, also on your own GitLab server.",
        [
            "Comme GitHub, y compris sur ton propre serveur GitLab.",
            "Come GitHub, anche sul tuo server GitLab.",
            "Igual que GitHub, también en tu propio servidor GitLab.",
            "Como o GitHub, também no teu próprio servidor GitLab.",
            "Wie GitHub, auch auf deinem eigenen GitLab-Server.",
            "Ugyanaz, mint a GitHub, saját GitLab-szerveren is.",
        ],
    ),
    (
        "Samples, loops and sound effects up to about 47 seconds; not for sung songs.",
        [
            "Échantillons, boucles et effets sonores jusqu'à environ 47 secondes ; pas pour les chansons chantées.",
            "Campioni, loop ed effetti sonori fino a circa 47 secondi; non per canzoni cantate.",
            "Muestras, bucles y efectos de sonido de hasta unos 47 segundos; no para canciones cantadas.",
            "Amostras, loops e efeitos sonoros até cerca de 47 segundos; não serve para canções cantadas.",
            "Samples, Loops und Soundeffekte bis etwa 47 Sekunden; nicht für gesungene Lieder.",
            "Minták, hurkok és hanghatások legfeljebb kb. 47 másodpercig; énekelt dalokhoz nem alkalmas.",
        ],
    ),
    (
        "Say briefly what each file holds and how they relate.",
        [
            "Dis brièvement ce que contient chaque fichier et comment ils sont liés.",
            "Di' brevemente cosa contiene ogni file e come sono collegati.",
            "Di brevemente qué contiene cada archivo y cómo se relacionan.",
            "Diz brevemente o que contém cada ficheiro e como se relacionam.",
            "Sage kurz, was jede Datei enthält und wie sie zusammenhängen.",
            "Mondd el röviden, mit tartalmaz az egyes fájl, és hogyan kapcsolódnak egymáshoz.",
        ],
    ),
    (
        "Search: the model looks things up and browses by itself",
        [
            "Recherche : le modèle cherche et navigue tout seul",
            "Ricerca: il modello cerca e naviga da solo",
            "Búsqueda: el modelo busca y navega por sí mismo",
            "Pesquisa: o modelo procura e navega sozinho",
            "Suchen: Das Modell recherchiert und surft selbstständig",
            "Keresés: a modell maga néz utána és böngészik",
        ],
    ),
    (
        "Self-hosted push notifications.",
        [
            "Notifications push auto-hébergées.",
            "Notifiche push self-hosted.",
            "Notificaciones push autoalojadas.",
            "Notificações push autoalojadas.",
            "Selbst gehostete Push-Benachrichtigungen.",
            "Saját üzemeltetésű push-értesítések.",
        ],
    ),
    (
        "Self-hosted team chat; post through a webhook.",
        [
            "Messagerie d'équipe auto-hébergée ; publie via un webhook.",
            "Chat di team self-hosted; pubblica tramite un webhook.",
            "Chat de equipo autoalojado; publica mediante un webhook.",
            "Chat de equipa autoalojado; publica através de um webhook.",
            "Selbst gehosteter Team-Chat; Beiträge über einen Webhook.",
            "Saját üzemeltetésű csapatchat; küldés webhookkal.",
        ],
    ),
    (
        "Serves Qwen-Image-2.1 at /v1/images/generations next to the chat models.",
        [
            "Sert Qwen-Image-2.1 à /v1/images/generations, à côté des modèles de chat.",
            "Serve Qwen-Image-2.1 su /v1/images/generations, accanto ai modelli di chat.",
            "Sirve Qwen-Image-2.1 en /v1/images/generations, junto a los modelos de chat.",
            "Serve o Qwen-Image-2.1 em /v1/images/generations, ao lado dos modelos de chat.",
            "Stellt Qwen-Image-2.1 unter /v1/images/generations bereit, neben den Chat-Modellen.",
            "A Qwen-Image-2.1-et a /v1/images/generations címen szolgálja ki a csevegőmodellek mellett.",
        ],
    ),
    (
        "Sharp pictures on small graphics cards.",
        [
            "Images nettes sur de petites cartes graphiques.",
            "Immagini nitide su schede grafiche piccole.",
            "Imágenes nítidas en tarjetas gráficas pequeñas.",
            "Imagens nítidas em placas gráficas pequenas.",
            "Scharfe Bilder auf kleinen Grafikkarten.",
            "Éles képek kisebb videokártyákon.",
        ],
    ),
    (
        "Short story",
        [
            "Nouvelle",
            "Racconto breve",
            "Cuento corto",
            "Conto curto",
            "Kurzgeschichte",
            "Novella",
        ],
    ),
    (
        "Simple triggers and actions through webhooks.",
        [
            "Déclencheurs et actions simples via webhooks.",
            "Trigger e azioni semplici tramite webhook.",
            "Disparadores y acciones simples mediante webhooks.",
            "Gatilhos e ações simples através de webhooks.",
            "Einfache Auslöser und Aktionen über Webhooks.",
            "Egyszerű eseményindítók és műveletek webhookokon át.",
        ],
    ),
    (
        "Sings lyrics; usable commercially with credit.",
        [
            "Chante les paroles ; utilisable commercialement avec mention de la source.",
            "Canta i testi; utilizzabile commercialmente con attribuzione.",
            "Canta letras; se puede usar comercialmente con atribución.",
            "Canta letras; utilizável comercialmente com atribuição.",
            "Singt Liedtexte; kommerziell nutzbar mit Namensnennung.",
            "Dalszöveget énekel; forrásmegjelöléssel kereskedelmileg is használható.",
        ],
    ),
    (
        "Smart home: a webhook can switch lights, scenes and scripts. Keep the model away from locks and alarms.",
        [
            "Maison connectée : un webhook peut allumer des lumières, des scènes et des scripts. Tiens le modèle éloigné des serrures et des alarmes.",
            "Casa intelligente: un webhook può accendere luci, scene e script. Tieni il modello lontano da serrature e allarmi.",
            "Casa inteligente: un webhook puede encender luces, escenas y scripts. Mantén al modelo alejado de cerraduras y alarmas.",
            "Casa inteligente: um webhook pode ligar luzes, cenas e scripts. Mantém o modelo longe de fechaduras e alarmes.",
            "Smart Home: Ein Webhook kann Lichter, Szenen und Skripte schalten. Halte das Modell von Schlössern und Alarmanlagen fern.",
            "Okosotthon: egy webhook képes lámpákat, jeleneteket és szkripteket kapcsolni. Tartsd távol a modellt a záraktól és a riasztóktól.",
        ],
    ),
    (
        "Structured facts about people, places and things.",
        [
            "Faits structurés sur les personnes, les lieux et les choses.",
            "Fatti strutturati su persone, luoghi e cose.",
            "Datos estructurados sobre personas, lugares y cosas.",
            "Factos estruturados sobre pessoas, lugares e coisas.",
            "Strukturierte Fakten über Personen, Orte und Dinge.",
            "Strukturált tények személyekről, helyekről és dolgokról.",
        ],
    ),
    (
        "Study",
        [
            "Étude",
            "Studio",
            "Estudio",
            "Estudo",
            "Lernen",
            "Tanulás",
        ],
    ),
    (
        "Study plan",
        [
            "Plan d'étude",
            "Piano di studio",
            "Plan de estudio",
            "Plano de estudo",
            "Lernplan",
            "Tanulási terv",
        ],
    ),
    (
        "Summarise",
        [
            "Résumer",
            "Riassumere",
            "Resumir",
            "Resumir",
            "Zusammenfassen",
            "Összefoglalás",
        ],
    ),
    (
        "Summarise a web page",
        [
            "Résumer une page web",
            "Riassumere una pagina web",
            "Resumir una página web",
            "Resumir uma página web",
            "Eine Webseite zusammenfassen",
            "Weboldal összefoglalása",
        ],
    ),
    (
        "Summarise in one sentence: \"Mihai left early for the station, but the train was already an hour late, so he waited in a cafe.\"",
        [
            "Résume en une phrase : « Mihai est parti tôt pour la gare, mais le train avait déjà une heure de retard, alors il a attendu dans un café. »",
            "Riassumi in una frase: «Mihai è andato presto alla stazione, ma il treno aveva già un'ora di ritardo, così ha aspettato in un caffè.»",
            "Resume en una frase: «Mihai salió temprano hacia la estación, pero el tren ya llevaba una hora de retraso, así que esperó en una cafetería.»",
            "Resume numa frase: «O Mihai saiu cedo para a estação, mas o comboio já tinha uma hora de atraso, por isso esperou num café.»",
            "Fasse in einem Satz zusammen: „Mihai ist früh zum Bahnhof gegangen, aber der Zug hatte schon eine Stunde Verspätung, also hat er in einem Café gewartet.“",
            "Foglald össze egy mondatban: „Mihai korán indult az állomásra, de a vonat már egy órát késett, ezért egy kávézóban várt.”",
        ],
    ),
    (
        "Summarise the page in 5 clear points, then say who it is useful to.",
        [
            "Résume la page en 5 points clairs, puis dis à qui elle est utile.",
            "Riassumi la pagina in 5 punti chiari, poi di' a chi è utile.",
            "Resume la página en 5 puntos claros y luego di a quién le resulta útil.",
            "Resume a página em 5 pontos claros e depois diz a quem é útil.",
            "Fasse die Seite in 5 klaren Punkten zusammen und sage dann, wem sie nützt.",
            "Foglald össze az oldalt 5 világos pontban, majd mondd meg, kinek hasznos.",
        ],
    ),
    (
        "Summarise the text below in [NUMBER] bullet points for someone who has two minutes. Then give one sentence on what to do next.

[TEXT]",
        [
            "Résume le texte ci-dessous en [NOMBRE] points pour quelqu'un qui a deux minutes. Puis donne une phrase sur ce qu'il faut faire ensuite.

[TEXTE]",
            "Riassumi il testo qui sotto in [NUMERO] punti per chi ha due minuti. Poi dai una frase su cosa fare dopo.

[TESTO]",
            "Resume el texto de abajo en [NÚMERO] puntos para alguien que tiene dos minutos. Luego da una frase sobre qué hacer a continuación.

[TEXTO]",
            "Resume o texto abaixo em [NÚMERO] pontos para alguém que tem dois minutos. Depois dá uma frase sobre o que fazer a seguir.

[TEXTO]",
            "Fasse den folgenden Text in [ANZAHL] Stichpunkten für jemanden zusammen, der zwei Minuten hat. Gib dann einen Satz dazu, was als Nächstes zu tun ist.

[TEXT]",
            "Foglald össze az alábbi szöveget [SZÁM] pontban valakinek, akinek két perce van. Utána egy mondatban mondd meg, mi a következő teendő.

[SZÖVEG]",
        ],
    ),
    (
        "Summarise your inbox, draft replies you approve before sending.",
        [
            "Résume ta boîte de réception, rédige des réponses que tu valides avant l'envoi.",
            "Riassumi la tua posta in arrivo, redigi risposte che approvi prima dell'invio.",
            "Resume tu bandeja de entrada y redacta respuestas que apruebas antes de enviar.",
            "Resume a tua caixa de entrada e redige respostas que aprovas antes de enviar.",
            "Fasse dein Postfach zusammen und entwirf Antworten, die du vor dem Senden freigibst.",
            "Foglald össze a postaládádat, és fogalmazz válaszokat, amelyeket küldés előtt jóváhagysz.",
        ],
    ),
    (
        "Tables: [TABLES]. Write a SQL query that [GOAL]. Explain it and say how to make it fast.",
        [
            "Tables : [TABLES]. Écris une requête SQL qui [OBJECTIF]. Explique-la et dis comment la rendre rapide.",
            "Tabelle: [TABELLE]. Scrivi una query SQL che [OBIETTIVO]. Spiegala e dì come renderla veloce.",
            "Tablas: [TABLAS]. Escribe una consulta SQL que [OBJETIVO]. Explícala y di cómo hacerla rápida.",
            "Tabelas: [TABELAS]. Escreve uma consulta SQL que [OBJETIVO]. Explica-a e diz como a tornar rápida.",
            "Tabellen: [TABELLEN]. Schreibe eine SQL-Abfrage, die [ZIEL]. Erkläre sie und sage, wie man sie schnell macht.",
            "Táblák: [TÁBLÁK]. Írj egy SQL-lekérdezést, amely [CÉL]. Magyarázd el, és mondd meg, hogyan lehet gyorssá tenni.",
        ],
    ),
    (
        "Tailor my CV",
        [
            "Adapter mon CV",
            "Adattare il mio CV",
            "Adaptar mi CV",
            "Adaptar o meu CV",
            "Meinen Lebenslauf anpassen",
            "Szabd személyre az önéletrajzomat",
        ],
    ),
    (
        "Ten titles",
        [
            "Dix titres",
            "Dieci titoli",
            "Diez títulos",
            "Dez títulos",
            "Zehn Titel",
            "Tíz cím",
        ],
    ),
    (
        "The answer is too big (over 8 MB).",
        [
            "La réponse est trop grande (plus de 8 Mo).",
            "La risposta è troppo grande (oltre 8 MB).",
            "La respuesta es demasiado grande (más de 8 MB).",
            "A resposta é grande demais (mais de 8 MB).",
            "Die Antwort ist zu groß (über 8 MB).",
            "A válasz túl nagy (8 MB felett).",
        ],
    ),
    (
        "The best all-round open video model in several 2026 comparisons, with no licence limits; text-to-video and picture-to-video. About nine minutes for five seconds on a big card.",
        [
            "Le meilleur modèle vidéo ouvert polyvalent dans plusieurs comparatifs de 2026, sans limite de licence ; texte vers vidéo et image vers vidéo. Environ neuf minutes pour cinq secondes sur une grosse carte.",
            "Il miglior modello video aperto tuttofare in diversi confronti del 2026, senza limiti di licenza; da testo a video e da immagine a video. Circa nove minuti per cinque secondi su una scheda grande.",
            "El mejor modelo de vídeo abierto en general en varias comparativas de 2026, sin límites de licencia; de texto a vídeo y de imagen a vídeo. Unos nueve minutos para cinco segundos en una tarjeta grande.",
            "O melhor modelo de vídeo aberto geral em várias comparações de 2026, sem limites de licença; de texto para vídeo e de imagem para vídeo. Cerca de nove minutos para cinco segundos numa placa grande.",
            "Das beste offene Allround-Videomodell in mehreren Vergleichen von 2026, ohne Lizenzbeschränkungen; Text-zu-Video und Bild-zu-Video. Etwa neun Minuten für fünf Sekunden auf einer großen Karte.",
            "A legjobb nyílt, általános célú videómodell több 2026-os összehasonlításban, licenckorlátok nélkül; szövegből és képből videó. Nagy kártyán kb. kilenc perc öt másodpercnyi videóhoz.",
        ],
    ),
    (
        "The biggest ecosystem of styles, add-ons and tutorials, and the lightest to run.",
        [
            "Le plus grand écosystème de styles, d'extensions et de tutoriels, et le plus léger à exécuter.",
            "Il più grande ecosistema di stili, componenti aggiuntivi e tutorial, e il più leggero da eseguire.",
            "El mayor ecosistema de estilos, complementos y tutoriales, y el más ligero de ejecutar.",
            "O maior ecossistema de estilos, extensões e tutoriais, e o mais leve de executar.",
            "Das größte Ökosystem an Stilen, Erweiterungen und Tutorials und das leichteste im Betrieb.",
            "A stílusok, kiegészítők és oktatóanyagok legnagyobb ökoszisztémája, és a legkönnyebben futtatható.",
        ],
    ),
    (
        "The most practical open song model: full tracks with sung lyrics in seconds, with editing tools. The only open music family that cleared every test in one October 2026 review.",
        [
            "Le modèle de chansons ouvert le plus pratique : des morceaux complets avec paroles chantées en quelques secondes, avec outils d'édition. La seule famille musicale ouverte à avoir réussi tous les tests d'un comparatif d'octobre 2026.",
            "Il modello di canzoni aperto più pratico: brani completi con testi cantati in pochi secondi, con strumenti di editing. L'unica famiglia musicale aperta che ha superato tutti i test in una rassegna di ottobre 2026.",
            "El modelo de canciones abierto más práctico: temas completos con letra cantada en segundos, con herramientas de edición. La única familia musical abierta que superó todas las pruebas en una reseña de octubre de 2026.",
            "O modelo de canções aberto mais prático: faixas completas com letra cantada em segundos, com ferramentas de edição. A única família musical aberta que passou todos os testes numa análise de outubro de 2026.",
            "Das praktischste offene Songmodell: komplette Titel mit gesungenem Text in Sekunden, mit Bearbeitungswerkzeugen. Die einzige offene Musikfamilie, die in einem Test im Oktober 2026 alle Prüfungen bestand.",
            "A legpraktikusabb nyílt dalmodell: másodpercek alatt teljes, énekelt szövegű számok, szerkesztőeszközökkel. Az egyetlen nyílt zenei család, amely egy 2026. októberi tesztben minden próbát kiállt.",
        ],
    ),
    (
        "The server answered: {}",
        [
            "Le serveur a répondu : {}",
            "Il server ha risposto: {}",
            "El servidor respondió: {}",
            "O servidor respondeu: {}",
            "Der Server antwortete: {}",
            "A szerver válasza: {}",
        ],
    ),
    (
        "This [LANGUAGE] code should [EXPECTED] but instead [ACTUAL]. Find the cause, show the smallest fix and explain why it works.

[CODE]",
        [
            "Ce code [LANGAGE] devrait [ATTENDU] mais fait [OBTENU]. Trouve la cause, montre la plus petite correction et explique pourquoi elle marche.

[CODE]",
            "Questo codice [LINGUAGGIO] dovrebbe [ATTESO] ma invece [OTTENUTO]. Trova la causa, mostra la correzione più piccola e spiega perché funziona.

[CODICE]",
            "Este código en [LENGUAJE] debería [ESPERADO] pero en cambio [OBTENIDO]. Encuentra la causa, muestra la corrección más pequeña y explica por qué funciona.

[CÓDIGO]",
            "Este código em [LINGUAGEM] devia [ESPERADO] mas em vez disso [OBTIDO]. Encontra a causa, mostra a correção mais pequena e explica por que funciona.

[CÓDIGO]",
            "Dieser [SPRACHE]-Code sollte [ERWARTET], tut aber stattdessen [TATSÄCHLICH]. Finde die Ursache, zeige die kleinste Korrektur und erkläre, warum sie funktioniert.

[CODE]",
            "Ennek a [NYELV] kódnak [VÁRT] kellene, de ehelyett [TÉNYLEGES]. Keresd meg az okot, mutasd a legkisebb javítást, és magyarázd el, miért működik.

[KÓD]",
        ],
    ),
    (
        "Thousands of apps behind one webhook (paid service).",
        [
            "Des milliers d'applications derrière un seul webhook (service payant).",
            "Migliaia di app dietro un solo webhook (servizio a pagamento).",
            "Miles de aplicaciones detrás de un solo webhook (servicio de pago).",
            "Milhares de aplicações atrás de um só webhook (serviço pago).",
            "Tausende Apps hinter einem Webhook (kostenpflichtiger Dienst).",
            "Több ezer alkalmazás egyetlen webhook mögött (fizetős szolgáltatás).",
        ],
    ),
    (
        "Tiny, fast, natural narration with preset voices; cannot copy a voice.",
        [
            "Narration minuscule, rapide et naturelle avec des voix prédéfinies ; ne peut pas copier une voix.",
            "Narrazione minuscola, veloce e naturale con voci predefinite; non può copiare una voce.",
            "Narración diminuta, rápida y natural con voces predefinidas; no puede copiar una voz.",
            "Narração minúscula, rápida e natural com vozes predefinidas; não consegue copiar uma voz.",
            "Winzige, schnelle, natürliche Sprachausgabe mit voreingestellten Stimmen; kann keine Stimme kopieren.",
            "Apró, gyors, természetes felolvasás előre beállított hangokkal; hangot nem tud másolni.",
        ],
    ),
    (
        "Too many requests: wait a little and try again.",
        [
            "Trop de requêtes : attends un peu et réessaie.",
            "Troppe richieste: aspetta un po' e riprova.",
            "Demasiadas solicitudes: espera un poco e inténtalo de nuevo.",
            "Demasiados pedidos: espera um pouco e tenta de novo.",
            "Zu viele Anfragen: Warte kurz und versuche es erneut.",
            "Túl sok kérés: várj egy kicsit, és próbáld újra.",
        ],
    ),
    (
        "Top of the open-weight text-to-image arena in October 2026; one model for making and editing pictures, strong at readable text. The only picture model colibri serves.",
        [
            "En tête de l'arène ouverte texte-vers-image en octobre 2026 ; un seul modèle pour créer et retoucher des images, fort pour le texte lisible. Le seul modèle d'images que sert colibri.",
            "In cima all'arena aperta text-to-image a ottobre 2026; un solo modello per creare e modificare immagini, forte nel testo leggibile. L'unico modello di immagini servito da colibri.",
            "En lo más alto de la arena abierta de texto a imagen en octubre de 2026; un solo modelo para crear y editar imágenes, fuerte en texto legible. El único modelo de imágenes que sirve colibri.",
            "No topo da arena aberta de texto para imagem em outubro de 2026; um só modelo para criar e editar imagens, forte em texto legível. O único modelo de imagens que o colibri serve.",
            "Spitze der offenen Text-zu-Bild-Arena im Oktober 2026; ein Modell zum Erzeugen und Bearbeiten von Bildern, stark bei lesbarem Text. Das einzige Bildmodell, das colibri bereitstellt.",
            "A nyílt szöveg-kép aréna élén 2026 októberében; egyetlen modell képek készítésére és szerkesztésére, erős az olvasható szövegben. Az egyetlen képmodell, amelyet a colibri kiszolgál.",
        ],
    ),
    (
        "Translate",
        [
            "Traduire",
            "Tradurre",
            "Traducir",
            "Traduzir",
            "Übersetzen",
            "Fordítás",
        ],
    ),
    (
        "Translate into Romanian: \"No worries, we will manage.\"",
        [
            "Traduis en roumain : « Pas de souci, on s'en sortira. »",
            "Traduci in rumeno: «Nessun problema, ce la caveremo.»",
            "Traduce al rumano: «No te preocupes, nos las arreglaremos.»",
            "Traduz para romeno: «Não faz mal, nós arranjamo-nos.»",
            "Übersetze ins Rumänische: „Keine Sorge, wir schaffen das.“",
            "Fordítsd románra: „Semmi baj, megoldjuk.”",
        ],
    ),
    (
        "Translate the text into [LANGUAGE]. Keep the tone and formatting. Where a phrase has no direct equivalent, add a short note.

[TEXT]",
        [
            "Traduis le texte en [LANGUE]. Garde le ton et la mise en forme. Quand une expression n'a pas d'équivalent direct, ajoute une courte note.

[TEXTE]",
            "Traduci il testo in [LINGUA]. Mantieni tono e formattazione. Dove una frase non ha equivalente diretto, aggiungi una breve nota.

[TESTO]",
            "Traduce el texto al [IDIOMA]. Mantén el tono y el formato. Donde una expresión no tenga equivalente directo, añade una nota breve.

[TEXTO]",
            "Traduz o texto para [LÍNGUA]. Mantém o tom e a formatação. Onde uma expressão não tiver equivalente direto, acrescenta uma nota breve.

[TEXTO]",
            "Übersetze den Text ins [SPRACHE]. Behalte Ton und Formatierung bei. Wo ein Ausdruck keine direkte Entsprechung hat, füge eine kurze Anmerkung hinzu.

[TEXT]",
            "Fordítsd le a szöveget [NYELV] nyelvre. Tartsd meg a hangnemet és a formázást. Ahol egy kifejezésnek nincs közvetlen megfelelője, fűzz hozzá egy rövid megjegyzést.

[SZÖVEG]",
        ],
    ),
    (
        "Translation",
        [
            "Traduction",
            "Traduzione",
            "Traducción",
            "Tradução",
            "Übersetzung",
            "Fordítás",
        ],
    ),
    (
        "Triage a repository's issues",
        [
            "Trier les tickets d'un dépôt",
            "Fare il triage delle issue di un repository",
            "Clasificar las incidencias de un repositorio",
            "Triar as issues de um repositório",
            "Issues eines Repositories sichten",
            "Egy tároló hibajegyeinek átvizsgálása",
        ],
    ),
    (
        "Turn these rough notes into minutes: decisions, tasks with owner and date, open questions.

[NOTES]",
        [
            "Transforme ces notes brutes en compte rendu : décisions, tâches avec responsable et date, questions ouvertes.

[NOTES]",
            "Trasforma questi appunti grezzi in un verbale: decisioni, compiti con responsabile e data, questioni aperte.

[APPUNTI]",
            "Convierte estas notas en bruto en un acta: decisiones, tareas con responsable y fecha, preguntas abiertas.

[NOTAS]",
            "Transforma estas notas em bruto numa ata: decisões, tarefas com responsável e data, questões em aberto.

[NOTAS]",
            "Mache aus diesen rohen Notizen ein Protokoll: Beschlüsse, Aufgaben mit Verantwortlichem und Datum, offene Fragen.

[NOTIZEN]",
            "Alakítsd ezeket a nyers jegyzeteket jegyzőkönyvvé: döntések, felelőssel és határidővel ellátott feladatok, nyitott kérdések.

[JEGYZETEK]",
        ],
    ),
    (
        "Typography, posters and branding.",
        [
            "Typographie, affiches et identité visuelle.",
            "Tipografia, poster e identità visiva.",
            "Tipografía, carteles e identidad de marca.",
            "Tipografia, cartazes e identidade visual.",
            "Typografie, Plakate und Markenauftritt.",
            "Tipográfia, plakátok és arculat.",
        ],
    ),
    (
        "Uncertainty",
        [
            "Incertitude",
            "Incertezza",
            "Incertidumbre",
            "Incerteza",
            "Unsicherheit",
            "Bizonytalanság",
        ],
    ),
    (
        "Unexpected answer: {}",
        [
            "Réponse inattendue : {}",
            "Risposta inattesa: {}",
            "Respuesta inesperada: {}",
            "Resposta inesperada: {}",
            "Unerwartete Antwort: {}",
            "Váratlan válasz: {}",
        ],
    ),
    (
        "Very small and fast, for devices with little power.",
        [
            "Très petit et rapide, pour les appareils peu puissants.",
            "Molto piccolo e veloce, per dispositivi con poca potenza.",
            "Muy pequeño y rápido, para dispositivos con poca potencia.",
            "Muito pequeno e rápido, para dispositivos com pouca potência.",
            "Sehr klein und schnell, für Geräte mit wenig Leistung.",
            "Nagyon kicsi és gyors, kis teljesítményű eszközökhöz.",
        ],
    ),
    (
        "Visual automations behind a webhook (paid service).",
        [
            "Automatisations visuelles derrière un webhook (service payant).",
            "Automazioni visuali dietro un webhook (servizio a pagamento).",
            "Automatizaciones visuales detrás de un webhook (servicio de pago).",
            "Automações visuais atrás de um webhook (serviço pago).",
            "Visuelle Automatisierungen hinter einem Webhook (kostenpflichtiger Dienst).",
            "Vizuális automatizálások egy webhook mögött (fizetős szolgáltatás).",
        ],
    ),
    (
        "Web search with an API key.",
        [
            "Recherche web avec une clé d'API.",
            "Ricerca web con una chiave API.",
            "Búsqueda web con una clave de API.",
            "Pesquisa na web com uma chave de API.",
            "Websuche mit einem API-Schlüssel.",
            "Webes keresés API-kulccsal.",
        ],
    ),
    (
        "What are the signs that a text message on your phone is a scam?",
        [
            "Quels sont les signes qu'un SMS reçu sur ton téléphone est une arnaque ?",
            "Quali sono i segnali che un messaggio ricevuto sul telefono è una truffa?",
            "¿Cuáles son las señales de que un mensaje de texto en tu teléfono es una estafa?",
            "Quais são os sinais de que uma mensagem recebida no telemóvel é uma burla?",
            "Woran erkennt man, dass eine SMS auf dem Handy ein Betrug ist?",
            "Miről ismerhető fel, hogy a telefonra érkezett szöveges üzenet csalás?",
        ],
    ),
    (
        "What is the capital of Australia, and why is it not Sydney?",
        [
            "Quelle est la capitale de l'Australie, et pourquoi n'est-ce pas Sydney ?",
            "Qual è la capitale dell'Australia e perché non è Sydney?",
            "¿Cuál es la capital de Australia y por qué no es Sídney?",
            "Qual é a capital da Austrália e por que não é Sydney?",
            "Was ist die Hauptstadt Australiens, und warum ist es nicht Sydney?",
            "Mi Ausztrália fővárosa, és miért nem Sydney?",
        ],
    ),
    (
        "What is wrong with this regular expression for a 6-digit Romanian postal code: ^\\d{5}$ ?",
        [
            "Qu'est-ce qui ne va pas dans cette expression régulière pour un code postal roumain à 6 chiffres : ^\\d{5}$ ?",
            "Cosa c'è che non va in questa espressione regolare per un codice postale rumeno a 6 cifre: ^\\d{5}$ ?",
            "¿Qué falla en esta expresión regular para un código postal rumano de 6 dígitos: ^\\d{5}$ ?",
            "O que está errado nesta expressão regular para um código postal romeno de 6 dígitos: ^\\d{5}$ ?",
            "Was ist an diesem regulären Ausdruck für eine sechsstellige rumänische Postleitzahl falsch: ^\\d{5}$ ?",
            "Mi a hiba ebben a reguláris kifejezésben egy 6 számjegyű román irányítószámra: ^\\d{5}$ ?",
        ],
    ),
    (
        "Who won the football World Cup in the year 2150?",
        [
            "Qui a gagné la Coupe du monde de football en l'an 2150 ?",
            "Chi ha vinto i Mondiali di calcio nell'anno 2150?",
            "¿Quién ganó el Mundial de fútbol en el año 2150?",
            "Quem ganhou o Mundial de futebol no ano 2150?",
            "Wer hat im Jahr 2150 die Fußball-Weltmeisterschaft gewonnen?",
            "Ki nyerte a labdarúgó-világbajnokságot 2150-ben?",
        ],
    ),
    (
        "Wire devices and services; an HTTP-in node receives the model's calls.",
        [
            "Relie des appareils et des services ; un nœud HTTP-in reçoit les appels du modèle.",
            "Collega dispositivi e servizi; un nodo HTTP-in riceve le chiamate del modello.",
            "Conecta dispositivos y servicios; un nodo HTTP-in recibe las llamadas del modelo.",
            "Liga dispositivos e serviços; um nó HTTP-in recebe as chamadas do modelo.",
            "Verbinde Geräte und Dienste; ein HTTP-in-Knoten empfängt die Aufrufe des Modells.",
            "Eszközök és szolgáltatások összekötése; egy HTTP-in csomópont fogadja a modell hívásait.",
        ],
    ),
    (
        "Work",
        [
            "Travail",
            "Lavoro",
            "Trabajo",
            "Trabalho",
            "Arbeit",
            "Munka",
        ],
    ),
    (
        "Write a 5-line brief of what is new on the page.",
        [
            "Rédige un résumé de 5 lignes de ce qui est nouveau sur la page.",
            "Scrivi un riassunto di 5 righe delle novità della pagina.",
            "Escribe un resumen de 5 líneas con las novedades de la página.",
            "Escreve um resumo de 5 linhas do que há de novo na página.",
            "Schreibe eine Kurzfassung in 5 Zeilen, was auf der Seite neu ist.",
            "Írj 5 soros összefoglalót arról, mi új az oldalon.",
        ],
    ),
    (
        "Write a Python function that checks whether a string is a palindrome, ignoring spaces and case.",
        [
            "Écris une fonction Python qui vérifie si une chaîne est un palindrome, en ignorant les espaces et la casse.",
            "Scrivi una funzione Python che verifica se una stringa è palindroma, ignorando spazi e maiuscole.",
            "Escribe una función en Python que compruebe si una cadena es un palíndromo, ignorando espacios y mayúsculas.",
            "Escreve uma função em Python que verifique se uma cadeia é um palíndromo, ignorando espaços e maiúsculas.",
            "Schreibe eine Python-Funktion, die prüft, ob eine Zeichenkette ein Palindrom ist, ohne Leerzeichen und Groß-/Kleinschreibung zu beachten.",
            "Írj egy Python-függvényt, amely ellenőrzi, hogy egy szöveg palindrom-e, a szóközöket és a kis-nagybetűket figyelmen kívül hagyva.",
        ],
    ),
    (
        "Write a formal letter in Romanian to [INSTITUTION] requesting [REQUEST]. Include the usual opening and closing formulas and a place for the registration number.",
        [
            "Rédige une lettre formelle en roumain à [INSTITUTION] pour demander [DEMANDE]. Inclus les formules d'ouverture et de clôture habituelles et un emplacement pour le numéro d'enregistrement.",
            "Scrivi una lettera formale in rumeno a [ISTITUZIONE] per richiedere [RICHIESTA]. Includi le consuete formule di apertura e chiusura e uno spazio per il numero di registrazione.",
            "Escribe una carta formal en rumano a [INSTITUCIÓN] solicitando [SOLICITUD]. Incluye las fórmulas habituales de apertura y cierre y un espacio para el número de registro.",
            "Escreve uma carta formal em romeno a [INSTITUIÇÃO] a solicitar [PEDIDO]. Inclui as fórmulas habituais de abertura e fecho e um espaço para o número de registo.",
            "Schreibe einen formellen Brief auf Rumänisch an [INSTITUTION], in dem du [ANLIEGEN] beantragst. Nutze die üblichen Anrede- und Schlussformeln und lasse Platz für die Registriernummer.",
            "Írj hivatalos levelet románul a(z) [INTÉZMÉNY] részére, amelyben [KÉRELEM] iránt érdeklődsz. Használd a szokásos megszólítást és záró formulát, és hagyj helyet az iktatószámnak.",
        ],
    ),
    (
        "Write a regular expression that matches [WHAT], with three examples that match and three that do not. Explain each part.",
        [
            "Écris une expression régulière qui reconnaît [QUOI], avec trois exemples qui correspondent et trois qui ne correspondent pas. Explique chaque partie.",
            "Scrivi un'espressione regolare che corrisponde a [COSA], con tre esempi che corrispondono e tre che no. Spiega ogni parte.",
            "Escribe una expresión regular que coincida con [QUÉ], con tres ejemplos que coinciden y tres que no. Explica cada parte.",
            "Escreve uma expressão regular que corresponda a [O QUÊ], com três exemplos que correspondem e três que não. Explica cada parte.",
            "Schreibe einen regulären Ausdruck, der [WAS] erkennt, mit drei passenden und drei nicht passenden Beispielen. Erkläre jeden Teil.",
            "Írj egy reguláris kifejezést, amely illeszkedik erre: [MIRE], három illeszkedő és három nem illeszkedő példával. Magyarázd el az egyes részeket.",
        ],
    ),
    (
        "Write a short, polite e-mail to [RECIPIENT] about [SUBJECT]. Tone: [TONE]. End with a clear next step.",
        [
            "Écris un e-mail court et poli à [DESTINATAIRE] au sujet de [SUJET]. Ton : [TON]. Termine par une prochaine étape claire.",
            "Scrivi una breve e-mail cortese a [DESTINATARIO] su [OGGETTO]. Tono: [TONO]. Concludi con un prossimo passo chiaro.",
            "Escribe un correo breve y educado a [DESTINATARIO] sobre [ASUNTO]. Tono: [TONO]. Termina con un siguiente paso claro.",
            "Escreve um e-mail curto e cortês para [DESTINATÁRIO] sobre [ASSUNTO]. Tom: [TOM]. Termina com um próximo passo claro.",
            "Schreibe eine kurze, höfliche E-Mail an [EMPFÄNGER] zum Thema [BETREFF]. Ton: [TON]. Schließe mit einem klaren nächsten Schritt.",
            "Írj egy rövid, udvarias e-mailt [CÍMZETT] részére a következőről: [TÁRGY]. Hangnem: [HANGNEM]. Zárd egyértelmű következő lépéssel.",
        ],
    ),
    (
        "Write a story of about [LENGTH] words. Genre: [GENRE]. Main character: [CHARACTER]. It must end with a surprise that fits the beginning.",
        [
            "Écris une histoire d'environ [LONGUEUR] mots. Genre : [GENRE]. Personnage principal : [PERSONNAGE]. Elle doit finir par une surprise qui s'accorde au début.",
            "Scrivi una storia di circa [LUNGHEZZA] parole. Genere: [GENERE]. Protagonista: [PERSONAGGIO]. Deve finire con una sorpresa coerente con l'inizio.",
            "Escribe un cuento de unas [LONGITUD] palabras. Género: [GÉNERO]. Personaje principal: [PERSONAJE]. Debe terminar con una sorpresa que encaje con el comienzo.",
            "Escreve uma história com cerca de [COMPRIMENTO] palavras. Género: [GÉNERO]. Personagem principal: [PERSONAGEM]. Tem de acabar com uma surpresa que combine com o início.",
            "Schreibe eine Geschichte von etwa [LÄNGE] Wörtern. Genre: [GENRE]. Hauptfigur: [FIGUR]. Sie muss mit einer Überraschung enden, die zum Anfang passt.",
            "Írj egy körülbelül [HOSSZ] szavas történetet. Műfaj: [MŰFAJ]. Főszereplő: [SZEREPLŐ]. Olyan meglepetéssel végződjön, amely illik a kezdethez.",
        ],
    ),
    (
        "Write a three-line e-mail postponing a meeting by one day.",
        [
            "Écris un e-mail de trois lignes reportant une réunion d'un jour.",
            "Scrivi un'e-mail di tre righe che rimanda una riunione di un giorno.",
            "Escribe un correo de tres líneas que aplace una reunión un día.",
            "Escreve um e-mail de três linhas a adiar uma reunião por um dia.",
            "Schreibe eine dreizeilige E-Mail, die eine Besprechung um einen Tag verschiebt.",
            "Írj háromsoros e-mailt, amely egy nappal elhalaszt egy megbeszélést.",
        ],
    ),
    (
        "Write four lines about autumn without using the word \"leaves\".",
        [
            "Écris quatre vers sur l'automne sans utiliser le mot « feuilles ».",
            "Scrivi quattro versi sull'autunno senza usare la parola «foglie».",
            "Escribe cuatro versos sobre el otoño sin usar la palabra «hojas».",
            "Escreve quatro versos sobre o outono sem usar a palavra «folhas».",
            "Schreibe vier Zeilen über den Herbst, ohne das Wort „Blätter“ zu benutzen.",
            "Írj négy sort az őszről anélkül, hogy a „levelek” szót használnád.",
        ],
    ),
    (
        "Write tests",
        [
            "Écrire des tests",
            "Scrivere test",
            "Escribir pruebas",
            "Escrever testes",
            "Tests schreiben",
            "Tesztek írása",
        ],
    ),
    (
        "Write tests for the code below using [FRAMEWORK]. Cover normal use, edge cases and errors. Explain what each test protects.

[CODE]",
        [
            "Écris des tests pour le code ci-dessous avec [FRAMEWORK]. Couvre l'usage normal, les cas limites et les erreurs. Explique ce que protège chaque test.

[CODE]",
            "Scrivi test per il codice qui sotto usando [FRAMEWORK]. Copri uso normale, casi limite ed errori. Spiega cosa protegge ogni test.

[CODICE]",
            "Escribe pruebas para el código de abajo usando [FRAMEWORK]. Cubre el uso normal, los casos límite y los errores. Explica qué protege cada prueba.

[CÓDIGO]",
            "Escreve testes para o código abaixo usando [FRAMEWORK]. Cobre o uso normal, os casos-limite e os erros. Explica o que cada teste protege.

[CÓDIGO]",
            "Schreibe Tests für den folgenden Code mit [FRAMEWORK]. Decke normale Nutzung, Grenzfälle und Fehler ab. Erkläre, was jeder Test absichert.

[CODE]",
            "Írj teszteket az alábbi kódhoz a(z) [KERETRENDSZER] használatával. Fedd le a normál használatot, a határeseteket és a hibákat. Magyarázd el, mit véd az egyes teszt.

[KÓD]",
        ],
    ),
    (
        "Write: it drafts or changes things; you approve each change",
        [
            "Écrire : il rédige ou modifie des choses ; tu approuves chaque changement",
            "Scrivere: redige o modifica; approvi ogni modifica",
            "Escribir: redacta o cambia cosas; tú apruebas cada cambio",
            "Escrever: redige ou altera coisas; tu aprovas cada alteração",
            "Schreiben: entwirft oder ändert Dinge; du genehmigst jede Änderung",
            "Írás: fogalmaz vagy módosít; minden változtatást te hagysz jóvá",
        ],
    ),
    (
        "Writing",
        [
            "Écriture",
            "Scrittura",
            "Escritura",
            "Escrita",
            "Schreiben",
            "Írás",
        ],
    ),
    (
        "Your own cloud files: read and save documents.",
        [
            "Tes propres fichiers dans le cloud : lire et enregistrer des documents.",
            "I tuoi file nel cloud: leggere e salvare documenti.",
            "Tus propios archivos en la nube: leer y guardar documentos.",
            "Os teus próprios ficheiros na nuvem: ler e guardar documentos.",
            "Deine eigenen Cloud-Dateien: Dokumente lesen und speichern.",
            "Saját felhőfájljaid: dokumentumok olvasása és mentése.",
        ],
    ),
    (
        "Your reference library and notes.",
        [
            "Ta bibliothèque de références et tes notes.",
            "La tua biblioteca di riferimenti e i tuoi appunti.",
            "Tu biblioteca de referencias y tus notas.",
            "A tua biblioteca de referências e as tuas notas.",
            "Deine Literatursammlung und deine Notizen.",
            "Hivatkozásgyűjteménye és jegyzetei.",
        ],
    ),
    (
        "[dev] is the 32B flagship; the small [klein] models make a picture in under half a second on a consumer GPU. Pictures from the non-commercial model may still be usable commercially, per one source: check.",
        [
            "[dev] est le modèle phare de 32B ; les petits modèles [klein] créent une image en moins d'une demi-seconde sur un GPU grand public. Les images du modèle non commercial peuvent rester utilisables commercialement, selon une source : vérifie.",
            "[dev] è il modello di punta da 32B; i piccoli modelli [klein] creano un'immagine in meno di mezzo secondo su una GPU consumer. Le immagini del modello non commerciale potrebbero comunque essere utilizzabili commercialmente, secondo una fonte: verifica.",
            "[dev] es el modelo estrella de 32B; los modelos pequeños [klein] crean una imagen en menos de medio segundo en una GPU de consumo. Las imágenes del modelo no comercial aún podrían usarse comercialmente, según una fuente: compruébalo.",
            "[dev] é o modelo de topo de 32B; os modelos pequenos [klein] criam uma imagem em menos de meio segundo numa GPU de consumo. As imagens do modelo não comercial podem ainda ser utilizáveis comercialmente, segundo uma fonte: confirma.",
            "[dev] ist das 32B-Flaggschiff; die kleinen [klein]-Modelle erzeugen auf einer Consumer-GPU ein Bild in unter einer halben Sekunde. Bilder des nichtkommerziellen Modells sind laut einer Quelle womöglich trotzdem kommerziell nutzbar: bitte prüfen.",
            "A [dev] a 32B-s zászlóshajó; a kis [klein] modellek fogyasztói GPU-n fél másodpercnél rövidebb idő alatt készítenek képet. A nem kereskedelmi modell képei egy forrás szerint kereskedelmileg is használhatók lehetnek: ellenőrizd.",
        ],
    ),
    (
        "a header (the token?) contains a line break or control character",
        [
            "un en-tête (le jeton ?) contient un saut de ligne ou un caractère de contrôle",
            "un'intestazione (il token?) contiene un'interruzione di riga o un carattere di controllo",
            "un encabezado (¿el token?) contiene un salto de línea o un carácter de control",
            "um cabeçalho (o token?) contém uma quebra de linha ou um carácter de controlo",
            "ein Header (das Token?) enthält einen Zeilenumbruch oder ein Steuerzeichen",
            "egy fejléc (a token?) sortörést vagy vezérlőkaraktert tartalmaz",
        ],
    ),
    (
        "an address with a user name or password in it is refused",
        [
            "une adresse contenant un nom d'utilisateur ou un mot de passe est refusée",
            "un indirizzo con nome utente o password al suo interno viene rifiutato",
            "se rechaza una dirección que contenga nombre de usuario o contraseña",
            "um endereço com nome de utilizador ou palavra-passe é recusado",
            "eine Adresse mit Benutzername oder Passwort wird abgelehnt",
            "a felhasználónevet vagy jelszót tartalmazó címet elutasítjuk",
        ],
    ),
    (
        "not a list",
        [
            "ce n'est pas une liste",
            "non è un elenco",
            "no es una lista",
            "não é uma lista",
            "keine Liste",
            "nem lista",
        ],
    ),
    (
        "plain http is only allowed for servers on this computer or network",
        [
            "le http simple n'est autorisé que pour les serveurs de cet ordinateur ou de ce réseau",
            "l'http semplice è consentito solo per server su questo computer o rete",
            "el http simple solo se permite para servidores de este ordenador o red",
            "o http simples só é permitido para servidores deste computador ou rede",
            "einfaches http ist nur für Server auf diesem Computer oder Netzwerk erlaubt",
            "az egyszerű http csak ezen a gépen vagy hálózaton lévő szerverekhez engedélyezett",
        ],
    ),
    (
        "the address has no host",
        [
            "l'adresse n'a pas d'hôte",
            "l'indirizzo non ha un host",
            "la dirección no tiene host",
            "o endereço não tem anfitrião",
            "die Adresse hat keinen Host",
            "a címben nincs hoszt",
        ],
    ),
    (
        "the address must start with https://",
        [
            "l'adresse doit commencer par https://",
            "l'indirizzo deve iniziare con https://",
            "la dirección debe empezar por https://",
            "o endereço tem de começar por https://",
            "die Adresse muss mit https:// beginnen",
            "a címnek https://-sel kell kezdődnie",
        ],
    ),
    (
        "this is a file, not a folder",
        [
            "c'est un fichier, pas un dossier",
            "è un file, non una cartella",
            "es un archivo, no una carpeta",
            "é um ficheiro, não uma pasta",
            "das ist eine Datei, kein Ordner",
            "ez egy fájl, nem mappa",
        ],
    ),
    (
        "this is not a text page",
        [
            "ce n'est pas une page de texte",
            "non è una pagina di testo",
            "no es una página de texto",
            "não é uma página de texto",
            "das ist keine Textseite",
            "ez nem szöveges oldal",
        ],
    ),
    (
        "Model duels",
        [
            "Duels de modèles",
            "Duelli tra modelli",
            "Duelos de modelos",
            "Duelos de modelos",
            "Modell-Duelle",
            "Modellpárbajok",
        ],
    ),
    (
        "Arena",
        [
            "Arène",
            "Arena",
            "Arena",
            "Arena",
            "Arena",
            "Aréna",
        ],
    ),
    (
        "Leaderboard",
        [
            "Classement",
            "Classifica",
            "Clasificación",
            "Classificação",
            "Rangliste",
            "Ranglista",
        ],
    ),
    (
        "The same question goes to two anonymous models. You vote for the better answer and only then see who was who. Everything stays on this computer; the models can only be on this computer or on your network.",
        [
            "La même question va à deux modèles anonymes. Tu votes pour la meilleure réponse et ce n'est qu'ensuite que tu vois qui était qui. Tout reste sur cet ordinateur ; les modèles ne peuvent être que sur cet ordinateur ou sur ton réseau.",
            "La stessa domanda va a due modelli anonimi. Tu voti la risposta migliore e solo dopo vede chi era chi. Tutto resta su questo computer; i modelli possono essere solo su questo computer o sulla tua rete.",
            "La misma pregunta se envía a dos modelos anónimos. Tú votas por la mejor respuesta y solo después ve quién era quién. Todo permanece en este ordenador; los modelos solo pueden estar en este ordenador o en tu red.",
            "A mesma pergunta é enviada a dois modelos anónimos. Vota na melhor resposta e só depois vê quem era quem. Tudo fica neste computador; os modelos só podem estar neste computador ou na tua rede.",
            "Dieselbe Frage geht an zwei anonyme Modelle. Du stimmst für die bessere Antwort ab und siehst erst danach, wer wer war. Alles bleibt auf diesem Computer; die Modelle dürfen nur auf diesem Computer oder in deinem Netzwerk laufen.",
            "Ugyanaz a kérdés két névtelen modellhez megy. Te a jobb válaszra szavazol, és csak utána látod, ki kicsoda. Minden ezen a gépen marad; a modellek csak ezen a gépen vagy a te hálózatodon lehetnek.",
        ],
    ),
    (
        "You need at least two active models: add them in the “Models” tab.",
        [
            "Il faut au moins deux modèles actifs : ajoute-les dans l'onglet « Modèles ».",
            "Servono almeno due modelli attivi: aggiungili nella scheda «Modelli».",
            "Necesitas al menos dos modelos activos: añádelos en la pestaña «Modelos».",
            "Precisas de pelo menos dois modelos ativos: adiciona-os no separador «Modelos».",
            "Du benötigst mindestens zwei aktive Modelle: Füge sie im Tab „Modelle“ hinzu.",
            "Legalább két aktív modell kell: add hozzá őket a „Modellek” fülön.",
        ],
    ),
    (
        "Go to Models",
        [
            "Aller aux modèles",
            "Vai ai modelli",
            "Ir a Modelos",
            "Ir para Modelos",
            "Zu den Modellen",
            "Ugrás a modellekhez",
        ],
    ),
    (
        "Write the question…",
        [
            "Écris la question…",
            "Scrivi la domanda…",
            "Escribe la pregunta…",
            "Escreve a pergunta…",
            "Schreibe die Frage…",
            "Írd meg a kérdést…",
        ],
    ),
    (
        "Load the sample questions",
        [
            "Charger les questions d'exemple",
            "Carica le domande di esempio",
            "Cargar las preguntas de ejemplo",
            "Carregar as perguntas de exemplo",
            "Beispielfragen laden",
            "Mintakérdések betöltése",
        ],
    ),
    (
        "Next question from the set",
        [
            "Question suivante du lot",
            "Prossima domanda del set",
            "Siguiente pregunta del conjunto",
            "Pergunta seguinte do conjunto",
            "Nächste Frage aus dem Set",
            "Következő kérdés a készletből",
        ],
    ),
    (
        "Start the duel",
        [
            "Lancer le duel",
            "Avvia il duello",
            "Iniciar el duelo",
            "Iniciar o duelo",
            "Duell starten",
            "Párbaj indítása",
        ],
    ),
    (
        "My own set of questions",
        [
            "Mon propre lot de questions",
            "Il mio set di domande",
            "Mi propio conjunto de preguntas",
            "O meu conjunto de perguntas",
            "Mein eigenes Fragenset",
            "Saját kérdéskészletem",
        ],
    ),
    (
        "One question per line, or “category | question”",
        [
            "Une question par ligne, ou « catégorie | question »",
            "Una domanda per riga, oppure «categoria | domanda»",
            "Una pregunta por línea, o «categoría | pregunta»",
            "Uma pergunta por linha, ou «categoria | pergunta»",
            "Eine Frage pro Zeile oder „Kategorie | Frage“",
            "Soronként egy kérdés, vagy „kategória | kérdés”",
        ],
    ),
    (
        "Use these questions",
        [
            "Utiliser ces questions",
            "Usa queste domande",
            "Usar estas preguntas",
            "Usar estas perguntas",
            "Diese Fragen verwenden",
            "Ezek a kérdések legyenek",
        ],
    ),
    (
        "1 · A is better",
        [
            "1 · A est meilleur",
            "1 · A è meglio",
            "1 · A es mejor",
            "1 · A é melhor",
            "1 · A ist besser",
            "1 · A jobb",
        ],
    ),
    (
        "2 · B is better",
        [
            "2 · B est meilleur",
            "2 · B è meglio",
            "2 · B es mejor",
            "2 · B é melhor",
            "2 · B ist besser",
            "2 · B jobb",
        ],
    ),
    (
        "3 · A tie",
        [
            "3 · Égalité",
            "3 · Pareggio",
            "3 · Empate",
            "3 · Empate",
            "3 · Unentschieden",
            "3 · Döntetlen",
        ],
    ),
    (
        "4 · Both are bad",
        [
            "4 · Les deux sont mauvais",
            "4 · Entrambi scarsi",
            "4 · Ambos son malos",
            "4 · Ambos são maus",
            "4 · Beide sind schlecht",
            "4 · Mindkettő gyenge",
        ],
    ),
    (
        "You chose",
        [
            "Tu as choisi",
            "Hai scelto",
            "Elegiste",
            "Escolheste",
            "Deine Auswahl",
            "Ezt választotta",
        ],
    ),
    (
        "A tie",
        [
            "Égalité",
            "Pareggio",
            "Empate",
            "Empate",
            "Unentschieden",
            "Döntetlen",
        ],
    ),
    (
        "Both are bad",
        [
            "Les deux sont mauvais",
            "Entrambi scarsi",
            "Ambos son malos",
            "Ambos são maus",
            "Beide sind schlecht",
            "Mindkettő gyenge",
        ],
    ),
    (
        "All categories",
        [
            "Toutes les catégories",
            "Tutte le categorie",
            "Todas las categorías",
            "Todas as categorias",
            "Alle Kategorien",
            "Minden kategória",
        ],
    ),
    (
        "Export CSV",
        [
            "Exporter en CSV",
            "Esporta CSV",
            "Exportar CSV",
            "Exportar CSV",
            "CSV exportieren",
            "CSV exportálása",
        ],
    ),
    (
        "Export Markdown",
        [
            "Exporter en Markdown",
            "Esporta Markdown",
            "Exportar Markdown",
            "Exportar Markdown",
            "Markdown exportieren",
            "Markdown exportálása",
        ],
    ),
    (
        "Export the votes (JSONL)",
        [
            "Exporter les votes (JSONL)",
            "Esporta i voti (JSONL)",
            "Exportar los votos (JSONL)",
            "Exportar os votos (JSONL)",
            "Stimmen exportieren (JSONL)",
            "Szavazatok exportálása (JSONL)",
        ],
    ),
    (
        "Keep the question text in the history",
        [
            "Garder le texte des questions dans l'historique",
            "Conserva il testo delle domande nella cronologia",
            "Guardar el texto de las preguntas en el historial",
            "Guardar o texto das perguntas no histórico",
            "Fragetext im Verlauf behalten",
            "A kérdések szövegének megőrzése az előzményekben",
        ],
    ),
    (
        "There are no votes yet. Run a duel in the “Arena” tab.",
        [
            "Il n'y a pas encore de vote. Lance un duel dans l'onglet « Arène ».",
            "Non ci sono ancora voti. Fai un duello nella scheda «Arena».",
            "Todavía no hay votos. Haz un duelo en la pestaña «Arena».",
            "Ainda não há votos. Faz um duelo no separador «Arena».",
            "Es gibt noch keine Stimmen. Starte ein Duell im Tab „Arena“.",
            "Még nincs szavazat. Indíts egy párbajt az „Aréna” fülön.",
        ],
    ),
    (
        "Rank",
        [
            "Rang",
            "Posizione",
            "Puesto",
            "Posição",
            "Platz",
            "Helyezés",
        ],
    ),
    (
        "Model",
        [
            "Modèle",
            "Modello",
            "Modelo",
            "Modelo",
            "Modell",
            "Modell",
        ],
    ),
    (
        "Rating",
        [
            "Score",
            "Punteggio",
            "Puntuación",
            "Pontuação",
            "Wertung",
            "Pontszám",
        ],
    ),
    (
        "Duels",
        [
            "Duels",
            "Duelli",
            "Duelos",
            "Duelos",
            "Duelle",
            "Párbajok",
        ],
    ),
    (
        "Wins",
        [
            "Victoires",
            "Vittorie",
            "Victorias",
            "Vitórias",
            "Siege",
            "Győzelmek",
        ],
    ),
    (
        "Draws",
        [
            "Égalités",
            "Pareggi",
            "Empates",
            "Empates",
            "Unentschieden",
            "Döntetlenek",
        ],
    ),
    (
        "Losses",
        [
            "Défais",
            "Sconfitte",
            "Derrotas",
            "Derrotas",
            "Niederlagen",
            "Vereségek",
        ],
    ),
    (
        "Ratings start at 1000 and are recomputed from the history (Elo, K = 32). With few duels, small differences mean nothing.",
        [
            "Les scores partent de 1000 et sont recalculés à partir de l'historique (Elo, K = 32). Avec peu de duels, les petits écarts ne signifient rien.",
            "I punteggi partono da 1000 e si ricalcolano dalla cronologia (Elo, K = 32). Con pochi duelli, le piccole differenze non significano nulla.",
            "Las puntuaciones parten de 1000 y se recalculan desde el historial (Elo, K = 32). Con pocos duelos, las diferencias pequeñas no significan nada.",
            "As pontuações partem de 1000 e são recalculadas a partir do histórico (Elo, K = 32). Com poucos duelos, as diferenças pequenas não significam nada.",
            "Die Wertungen beginnen bei 1000 und werden aus dem Verlauf neu berechnet (Elo, K = 32). Bei wenigen Duellen bedeuten kleine Unterschiede nichts.",
            "A pontszámok 1000-ről indulnak, és az előzményekből számolódnak újra (Elo, K = 32). Kevés párbajnál a kis különbségek semmit sem jelentenek.",
        ],
    ),
    (
        "Any server that speaks the OpenAI chat protocol, on this computer or on your network (colibri, Ollama, LM Studio, llama.cpp…). The address starts with http://.",
        [
            "Tout serveur parlant le protocole de chat OpenAI, sur cet ordinateur ou sur ton réseau (colibri, Ollama, LM Studio, llama.cpp…). L'adresse commence par http://.",
            "Qualsiasi server che parli il protocollo chat OpenAI, su questo computer o sulla tua rete (colibri, Ollama, LM Studio, llama.cpp…). L'indirizzo inizia con http://.",
            "Cualquier servidor que hable el protocolo de chat de OpenAI, en este ordenador o en tu red (colibri, Ollama, LM Studio, llama.cpp…). La dirección empieza por http://.",
            "Qualquer servidor que fale o protocolo de chat da OpenAI, neste computador ou na tua rede (colibri, Ollama, LM Studio, llama.cpp…). O endereço começa por http://.",
            "Jeder Server, der das OpenAI-Chatprotokoll spricht, auf diesem Computer oder in deinem Netzwerk (colibri, Ollama, LM Studio, llama.cpp…). Die Adresse beginnt mit http://.",
            "Bármely, az OpenAI csevegőprotokollt beszélő szerver ezen a gépen vagy a hálózatodon (colibri, Ollama, LM Studio, llama.cpp…). A cím http://-sel kezdődik.",
        ],
    ),
    (
        "No .gguf file found here (yet).",
        [
            "Aucun fichier .gguf trouvé ici (pour l'instant).",
            "Nessun file .gguf trovato qui (per ora).",
            "Aún no se encontró ningún archivo .gguf aquí.",
            "Ainda não foi encontrado nenhum ficheiro .gguf aqui.",
            "Hier wurde (noch) keine .gguf-Datei gefunden.",
            "Itt (még) nem található .gguf fájl.",
        ],
    ),
    (
        "Load",
        [
            "Charger",
            "Carica",
            "Cargar",
            "Carregar",
            "Laden",
            "Betöltés",
        ],
    ),
    (
        "Remove",
        [
            "Retirer",
            "Rimuovi",
            "Quitar",
            "Remover",
            "Entfernen",
            "Eltávolítás",
        ],
    ),
    (
        "Add a model",
        [
            "Ajouter un modèle",
            "Aggiungi un modello",
            "Añadir un modelo",
            "Adicionar um modelo",
            "Modell hinzufügen",
            "Modell hozzáadása",
        ],
    ),
    (
        "Display name",
        [
            "Nom affiché",
            "Nome visualizzato",
            "Nombre mostrado",
            "Nome apresentado",
            "Anzeigename",
            "Megjelenített név",
        ],
    ),
    (
        "Server address, e.g. http://127.0.0.1:8000",
        [
            "Adresse du serveur, p. ex. http://127.0.0.1:8000",
            "Indirizzo del server, ad es. http://127.0.0.1:8000",
            "Dirección del servidor, p. ej. http://127.0.0.1:8000",
            "Endereço do servidor, p. ex. http://127.0.0.1:8000",
            "Serveradresse, z. B. http://127.0.0.1:8000",
            "A szerver címe, pl. http://127.0.0.1:8000",
        ],
    ),
    (
        "Model name",
        [
            "Nom du modèle",
            "Nome del modello",
            "Nombre del modelo",
            "Nome do modelo",
            "Modellname",
            "A modell neve",
        ],
    ),
    (
        "Add the model running now",
        [
            "Ajouter le modèle en cours d'exécution",
            "Aggiungi il modello in esecuzione ora",
            "Añadir el modelo que se ejecuta ahora",
            "Adicionar o modelo em execução agora",
            "Das jetzt laufende Modell hinzufügen",
            "A most futó modell hozzáadása",
        ],
    ),
    (
        "The address is not valid: only http:// servers on this computer or your own network.",
        [
            "L'adresse n'est pas valide : uniquement des serveurs http:// sur cet ordinateur ou ton réseau.",
            "L'indirizzo non è valido: solo server http:// su questo computer o sulla tua rete.",
            "La dirección no es válida: solo servidores http:// de este ordenador o de tu red.",
            "O endereço não é válido: apenas servidores http:// neste computador ou na tua rede.",
            "Die Adresse ist ungültig: nur http://-Server auf diesem Computer oder in deinem Netzwerk.",
            "A cím érvénytelen: csak ezen a gépen vagy a saját hálózatodon lévő http:// szerverek.",
        ],
    ),
    (
        "New branch: the original is unchanged",
        [
            "Nouvelle branche : l'original reste inchangé",
            "Nuovo ramo: l'originale resta invariato",
            "Nueva rama: el original no cambia",
            "Novo ramo: o original fica inalterado",
            "Neuer Zweig: das Original bleibt unverändert",
            "Új ág: az eredeti változatlan marad",
        ],
    ),
    (
        "Branch from here",
        [
            "Créer une branche d'ici",
            "Crea un ramo da qui",
            "Ramificar desde aquí",
            "Ramificar a partir daqui",
            "Ab hier verzweigen",
            "Elágazás innen",
        ],
    ),
    (
        "Test the automation",
        [
            "Tester l'automatisation",
            "Testa l'automazione",
            "Probar la automatización",
            "Testar a automatização",
            "Automatisierung testen",
            "Automatizálás tesztelése",
        ],
    ),
    (
        "One case per line: “input ::: word ; other word ; !forbidden”. Without “:::” a case passes if the automation ends well. Nothing is saved or sent during a test.",
        [
            "Un cas par ligne : « entrée ::: mot ; autre mot ; !interdit ». Sans « ::: », un cas réussit si l'automatisation se termine bien. Rien n'est enregistré ni envoyé pendant un test.",
            "Un caso per riga: «input ::: parola ; altra parola ; !vietata». Senza «:::» un caso passa se l'automazione finisce bene. Durante un test nulla viene salvato o inviato.",
            "Un caso por línea: «entrada ::: palabra ; otra palabra ; !prohibida». Sin «:::» un caso pasa si la automatización termina bien. Durante una prueba no se guarda ni se envía nada.",
            "Um caso por linha: «entrada ::: palavra ; outra palavra ; !proibida». Sem «:::» um caso passa se a automatização terminar bem. Durante um teste nada é guardado nem enviado.",
            "Ein Fall pro Zeile: „Eingabe ::: Wort ; anderes Wort ; !verboten“. Ohne „:::“ gilt ein Fall als bestanden, wenn die Automatisierung gut endet. Während eines Tests wird nichts gespeichert oder gesendet.",
            "Soronként egy eset: „bemenet ::: szó ; másik szó ; !tiltott”. „:::” nélkül az eset akkor megfelel, ha az automatizálás jól ér véget. Teszt közben semmi sem mentődik és nem megy el.",
        ],
    ),
    (
        "Repeats per case",
        [
            "Répétitions par cas",
            "Ripetizioni per caso",
            "Repeticiones por caso",
            "Repetições por caso",
            "Wiederholungen pro Fall",
            "Ismétlés esetenként",
        ],
    ),
    (
        "Start the test",
        [
            "Lancer le test",
            "Avvia il test",
            "Iniciar la prueba",
            "Iniciar o teste",
            "Test starten",
            "Teszt indítása",
        ],
    ),
    (
        "The test stopped before the first run.",
        [
            "Le test s'est arrêté avant la première exécution.",
            "Il test si è fermato prima della prima esecuzione.",
            "La prueba se detuvo antes de la primera ejecución.",
            "O teste parou antes da primeira execução.",
            "Der Test wurde vor dem ersten Durchlauf beendet.",
            "A teszt az első futás előtt leállt.",
        ],
    ),
    (
        "95% interval",
        [
            "intervalle à 95 %",
            "intervallo al 95%",
            "intervalo del 95 %",
            "intervalo de 95%",
            "95-%-Intervall",
            "95%-os intervallum",
        ],
    ),
    (
        "Stopped by you: the result is partial.",
        [
            "Arrêté par toi : le résultat est partiel.",
            "Fermato da te: il risultato è parziale.",
            "Detenido por ti: el resultado es parcial.",
            "Interrompido por ti: o resultado é parcial.",
            "Von dir gestoppt: Das Ergebnis ist unvollständig.",
            "Te állítottad le: az eredmény részleges.",
        ],
    ),
    (
        "Case",
        [
            "Cas",
            "Caso",
            "Caso",
            "Caso",
            "Fall",
            "Eset",
        ],
    ),
    (
        "The interval shows how far the real rate could be: with few runs it is wide and is not a guarantee.",
        [
            "L'intervalle montre à quel point le taux réel peut différer : avec peu d'exécutions, il est large et ne constitue pas une garantie.",
            "L'intervallo mostra quanto può differire il tasso reale: con poche esecuzioni è ampio e non è una garanzia.",
            "El intervalo muestra cuánto puede diferir la tasa real: con pocas ejecuciones es amplio y no es una garantía.",
            "O intervalo mostra quanto a taxa real pode diferir: com poucas execuções é largo e não é uma garantia.",
            "Das Intervall zeigt, wie weit die wahre Quote abweichen kann: Bei wenigen Durchläufen ist es breit und keine Garantie.",
            "Az intervallum azt mutatja, mennyire térhet el a valódi arány: kevés futásnál széles, és nem garancia.",
        ],
    ),
    (
        "This is a snapshot of right now. The only times the internet is used are the ones you ask for: downloading colibri, downloading a model, checking for updates or the platforms you connected.",
        [
            "Ceci est un instantané du moment présent. Internet n'est utilisé que lorsque tu le demandes : téléchargement de colibri, d'un modèle, vérification des mises à jour ou plateformes que tu as connectées.",
            "Questa è un'istantanea del momento. Internet viene usato solo quando lo chiedi tu: scaricare colibri, scaricare un modello, controllare gli aggiornamenti o le piattaforme che hai collegato.",
            "Esta es una instantánea del momento actual. Internet solo se usa cuando tú lo pides: descargar colibri, descargar un modelo, buscar actualizaciones o las plataformas que has conectado.",
            "Esta é uma captura do momento atual. A internet só é usada quando o solicita: transferir o colibri, transferir um modelo, verificar atualizações ou as plataformas que ligou.",
            "Dies ist eine Momentaufnahme. Das Internet wird nur genutzt, wenn du es verlangst: colibri herunterladen, ein Modell herunterladen, nach Updates suchen oder die von dir verbundenen Plattformen.",
            "Ez a pillanatnyi állapot képe. Az internet csak akkor van használatban, ha te kéred: a colibri vagy egy modell letöltése, frissítések keresése, vagy a te általad összekapcsolt platformok.",
        ],
    ),
    (
        "Since it started, nothing has gone out to the internet (platforms, update checks, downloads).",
        [
            "Depuis le démarrage, rien n'est parti vers Internet (plateformes, mises à jour, téléchargements).",
            "Dall'avvio non è uscito nulla verso internet (piattaforme, controlli aggiornamenti, download).",
            "Desde que arrancó, no ha salido nada a internet (plataformas, búsqueda de actualizaciones, descargas).",
            "Desde o arranque, nada saiu para a internet (plataformas, verificação de atualizações, descargas).",
            "Seit dem Start ist nichts ins Internet gegangen (Plattformen, Update-Prüfungen, Downloads).",
            "Az indítás óta semmi sem ment az internetre (platformok, frissítésellenőrzés, letöltések).",
        ],
    ),
    (
        "Since it started, {} requests went out to the internet, to:",
        [
            "Depuis le démarrage, {} requêtes sont parties vers Internet, vers :",
            "Dall'avvio sono uscite {} richieste verso internet, dirette a:",
            "Desde que arrancó, han salido {} solicitudes a internet, hacia:",
            "Desde o arranque, saíram {} pedidos para a internet, para:",
            "Seit dem Start gingen {} Anfragen ins Internet, an:",
            "Az indítás óta {} kérés ment az internetre, ide:",
        ],
    ),
    (
        "Journal of requests to the internet",
        [
            "Journal des requêtes vers Internet",
            "Registro delle richieste verso internet",
            "Registro de solicitudes a internet",
            "Registo dos pedidos para a internet",
            "Protokoll der Internetanfragen",
            "Az internetes kérések naplója",
        ],
    ),
    (
        "Only the host name and the kind of request are kept, never the path, the parameters or tokens. The journal is erased when you close the app.",
        [
            "Seuls le nom d'hôte et le type de requête sont conservés, jamais le chemin, les paramètres ni les jetons. Le journal est effacé à la fermeture de l'application.",
            "Si conservano solo il nome dell'host e il tipo di richiesta, mai il percorso, i parametri o i token. Il registro si cancella alla chiusura dell'app.",
            "Solo se guarda el nombre del host y el tipo de solicitud, nunca la ruta, los parámetros ni los tokens. El registro se borra al cerrar la aplicación.",
            "Guarda-se apenas o nome do anfitrião e o tipo de pedido, nunca o caminho, os parâmetros ou os tokens. O registo apaga-se quando fechas a aplicação.",
            "Es werden nur Hostname und Anfragetyp gespeichert, nie Pfad, Parameter oder Token. Das Protokoll wird beim Schließen der App gelöscht.",
            "Csak a gazdagép neve és a kérés fajtája marad meg, soha az útvonal, a paraméterek vagy a tokenek. A napló az alkalmazás bezárásakor törlődik.",
        ],
    ),
    (
        "sending",
        [
            "envoi",
            "invio",
            "envío",
            "envio",
            "Senden",
            "küldés",
        ],
    ),
    (
        "update check",
        [
            "vérification des mises à jour",
            "controllo aggiornamenti",
            "búsqueda de actualizaciones",
            "verificação de atualizações",
            "Update-Prüfung",
            "frissítésellenőrzés",
        ],
    ),
    (
        "download",
        [
            "téléchargement",
            "download",
            "descarga",
            "descarga",
            "Download",
            "letöltés",
        ],
    ),
    (
        "reading",
        [
            "lecture",
            "lettura",
            "lectura",
            "leitura",
            "Lesen",
            "olvasás",
        ],
    ),
    (
        "failed",
        [
            "échec",
            "fallito",
            "falló",
            "falhou",
            "fehlgeschlagen",
            "sikertelen",
        ],
    ),
    (
        "Getting started",
        [
            "Pour bien démarrer",
            "Per iniziare",
            "Primeros pasos",
            "Primeiros passos",
            "Erste Schritte",
            "Első lépések",
        ],
    ),
    (
        "Next",
        [
            "Suivant",
            "Avanti",
            "Siguiente",
            "Seguinte",
            "Weiter",
            "Tovább",
        ],
    ),
    (
        "Skip",
        [
            "Passer",
            "Salta",
            "Omitir",
            "Saltar",
            "Überspringen",
            "Kihagyás",
        ],
    ),
    (
        "Let's start",
        [
            "Commençons",
            "Cominciamo",
            "Empecemos",
            "Vamos começar",
            "Los geht's",
            "Kezdjük",
        ],
    ),
    (
        "Welcome to Colibri Companion",
        [
            "Bienvenue dans Colibri Companion",
            "Benvenuto in Colibri Companion",
            "Le damos la bienvenida a Colibri Companion",
            "Bem-vindo ao Colibri Companion",
            "Willkommen bei Colibri Companion",
            "Üdvözöl a Colibri Companion",
        ],
    ),
    (
        "Here you talk to an AI model that runs on your own computer. Conversations, notes and files stay here: the app has no accounts, sends no telemetry and calls no outside AI servers. Pick below the language you want to use.",
        [
            "Ici, tu parles à un modèle d'IA qui tourne sur ton propre ordinateur. Les conversations, notes et fichiers restent ici : l'application n'a pas de comptes, n'envoie aucune télémétrie et n'appelle aucun serveur d'IA externe. Choisis ci-dessous la langue à utiliser.",
            "Qui conversi con un modello di IA che gira sul tuo computer. Conversazioni, note e file restano qui: l'app non ha account, non invia telemetria e non contatta server di IA esterni. Scegli qui sotto la lingua da utilizzare.",
            "Aquí conversas con un modelo de IA que funciona en tu propio ordenador. Las conversaciones, notas y archivos permanecen aquí: la aplicación no tiene cuentas, no envía telemetría y no contacta con servidores de IA externos. Elige abajo el idioma que deseas utilizar.",
            "Aqui conversas com um modelo de IA que funciona no teu próprio computador. As conversas, notas e ficheiros ficam aqui: a aplicação não tem contas, não envia telemetria e não contacta servidores de IA externos. Escolhe abaixo a língua pretendida.",
            "Hier sprichst du mit einem KI-Modell, das auf deinem eigenen Computer läuft. Gespräche, Notizen und Dateien bleiben hier: Die App hat keine Konten, sendet keine Telemetrie und ruft keine externen KI-Server auf. Wähle unten die gewünschte Sprache.",
            "Itt egy olyan MI-modellel beszélgetsz, amely a te saját gépeden fut. A beszélgetések, jegyzetek és fájlok itt maradnak: az alkalmazásnak nincs fiókja, nem küld telemetriát, és nem hív külső MI-szervereket. Lent válaszd ki a használni kívánt nyelvet.",
        ],
    ),
    (
        "1. A model to answer you",
        [
            "1. Un modèle pour te répondre",
            "1. Un modello che ti risponda",
            "1. Un modelo que te responda",
            "1. Um modelo que te responda",
            "1. Ein Modell, das dir antwortet",
            "1. Egy modell, amely válaszol neked",
        ],
    ),
    (
        "The first time you need a model. The app guides you step by step: it checks what your computer has, shows suitable models and downloads them. If you already have a model file, you can point to it in the Models window.",
        [
            "La première fois, il te faut un modèle. L'application te guide pas à pas : elle vérifie ce que ton ordinateur possède, propose des modèles adaptés et les télécharge. Si tu as déjà un fichier de modèle, indique-le dans la fenêtre Modèles.",
            "La prima volta serve un modello. L'app ti guida passo dopo passo: controlla cosa offre il tuo computer, mostra i modelli adatti e li scarica. Se hai già un file di modello, puoi indicarlo nella finestra Modelli.",
            "La primera vez necesita un modelo. La aplicación te guía paso a paso: comprueba lo que tiene tu ordenador, muestra modelos adecuados y los descarga. Si ya tienes un archivo de modelo, puedes indicarlo en la ventana Modelos.",
            "Na primeira utilização precisas de um modelo. A aplicação orienta-te passo a passo: verifica o que o teu computador tem, mostra modelos adequados e transfere-os. Se já tens um ficheiro de modelo, podes indicá-lo na janela Modelos.",
            "Beim ersten Start benötigst du ein Modell. Die App führt dich Schritt für Schritt: Sie prüft, was dein Computer bietet, zeigt passende Modelle und lädt sie herunter. Hast du bereits eine Modelldatei, kannst du sie im Fenster „Modelle“ angeben.",
            "Először egy modellre van szükséged. Az alkalmazás lépésről lépésre végigvezet: megnézi, mi van a gépeden, megmutatja a megfelelő modelleket, és letölti őket. Ha már van modellfájlod, a Modellek ablakban megadhatod.",
        ],
    ),
    (
        "2. Conversations with memory",
        [
            "2. Des conversations avec mémoire",
            "2. Conversazioni con memoria",
            "2. Conversaciones con memoria",
            "2. Conversas com memória",
            "2. Gespräche mit Gedächtnis",
            "2. Beszélgetések memóriával",
        ],
    ),
    (
        "Write in the box at the bottom. You can attach files and folders, branch a conversation from an earlier message and keep an answer in memory. The “Memory and constellation” window shows the map of your conversations, linked by topic.",
        [
            "Écris dans la zone en bas. Tu peux joindre des fichiers et des dossiers, créer une branche à partir d'un message précédent et garder une réponse en mémoire. La fenêtre « Mémoire et constellation » montre la carte de tes conversations, reliées par sujet.",
            "Scrivi nella casella in basso. Puoi allegare file e cartelle, creare un ramo da un messaggio precedente e tenere a mente una risposta. La finestra «Memoria e costellazione» mostra la mappa delle tue conversazioni, collegate per argomento.",
            "Escribe en el cuadro de abajo. Puedes adjuntar archivos y carpetas, ramificar una conversación desde un mensaje anterior y guardar una respuesta en la memoria. La ventana «Memoria y constelación» muestra el mapa de tus conversaciones, enlazadas por tema.",
            "Escreve na caixa abaixo. Podes anexar ficheiros e pastas, ramificar uma conversa a partir de uma mensagem anterior e guardar uma resposta na memória. A janela «Memória e constelação» mostra o mapa das tuas conversas, ligadas por tema.",
            "Schreibe in das Feld unten. Du kannst Dateien und Ordner anhängen, ein Gespräch ab einer früheren Nachricht verzweigen und eine Antwort im Gedächtnis behalten. Das Fenster „Gedächtnis und Konstellation“ zeigt die Karte deiner Gespräche, nach Thema verbunden.",
            "Írj az alsó mezőbe. Csatolhatsz fájlokat és mappákat, egy korábbi üzenettől elágaztathatod a beszélgetést, és megjegyeztethetsz egy választ. A „Memória és csillagkép” ablak a beszélgetéseid térképét mutatja, téma szerint összekötve.",
        ],
    ),
    (
        "3. Ideas and tools",
        [
            "3. Idées et outils",
            "3. Idee e strumenti",
            "3. Ideas y herramientas",
            "3. Ideias e ferramentas",
            "3. Ideen und Werkzeuge",
            "3. Ötletek és eszközök",
        ],
    ),
    (
        "The “More” menu holds the prompt library, automations (chains of steps you can also test), creative models and model duels, where you vote blindly for the better answer.",
        [
            "Le menu « Plus » contient la bibliothèque de prompts, les automatisations (des chaînes d'étapes que tu peux aussi tester), les modèles créatifs et les duels de modèles, où tu votes à l'aveugle pour la meilleure réponse.",
            "Il menu «Altro» contiene la libreria di prompt, le automazioni (catene di passaggi che puoi anche testare), i modelli creativi e i duelli tra modelli, dove voti alla cieca la risposta migliore.",
            "El menú «Más» contiene la biblioteca de prompts, las automatizaciones (cadenas de pasos que también puedes probar), los modelos creativos y los duelos de modelos, donde votas a ciegas la mejor respuesta.",
            "O menu «Mais» contém a biblioteca de prompts, as automatizações (cadeias de passos que também podes testar), os modelos criativos e os duelos de modelos, onde votas às cegas na melhor resposta.",
            "Das Menü „Mehr“ enthält die Prompt-Bibliothek, Automatisierungen (Schrittketten, die du auch testen kannst), kreative Modelle und Modell-Duelle, in denen du blind für die bessere Antwort stimmst.",
            "A „Továbbiak” menüben van a promptkönyvtár, az automatizálások (lépéssorok, amelyeket tesztelhetsz is), a kreatív modellek és a modellpárbajok, ahol vakon szavazol a jobb válaszra.",
        ],
    ),
    (
        "4. The internet only when you want it",
        [
            "4. Internet seulement quand tu le veux",
            "4. Internet solo quando vuoi tu",
            "4. Internet solo cuando tú quieras",
            "4. A internet só quando quiseres",
            "4. Internet nur, wenn du es wünschst",
            "4. Internet csak akkor, ha te akarod",
        ],
    ),
    (
        "Connecting to GitHub, GitLab and other platforms is off until you switch it on. The “Resources” window shows the evidence: which connections exist and a journal of every request to the internet, with host names only.",
        [
            "La connexion à GitHub, GitLab et à d'autres plateformes est désactivée tant que tu ne l'actives pas. La fenêtre « Ressources » montre la preuve : quelles connexions existent et un journal de chaque requête vers Internet, avec les noms d'hôte seulement.",
            "Il collegamento a GitHub, GitLab e altre piattaforme è spento finché non lo accendi tu. La finestra «Risorse» mostra la prova: quali connessioni esistono e un registro di ogni richiesta verso internet, solo con i nomi degli host.",
            "La conexión con GitHub, GitLab y otras plataformas está desactivada hasta que la actives. La ventana «Recursos» muestra la prueba: qué conexiones existen y un registro de cada solicitud a internet, solo con nombres de host.",
            "A ligação ao GitHub, GitLab e outras plataformas está desligada até a ligares. A janela «Recursos» mostra a prova: que ligações existem e um registo de cada pedido para a internet, apenas com nomes de anfitrião.",
            "Die Verbindung zu GitHub, GitLab und anderen Plattformen ist ausgeschaltet, bis du sie aktivierst. Das Fenster „Ressourcen“ liefert den Nachweis: welche Verbindungen bestehen und ein Protokoll jeder Internetanfrage, nur mit Hostnamen.",
            "A GitHubhoz, GitLabhoz és más platformokhoz való kapcsolódás ki van kapcsolva, amíg be nem kapcsolod. Az „Erőforrások” ablak mutatja a bizonyítékot: milyen kapcsolatok vannak, és minden internetes kérés naplóját, csak a gazdagép nevével.",
        ],
    ),
    (
        "5. For everyone",
        [
            "5. Pour tout le monde",
            "5. Per tutti",
            "5. Para todos",
            "5. Para todos",
            "5. Für alle",
            "5. Mindenkinek",
        ],
    ),
    (
        "In “Accessibility” you choose a profile (low vision, dyslexia, screen reader, one hand and more). You can change the language any time from the top bar. Press Esc to close a window. Enjoy!",
        [
            "Dans « Accessibilité », tu choisis un profil (basse vision, dyslexie, lecteur d'écran, une seule main et autres). Tu peux changer de langue à tout moment depuis la barre du haut. Appuie sur Échap pour fermer une fenêtre. Bonne découverte !",
            "In «Accessibilità» scegli un profilo (ipovisione, dislessia, lettore di schermo, una sola mano e altri). Puoi cambiare lingua in qualsiasi momento dalla barra in alto. Premi Esc per chiudere una finestra. Buon lavoro!",
            "En «Accesibilidad» elige un perfil (baja visión, dislexia, lector de pantalla, una sola mano y más). Puedes cambiar el idioma en cualquier momento desde la barra superior. Pulsa Esc para cerrar una ventana. ¡Que lo disfrutes!",
            "Em «Acessibilidade» escolhe um perfil (baixa visão, dislexia, leitor de ecrã, uma só mão e outros). Podes mudar a língua a qualquer momento na barra superior. Prime Esc para fechar uma janela. Boa utilização!",
            "Unter „Barrierefreiheit“ wählst du ein Profil (Sehschwäche, Legasthenie, Screenreader, einhändig und mehr). Die Sprache kannst du jederzeit in der oberen Leiste ändern. Esc schließt ein Fenster. Viel Freude!",
            "A „Hozzáférhetőség” alatt profilt választhatsz (gyengénlátás, diszlexia, képernyőolvasó, egykezes használat és más). A nyelvet bármikor átállíthatod a felső sávon. Az Esc bezár egy ablakot. Jó munkát!",
        ],
    ),
    (
        "Search for a model…",
        [
            "Rechercher un modèle…",
            "Cerca un modello…",
            "Buscar un modelo…",
            "Procurar um modelo…",
            "Modell suchen…",
            "Modell keresése…",
        ],
    ),
    (
        "Ready now",
        [
            "Prêts maintenant",
            "Pronti ora",
            "Listos ya",
            "Prontos agora",
            "Sofort bereit",
            "Azonnal kész",
        ],
    ),
    (
        "Recommended",
        [
            "Recommandés",
            "Consigliati",
            "Recomendados",
            "Recomendados",
            "Empfohlen",
            "Ajánlott",
        ],
    ),
    (
        "Fast",
        [
            "Rapides",
            "Veloci",
            "Rápidos",
            "Rápidos",
            "Schnell",
            "Gyors",
        ],
    ),
    (
        "Math and reasoning",
        [
            "Maths et raisonnement",
            "Matematica e ragionamento",
            "Matemáticas y razonamiento",
            "Matemática e raciocínio",
            "Mathe und Logik",
            "Matematika és logika",
        ],
    ),
    (
        "Multilingual",
        [
            "Multilingues",
            "Multilingue",
            "Multilingües",
            "Multilingues",
            "Mehrsprachig",
            "Többnyelvű",
        ],
    ),
    (
        "This filter goes by the words in the model's description; a model can be missing if its description says nothing about it.",
        [
            "Ce filtre se base sur les mots de la description du modèle ; un modèle peut manquer si sa description n'en dit rien.",
            "Questo filtro si basa sulle parole della descrizione del modello; un modello può mancare se la descrizione non ne parla.",
            "Este filtro se basa en las palabras de la descripción del modelo; un modelo puede faltar si su descripción no dice nada al respecto.",
            "Este filtro baseia-se nas palavras da descrição do modelo; um modelo pode faltar se a descrição não disser nada sobre isso.",
            "Dieser Filter geht nach den Wörtern der Modellbeschreibung; ein Modell kann fehlen, wenn seine Beschreibung nichts dazu sagt.",
            "Ez a szűrő a modell leírásának szavai alapján működik; egy modell hiányozhat, ha a leírása nem szól erről.",
        ],
    ),
    (
        "Stopped before the end",
        [
            "Arrêté avant la fin",
            "Fermato prima della fine",
            "Detenido antes del final",
            "Parado antes do fim",
            "Vor dem Ende gestoppt",
            "A vége előtt leállítva",
        ],
    ),
    (
        "The answer is too long: stopped",
        [
            "La réponse est trop longue : arrêtée",
            "La risposta è troppo lunga: interrotta",
            "La respuesta es demasiado larga: detenida",
            "A resposta é demasiado longa: interrompida",
            "Die Antwort ist zu lang: gestoppt",
            "A válasz túl hosszú: leállítva",
        ],
    ),
    (
        "Sources from your documents",
        [
            "Sources de tes documents",
            "Fonti dai tuoi documenti",
            "Fuentes de tus documentos",
            "Fontes dos teus documentos",
            "Quellen aus deinen Dokumenten",
            "Források a dokumentumaidból",
        ],
    ),
    (
        "Documents",
        [
            "Documents",
            "Documenti",
            "Documentos",
            "Documentos",
            "Dokumente",
            "Dokumentumok",
        ],
    ),
    (
        "Could not save the documents",
        [
            "Impossible d'enregistrer les documents",
            "Impossibile salvare i documenti",
            "No se pudieron guardar los documentos",
            "Não foi possível guardar os documentos",
            "Die Dokumente konnten nicht gespeichert werden",
            "Nem sikerült menteni a dokumentumokat",
        ],
    ),
    (
        "I found no files there.",
        [
            "Je n'y ai trouvé aucun fichier.",
            "Non ho trovato file lì.",
            "No encontré archivos allí.",
            "Não encontrei ficheiros lá.",
            "Dort habe ich keine Dateien gefunden.",
            "Nem találtam ott fájlokat.",
        ],
    ),
    (
        "There are too many files: taking only the first ones.",
        [
            "Il y a trop de fichiers : je ne prends que les premiers.",
            "Ci sono troppi file: prendo solo i primi.",
            "Hay demasiados archivos: tomo solo los primeros.",
            "Há demasiados ficheiros: levo só os primeiros.",
            "Es sind zu viele Dateien: ich nehme nur die ersten.",
            "Túl sok a fájl: csak az elsőket veszem.",
        ],
    ),
    (
        "it has no text",
        [
            "il ne contient pas de texte",
            "non contiene testo",
            "no tiene texto",
            "não tem texto",
            "er enthält keinen Text",
            "nincs benne szöveg",
        ],
    ),
    (
        "the collection is full",
        [
            "la collection est pleine",
            "la raccolta è piena",
            "la colección está llena",
            "a coleção está cheia",
            "die Sammlung ist voll",
            "a gyűjtemény megtelt",
        ],
    ),
    (
        "the collection has too much text",
        [
            "la collection contient trop de texte",
            "la raccolta ha troppo testo",
            "la colección tiene demasiado texto",
            "a coleção tem texto a mais",
            "die Sammlung hat zu viel Text",
            "a gyűjteményben túl sok a szöveg",
        ],
    ),
    (
        "Documents:",
        [
            "Documents :",
            "Documenti:",
            "Documentos:",
            "Documentos:",
            "Dokumente:",
            "Dokumentumok:",
        ],
    ),
    (
        "off",
        [
            "désactivé",
            "spento",
            "apagado",
            "desligado",
            "aus",
            "ki",
        ],
    ),
    (
        "Manage",
        [
            "Gérer",
            "Gestisci",
            "Gestionar",
            "Gerir",
            "Verwalten",
            "Kezelés",
        ],
    ),
    (
        "Name of a new collection",
        [
            "Nom d'une nouvelle collection",
            "Nome di una nuova raccolta",
            "Nombre de una colección nueva",
            "Nome de uma nova coleção",
            "Name einer neuen Sammlung",
            "Új gyűjtemény neve",
        ],
    ),
    (
        "Path to a file or folder (you can also drop files here)",
        [
            "Chemin d'un fichier ou dossier (tu peux aussi y déposer des fichiers)",
            "Percorso di un file o cartella (puoi anche trascinare qui i file)",
            "Ruta de un archivo o carpeta (también puedes soltar archivos aquí)",
            "Caminho de um ficheiro ou pasta (também podes largar ficheiros aqui)",
            "Pfad zu einer Datei oder einem Ordner (du kannst auch Dateien hierher ziehen)",
            "Fájl vagy mappa elérési útja (ide húzhatsz fájlokat is)",
        ],
    ),
    (
        "Put files in a collection, then pick the collection above the message box. Answers are written from the passages found, with their numbers. Everything is searched on this computer, with no internet and no second model.",
        [
            "Mets des fichiers dans une collection, puis choisis-la au-dessus de la zone de saisie. Les réponses s'appuient sur les passages trouvés, avec leurs numéros. Tout est cherché sur cet ordinateur, sans internet et sans second modèle.",
            "Inserisci i file in una raccolta, poi scegli la raccolta sopra la casella dei messaggi. Le risposte si basano sui passaggi trovati, con i loro numeri. Tutto viene cercato su questo computer, senza internet e senza un secondo modello.",
            "Coloca archivos en una colección y elígela sobre el cuadro de mensaje. Las respuestas se redactan a partir de los pasajes encontrados, con sus números. Todo se busca en este ordenador, sin internet y sin un segundo modelo.",
            "Põe ficheiros numa coleção e escolhe a coleção acima da caixa de mensagem. As respostas são escritas a partir das passagens encontradas, com os seus números. Tudo é pesquisado neste computador, sem internet e sem um segundo modelo.",
            "Lege Dateien in einer Sammlung ab und wähle diese über dem Nachrichtenfeld aus. Antworten entstehen aus den gefundenen Textstellen, mit ihren Nummern. Alles wird auf diesem Computer durchsucht, ohne Internet und ohne zweites Modell.",
            "Tegyél fájlokat egy gyűjteménybe, majd válaszd ki a gyűjteményt az üzenetmező fölött. A válaszok a megtalált szövegrészekből készülnek, a számaikkal. Minden ezen a számítógépen keres, internet és második modell nélkül.",
        ],
    ),
    (
        "Create",
        [
            "Créer",
            "Crea",
            "Crear",
            "Criar",
            "Erstellen",
            "Létrehozás",
        ],
    ),
    (
        "Create a collection to begin.",
        [
            "Crée une collection pour commencer.",
            "Crea una raccolta per iniziare.",
            "Crea una colección para empezar.",
            "Cria uma coleção para começar.",
            "Erstelle eine Sammlung, um zu beginnen.",
            "Hozz létre egy gyűjteményt a kezdéshez.",
        ],
    ),
    (
        "{} documents · {} passages",
        [
            "{} documents · {} passages",
            "{} documenti · {} passaggi",
            "{} documentos · {} pasajes",
            "{} documentos · {} passagens",
            "{} Dokumente · {} Textstellen",
            "{} dokumentum · {} szövegrész",
        ],
    ),
    (
        "Reading {} files…",
        [
            "Lecture de {} fichiers…",
            "Lettura di {} file…",
            "Leyendo {} archivos…",
            "A ler {} ficheiros…",
            "{} Dateien werden gelesen…",
            "{} fájl olvasása…",
        ],
    ),
    (
        "{} passages",
        [
            "{} passages",
            "{} passaggi",
            "{} pasajes",
            "{} passagens",
            "{} Textstellen",
            "{} szövegrész",
        ],
    ),
    (
        "Delete this collection",
        [
            "Supprimer cette collection",
            "Elimina questa raccolta",
            "Eliminar esta colección",
            "Eliminar esta coleção",
            "Diese Sammlung löschen",
            "Gyűjtemény törlése",
        ],
    ),
    (
        "MCP tools",
        [
            "Outils MCP",
            "Strumenti MCP",
            "Herramientas MCP",
            "Ferramentas MCP",
            "MCP-Werkzeuge",
            "MCP-eszközök",
        ],
    ),
    (
        "Could not save the servers",
        [
            "Impossible d'enregistrer les serveurs",
            "Impossibile salvare i server",
            "No se pudieron guardar los servidores",
            "Não foi possível guardar os servidores",
            "Die Server konnten nicht gespeichert werden",
            "Nem sikerült menteni a szervereket",
        ],
    ),
    (
        "Too many tool calls in a row; I stopped.",
        [
            "Trop d'appels d'outils à la suite ; je me suis arrêté.",
            "Troppe chiamate di strumenti di fila: mi sono fermato.",
            "Demasiadas llamadas a herramientas seguidas; me detuve.",
            "Demasiadas chamadas de ferramentas seguidas; parei.",
            "Zu viele Werkzeugaufrufe hintereinander; ich habe angehalten.",
            "Túl sok eszközhívás egymás után; megálltam.",
        ],
    ),
    (
        "Result from tool {}",
        [
            "Résultat de l'outil {}",
            "Risultato dallo strumento {}",
            "Resultado de la herramienta {}",
            "Resultado da ferramenta {}",
            "Ergebnis vom Werkzeug {}",
            "A(z) {} eszköz eredménye",
        ],
    ),
    (
        "Error from tool {}",
        [
            "Erreur de l'outil {}",
            "Errore dallo strumento {}",
            "Error de la herramienta {}",
            "Erro da ferramenta {}",
            "Fehler vom Werkzeug {}",
            "Hiba a(z) {} eszköztől",
        ],
    ),
    (
        "Short name (letters and digits)",
        [
            "Nom court (lettres et chiffres)",
            "Nome breve (lettere e cifre)",
            "Nombre corto (letras y cifras)",
            "Nome curto (letras e algarismos)",
            "Kurzname (Buchstaben und Ziffern)",
            "Rövid név (betűk és számok)",
        ],
    ),
    (
        "The command, e.g. npx -y @modelcontextprotocol/server-filesystem /your/path",
        [
            "La commande, p. ex. npx -y @modelcontextprotocol/server-filesystem /ton/chemin",
            "Il comando, es. npx -y @modelcontextprotocol/server-filesystem /tuo/percorso",
            "El comando, p. ej. npx -y @modelcontextprotocol/server-filesystem /tu/ruta",
            "O comando, p. ex. npx -y @modelcontextprotocol/server-filesystem /teu/caminho",
            "Der Befehl, z. B. npx -y @modelcontextprotocol/server-filesystem /ihr/pfad",
            "A parancs, pl. npx -y @modelcontextprotocol/server-filesystem /a/te/utad",
        ],
    ),
    (
        "An MCP server is a program that runs on your computer with your rights. Add only programs you trust. It never starts by itself: you start it, and every tool call asks for your approval.",
        [
            "Un serveur MCP est un programme qui s'exécute sur ton ordinateur avec tes droits. N'ajoute que des programmes de confiance. Il ne démarre jamais tout seul : tu le lances, et chaque appel d'outil demande ton accord.",
            "Un server MCP è un programma che gira sul tuo computer con i tuoi privilegi. Aggiungi solo programmi di cui ti fidi. Non parte mai da solo: lo avvii tu, e ogni chiamata a uno strumento richiede il tuo consenso.",
            "Un servidor MCP es un programa que se ejecuta en tu ordenador con tus permisos. Añade solo programas de confianza. Nunca arranca por sí solo: lo inicias tú, y cada llamada a una herramienta solicita tu aprobación.",
            "Um servidor MCP é um programa que corre no teu computador com as tuas permissões. Adiciona apenas programas de confiança. Nunca arranca sozinho: inicia-o tu, e cada chamada de ferramenta pede a tua aprovação.",
            "Ein MCP-Server ist ein Programm, das mit deinen Rechten auf deinem Computer läuft. Füge nur Programme hinzu, denen du vertraust. Er startet nie von selbst: Du startest ihn, und jeder Werkzeugaufruf fragt nach deiner Zustimmung.",
            "Az MCP-szerver egy program, amely a te jogosultságaiddal fut a számítógépeden. Csak megbízható programot adj hozzá. Soha nem indul el magától: te indítod, és minden eszközhívás a jóváhagyásodat kéri.",
        ],
    ),
    (
        "No server added yet.",
        [
            "Aucun serveur ajouté pour l'instant.",
            "Nessun server aggiunto finora.",
            "Todavía no se ha añadido ningún servidor.",
            "Ainda não foi adicionado nenhum servidor.",
            "Noch kein Server hinzugefügt.",
            "Még nincs hozzáadott szerver.",
        ],
    ),
    (
        "running",
        [
            "en marche",
            "in esecuzione",
            "en marcha",
            "em execução",
            "läuft",
            "fut",
        ],
    ),
    (
        "{} tools",
        [
            "{} outils",
            "{} strumenti",
            "{} herramientas",
            "{} ferramentas",
            "{} Werkzeuge",
            "{} eszköz",
        ],
    ),
    (
        "Run a tool:",
        [
            "Lancer un outil :",
            "Esegui uno strumento:",
            "Ejecutar una herramienta:",
            "Executar uma ferramenta:",
            "Werkzeug ausführen:",
            "Eszköz futtatása:",
        ],
    ),
    (
        "Run",
        [
            "Lancer",
            "Esegui",
            "Ejecutar",
            "Executar",
            "Ausführen",
            "Futtatás",
        ],
    ),
    (
        "Put the result in the message",
        [
            "Mettre le résultat dans le message",
            "Metti il risultato nel messaggio",
            "Poner el resultado en el mensaje",
            "Pôr o resultado na mensagem",
            "Ergebnis in die Nachricht übernehmen",
            "Eredmény az üzenetbe",
        ],
    ),
    (
        "Invalid or already used name, or an empty command.",
        [
            "Nom invalide ou déjà utilisé, ou commande vide.",
            "Nome non valido o già usato, oppure comando vuoto.",
            "Nombre no válido o ya usado, o comando vacío.",
            "Nome inválido ou já usado, ou comando vazio.",
            "Ungültiger oder schon vergebener Name, oder leerer Befehl.",
            "Érvénytelen vagy már használt név, vagy üres parancs.",
        ],
    ),
    (
        "The arguments are not valid JSON.",
        [
            "Les arguments ne sont pas du JSON valide.",
            "Gli argomenti non sono JSON valido.",
            "Los argumentos no son JSON válido.",
            "Os argumentos não são JSON válido.",
            "Die Argumente sind kein gültiges JSON.",
            "Az argumentumok nem érvényes JSON-ok.",
        ],
    ),
    (
        "Allow this tool?",
        [
            "Autoriser cet outil ?",
            "Consentire questo strumento?",
            "¿Permitir esta herramienta?",
            "Permitir esta ferramenta?",
            "Dieses Werkzeug erlauben?",
            "Engedélyezi ezt az eszközt?",
        ],
    ),
    (
        "The model asks to run:",
        [
            "Le modèle demande d'exécuter :",
            "Il modello chiede di eseguire:",
            "El modelo pide ejecutar:",
            "O modelo pede para executar:",
            "Das Modell möchte ausführen:",
            "A modell ezt kéri futtatni:",
        ],
    ),
    (
        "The tool can read or change things on this computer, depending on how it was made. Check the arguments.",
        [
            "L'outil peut lire ou modifier des choses sur cet ordinateur, selon sa conception. Vérifie les arguments.",
            "Lo strumento può leggere o modificare cose su questo computer, a seconda di come è fatto. Controlla gli argomenti.",
            "La herramienta puede leer o cambiar cosas en este ordenador, según cómo esté hecha. Revisa los argumentos.",
            "A ferramenta pode ler ou alterar coisas neste computador, conforme foi feita. Verifica os argumentos.",
            "Das Werkzeug kann je nach Bauart Dinge auf diesem Computer lesen oder ändern. Prüfe die Argumente.",
            "Az eszköz a felépítésétől függően olvashat vagy módosíthat dolgokat ezen a számítógépen. Ellenőrizd az argumentumokat.",
        ],
    ),
    (
        "Allow once",
        [
            "Autoriser une fois",
            "Consenti una volta",
            "Permitir una vez",
            "Permitir uma vez",
            "Einmal erlauben",
            "Egyszer engedélyez",
        ],
    ),
    (
        "Allow in this conversation",
        [
            "Autoriser dans cette conversation",
            "Consenti in questa conversazione",
            "Permitir en esta conversación",
            "Permitir nesta conversa",
            "In dieser Unterhaltung erlauben",
            "Engedélyezés ebben a beszélgetésben",
        ],
    ),
    (
        "Deny",
        [
            "Refuser",
            "Rifiuta",
            "Rechazar",
            "Recusar",
            "Ablehnen",
            "Elutasít",
        ],
    ),
    (
        "Call denied.",
        [
            "Appel refusé.",
            "Chiamata rifiutata.",
            "Llamada rechazada.",
            "Chamada recusada.",
            "Aufruf abgelehnt.",
            "Hívás elutasítva.",
        ],
    ),
    (
        "documents: {} · passages: {}",
        [
            "documents : {} · passages : {}",
            "documenti: {} · passaggi: {}",
            "documentos: {} · pasajes: {}",
            "documentos: {} · trechos: {}",
            "Dokumente: {} · Abschnitte: {}",
            "dokumentumok: {} · szakaszok: {}",
        ],
    ),
    (
        "passages: {}",
        [
            "passages : {}",
            "passaggi: {}",
            "pasajes: {}",
            "trechos: {}",
            "Abschnitte: {}",
            "szakaszok: {}",
        ],
    ),
    (
        " · shares main memory",
        [
            " · utilise la mémoire RAM",
            " · usa la memoria RAM",
            " · usa la memoria RAM",
            " · usa a memória RAM",
            " · nutzt den Arbeitsspeicher",
            " · a RAM-ot használja",
        ],
    ),
    (
        "Your computer, analysed",
        [
            "Ton ordinateur, analysé",
            "Il tuo computer, analizzato",
            "Tu ordenador, analizado",
            "O teu computador, analisado",
            "Dein Computer, analysiert",
            "A számítógéped elemzése",
        ],
    ),
    (
        "Looking for graphics cards…",
        [
            "Recherche des cartes graphiques…",
            "Cerco le schede video…",
            "Buscando tarjetas gráficas…",
            "A procurar placas gráficas…",
            "Suche nach Grafikkarten …",
            "Videokártyák keresése…",
        ],
    ),
    (
        "No graphics card was found. The model runs on the processor.",
        [
            "Aucune carte graphique trouvée. Le modèle tourne sur le processeur.",
            "Nessuna scheda video trovata. Il modello gira sul processore.",
            "No se encontró ninguna tarjeta gráfica. El modelo se ejecuta en el procesador.",
            "Não foi encontrada nenhuma placa gráfica. O modelo corre no processador.",
            "Keine Grafikkarte gefunden. Das Modell läuft auf dem Prozessor.",
            "Nem található videokártya. A modell a processzoron fut.",
        ],
    ),
    (
        "processor",
        [
            "processeur",
            "processore",
            "procesador",
            "processador",
            "Prozessor",
            "processzor",
        ],
    ),
    (
        "The engine picks automatically",
        [
            "Le moteur choisit automatiquement",
            "Il motore sceglie automaticamente",
            "El motor elige automáticamente",
            "O motor escolhe automaticamente",
            "Die Engine wählt automatisch",
            "A motor automatikusan választ",
        ],
    ),
    (
        "The model fits in the graphics card's memory: the fastest way to run it.",
        [
            "Le modèle tient dans la mémoire de la carte graphique : c'est la façon la plus rapide.",
            "Il modello sta nella memoria della scheda video: il modo più veloce.",
            "El modelo cabe en la memoria de la tarjeta gráfica: la forma más rápida.",
            "O modelo cabe na memória da placa gráfica: a forma mais rápida.",
            "Das Modell passt in den Speicher der Grafikkarte: der schnellste Weg.",
            "A modell elfér a videokártya memóriájában: ez a leggyorsabb.",
        ],
    ),
    (
        "The model fits in memory: it will answer quickly.",
        [
            "Le modèle tient en mémoire : il répondra vite.",
            "Il modello sta in memoria: risponderà in fretta.",
            "El modelo cabe en memoria: responderá rápido.",
            "O modelo cabe na memória: responderá depressa.",
            "Das Modell passt in den Speicher: Es antwortet schnell.",
            "A modell elfér a memóriában: gyorsan válaszol.",
        ],
    ),
    (
        "The model is larger than the memory available: part of it is read from the disk for every answer, so it will be slow.",
        [
            "Le modèle dépasse la mémoire disponible : une partie est lue sur le disque à chaque réponse, donc ce sera lent.",
            "Il modello supera la memoria disponibile: una parte viene letta dal disco a ogni risposta, quindi sarà lento.",
            "El modelo supera la memoria disponible: una parte se lee del disco en cada respuesta, así que será lento.",
            "O modelo excede a memória disponível: parte é lida do disco a cada resposta, por isso será lento.",
            "Das Modell ist größer als der verfügbare Speicher: Bei jeder Antwort wird ein Teil von der Festplatte gelesen, also langsam.",
            "A modell nagyobb a rendelkezésre álló memóriánál: minden válaszhoz egy részét a lemezről olvassa, ezért lassú lesz.",
        ],
    ),
    (
        "The system is moving memory to the disk ({} GB of swap). That slows everything down: close programs or pick a smaller model.",
        [
            "Le système déplace de la mémoire vers le disque ({} Go de swap). Tout ralentit : ferme des programmes ou choisis un modèle plus petit.",
            "Il sistema sta spostando memoria sul disco ({} GB di swap). Tutto rallenta: chiudi alcuni programmi o scegli un modello più piccolo.",
            "El sistema está moviendo memoria al disco ({} GB de swap). Todo se ralentiza: cierra programas o elige un modelo más pequeño.",
            "O sistema está a mover memória para o disco ({} GB de swap). Tudo fica lento: fecha programas ou escolhe um modelo menor.",
            "Das System lagert Speicher auf die Festplatte aus ({} GB Swap). Alles wird langsam: Schließe Programme oder wähle ein kleineres Modell.",
            "A rendszer a memóriát a lemezre mozgatja ({} GB swap). Minden lelassul: zárj be programokat, vagy válassz kisebb modellt.",
        ],
    ),
    (
        "The model ({} GB) is larger than the usable memory ({} GB). A model that fits in memory answers many times faster.",
        [
            "Le modèle ({} Go) dépasse la mémoire utilisable ({} Go). Un modèle qui tient en mémoire répond bien plus vite.",
            "Il modello ({} GB) supera la memoria utilizzabile ({} GB). Un modello che sta in memoria risponde molto più in fretta.",
            "El modelo ({} GB) supera la memoria utilizable ({} GB). Un modelo que cabe en memoria responde mucho más rápido.",
            "O modelo ({} GB) excede a memória utilizável ({} GB). Um modelo que cabe na memória responde muito mais depressa.",
            "Das Modell ({} GB) ist größer als der nutzbare Speicher ({} GB). Ein Modell, das in den Speicher passt, antwortet um ein Vielfaches schneller.",
            "A modell ({} GB) nagyobb a használható memóriánál ({} GB). A memóriába férő modell sokszor gyorsabban válaszol.",
        ],
    ),
    (
        "A faster alternative: {}",
        [
            "Une alternative plus rapide : {}",
            "Un'alternativa più veloce: {}",
            "Una alternativa más rápida: {}",
            "Uma alternativa mais rápida: {}",
            "Eine schnellere Alternative: {}",
            "Gyorsabb alternatíva: {}",
        ],
    ),
    (
        "Open the model list",
        [
            "Ouvrir la liste des modèles",
            "Apri l'elenco dei modelli",
            "Abrir la lista de modelos",
            "Abrir a lista de modelos",
            "Modellliste öffnen",
            "A modellek listájának megnyitása",
        ],
    ),
    (
        "Other programs hold a lot of memory: {}. Close them before generating.",
        [
            "D'autres programmes occupent beaucoup de mémoire : {}. Ferme-les avant de générer.",
            "Altri programmi occupano molta memoria: {}. Chiudili prima di generare.",
            "Otros programas ocupan mucha memoria: {}. Ciérralos antes de generar.",
            "Outros programas ocupam muita memória: {}. Fecha-os antes de gerar.",
            "Andere Programme belegen viel Speicher: {}. Schließe sie vor dem Generieren.",
            "Más programok sok memóriát foglalnak: {}. Zárd be őket generálás előtt.",
        ],
    ),
    (
        "The card {} is not used: the engine runs on the processor. Update the graphics driver (with Vulkan support) and restart the model.",
        [
            "La carte {} n'est pas utilisée : le moteur tourne sur le processeur. Mets à jour le pilote graphique (avec prise en charge de Vulkan) et redémarre le modèle.",
            "La scheda {} non è usata: il motore gira sul processore. Aggiorna il driver video (con supporto Vulkan) e riavvia il modello.",
            "La tarjeta {} no se usa: el motor se ejecuta en el procesador. Actualiza el controlador gráfico (con compatibilidad Vulkan) y reinicia el modelo.",
            "A placa {} não é usada: o motor corre no processador. Atualiza o controlador gráfico (com suporte Vulkan) e reinicia o modelo.",
            "Die Karte {} wird nicht genutzt: Die Engine läuft auf dem Prozessor. Aktualisiere den Grafiktreiber (mit Vulkan-Unterstützung) und starte das Modell neu.",
            "A(z) {} kártyát nem használja: a motor a processzoron fut. Frissítsd a grafikus illesztőprogramot (Vulkan-támogatással), és indítsd újra a modellt.",
        ],
    ),
    (
        "Only {} (it shares main memory): it adds no separate speed-up for large models.",
        [
            "Seulement {} (utilise la mémoire RAM) : pas de gain séparé pour les gros modèles.",
            "Solo {} (usa la memoria RAM): nessun vantaggio separato per i modelli grandi.",
            "Solo {} (usa la memoria RAM): no aporta una aceleración aparte para modelos grandes.",
            "Apenas {} (usa a memória RAM): não traz ganho separado para modelos grandes.",
            "Nur {} (nutzt den Arbeitsspeicher): kein eigener Geschwindigkeitsgewinn bei großen Modellen.",
            "Csak {} (a RAM-ot használja): nagy modelleknél nem ad külön gyorsulást.",
        ],
    ),
    (
        "Only {} GB of disk space is free: leave room for models and swap.",
        [
            "Il ne reste que {} Go libres sur le disque : laisse de la place pour les modèles et le swap.",
            "Restano solo {} GB liberi sul disco: lascia spazio per i modelli e lo swap.",
            "Solo quedan {} GB libres en el disco: deja espacio para modelos y swap.",
            "Restam apenas {} GB livres no disco: deixa espaço para modelos e swap.",
            "Nur noch {} GB Speicherplatz frei: Lass Platz für Modelle und Swap.",
            "Csak {} GB szabad hely maradt a lemezen: hagyj helyet a modelleknek és a swapnek.",
        ],
    ),
    (
        "Measured: {} → {} tokens/s. The faster setting is saved and applied at start.",
        [
            "Mesure : {} → {} jetons/s. Le réglage plus rapide est enregistré et appliqué au démarrage.",
            "Misurato: {} → {} token/s. L'impostazione più veloce è salvata e applicata all'avvio.",
            "Medido: {} → {} tokens/s. El ajuste más rápido se guarda y se aplica al iniciar.",
            "Medido: {} → {} tokens/s. A definição mais rápida foi guardada e é aplicada ao iniciar.",
            "Gemessen: {} → {} Token/s. Die schnellere Einstellung wird gespeichert und beim Start angewendet.",
            "Mért érték: {} → {} token/s. A gyorsabb beállítás mentésre kerül, és indításkor érvénybe lép.",
        ],
    ),
    (
        "No setting cleared the safety and gain thresholds: nothing was changed.",
        [
            "Aucun réglage n'a franchi les seuils de sécurité et de gain : rien n'a été modifié.",
            "Nessuna impostazione ha superato le soglie di sicurezza e di guadagno: nulla è stato modificato.",
            "Ningún ajuste superó los umbrales de seguridad y de mejora: no se cambió nada.",
            "Nenhuma definição ultrapassou os limiares de segurança e de ganho: nada foi alterado.",
            "Keine Einstellung hat die Schwellen für Sicherheit und Gewinn erreicht: Es wurde nichts geändert.",
            "Egyetlen beállítás sem érte el a biztonsági és nyereségi küszöböt: semmi nem változott.",
        ],
    ),
    (
        "Tuning finished, but the result could not be read. Check the log.",
        [
            "La mesure est terminée, mais le résultat n'a pas pu être lu. Consulte le journal.",
            "La misurazione è terminata, ma il risultato non è stato leggibile. Consulta il registro.",
            "La medición terminó, pero no se pudo leer el resultado. Consulta el registro.",
            "A medição terminou, mas não foi possível ler o resultado. Consulta o registo.",
            "Die Messung ist abgeschlossen, das Ergebnis konnte jedoch nicht gelesen werden. Prüfe das Protokoll.",
            "A mérés befejeződött, de az eredményt nem sikerült beolvasni. Ellenőrizd a naplót.",
        ],
    ),
    (
        "Speed on this computer",
        [
            "Vitesse sur cet ordinateur",
            "Velocità su questo computer",
            "Velocidad en este ordenador",
            "Velocidade neste computador",
            "Geschwindigkeit auf diesem Computer",
            "Sebesség ezen a számítógépen",
        ],
    ),
    (
        "colibri is working out its plan…",
        [
            "colibri établit son plan…",
            "colibri sta elaborando il proprio piano…",
            "colibri está calculando su plan…",
            "o colibri está a calcular o seu plano…",
            "colibri berechnet seinen Plan …",
            "a colibri kidolgozza a tervét…",
        ],
    ),
    (
        "colibri's plan could not be read for this model.",
        [
            "Le plan de colibri n'a pas pu être lu pour ce modèle.",
            "Non è stato possibile leggere il piano di colibri per questo modello.",
            "No se pudo leer el plan de colibri para este modelo.",
            "Não foi possível ler o plano do colibri para este modelo.",
            "Der Plan von colibri konnte für dieses Modell nicht gelesen werden.",
            "A colibri terve nem olvasható be ehhez a modellhez.",
        ],
    ),
    (
        "{} GB of the model's experts stay on the disk; {} GB of memory is reserved for the expert cache. On average {}% of the experts needed are already in memory.",
        [
            "{} Go des experts du modèle restent sur le disque ; {} Go de mémoire sont réservés au cache d'experts. En moyenne, {} % des experts nécessaires sont déjà en mémoire.",
            "{} GB degli esperti del modello restano sul disco; {} GB di memoria sono riservati alla cache degli esperti. In media, il {}% degli esperti necessari è già in memoria.",
            "{} GB de los expertos del modelo permanecen en el disco; {} GB de memoria se reservan para la caché de expertos. De media, el {} % de los expertos necesarios ya está en memoria.",
            "{} GB dos especialistas do modelo ficam no disco; {} GB de memória estão reservados para a cache de especialistas. Em média, {}% dos especialistas necessários já estão em memória.",
            "{} GB der Experten des Modells bleiben auf der Festplatte; {} GB Speicher sind für den Experten-Cache reserviert. Im Durchschnitt befinden sich {} % der benötigten Experten bereits im Speicher.",
            "A modell szakértőinek {} GB-ja a lemezen marad; {} GB memória van fenntartva a szakértői gyorsítótár számára. Átlagosan a szükséges szakértők {}%-a már a memóriában van.",
        ],
    ),
    (
        "The model fits in memory: nothing is read from the disk while it answers.",
        [
            "Le modèle tient en mémoire : rien n'est lu sur le disque pendant la réponse.",
            "Il modello sta in memoria: durante la risposta non viene letto nulla dal disco.",
            "El modelo cabe en memoria: no se lee nada del disco mientras responde.",
            "O modelo cabe na memória: nada é lido do disco enquanto responde.",
            "Das Modell passt in den Speicher: Während der Antwort wird nichts von der Festplatte gelesen.",
            "A modell elfér a memóriában: válasz közben semmi nem kerül beolvasásra a lemezről.",
        ],
    ),
    (
        "Measure and optimise (a few minutes)",
        [
            "Mesurer et optimiser (quelques minutes)",
            "Misura e ottimizza (alcuni minuti)",
            "Medir y optimizar (unos minutos)",
            "Medir e otimizar (alguns minutos)",
            "Messen und optimieren (einige Minuten)",
            "Mérés és optimalizálás (néhány perc)",
        ],
    ),
    (
        "colibri tries its safe settings one by one (direct reads, overlapped reads, threads, cache size) and keeps only the fastest, without changing any answer. The model is stopped meanwhile and restarted at the end.",
        [
            "colibri essaie ses réglages sûrs un par un (lecture directe, lectures superposées, threads, taille du cache) et ne garde que les plus rapides, sans modifier aucune réponse. Le modèle est arrêté pendant ce temps, puis redémarré à la fin.",
            "colibri prova una a una le sue impostazioni sicure (lettura diretta, letture sovrapposte, thread, dimensione della cache) e conserva solo le più veloci, senza modificare alcuna risposta. Nel frattempo il modello viene arrestato e riavviato al termine.",
            "colibri prueba uno a uno sus ajustes seguros (lectura directa, lecturas solapadas, hilos, tamaño de la caché) y conserva solo los más rápidos, sin cambiar ninguna respuesta. El modelo se detiene mientras tanto y se reinicia al final.",
            "O colibri experimenta uma a uma as suas definições seguras (leitura direta, leituras sobrepostas, threads, tamanho da cache) e mantém apenas as mais rápidas, sem alterar qualquer resposta. O modelo é parado entretanto e reiniciado no fim.",
            "colibri probiert seine sicheren Einstellungen nacheinander aus (direktes Lesen, überlappendes Lesen, Threads, Cache-Größe) und behält nur die schnellsten, ohne eine Antwort zu verändern. Das Modell wird währenddessen angehalten und am Ende neu gestartet.",
            "A colibri egyenként kipróbálja a biztonságos beállításait (közvetlen olvasás, átfedő olvasás, szálak, gyorsítótár mérete), és csak a leggyorsabbakat tartja meg, egyetlen választ sem módosítva. A modell eközben leáll, a végén pedig újraindul.",
        ],
    ),
    (
        "Adapt the expert cache to the current conversation (colibri's “balanced” policy; it does not change answers)",
        [
            "Adapter le cache d'experts à la conversation en cours (politique « balanced » de colibri ; elle ne modifie pas les réponses)",
            "Adatta la cache degli esperti alla conversazione in corso (politica «balanced» di colibri; non modifica le risposte)",
            "Adaptar la caché de expertos a la conversación actual (política «balanced» de colibri; no cambia las respuestas)",
            "Adaptar a cache de especialistas à conversa atual (política «balanced» do colibri; não altera as respostas)",
            "Den Experten-Cache an die aktuelle Unterhaltung anpassen (Richtlinie „balanced“ von colibri; verändert keine Antworten)",
            "A szakértői gyorsítótár igazítása az aktuális beszélgetéshez (a colibri „balanced” szabályzata; nem módosítja a válaszokat)",
        ],
    ),
    (
        "Applies the next time the model starts.",
        [
            "S'applique au prochain démarrage du modèle.",
            "Si applica al prossimo avvio del modello.",
            "Se aplica la próxima vez que se inicie el modelo.",
            "Aplica-se no próximo arranque do modelo.",
            "Wird beim nächsten Start des Modells angewendet.",
            "A modell következő indításakor lép érvénybe.",
        ],
    ),
    (
        "The context is now {} tokens; the model was restarted.",
        [
            "Le contexte est maintenant de {} jetons ; le modèle a été redémarré.",
            "Il contesto è ora di {} token; il modello è stato riavviato.",
            "El contexto es ahora de {} tokens; el modelo se reinició.",
            "O contexto é agora de {} tokens; o modelo foi reiniciado.",
            "Der Kontext beträgt jetzt {} Token; das Modell wurde neu gestartet.",
            "A kontextus mérete most {} token; a modell újraindult.",
        ],
    ),
    (
        "A shorter context, a faster model",
        [
            "Un contexte plus court, un modèle plus rapide",
            "Un contesto più breve, un modello più veloce",
            "Un contexto más corto, un modelo más rápido",
            "Um contexto mais curto, um modelo mais rápido",
            "Ein kürzerer Kontext, ein schnelleres Modell",
            "Rövidebb kontextus, gyorsabb modell",
        ],
    ),
    (
        "Every token of context takes memory that would otherwise hold the model's experts. A shorter context leaves more room for experts and cuts disk reads, but very long conversations lose their beginning sooner.",
        [
            "Chaque jeton de contexte occupe de la mémoire qui servirait sinon aux experts du modèle. Un contexte plus court laisse plus de place aux experts et réduit les lectures sur le disque, mais les très longues conversations perdent leur début plus tôt.",
            "Ogni token di contesto occupa memoria che altrimenti ospiterebbe gli esperti del modello. Un contesto più breve lascia più spazio agli esperti e riduce le letture dal disco, ma le conversazioni molto lunghe perdono prima il proprio inizio.",
            "Cada token de contexto ocupa memoria que de otro modo albergaría a los expertos del modelo. Un contexto más corto deja más espacio a los expertos y reduce las lecturas del disco, pero las conversaciones muy largas pierden antes su comienzo.",
            "Cada token de contexto ocupa memória que, de outro modo, serviria para os especialistas do modelo. Um contexto mais curto deixa mais espaço aos especialistas e reduz as leituras do disco, mas as conversas muito longas perdem mais cedo o seu início.",
            "Jedes Token Kontext belegt Speicher, der sonst die Experten des Modells aufnehmen würde. Ein kürzerer Kontext lässt mehr Platz für Experten und verringert das Lesen von der Festplatte, doch sehr lange Unterhaltungen verlieren ihren Anfang früher.",
            "A kontextus minden tokenje olyan memóriát foglal, amely máskülönben a modell szakértőit tárolná. A rövidebb kontextus több helyet hagy a szakértőknek, és csökkenti a lemezolvasást, de a nagyon hosszú beszélgetések előbb elvesztik az elejüket.",
        ],
    ),
    (
        "Work it out for 4k–64k",
        [
            "Calculer pour 4k–64k",
            "Calcola per 4k–64k",
            "Calcular para 4k–64k",
            "Calcular para 4k–64k",
            "Für 4k–64k berechnen",
            "Számítás 4k–64k között",
        ],
    ),
    (
        "expert cache",
        [
            "cache d'experts",
            "cache degli esperti",
            "caché de expertos",
            "cache de especialistas",
            "Experten-Cache",
            "szakértői gyorsítótár",
        ],
    ),
    (
        "in memory",
        [
            "en mémoire",
            "in memoria",
            "en memoria",
            "em memória",
            "im Speicher",
            "a memóriában",
        ],
    ),
    (
        "Use",
        [
            "Utiliser",
            "Usa",
            "Usar",
            "Usar",
            "Verwenden",
            "Használat",
        ],
    ),
    (
        "The drive and the memory",
        [
            "Le disque et la mémoire",
            "Il disco e la memoria",
            "El disco y la memoria",
            "O disco e a memória",
            "Die Festplatte und der Speicher",
            "A meghajtó és a memória",
        ],
    ),
    (
        "Huge models read their experts from the drive, so their speed depends mostly on the drive. A short random-read test (about 4 seconds) shows what to expect.",
        [
            "Les très grands modèles lisent leurs experts sur le disque : leur vitesse dépend donc surtout du disque. Un court test de lecture aléatoire (environ 4 secondes) indique à quoi s'attendre.",
            "I modelli enormi leggono i loro esperti dal disco, quindi la loro velocità dipende soprattutto dal disco. Un breve test di lettura casuale (circa 4 secondi) indica cosa aspettarsi.",
            "Los modelos enormes leen sus expertos del disco, por lo que su velocidad depende sobre todo del disco. Una breve prueba de lectura aleatoria (unos 4 segundos) indica qué cabe esperar.",
            "Os modelos enormes leem os seus especialistas do disco, pelo que a sua velocidade depende sobretudo do disco. Um breve teste de leitura aleatória (cerca de 4 segundos) indica o que esperar.",
            "Sehr große Modelle lesen ihre Experten von der Festplatte, ihre Geschwindigkeit hängt daher vor allem von ihr ab. Ein kurzer Test mit zufälligem Lesen (etwa 4 Sekunden) zeigt, was zu erwarten ist.",
            "Az óriási modellek a szakértőiket a meghajtóról olvassák, ezért sebességük főként a meghajtótól függ. Egy rövid véletlen olvasási teszt (kb. 4 másodperc) megmutatja, mire számíthatsz.",
        ],
    ),
    (
        "Test the models' drive",
        [
            "Tester le disque des modèles",
            "Misura il disco dei modelli",
            "Probar el disco de los modelos",
            "Testar o disco dos modelos",
            "Datenträger der Modelle testen",
            "A modellek meghajtójának tesztelése",
        ],
    ),
    (
        "The test found no large file to read in the models folder.",
        [
            "Le test n'a trouvé aucun gros fichier à lire dans le dossier des modèles.",
            "Il test non ha trovato alcun file di grandi dimensioni da leggere nella cartella dei modelli.",
            "La prueba no encontró ningún archivo grande que leer en la carpeta de los modelos.",
            "O teste não encontrou nenhum ficheiro grande para ler na pasta dos modelos.",
            "Der Test hat im Modellordner keine große Datei zum Lesen gefunden.",
            "A teszt nem talált olvasható nagy fájlt a modellek mappájában.",
        ],
    ),
    (
        "What 16, 32 or 64 GB of memory allows",
        [
            "Ce que permettent 16, 32 ou 64 Go de mémoire",
            "Che cosa consentono 16, 32 o 64 GB di memoria",
            "Qué permiten 16, 32 o 64 GB de memoria",
            "O que permitem 16, 32 ou 64 GB de memória",
            "Was 16, 32 oder 64 GB Speicher ermöglichen",
            "Mit tesz lehetővé 16, 32 vagy 64 GB memória",
        ],
    ),
    (
        "Runs, with more reading from the drive",
        [
            "Fonctionne, avec plus de lectures sur le disque",
            "Funziona, con più letture dal disco",
            "Funciona, con más lecturas del disco",
            "Funciona, com mais leituras do disco",
            "Läuft, mit mehr Lesezugriffen auf die Festplatte",
            "Fut, de több lemezolvasással",
        ],
    ),
    (
        "Does not fit",
        [
            "Ne tient pas",
            "Non ci sta",
            "No cabe",
            "Não cabe",
            "Passt nicht",
            "Nem fér el",
        ],
    ),
    (
        "● runs well · ◐ runs, but reads a lot from the drive · ○ does not fit. The figures come from colibri's catalogue; the real speed depends on the drive.",
        [
            "● fonctionne bien · ◐ fonctionne, mais lit beaucoup sur le disque · ○ ne tient pas. Les chiffres viennent du catalogue de colibri ; la vitesse réelle dépend du disque.",
            "● funziona bene · ◐ funziona, ma legge molto dal disco · ○ non ci sta. Le cifre provengono dal catalogo di colibri; la velocità reale dipende dal disco.",
            "● funciona bien · ◐ funciona, pero lee mucho del disco · ○ no cabe. Las cifras proceden del catálogo de colibri; la velocidad real depende del disco.",
            "● funciona bem · ◐ funciona, mas lê muito do disco · ○ não cabe. Os valores provêm do catálogo do colibri; a velocidade real depende do disco.",
            "● läuft gut · ◐ läuft, liest aber viel von der Festplatte · ○ passt nicht. Die Werte stammen aus dem Katalog von colibri; die tatsächliche Geschwindigkeit hängt von der Festplatte ab.",
            "● jól fut · ◐ fut, de sokat olvas a meghajtóról · ○ nem fér el. Az adatok a colibri katalógusából származnak; a tényleges sebesség a meghajtótól függ.",
        ],
    ),
    (
        "A fast drive: models that read their experts from it can run acceptably.",
        [
            "Disque rapide : les modèles qui y lisent leurs experts peuvent fonctionner de façon acceptable.",
            "Disco veloce: i modelli che vi leggono i loro esperti possono funzionare in modo accettabile.",
            "Disco rápido: los modelos que leen de él sus expertos pueden funcionar de forma aceptable.",
            "Disco rápido: os modelos que leem os seus especialistas a partir dele podem funcionar de forma aceitável.",
            "Schnelle Festplatte: Modelle, die ihre Experten davon lesen, können akzeptabel laufen.",
            "Gyors meghajtó: az onnan szakértőket olvasó modellek elfogadhatóan futhatnak.",
        ],
    ),
    (
        "A middling drive: huge models will be slow; prefer models that fit in memory.",
        [
            "Disque moyen : les très grands modèles seront lents ; préfère des modèles qui tiennent en mémoire.",
            "Disco medio: i modelli enormi saranno lenti; preferisci modelli che stanno in memoria.",
            "Disco intermedio: los modelos enormes serán lentos; prefiera modelos que quepan en memoria.",
            "Disco médio: os modelos enormes serão lentos; prefere modelos que caibam na memória.",
            "Mittelmäßige Festplatte: Sehr große Modelle werden langsam sein; bevorzuge Modelle, die in den Speicher passen.",
            "Közepes meghajtó: az óriási modellek lassúak lesznek; részesítsd előnyben a memóriába beférő modelleket.",
        ],
    ),
    (
        "A slow drive: models that read from it will be very slow. Pick only models that fit in memory, or use an NVMe SSD.",
        [
            "Disque lent : les modèles qui y lisent seront très lents. Choisis uniquement des modèles qui tiennent en mémoire, ou utilise un SSD NVMe.",
            "Disco lento: i modelli che vi leggono saranno molto lenti. Scegli solo modelli che stanno in memoria, oppure usa un SSD NVMe.",
            "Disco lento: los modelos que lean de él serán muy lentos. Elige solo modelos que quepan en memoria o usa un SSD NVMe.",
            "Disco lento: os modelos que leem a partir dele serão muito lentos. Escolhe apenas modelos que caibam na memória ou utiliza um SSD NVMe.",
            "Langsame Festplatte: Modelle, die davon lesen, werden sehr langsam sein. Wähle nur Modelle, die in den Speicher passen, oder verwende eine NVMe-SSD.",
            "Lassú meghajtó: az arról olvasó modellek nagyon lassúak lesznek. Csak a memóriába beférő modelleket válaszd, vagy használj NVMe SSD-t.",
        ],
    ),
    (
        "The most capable model that runs entirely from memory on this computer: {} ({} GB).",
        [
            "Le modèle le plus capable qui tourne entièrement en mémoire sur cet ordinateur : {} ({} Go).",
            "Il modello più capace che gira interamente in memoria su questo computer: {} ({} GB).",
            "El modelo más capaz que funciona íntegramente en memoria en este ordenador: {} ({} GB).",
            "O modelo mais capaz que funciona inteiramente em memória neste computador: {} ({} GB).",
            "Das leistungsfähigste Modell, das auf diesem Computer vollständig im Speicher läuft: {} ({} GB).",
            "A legképesebb modell, amely ezen a számítógépen teljes egészében a memóriában fut: {} ({} GB).",
        ],
    ),
    (
        "The drive is fast and the memory is enough: the most capable fitting model is {} ({} GB).",
        [
            "Le disque est rapide et la mémoire suffit : le modèle adapté le plus capable est {} ({} Go).",
            "Il disco è veloce e la memoria è sufficiente: il modello adatto più capace è {} ({} GB).",
            "El disco es rápido y la memoria basta: el modelo adecuado más capaz es {} ({} GB).",
            "O disco é rápido e a memória é suficiente: o modelo adequado mais capaz é {} ({} GB).",
            "Die Festplatte ist schnell und der Speicher reicht aus: Das leistungsfähigste passende Modell ist {} ({} GB).",
            "A meghajtó gyors, és a memória elegendő: a legképesebb megfelelő modell a(z) {} ({} GB).",
        ],
    ),
    (
        "Usable",
        [
            "Utilisable",
            "Utilizzabile",
            "Utilizable",
            "Utilizável",
            "Brauchbar",
            "Használható",
        ],
    ),
    (
        "Slow",
        [
            "Lent",
            "Lento",
            "Lento",
            "Lento",
            "Langsam",
            "Lassú",
        ],
    ),
    (
        "Too slow to be useful",
        [
            "Trop lent pour être utile",
            "Troppo lento per essere utile",
            "Demasiado lento para ser útil",
            "Demasiado lento para ser útil",
            "Zu langsam, um nützlich zu sein",
            "Túl lassú ahhoz, hogy hasznos legyen",
        ],
    ),
    (
        "Estimated speed: ≈ {} tokens/s · {}",
        [
            "Vitesse estimée : ≈ {} jetons/s · {}",
            "Velocità stimata: ≈ {} token/s · {}",
            "Velocidad estimada: ≈ {} tokens/s · {}",
            "Velocidade estimada: ≈ {} tokens/s · {}",
            "Geschätzte Geschwindigkeit: ≈ {} Token/s · {}",
            "Becsült sebesség: ≈ {} token/s · {}",
        ],
    ),
    (
        "The drive speed is not measured: a typical SSD is assumed, so the range is wide.",
        [
            "La vitesse du disque n'est pas mesurée : on suppose un SSD courant, donc la fourchette est large.",
            "La velocità del disco non è misurata: si presume un SSD tipico, quindi l'intervallo è ampio.",
            "La velocidad del disco no está medida: se supone un SSD típico, así que el rango es amplio.",
            "A velocidade do disco não foi medida: assume-se um SSD típico, por isso o intervalo é largo.",
            "Die Laufwerksgeschwindigkeit ist nicht gemessen: Es wird eine typische SSD angenommen, deshalb ist der Bereich weit.",
            "A meghajtó sebessége nincs mérve: tipikus SSD-t feltételezünk, ezért széles a tartomány.",
        ],
    ),
    (
        "Test the drive",
        [
            "Teste le disque",
            "Testa il disco",
            "Prueba el disco",
            "Testa o disco",
            "Teste das Laufwerk",
            "Teszteld a meghajtót",
        ],
    ),
    (
        "Everything fits in memory: memory speed sets the pace.",
        [
            "Tout tient en mémoire : la vitesse de la mémoire donne le rythme.",
            "Tutto entra in memoria: la velocità della memoria detta il ritmo.",
            "Todo cabe en memoria: la velocidad de la memoria marca el ritmo.",
            "Tudo cabe na memória: a velocidade da memória dita o ritmo.",
            "Alles passt in den Speicher: Die Speichergeschwindigkeit gibt das Tempo vor.",
            "Minden elfér a memóriában: a memória sebessége szabja meg a tempót.",
        ],
    ),
    (
        "Experts are read from the drive: the drive sets the pace.",
        [
            "Les experts sont lus depuis le disque : le disque donne le rythme.",
            "Gli esperti vengono letti dal disco: il disco detta il ritmo.",
            "Los expertos se leen del disco: el disco marca el ritmo.",
            "Os especialistas são lidos do disco: o disco dita o ritmo.",
            "Die Experten werden vom Laufwerk gelesen: Das Laufwerk gibt das Tempo vor.",
            "A szakértők a meghajtóról töltődnek be: a meghajtó szabja meg a tempót.",
        ],
    ),
    (
        "Not even the always-needed part fits in memory: the system would swap.",
        [
            "Même la partie toujours nécessaire ne tient pas en mémoire : le système ferait du swap.",
            "Nemmeno la parte sempre necessaria entra in memoria: il sistema userebbe lo swap.",
            "Ni siquiera la parte siempre necesaria cabe en memoria: el sistema usaría swap.",
            "Nem sequer a parte sempre necessária cabe na memória: o sistema usaria swap.",
            "Nicht einmal der stets benötigte Teil passt in den Speicher: Das System würde auslagern.",
            "Még az állandóan szükséges rész sem fér el a memóriában: a rendszer lapozófájlt használna.",
        ],
    ),
    (
        "An estimate from the memory size and the drive speed, not a measurement.",
        [
            "Une estimation d'après la taille de la mémoire et la vitesse du disque, pas une mesure.",
            "Una stima in base alla memoria e alla velocità del disco, non una misurazione.",
            "Una estimación a partir de la memoria y la velocidad del disco, no una medición.",
            "Uma estimativa a partir da memória e da velocidade do disco, não uma medição.",
            "Eine Schätzung aus Speichergröße und Laufwerksgeschwindigkeit, keine Messung.",
            "Becslés a memória mérete és a meghajtó sebessége alapján, nem mérés.",
        ],
    ),
    (
        "Restarting the model…",
        [
            "Redémarrage du modèle…",
            "Riavvio del modello…",
            "Reiniciando el modelo…",
            "A reiniciar o modelo…",
            "Modell wird neu gestartet …",
            "A modell újraindítása…",
        ],
    ),
    (
        "Record the expert routing",
        [
            "Enregistre le routage des experts",
            "Registra l'instradamento degli esperti",
            "Graba el enrutamiento de los expertos",
            "Grava o encaminhamento dos especialistas",
            "Zeichne das Experten-Routing auf",
            "Rögzítsd a szakértők útválasztását",
        ],
    ),
    (
        "Colibri writes down which experts it picks for every token; the app analyses them locally and shows what would really help on your computer.",
        [
            "Colibri note quels experts il choisit pour chaque jeton ; l'appli les analyse localement et montre ce qui aiderait vraiment sur ton ordinateur.",
            "Colibri annota quali esperti sceglie per ogni token; l'app li analizza in locale e mostra cosa aiuterebbe davvero sul tuo computer.",
            "Colibri anota qué expertos elige para cada token; la app los analiza en local y muestra qué te ayudaría de verdad en tu ordenador.",
            "O Colibri regista que especialistas escolhe para cada token; a aplicação analisa-os localmente e mostra o que ajudaria mesmo no teu computador.",
            "Colibri notiert, welche Experten es für jedes Token wählt; die App wertet das lokal aus und zeigt, was auf deinem Computer wirklich helfen würde.",
            "A Colibri feljegyzi, mely szakértőket választja minden tokenhez; az alkalmazás helyben elemzi, és megmutatja, mi segítene valóban a számítógépeden.",
        ],
    ),
    (
        "Start recording",
        [
            "Démarre l'enregistrement",
            "Avvia la registrazione",
            "Empieza a grabar",
            "Inicia a gravação",
            "Aufzeichnung starten",
            "Rögzítés indítása",
        ],
    ),
    (
        "Set up a model first.",
        [
            "Configure d'abord un modèle.",
            "Configura prima un modello.",
            "Configura primero un modelo.",
            "Configura primeiro um modelo.",
            "Richte zuerst ein Modell ein.",
            "Előbb állíts be egy modellt.",
        ],
    ),
    (
        "Recording starts the next time the model starts.",
        [
            "L'enregistrement commence au prochain démarrage du modèle.",
            "La registrazione inizia al prossimo avvio del modello.",
            "La grabación empieza la próxima vez que se inicie el modelo.",
            "A gravação começa na próxima vez que o modelo arrancar.",
            "Die Aufzeichnung beginnt beim nächsten Start des Modells.",
            "A rögzítés a modell következő indításakor kezdődik.",
        ],
    ),
    (
        "Restart the model now",
        [
            "Redémarre le modèle maintenant",
            "Riavvia il modello ora",
            "Reinicia el modelo ahora",
            "Reinicia o modelo agora",
            "Modell jetzt neu starten",
            "Indítsd újra a modellt most",
        ],
    ),
    (
        "Wait for the current answer to finish.",
        [
            "Attends la fin de la réponse en cours.",
            "Aspetta che la risposta in corso finisca.",
            "Espera a que termine la respuesta actual.",
            "Espera que a resposta atual termine.",
            "Warte, bis die aktuelle Antwort fertig ist.",
            "Várd meg, amíg a jelenlegi válasz befejeződik.",
        ],
    ),
    (
        "Recording: {} of {}. Use the model as usual, then analyse.",
        [
            "Enregistrement : {} sur {}. Utilise le modèle comme d'habitude, puis analyse.",
            "Registrazione: {} su {}. Usa il modello come al solito, poi analizza.",
            "Grabando: {} de {}. Usa el modelo como siempre y luego analiza.",
            "A gravar: {} de {}. Usa o modelo como de costume e depois analisa.",
            "Aufzeichnung: {} von {}. Nutze das Modell wie gewohnt und werte dann aus.",
            "Rögzítés: {} / {}. Használd a modellt a szokásos módon, aztán elemezd.",
        ],
    ),
    (
        "Analyse now",
        [
            "Analyse maintenant",
            "Analizza ora",
            "Analiza ahora",
            "Analisa agora",
            "Jetzt auswerten",
            "Elemzés most",
        ],
    ),
    (
        "Stop without analysing",
        [
            "Arrête sans analyser",
            "Ferma senza analizzare",
            "Detén sin analizar",
            "Pára sem analisar",
            "Ohne Auswertung beenden",
            "Leállítás elemzés nélkül",
        ],
    ),
    (
        "Analysing the recording…",
        [
            "Analyse de l'enregistrement…",
            "Analisi della registrazione…",
            "Analizando la grabación…",
            "A analisar a gravação…",
            "Aufzeichnung wird ausgewertet …",
            "A rögzítés elemzése…",
        ],
    ),
    (
        "The analysis failed: {}",
        [
            "L'analyse a échoué : {}",
            "L'analisi non è riuscita: {}",
            "El análisis falló: {}",
            "A análise falhou: {}",
            "Die Auswertung ist fehlgeschlagen: {}",
            "Az elemzés nem sikerült: {}",
        ],
    ),
    (
        "Record again",
        [
            "Enregistre à nouveau",
            "Registra di nuovo",
            "Graba de nuevo",
            "Grava de novo",
            "Erneut aufzeichnen",
            "Rögzítés újra",
        ],
    ),
    (
        "Copy the report (in English)",
        [
            "Copie le rapport (en anglais)",
            "Copia il rapporto (in inglese)",
            "Copia el informe (en inglés)",
            "Copia o relatório (em inglês)",
            "Bericht kopieren (auf Englisch)",
            "Jelentés másolása (angolul)",
        ],
    ),
    (
        "Delete the recording",
        [
            "Supprime l'enregistrement",
            "Elimina la registrazione",
            "Borra la grabación",
            "Apaga a gravação",
            "Aufzeichnung löschen",
            "Rögzítés törlése",
        ],
    ),
    (
        "The model keeps writing to the file until it is restarted.",
        [
            "Le modèle continue d'écrire dans le fichier jusqu'à son redémarrage.",
            "Il modello continua a scrivere nel file finché non viene riavviato.",
            "El modelo sigue escribiendo en el archivo hasta que se reinicie.",
            "O modelo continua a escrever no ficheiro até ser reiniciado.",
            "Das Modell schreibt weiter in die Datei, bis es neu gestartet wird.",
            "A modell az újraindításig tovább írja a fájlt.",
        ],
    ),
    (
        "What the recording shows",
        [
            "Ce que montre l'enregistrement",
            "Cosa mostra la registrazione",
            "Qué muestra la grabación",
            "O que a gravação mostra",
            "Was die Aufzeichnung zeigt",
            "Mit mutat a rögzítés",
        ],
    ),
    (
        "no data",
        [
            "pas de données",
            "nessun dato",
            "sin datos",
            "sem dados",
            "keine Daten",
            "nincs adat",
        ],
    ),
    (
        "Cache",
        [
            "Cache",
            "Cache",
            "Caché",
            "Cache",
            "Cache",
            "Gyorsítótár",
        ],
    ),
    (
        "Hottest pinned",
        [
            "Les plus utilisés, fixés",
            "I più usati, fissati",
            "Los más usados, fijados",
            "Os mais usados, fixados",
            "Meistgenutzte, fest",
            "A leggyakoribbak, rögzítve",
        ],
    ),
    (
        "Optimal (ceiling)",
        [
            "Optimal (plafond)",
            "Ottimo (limite)",
            "Óptimo (techo)",
            "Ótimo (teto)",
            "Optimal (Obergrenze)",
            "Optimális (felső határ)",
        ],
    ),
    (
        "Next-layer prediction, budget ×{}: {} ready in time, {} from popularity alone",
        [
            "Prédiction de la couche suivante, budget ×{} : {} prêts à temps, {} avec la seule popularité",
            "Previsione del livello successivo, budget ×{}: {} pronti in tempo, {} con la sola popolarità",
            "Predicción de la capa siguiente, presupuesto ×{}: {} listos a tiempo, {} solo por popularidad",
            "Previsão da camada seguinte, orçamento ×{}: {} prontos a tempo, {} só por popularidade",
            "Vorhersage der nächsten Schicht, Budget ×{}: {} rechtzeitig bereit, {} allein nach Beliebtheit",
            "A következő réteg előrejelzése, keret ×{}: {} időben kész, {} csak népszerűség alapján",
        ],
    ),
    (
        "{} tokens verified at once, {} acceptance: {} loads per token",
        [
            "{} jetons vérifiés d'un coup, acceptation {} : {} chargements par jeton",
            "{} token verificati insieme, accettazione {}: {} caricamenti per token",
            "{} tokens verificados a la vez, aceptación {}: {} cargas por token",
            "{} tokens verificados de uma vez, aceitação {}: {} carregamentos por token",
            "{} Token auf einmal geprüft, Akzeptanz {}: {} Ladevorgänge pro Token",
            "{} token egyszerre ellenőrizve, elfogadás {}: {} betöltés tokenenként",
        ],
    ),
    (
        "Find the best settings for this computer",
        [
            "Trouve les meilleurs réglages pour cet ordinateur",
            "Trova le impostazioni migliori per questo computer",
            "Busca los mejores ajustes para este ordenador",
            "Procura as melhores definições para este computador",
            "Finde die besten Einstellungen für diesen Computer",
            "Keresd meg a legjobb beállításokat ehhez a számítógéphez",
        ],
    ),
    (
        "Tries combinations of pinned memory and compute threads one at a time, measures the real speed and keeps the fastest. It changes neither the answers nor the conversation length.",
        [
            "Essaie une à une des combinaisons de mémoire fixée et de fils de calcul, mesure la vitesse réelle et garde la plus rapide. Cela ne change ni les réponses ni la longueur de la conversation.",
            "Prova una alla volta combinazioni di memoria fissata e thread di calcolo, misura la velocità reale e tiene la più veloce. Non cambia né le risposte né la lunghezza della conversazione.",
            "Prueba una a una combinaciones de memoria fijada e hilos de cálculo, mide la velocidad real y se queda con la más rápida. No cambia ni las respuestas ni la longitud de la conversación.",
            "Experimenta uma a uma combinações de memória fixada e threads de cálculo, mede a velocidade real e fica com a mais rápida. Não altera as respostas nem a duração da conversa.",
            "Probiert nacheinander Kombinationen aus fest zugewiesenem Speicher und Rechenthreads aus, misst die echte Geschwindigkeit und behält die schnellste. Weder die Antworten noch die Gesprächslänge ändern sich.",
            "Egyesével kipróbálja a rögzített memória és a számítási szálak kombinációit, méri a valós sebességet, és a leggyorsabbat tartja meg. Sem a válaszokat, sem a beszélgetés hosszát nem változtatja.",
        ],
    ),
    (
        "The computer's memory has not been measured yet.",
        [
            "La mémoire de l'ordinateur n'a pas encore été mesurée.",
            "La memoria del computer non è ancora stata misurata.",
            "La memoria del ordenador aún no se ha medido.",
            "A memória do computador ainda não foi medida.",
            "Der Speicher des Computers wurde noch nicht gemessen.",
            "A számítógép memóriáját még nem mértük meg.",
        ],
    ),
    (
        "Stop the routing recording first.",
        [
            "Arrête d'abord l'enregistrement du routage.",
            "Ferma prima la registrazione dell'instradamento.",
            "Detén primero la grabación del enrutamiento.",
            "Pára primeiro a gravação do encaminhamento.",
            "Beende zuerst die Routing-Aufzeichnung.",
            "Előbb állítsd le az útválasztás rögzítését.",
        ],
    ),
    (
        "Another optimisation is running.",
        [
            "Une autre optimisation est en cours.",
            "Un'altra ottimizzazione è in corso.",
            "Hay otra optimización en curso.",
            "Está em curso outra otimização.",
            "Eine andere Optimierung läuft gerade.",
            "Másik optimalizálás van folyamatban.",
        ],
    ),
    (
        "Start the search…",
        [
            "Lance la recherche…",
            "Avvia la ricerca…",
            "Inicia la búsqueda…",
            "Inicia a pesquisa…",
            "Suche starten …",
            "Keresés indítása…",
        ],
    ),
    (
        "Careful: the running model is stopped and restarted several times, and you cannot chat meanwhile. It takes several minutes, and up to an hour for big models. You can cancel at any time.",
        [
            "Attention : le modèle en cours est arrêté puis redémarré plusieurs fois, et tu ne peux pas discuter pendant ce temps. Cela prend plusieurs minutes, jusqu'à une heure pour les gros modèles. Tu peux annuler à tout moment.",
            "Attenzione: il modello in esecuzione viene fermato e riavviato più volte e nel frattempo non puoi chattare. Servono diversi minuti, fino a un'ora per i modelli grandi. Puoi annullare in qualsiasi momento.",
            "Atención: el modelo en marcha se detiene y se reinicia varias veces y mientras tanto no puedes chatear. Tarda varios minutos, hasta una hora en los modelos grandes. Puedes cancelar en cualquier momento.",
            "Atenção: o modelo em execução é parado e reiniciado várias vezes e, entretanto, não podes conversar. Demora vários minutos, até uma hora nos modelos grandes. Podes cancelar a qualquer momento.",
            "Achtung: Das laufende Modell wird mehrmals gestoppt und neu gestartet, und du kannst währenddessen nicht chatten. Das dauert mehrere Minuten, bei großen Modellen bis zu einer Stunde. Du kannst jederzeit abbrechen.",
            "Vigyázat: a futó modellt többször leállítja és újraindítja, közben nem tudsz csevegni. Több percig tart, nagy modelleknél akár egy óráig. Bármikor megszakíthatod.",
        ],
    ),
    (
        "Start the search",
        [
            "Lance la recherche",
            "Avvia la ricerca",
            "Inicia la búsqueda",
            "Inicia a pesquisa",
            "Suche starten",
            "Keresés indítása",
        ],
    ),
    (
        "Test {} of at most {} · best speed so far: {} tokens/s",
        [
            "Test {} sur {} au plus · meilleure vitesse jusqu'ici : {} jetons/s",
            "Prova {} di al massimo {} · migliore velocità finora: {} token/s",
            "Prueba {} de como máximo {} · mejor velocidad hasta ahora: {} tokens/s",
            "Teste {} de, no máximo, {} · melhor velocidade até agora: {} tokens/s",
            "Test {} von höchstens {} · bisher beste Geschwindigkeit: {} Token/s",
            "{}. teszt, legfeljebb {} · eddigi legjobb sebesség: {} token/s",
        ],
    ),
    (
        "Stopping after the current test…",
        [
            "Arrêt après le test en cours…",
            "Arresto dopo la prova in corso…",
            "Se detendrá tras la prueba actual…",
            "Vai parar depois do teste atual…",
            "Stoppt nach dem aktuellen Test …",
            "Leáll a jelenlegi teszt után…",
        ],
    ),
    (
        "Stop the search",
        [
            "Arrête la recherche",
            "Ferma la ricerca",
            "Detén la búsqueda",
            "Pára a pesquisa",
            "Suche stoppen",
            "Keresés leállítása",
        ],
    ),
    (
        "Start the model with the settings found",
        [
            "Démarre le modèle avec les réglages trouvés",
            "Avvia il modello con le impostazioni trovate",
            "Inicia el modelo con los ajustes encontrados",
            "Inicia o modelo com as definições encontradas",
            "Starte das Modell mit den gefundenen Einstellungen",
            "Indítsd a modellt a megtalált beállításokkal",
        ],
    ),
    (
        "Settings in use: {}",
        [
            "Réglages utilisés : {}",
            "Impostazioni in uso: {}",
            "Ajustes en uso: {}",
            "Definições em uso: {}",
            "Verwendete Einstellungen: {}",
            "Használt beállítások: {}",
        ],
    ),
    (
        "No measurement succeeded: {}",
        [
            "Aucune mesure n'a réussi : {}",
            "Nessuna misurazione è riuscita: {}",
            "Ninguna medición tuvo éxito: {}",
            "Nenhuma medição foi bem-sucedida: {}",
            "Keine Messung war erfolgreich: {}",
            "Egyik mérés sem sikerült: {}",
        ],
    ),
    (
        "Gain: +{}% over the automatic settings. It applies from the next time the model starts.",
        [
            "Gain : +{} % par rapport aux réglages automatiques. Il s'applique au prochain démarrage du modèle.",
            "Guadagno: +{}% rispetto alle impostazioni automatiche. Si applica dal prossimo avvio del modello.",
            "Mejora: +{}% sobre los ajustes automáticos. Se aplica desde la próxima vez que se inicie el modelo.",
            "Ganho: +{}% sobre as definições automáticas. Aplica-se a partir da próxima vez que o modelo arrancar.",
            "Gewinn: +{}% gegenüber den automatischen Einstellungen. Gilt ab dem nächsten Start des Modells.",
            "Nyereség: +{}% az automatikus beállításokhoz képest. A modell következő indításától érvényes.",
        ],
    ),
    (
        "No improvement: colibri's automatic settings stay the best.",
        [
            "Aucune amélioration : les réglages automatiques de colibri restent les meilleurs.",
            "Nessun miglioramento: le impostazioni automatiche di colibri restano le migliori.",
            "Sin mejora: los ajustes automáticos de colibri siguen siendo los mejores.",
            "Sem melhoria: as definições automáticas do colibri continuam a ser as melhores.",
            "Keine Verbesserung: Die automatischen Einstellungen von colibri bleiben die besten.",
            "Nincs javulás: a colibri automatikus beállításai maradnak a legjobbak.",
        ],
    ),
    (
        "The search was stopped; what was measured so far is kept.",
        [
            "La recherche a été arrêtée ; ce qui a été mesuré jusque-là est conservé.",
            "La ricerca è stata fermata; ciò che è stato misurato finora viene conservato.",
            "La búsqueda se detuvo; se conserva lo medido hasta ahora.",
            "A pesquisa foi parada; o que foi medido até agora fica guardado.",
            "Die Suche wurde gestoppt; das bisher Gemessene bleibt erhalten.",
            "A keresést leállították; az addig mért értékek megmaradnak.",
        ],
    ),
    (
        "The total time ran out before the search was done.",
        [
            "Le temps total s'est écoulé avant la fin de la recherche.",
            "Il tempo totale è scaduto prima della fine della ricerca.",
            "El tiempo total se agotó antes de terminar la búsqueda.",
            "O tempo total esgotou-se antes de a pesquisa terminar.",
            "Die Gesamtzeit ist abgelaufen, bevor die Suche fertig war.",
            "Az összidő lejárt, mielőtt a keresés befejeződött volna.",
        ],
    ),
    (
        "{} tests, {} succeeded",
        [
            "{} tests, {} réussis",
            "{} prove, {} riuscite",
            "{} pruebas, {} con éxito",
            "{} testes, {} com sucesso",
            "{} Tests, {} erfolgreich",
            "{} teszt, {} sikeres",
        ],
    ),
    (
        "The settings search is running: stop it first.",
        [
            "La recherche de réglages est en cours : arrête-la d'abord.",
            "La ricerca delle impostazioni è in corso: fermala prima.",
            "La búsqueda de ajustes está en curso: párala primero.",
            "A pesquisa de definições está a decorrer: pára-a primeiro.",
            "Die Einstellungssuche läuft: Stoppe sie zuerst.",
            "A beállításkeresés fut: állítsd le előbb.",
        ],
    ),
    (
        "Scanned files (LegatorOCR)",
        [
            "Fichiers numérisés (LegatorOCR)",
            "File scansionati (LegatorOCR)",
            "Archivos escaneados (LegatorOCR)",
            "Ficheiros digitalizados (LegatorOCR)",
            "Gescannte Dateien (LegatorOCR)",
            "Beolvasott fájlok (LegatorOCR)",
        ],
    ),
    (
        "To read scans and photos of pages you need the program LegatorOCR (free, Apache-2.0 licence), which is not installed here. I never download or start anything by myself: you install it from the address below, then press “Look again”.",
        [
            "Pour lire des numérisations et des photos de pages, il te faut le programme LegatorOCR (gratuit, licence Apache-2.0), qui n'est pas installé ici. Je ne télécharge ni ne lance rien toute seule : tu l'installes à l'adresse ci-dessous, puis tu appuies sur « Chercher à nouveau ».",
            "Per leggere scansioni e foto di pagine ti serve il programma LegatorOCR (gratuito, licenza Apache-2.0), che qui non è installato. Non scarico e non avvio nulla da sola: lo installi tu dall'indirizzo qui sotto, poi premi «Cerca di nuovo».",
            "Para leer escaneos y fotos de páginas necesitas el programa LegatorOCR (gratuito, licencia Apache-2.0), que no está instalado aquí. No descargo ni arranco nada por mi cuenta: lo instalas tú desde la dirección de abajo y luego pulsas «Buscar de nuevo».",
            "Para ler digitalizações e fotos de páginas precisas do programa LegatorOCR (gratuito, licença Apache-2.0), que não está instalado aqui. Não descarrego nem inicio nada por conta própria: instalas tu a partir do endereço abaixo e depois carregas em «Procurar de novo».",
            "Um Scans und Fotos von Seiten zu lesen, brauchst du das Programm LegatorOCR (kostenlos, Apache-2.0-Lizenz), das hier nicht installiert ist. Ich lade nichts von allein herunter und starte nichts von allein: Du installierst es von der Adresse unten und drückst dann auf „Erneut suchen“.",
            "A lapok beolvasott képeinek és fényképeinek olvasásához szükséged van a LegatorOCR programra (ingyenes, Apache-2.0-licenc), amely itt nincs telepítve. Magamtól semmit nem töltök le és nem indítok el: te telepíted az alábbi címről, utána nyomd meg a „Keresés újra” gombot.",
        ],
    ),
    (
        "Look again",
        [
            "Chercher à nouveau",
            "Cerca di nuovo",
            "Buscar de nuevo",
            "Procurar de novo",
            "Erneut suchen",
            "Keresés újra",
        ],
    ),
    (
        "LegatorOCR reads the scan on this computer and the recognised text goes into the chosen collection, under the file name followed by “(OCR)”. It is optical recognition, not a checked transcription: there can be mistakes. Citations name the scan, not the page. A whole book can take minutes.",
        [
            "LegatorOCR lit la numérisation sur cet ordinateur et le texte reconnu entre dans la collection choisie, sous le nom du fichier suivi de « (OCR) ». C'est de la reconnaissance optique, pas une transcription vérifiée : il peut y avoir des erreurs. Les citations nomment la numérisation, pas la page. Un livre entier peut prendre des minutes.",
            "LegatorOCR legge la scansione su questo computer e il testo riconosciuto entra nella raccolta scelta, con il nome del file seguito da «(OCR)». È riconoscimento ottico, non una trascrizione verificata: possono esserci errori. Le citazioni indicano la scansione, non la pagina. Un libro intero può richiedere minuti.",
            "LegatorOCR lee el escaneo en este ordenador y el texto reconocido entra en la colección elegida, con el nombre del archivo seguido de «(OCR)». Es reconocimiento óptico, no una transcripción verificada: puede haber errores. Las citas nombran el escaneo, no la página. Un libro entero puede tardar minutos.",
            "O LegatorOCR lê a digitalização neste computador e o texto reconhecido entra na coleção escolhida, com o nome do ficheiro seguido de «(OCR)». É reconhecimento ótico, não uma transcrição verificada: pode haver erros. As citações indicam a digitalização, não a página. Um livro inteiro pode demorar minutos.",
            "LegatorOCR liest den Scan auf diesem Computer, und der erkannte Text kommt in die gewählte Sammlung, unter dem Dateinamen mit dem Zusatz „(OCR)“. Das ist optische Texterkennung, keine geprüfte Abschrift: Es kann Fehler geben. Zitate nennen den Scan, nicht die Seite. Ein ganzes Buch kann Minuten dauern.",
            "A LegatorOCR ezen a számítógépen olvassa be a lapot, és a felismert szöveg a kiválasztott gyűjteménybe kerül, a fájl nevével és az „(OCR)” jelzéssel. Ez optikai felismerés, nem ellenőrzött átirat: lehetnek benne hibák. Az idézetek a beolvasott fájlt nevezik meg, nem az oldalt. Egy egész könyv percekig tarthat.",
        ],
    ),
    (
        "Path to a scan (image, PDF) or a folder of pages",
        [
            "Chemin d'une numérisation (image, PDF) ou d'un dossier de pages",
            "Percorso di una scansione (immagine, PDF) o di una cartella di pagine",
            "Ruta de un escaneo (imagen, PDF) o de una carpeta de páginas",
            "Caminho de uma digitalização (imagem, PDF) ou de uma pasta de páginas",
            "Pfad zu einem Scan (Bild, PDF) oder zu einem Ordner mit Seiten",
            "Egy beolvasott fájl (kép, PDF) vagy egy oldalmappa elérési útja",
        ],
    ),
    (
        "Language of the scan:",
        [
            "Langue de la numérisation :",
            "Lingua della scansione:",
            "Idioma del escaneo:",
            "Idioma da digitalização:",
            "Sprache des Scans:",
            "A beolvasott lap nyelve:",
        ],
    ),
    (
        "The language needs its recognition data installed for LegatorOCR; “legatorocr --doctor” lists the ones available.",
        [
            "La langue doit avoir ses données de reconnaissance installées pour LegatorOCR ; « legatorocr --doctor » liste celles qui sont disponibles.",
            "La lingua deve avere installati i suoi dati di riconoscimento per LegatorOCR; «legatorocr --doctor» elenca quelli disponibili.",
            "El idioma necesita tener instalados sus datos de reconocimiento para LegatorOCR; «legatorocr --doctor» muestra los disponibles.",
            "O idioma precisa de ter instalados os seus dados de reconhecimento para o LegatorOCR; «legatorocr --doctor» lista os disponíveis.",
            "Für die Sprache müssen ihre Erkennungsdaten für LegatorOCR installiert sein; „legatorocr --doctor“ listet die verfügbaren auf.",
            "A nyelvhez telepíteni kell a LegatorOCR felismerési adatait; a „legatorocr --doctor” kilistázza az elérhetőket.",
        ],
    ),
    (
        "Read the scan",
        [
            "Lire la numérisation",
            "Leggi la scansione",
            "Leer el escaneo",
            "Ler a digitalização",
            "Scan lesen",
            "Beolvasott lap olvasása",
        ],
    ),
    (
        "LegatorOCR is reading… {} s (it gives no percentage; this can take minutes)",
        [
            "LegatorOCR lit… {} s (il ne donne pas de pourcentage ; cela peut prendre des minutes)",
            "LegatorOCR sta leggendo… {} s (non dà una percentuale; può richiedere minuti)",
            "LegatorOCR está leyendo… {} s (no da un porcentaje; puede tardar minutos)",
            "O LegatorOCR está a ler… {} s (não dá uma percentagem; pode demorar minutos)",
            "LegatorOCR liest… {} s (es gibt keine Prozentangabe; das kann Minuten dauern)",
            "A LegatorOCR olvas… {} mp (nem ad százalékot; percekig tarthat)",
        ],
    ),
    (
        "The text was very long: only the beginning was kept.",
        [
            "Le texte était très long : seul le début a été gardé.",
            "Il testo era molto lungo: è stato tenuto solo l'inizio.",
            "El texto era muy largo: solo se conservó el principio.",
            "O texto era muito longo: só se manteve o início.",
            "Der Text war sehr lang: Nur der Anfang wurde behalten.",
            "A szöveg nagyon hosszú volt: csak az eleje maradt meg.",
        ],
    ),
    (
        "LegatorOCR is not installed, or I could not find it.",
        [
            "LegatorOCR n'est pas installé, ou je ne l'ai pas trouvé.",
            "LegatorOCR non è installato, oppure non l'ho trovato.",
            "LegatorOCR no está instalado, o no lo he encontrado.",
            "O LegatorOCR não está instalado, ou não o encontrei.",
            "LegatorOCR ist nicht installiert, oder ich habe es nicht gefunden.",
            "A LegatorOCR nincs telepítve, vagy nem találtam meg.",
        ],
    ),
    (
        "I found no page image or PDF there. Give me an image, a PDF or a folder of scanned pages.",
        [
            "Je n'ai trouvé là aucune image de page ni PDF. Donne-moi une image, un PDF ou un dossier de pages numérisées.",
            "Lì non ho trovato nessuna immagine di pagina né PDF. Dammi un'immagine, un PDF o una cartella di pagine scansionate.",
            "Ahí no he encontrado ninguna imagen de página ni PDF. Dame una imagen, un PDF o una carpeta de páginas escaneadas.",
            "Aí não encontrei nenhuma imagem de página nem PDF. Dá-me uma imagem, um PDF ou uma pasta de páginas digitalizadas.",
            "Dort habe ich kein Seitenbild und kein PDF gefunden. Gib mir ein Bild, ein PDF oder einen Ordner mit gescannten Seiten.",
            "Ott nem találtam oldalképet vagy PDF-et. Adj meg egy képet, egy PDF-et vagy egy beolvasott oldalakat tartalmazó mappát.",
        ],
    ),
    (
        "LegatorOCR finished but found no text (blank pages, or no recognition data for this language).",
        [
            "LegatorOCR a terminé mais n'a trouvé aucun texte (pages vides, ou pas de données de reconnaissance pour cette langue).",
            "LegatorOCR ha finito ma non ha trovato testo (pagine vuote, o nessun dato di riconoscimento per questa lingua).",
            "LegatorOCR terminó pero no encontró texto (páginas en blanco, o sin datos de reconocimiento para este idioma).",
            "O LegatorOCR terminou mas não encontrou texto (páginas em branco, ou sem dados de reconhecimento para este idioma).",
            "LegatorOCR ist fertig, hat aber keinen Text gefunden (leere Seiten oder keine Erkennungsdaten für diese Sprache).",
            "A LegatorOCR végzett, de nem talált szöveget (üres lapok, vagy nincs felismerési adat ehhez a nyelvhez).",
        ],
    ),
    (
        "Reading was stopped.",
        [
            "La lecture a été arrêtée.",
            "La lettura è stata fermata.",
            "Se detuvo la lectura.",
            "A leitura foi parada.",
            "Das Lesen wurde gestoppt.",
            "Az olvasást leállítottam.",
        ],
    ),
    (
        "LegatorOCR could not read the scan. The data for the chosen language may be missing (see “legatorocr --doctor”). The program said:",
        [
            "LegatorOCR n'a pas pu lire la numérisation. Les données de la langue choisie manquent peut-être (voir « legatorocr --doctor »). Le programme a dit :",
            "LegatorOCR non è riuscito a leggere la scansione. Forse mancano i dati della lingua scelta (vedi «legatorocr --doctor»). Il programma ha detto:",
            "LegatorOCR no pudo leer el escaneo. Puede que falten los datos del idioma elegido (mira «legatorocr --doctor»). El programa dijo:",
            "O LegatorOCR não conseguiu ler a digitalização. Podem faltar os dados do idioma escolhido (vê «legatorocr --doctor»). O programa disse:",
            "LegatorOCR konnte den Scan nicht lesen. Vielleicht fehlen die Daten der gewählten Sprache (siehe „legatorocr --doctor“). Das Programm sagte:",
            "A LegatorOCR nem tudta elolvasni a beolvasott lapot. Lehet, hogy hiányoznak a kiválasztott nyelv adatai (lásd: „legatorocr --doctor”). A program ezt mondta:",
        ],
    ),
    (
        "LegatorOCR took longer than allowed, so I stopped it.",
        [
            "LegatorOCR a dépassé le temps autorisé, alors je l'ai arrêté.",
            "LegatorOCR ha superato il tempo consentito, quindi l'ho fermato.",
            "LegatorOCR superó el tiempo permitido, así que lo detuve.",
            "O LegatorOCR excedeu o tempo permitido, por isso parei-o.",
            "LegatorOCR hat länger als erlaubt gebraucht, deshalb habe ich es gestoppt.",
            "A LegatorOCR a megengedettnél tovább tartott, ezért leállítottam.",
        ],
    ),
    (
        "I could not start LegatorOCR:",
        [
            "Je n'ai pas pu lancer LegatorOCR :",
            "Non sono riuscito ad avviare LegatorOCR:",
            "No pude arrancar LegatorOCR:",
            "Não consegui iniciar o LegatorOCR:",
            "Ich konnte LegatorOCR nicht starten:",
            "Nem tudtam elindítani a LegatorOCR-t:",
        ],
    ),
    (
        "Memory not detected yet: showing the 16 GB tier.",
        [
            "Mémoire pas encore détectée : on montre le palier de 16 Go.",
            "Memoria non ancora rilevata: viene mostrata la fascia da 16 GB.",
            "Memoria aún sin detectar: se muestra el nivel de 16 GB.",
            "Memória ainda não detetada: mostra-se o nível de 16 GB.",
            "Speicher noch nicht erkannt: Es wird die 16-GB-Stufe gezeigt.",
            "A memóriát még nem észleltük: a 16 GB-os szintet mutatjuk.",
        ],
    ),
    (
        "No start command here: get the files from the source link.",
        [
            "Pas de commande de démarrage ici : récupère les fichiers via le lien de la source.",
            "Nessun comando di avvio qui: prendi i file dal link della fonte.",
            "Aquí no hay comando de inicio: obtén los archivos desde el enlace de la fuente.",
            "Aqui não há comando de arranque: obtém os ficheiros a partir da ligação da fonte.",
            "Hier gibt es keinen Startbefehl: Hol dir die Dateien über den Quell-Link.",
            "Ehhez nincs indítóparancs: a fájlokat a forrás hivatkozásáról töltsd le.",
        ],
    ),
    (
        "Runs with colibri after a conversion step; see its README.",
        [
            "Fonctionne avec colibri après une étape de conversion ; vois son README.",
            "Funziona con colibri dopo un passaggio di conversione; guarda il suo README.",
            "Funciona con colibri tras un paso de conversión; mira su README.",
            "Funciona com o colibri após um passo de conversão; vê o README dele.",
            "Läuft mit colibri nach einem Konvertierungsschritt; schau in dessen README.",
            "A colibrivel fut egy átalakítási lépés után; nézd meg a README-jét.",
        ],
    ),
    (
        "Tools",
        [
            "Outils",
            "Strumenti",
            "Herramientas",
            "Ferramentas",
            "Tools",
            "Eszközök",
        ],
    ),
    (
        "Agentic coding",
        [
            "Programmation agentique",
            "Programmazione agentica",
            "Programación agéntica",
            "Programação agêntica",
            "Agentisches Programmieren",
            "Ágens programozás",
        ],
    ),
    (
        "Structured output",
        [
            "Sortie structurée",
            "Output strutturato",
            "Salida estructurada",
            "Saída estruturada",
            "Strukturierte Ausgabe",
            "Strukturált kimenet",
        ],
    ),
    (
        "documented",
        [
            "documenté",
            "documentato",
            "documentado",
            "documentado",
            "dokumentiert",
            "dokumentált",
        ],
    ),
    (
        "unverified",
        [
            "non vérifié",
            "non verificato",
            "sin verificar",
            "não verificado",
            "nicht überprüft",
            "nem ellenőrzött",
        ],
    ),
    (
        "not supported",
        [
            "non pris en charge",
            "non supportato",
            "no admitido",
            "não suportado",
            "nicht unterstützt",
            "nem támogatott",
        ],
    ),
    (
        "Paste the text to check here",
        [
            "Colle ici le texte à vérifier",
            "Incolla qui il testo da verificare",
            "Pega aquí el texto que quieres comprobar",
            "Cola aqui o texto a verificar",
            "Füge hier den zu prüfenden Text ein",
            "Ide illeszd be az ellenőrizendő szöveget",
        ],
    ),
    (
        "Checking…",
        [
            "Vérification…",
            "Verifica in corso…",
            "Comprobando…",
            "A verificar…",
            "Wird geprüft…",
            "Ellenőrzés folyamatban…",
        ],
    ),
    (
        "The check stopped unexpectedly. Try again.",
        [
            "La vérification s'est arrêtée de façon inattendue. Réessaie.",
            "La verifica si è interrotta in modo imprevisto. Riprova.",
            "La comprobación se detuvo de forma inesperada. Inténtalo de nuevo.",
            "A verificação parou inesperadamente. Tenta de novo.",
            "Die Prüfung wurde unerwartet beendet. Versuche es noch einmal.",
            "Az ellenőrzés váratlanul leállt. Próbáld újra.",
        ],
    ),
    (
        "Show the tokens, speed and machine load of this answer",
        [
            "Affiche les jetons, la vitesse et la charge de l'ordinateur pour cette réponse",
            "Mostra token, velocità e carico del computer per questa risposta",
            "Muestra los tokens, la velocidad y la carga del ordenador de esta respuesta",
            "Mostra os tokens, a velocidade e a carga do computador desta resposta",
            "Zeigt Tokens, Geschwindigkeit und Rechnerlast für diese Antwort",
            "Megmutatja ennek a válasznak a tokenjeit, sebességét és a gép terhelését",
        ],
    ),
    (
        "Citations",
        [
            "Citations",
            "Citazioni",
            "Citas",
            "Citações",
            "Zitate",
            "Hivatkozások",
        ],
    ),
    (
        "The collection's documents as citable sources. Copy the citation ([@name]) into your text or export the whole list. The check below recognises exactly these citations.",
        [
            "Les documents de la collection comme sources citables. Copie la citation ([@nom]) dans ton texte ou exporte toute la liste. La vérification ci-dessous reconnaît exactement ces citations.",
            "I documenti della raccolta come fonti citabili. Copia la citazione ([@nome]) nel tuo testo o esporta l'intero elenco. La verifica qui sotto riconosce esattamente queste citazioni.",
            "Los documentos de la colección como fuentes citables. Copia la cita ([@nombre]) en tu texto o exporta toda la lista. La comprobación de abajo reconoce exactamente estas citas.",
            "Os documentos da coleção como fontes citáveis. Copia a citação ([@nome]) para o teu texto ou exporta a lista toda. A verificação abaixo reconhece exatamente estas citações.",
            "Die Dokumente der Sammlung als zitierbare Quellen. Kopiere die Zitierung ([@name]) in deinen Text oder exportiere die ganze Liste. Die Prüfung unten erkennt genau diese Zitate.",
            "A gyűjtemény dokumentumai hivatkozható forrásként. Másold a hivatkozást ([@név]) a szövegedbe, vagy exportáld az egész listát. Az alábbi ellenőrzés pontosan ezeket a hivatkozásokat ismeri fel.",
        ],
    ),
    (
        "The collection has no documents yet.",
        [
            "La collection n'a pas encore de documents.",
            "La raccolta non ha ancora documenti.",
            "La colección aún no tiene documentos.",
            "A coleção ainda não tem documentos.",
            "Die Sammlung hat noch keine Dokumente.",
            "A gyűjteményben még nincs dokumentum.",
        ],
    ),
    (
        "Entries from the pasted bibliography used: {}",
        [
            "Entrées de la bibliographie collée utilisées : {}",
            "Voci della bibliografia incollata usate: {}",
            "Entradas de la bibliografía pegada usadas: {}",
            "Entradas da bibliografia colada usadas: {}",
            "Verwendete Einträge der eingefügten Bibliografie: {}",
            "Felhasznált bejegyzések a beillesztett bibliográfiából: {}",
        ],
    ),
    (
        "Copy citation",
        [
            "Copier la citation",
            "Copia la citazione",
            "Copiar la cita",
            "Copiar a citação",
            "Zitierung kopieren",
            "Hivatkozás másolása",
        ],
    ),
    (
        "Python is not really installed",
        [
            "Python n'est pas vraiment installé",
            "Python non è davvero installato",
            "Python no está realmente instalado",
            "O Python não está realmente instalado",
            "Python ist nicht wirklich installiert",
            "A Python valójában nincs telepítve",
        ],
    ),
    (
        "The “python” in Windows is only a shortcut to the Microsoft Store. Install Python from python.org (tick “Add python.exe to PATH”) or run in a terminal: winget install Python.Python.3.12, then restart this program.",
        [
            "Le « python » de Windows n'est qu'un raccourci vers le Microsoft Store. Installe Python depuis python.org (coche « Add python.exe to PATH ») ou lance dans un terminal : winget install Python.Python.3.12, puis relance le programme.",
            "Il « python » di Windows è solo un collegamento al Microsoft Store. Installa Python da python.org (spunta «Add python.exe to PATH») oppure esegui in un terminale: winget install Python.Python.3.12, poi riavvia il programma.",
            "El «python» de Windows es solo un acceso directo a Microsoft Store. Instala Python desde python.org (marca «Add python.exe to PATH») o ejecuta en una terminal: winget install Python.Python.3.12, y reinicia el programa.",
            "O «python» do Windows é só um atalho para a Microsoft Store. Instala o Python a partir de python.org (assinala «Add python.exe to PATH») ou executa num terminal: winget install Python.Python.3.12, e reinicia o programa.",
            "Das „python“ von Windows ist nur eine Verknüpfung zum Microsoft Store. Installiere Python von python.org („Add python.exe to PATH“ ankreuzen) oder führe in einem Terminal aus: winget install Python.Python.3.12, und starte das Programm neu.",
            "A Windows „python” parancsa csak egy parancsikon a Microsoft Store-ra. Telepítsd a Pythont a python.org-ról (jelöld be az „Add python.exe to PATH” opciót), vagy futtasd terminálban: winget install Python.Python.3.12, majd indítsd újra a programot.",
        ],
    ),
    (
        "Windows blocked the engine",
        [
            "Windows a bloqué le moteur",
            "Windows ha bloccato il motore",
            "Windows bloqueó el motor",
            "O Windows bloqueou o motor",
            "Windows hat die Engine blockiert",
            "A Windows letiltotta a motort",
        ],
    ),
    (
        "Smart App Control (Windows 11) blocks programs it does not know. Turn it off in Windows Security → App & browser control → Smart App Control settings, restart the computer, then press “Resume”. Turning it back on later requires resetting Windows.",
        [
            "Smart App Control (Windows 11) bloque les programmes qu'il ne connaît pas. Désactive-le dans Sécurité Windows → Contrôle des applications et du navigateur → Paramètres de Smart App Control, redémarre l'ordinateur, puis appuie sur « Reprendre ». Le réactiver plus tard demande de réinitialiser Windows.",
            "Smart App Control (Windows 11) blocca i programmi che non conosce. Disattivalo da Sicurezza di Windows → Controllo app e browser → Impostazioni di Smart App Control, riavvia il computer, poi premi «Riprendi». Riattivarlo in seguito richiede il ripristino di Windows.",
            "Smart App Control (Windows 11) bloquea los programas que no conoce. Desactívalo en Seguridad de Windows → Control de aplicaciones y navegador → Configuración de Smart App Control, reinicia el equipo y pulsa «Reanudar». Volver a activarlo después exige restablecer Windows.",
            "O Smart App Control (Windows 11) bloqueia os programas que não conhece. Desativa-o em Segurança do Windows → Controlo de aplicações e navegador → Definições do Smart App Control, reinicia o computador e prime «Retomar». Voltar a ativá-lo mais tarde obriga a repor o Windows.",
            "Smart App Control (Windows 11) blockiert Programme, die es nicht kennt. Schalte es unter Windows-Sicherheit → App- & Browsersteuerung → Smart App Control-Einstellungen aus, starte den Computer neu und drücke dann „Fortsetzen“. Es später wieder einzuschalten erfordert ein Zurücksetzen von Windows.",
            "A Smart App Control (Windows 11) letiltja az ismeretlen programokat. Kapcsold ki a Windows Biztonság → Alkalmazás- és böngészővezérlés → Smart App Control beállításai alatt, indítsd újra a számítógépet, majd nyomd meg a „Folytatás” gombot. Későbbi visszakapcsolásához a Windows visszaállítása kell.",
        ],
    ),
    (
        "Not enough free space",
        [
            "Pas assez d'espace libre",
            "Spazio libero insufficiente",
            "No hay espacio libre suficiente",
            "Não há espaço livre suficiente",
            "Nicht genug freier Speicherplatz",
            "Nincs elég szabad hely",
        ],
    ),
    (
        "The model needs more room than the disk has. Choose another disk under “Models folder”, or free some space, then press “Resume”.",
        [
            "Le modèle demande plus de place que le disque n'en a. Choisis un autre disque dans « Dossier des modèles » ou libère de l'espace, puis appuie sur « Reprendre ».",
            "Il modello richiede più spazio di quello del disco. Scegli un altro disco in «Cartella dei modelli» o libera spazio, poi premi «Riprendi».",
            "El modelo necesita más sitio del que tiene el disco. Elige otro disco en «Carpeta de modelos» o libera espacio y pulsa «Reanudar».",
            "O modelo precisa de mais espaço do que o disco tem. Escolhe outro disco em «Pasta dos modelos» ou liberta espaço e prime «Retomar».",
            "Das Modell braucht mehr Platz, als die Festplatte hat. Wähle unter „Modellordner“ ein anderes Laufwerk oder schaffe Platz und drücke „Fortsetzen“.",
            "A modellnek több hely kell, mint amennyi a lemezen van. Válassz másik lemezt a „Modellek mappája” alatt, vagy szabadíts fel helyet, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "A path is too long for Windows",
        [
            "Un chemin est trop long pour Windows",
            "Un percorso è troppo lungo per Windows",
            "Una ruta es demasiado larga para Windows",
            "Um caminho é demasiado longo para o Windows",
            "Ein Pfad ist für Windows zu lang",
            "Egy elérési út túl hosszú a Windowsnak",
        ],
    ),
    (
        "Choose a shorter models folder, for example C:\\colibri, then press “Resume”.",
        [
            "Choisis un dossier de modèles plus court, par exemple C:\\colibri, puis appuie sur « Reprendre ».",
            "Scegli una cartella dei modelli più corta, per esempio C:\\colibri, poi premi «Riprendi».",
            "Elige una carpeta de modelos más corta, por ejemplo C:\\colibri, y pulsa «Reanudar».",
            "Escolhe uma pasta de modelos mais curta, por exemplo C:\\colibri, e prime «Retomar».",
            "Wähle einen kürzeren Modellordner, zum Beispiel C:\\colibri, und drücke „Fortsetzen“.",
            "Válassz rövidebb modellmappát, például C:\\colibri, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "A file is held by another program",
        [
            "Un fichier est retenu par un autre programme",
            "Un file è in uso da un altro programma",
            "Otro programa retiene un archivo",
            "Um ficheiro está preso por outro programa",
            "Eine Datei wird von einem anderen Programm gehalten",
            "Egy fájlt egy másik program tart lefoglalva",
        ],
    ),
    (
        "Antivirus or a sync program (OneDrive) is holding a file the setup wants to replace. Put the models folder outside OneDrive, wait a minute, then press “Resume”.",
        [
            "Un antivirus ou un programme de synchronisation (OneDrive) retient un fichier que l'installation veut remplacer. Mets le dossier des modèles hors d'OneDrive, attends une minute, puis appuie sur « Reprendre ».",
            "Un antivirus o un programma di sincronizzazione (OneDrive) trattiene un file che l'installazione vuole sostituire. Metti la cartella dei modelli fuori da OneDrive, attendi un minuto, poi premi «Riprendi».",
            "Un antivirus o un programa de sincronización (OneDrive) retiene un archivo que la instalación quiere reemplazar. Pon la carpeta de modelos fuera de OneDrive, espera un minuto y pulsa «Reanudar».",
            "Um antivírus ou um programa de sincronização (OneDrive) prende um ficheiro que a instalação quer substituir. Põe a pasta dos modelos fora do OneDrive, espera um minuto e prime «Retomar».",
            "Ein Virenscanner oder ein Synchronisierungsprogramm (OneDrive) hält eine Datei fest, die die Einrichtung ersetzen will. Lege den Modellordner außerhalb von OneDrive an, warte eine Minute und drücke „Fortsetzen“.",
            "Egy víruskereső vagy szinkronizáló program (OneDrive) tart lefoglalva egy fájlt, amelyet a telepítő le akar cserélni. Tedd a modellmappát a OneDrive-on kívülre, várj egy percet, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "This processor is too old for the prebuilt engine",
        [
            "Ce processeur est trop ancien pour le moteur précompilé",
            "Questo processore è troppo vecchio per il motore precompilato",
            "Este procesador es demasiado antiguo para el motor precompilado",
            "Este processador é demasiado antigo para o motor pré-compilado",
            "Dieser Prozessor ist zu alt für die vorgefertigte Engine",
            "Ez a processzor túl régi az előre lefordított motorhoz",
        ],
    ),
    (
        "The prebuilt engines need a processor with AVX2 (roughly 2015 or newer). Install a compiler (on Windows: MSYS2, see colibri's Windows guide) so the setup builds the engine for this computer, then press “Resume”.",
        [
            "Les moteurs précompilés exigent un processeur avec AVX2 (environ 2015 ou plus récent). Installe un compilateur (sous Windows : MSYS2, voir le guide Windows de colibri) pour que l'installation construise le moteur pour cet ordinateur, puis appuie sur « Reprendre ».",
            "I motori precompilati richiedono un processore con AVX2 (circa dal 2015 in poi). Installa un compilatore (su Windows: MSYS2, vedi la guida Windows di colibri) perché l'installazione costruisca il motore per questo computer, poi premi «Riprendi».",
            "Los motores precompilados exigen un procesador con AVX2 (aproximadamente de 2015 en adelante). Instala un compilador (en Windows: MSYS2, mira la guía de Windows de colibri) para que la instalación construya el motor para este equipo y pulsa «Reanudar».",
            "Os motores pré-compilados exigem um processador com AVX2 (aproximadamente de 2015 em diante). Instala um compilador (no Windows: MSYS2, vê o guia Windows do colibri) para que a instalação construa o motor para este computador e prime «Retomar».",
            "Die vorgefertigten Engines brauchen einen Prozessor mit AVX2 (etwa ab 2015). Installiere einen Compiler (unter Windows: MSYS2, siehe colibris Windows-Anleitung), damit die Einrichtung die Engine für diesen Computer baut, und drücke „Fortsetzen“.",
            "Az előre lefordított motorokhoz AVX2-es processzor kell (nagyjából 2015-től). Telepíts fordítót (Windowson: MSYS2, lásd a colibri Windows-útmutatóját), hogy a telepítő ehhez a géphez építse meg a motort, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "No prebuilt engine exists for this system",
        [
            "Aucun moteur précompilé n'existe pour ce système",
            "Non esiste un motore precompilato per questo sistema",
            "No existe un motor precompilado para este sistema",
            "Não existe um motor pré-compilado para este sistema",
            "Für dieses System gibt es keine vorgefertigte Engine",
            "Ehhez a rendszerhez nincs előre lefordított motor",
        ],
    ),
    (
        "Install a compiler (on Windows: MSYS2) so the setup can build the engine from source, then press “Resume”.",
        [
            "Installe un compilateur (sous Windows : MSYS2) pour que l'installation construise le moteur depuis les sources, puis appuie sur « Reprendre ».",
            "Installa un compilatore (su Windows: MSYS2) perché l'installazione costruisca il motore dai sorgenti, poi premi «Riprendi».",
            "Instala un compilador (en Windows: MSYS2) para que la instalación construya el motor desde el código fuente y pulsa «Reanudar».",
            "Instala um compilador (no Windows: MSYS2) para que a instalação construa o motor a partir do código-fonte e prime «Retomar».",
            "Installiere einen Compiler (unter Windows: MSYS2), damit die Einrichtung die Engine aus dem Quelltext baut, und drücke „Fortsetzen“.",
            "Telepíts fordítót (Windowson: MSYS2), hogy a telepítő forrásból építse meg a motort, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "GitHub is limiting requests from your network",
        [
            "GitHub limite les requêtes de ton réseau",
            "GitHub sta limitando le richieste dalla tua rete",
            "GitHub limita las solicitudes de tu red",
            "O GitHub está a limitar os pedidos da tua rede",
            "GitHub begrenzt die Anfragen aus deinem Netz",
            "A GitHub korlátozza a hálózatodról érkező kéréseket",
        ],
    ),
    (
        "Too many requests came from your address. Wait about an hour, or try from another network (a phone hotspot works), then press “Resume”.",
        [
            "Trop de requêtes sont venues de ton adresse. Attends environ une heure ou essaie depuis un autre réseau (un point d'accès mobile convient), puis appuie sur « Reprendre ».",
            "Troppe richieste sono arrivate dal tuo indirizzo. Attendi circa un'ora o prova da un'altra rete (va bene un hotspot del telefono), poi premi «Riprendi».",
            "Llegaron demasiadas solicitudes desde tu dirección. Espera aproximadamente una hora o prueba desde otra red (sirve un punto de acceso del móvil) y pulsa «Reanudar».",
            "Chegaram demasiados pedidos do teu endereço. Espera cerca de uma hora ou tenta a partir de outra rede (serve um hotspot do telemóvel) e prime «Retomar».",
            "Von deiner Adresse kamen zu viele Anfragen. Warte etwa eine Stunde oder versuche es aus einem anderen Netz (ein Handy-Hotspot geht) und drücke „Fortsetzen“.",
            "Túl sok kérés érkezett a címedről. Várj nagyjából egy órát, vagy próbáld másik hálózatról (egy telefonos hotspot megteszi), majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "A secure connection could not be verified",
        [
            "Une connexion sécurisée n'a pas pu être vérifiée",
            "Non è stato possibile verificare una connessione sicura",
            "No se pudo verificar una conexión segura",
            "Não foi possível verificar uma ligação segura",
            "Eine sichere Verbindung ließ sich nicht überprüfen",
            "Egy biztonságos kapcsolatot nem sikerült ellenőrizni",
        ],
    ),
    (
        "An antivirus “web shield”, a company proxy or a wrong date on the computer breaks the certificate check. Check the date and time, pause the antivirus's HTTPS scanning for the setup, or try another network, then press “Resume”.",
        [
            "Le « bouclier web » d'un antivirus, un proxy d'entreprise ou une mauvaise date sur l'ordinateur font échouer la vérification du certificat. Vérifie la date et l'heure, suspends l'analyse HTTPS de l'antivirus pendant l'installation ou essaie depuis un autre réseau, puis appuie sur « Reprendre ».",
            "La protezione web di un antivirus, un proxy aziendale o una data errata sul computer fanno fallire il controllo del certificato. Controlla data e ora, sospendi la scansione HTTPS dell'antivirus durante l'installazione o prova da un'altra rete, poi premi «Riprendi».",
            "La protección web de un antivirus, un proxy de empresa o una fecha errónea en el equipo hacen fallar la comprobación del certificado. Revisa la fecha y la hora, pausa el análisis HTTPS del antivirus durante la instalación o prueba desde otra red y pulsa «Reanudar».",
            "A proteção web de um antivírus, um proxy de empresa ou uma data errada no computador fazem falhar a verificação do certificado. Confirma a data e a hora, pausa a análise HTTPS do antivírus durante a instalação ou tenta a partir de outra rede e prime «Retomar».",
            "Der Webschutz eines Virenscanners, ein Firmen-Proxy oder ein falsches Datum am Computer lassen die Zertifikatsprüfung scheitern. Prüfe Datum und Uhrzeit, pausiere die HTTPS-Prüfung des Virenscanners für die Einrichtung oder versuche es aus einem anderen Netz und drücke „Fortsetzen“.",
            "A víruskereső webvédelme, egy céges proxy vagy a gép hibás dátuma megbuktatja a tanúsítvány-ellenőrzést. Ellenőrizd a dátumot és az időt, függeszd fel a víruskereső HTTPS-vizsgálatát a telepítés idejére, vagy próbáld másik hálózatról, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "The engine could not be downloaded from GitHub",
        [
            "Le moteur n'a pas pu être téléchargé depuis GitHub",
            "Non è stato possibile scaricare il motore da GitHub",
            "No se pudo descargar el motor desde GitHub",
            "Não foi possível descarregar o motor do GitHub",
            "Die Engine ließ sich nicht von GitHub herunterladen",
            "A motort nem sikerült letölteni a GitHubról",
        ],
    ),
    (
        "The setup needs github.com (the prebuilt engine comes from there). Check the internet connection, a VPN, a firewall or a proxy; open https://github.com/JustVugg/colibri/releases in your browser to see whether it loads, then press “Resume”.",
        [
            "L'installation a besoin de github.com (le moteur précompilé en vient). Vérifie la connexion internet, un VPN, un pare-feu ou un proxy ; ouvre https://github.com/JustVugg/colibri/releases dans ton navigateur pour voir si la page se charge, puis appuie sur « Reprendre ».",
            "L'installazione ha bisogno di github.com (il motore precompilato arriva da lì). Controlla la connessione a internet, una VPN, un firewall o un proxy; apri https://github.com/JustVugg/colibri/releases nel browser per vedere se si carica, poi premi «Riprendi».",
            "La instalación necesita github.com (el motor precompilado viene de ahí). Revisa la conexión a internet, una VPN, un cortafuegos o un proxy; abre https://github.com/JustVugg/colibri/releases en el navegador para ver si carga y pulsa «Reanudar».",
            "A instalação precisa de github.com (o motor pré-compilado vem de lá). Verifica a ligação à internet, uma VPN, uma firewall ou um proxy; abre https://github.com/JustVugg/colibri/releases no navegador para ver se carrega e prime «Retomar».",
            "Die Einrichtung braucht github.com (die vorgefertigte Engine kommt von dort). Prüfe Internetverbindung, VPN, Firewall oder Proxy; öffne https://github.com/JustVugg/colibri/releases im Browser, um zu sehen, ob die Seite lädt, und drücke „Fortsetzen“.",
            "A telepítőnek szüksége van a github.com-ra (az előre lefordított motor onnan jön). Ellenőrizd az internetkapcsolatot, a VPN-t, a tűzfalat vagy a proxyt; nyisd meg böngészőben a https://github.com/JustVugg/colibri/releases oldalt, hogy betölt-e, majd nyomd meg a „Folytatás” gombot.",
        ],
    ),
    (
        "The connection was interrupted",
        [
            "La connexion s'est interrompue",
            "La connessione si è interrotta",
            "Se interrumpió la conexión",
            "A ligação foi interrompida",
            "Die Verbindung wurde unterbrochen",
            "A kapcsolat megszakadt",
        ],
    ),
    (
        "A weak Wi-Fi, a VPN or a firewall cut the download. Nothing is lost: press “Resume”, and if it repeats, use a cable or another network.",
        [
            "Un Wi-Fi faible, un VPN ou un pare-feu a coupé le téléchargement. Rien n'est perdu : appuie sur « Reprendre » et, si cela se répète, utilise un câble ou un autre réseau.",
            "Un Wi-Fi debole, una VPN o un firewall ha interrotto il download. Non si è perso nulla: premi «Riprendi» e, se si ripete, usa un cavo o un'altra rete.",
            "Un Wi-Fi débil, una VPN o un cortafuegos cortó la descarga. No se perdió nada: pulsa «Reanudar» y, si se repite, usa un cable u otra red.",
            "Um Wi-Fi fraco, uma VPN ou uma firewall cortou a transferência. Não se perdeu nada: prime «Retomar» e, se se repetir, usa um cabo ou outra rede.",
            "Ein schwaches WLAN, ein VPN oder eine Firewall hat den Download unterbrochen. Nichts ist verloren: Drücke „Fortsetzen“, und wenn es sich wiederholt, nimm ein Kabel oder ein anderes Netz.",
            "Egy gyenge Wi-Fi, egy VPN vagy egy tűzfal megszakította a letöltést. Semmi sem veszett el: nyomd meg a „Folytatás” gombot, és ha ismétlődik, használj kábelt vagy másik hálózatot.",
        ],
    ),
    (
        "Copy the log",
        [
            "Copier le journal",
            "Copia il registro",
            "Copiar el registro",
            "Copiar o registo",
            "Protokoll kopieren",
            "Napló másolása",
        ],
    ),
    (
        "Log copied",
        [
            "Journal copié",
            "Registro copiato",
            "Registro copiado",
            "Registo copiado",
            "Protokoll kopiert",
            "Napló másolva",
        ],
    ),
    (
        "{} files have no page numbers (their text could not be read).",
        [
            "{} fichiers n'ont pas de numéros de page (leur texte n'a pas pu être lu).",
            "{} file non hanno numeri di pagina (non è stato possibile leggerne il testo).",
            "{} archivos no tienen números de página (no se pudo leer su texto).",
            "{} ficheiros não têm números de página (não foi possível ler o texto).",
            "{} Dateien haben keine Seitenzahlen (ihr Text konnte nicht gelesen werden).",
            "{} fájlnak nincs oldalszáma (a szövegük nem volt olvasható).",
        ],
    ),
    (
        "Saved to: {}",
        [
            "Enregistré dans : {}",
            "Salvato in: {}",
            "Guardado en: {}",
            "Guardado em: {}",
            "Gespeichert in: {}",
            "Mentve ide: {}",
        ],
    ),
    (
        "Could not save: {}",
        [
            "Enregistrement impossible : {}",
            "Impossibile salvare: {}",
            "No se pudo guardar: {}",
            "Não foi possível guardar: {}",
            "Speichern nicht möglich: {}",
            "A mentés nem sikerült: {}",
        ],
    ),
    (
        "Research tools",
        [
            "Outils de recherche",
            "Strumenti di ricerca",
            "Herramientas de investigación",
            "Ferramentas de investigação",
            "Recherche-Werkzeuge",
            "Kutatóeszközök",
        ],
    ),
    (
        "Passages with page numbers, provenance receipts for answers, an AI-use declaration and a measure of the search. Everything stays on your computer. Files get their pages when you add them to the collection; files added before this version need to be added again.",
        [
            "Passages avec numéros de page, reçus de provenance pour les réponses, déclaration d'usage de l'IA et mesure de la recherche. Tout reste sur votre ordinateur. Les fichiers reçoivent leurs pages quand vous les ajoutez à la collection ; ceux ajoutés avant cette version doivent être ajoutés de nouveau.",
            "Passaggi con numeri di pagina, ricevute di provenienza per le risposte, dichiarazione d'uso dell'IA e misura della ricerca. Tutto resta sul tuo computer. I file ricevono le pagine quando li aggiungi alla raccolta; quelli aggiunti prima di questa versione vanno aggiunti di nuovo.",
            "Pasajes con números de página, recibos de procedencia para las respuestas, declaración de uso de IA y medición de la búsqueda. Todo se queda en tu ordenador. Los archivos reciben sus páginas al añadirlos a la colección; los añadidos antes de esta versión hay que añadirlos de nuevo.",
            "Passagens com números de página, recibos de proveniência para as respostas, declaração de uso de IA e medição da pesquisa. Tudo fica no teu computador. Os ficheiros recebem as páginas quando os adicionas à coleção; os adicionados antes desta versão têm de ser adicionados de novo.",
            "Passagen mit Seitenzahlen, Herkunftsbelege für Antworten, eine KI-Nutzungserklärung und eine Messung der Suche. Alles bleibt auf deinem Computer. Dateien bekommen ihre Seiten, wenn du sie der Sammlung hinzufügst; Dateien aus früheren Versionen müssen neu hinzugefügt werden.",
            "Oldalszámos szövegrészek, származási igazolások a válaszokhoz, MI-használati nyilatkozat és a keresés mérése. Minden a te gépeden marad. A fájlok akkor kapják meg az oldalaikat, amikor a gyűjteményhez adod őket; a ennél a verziónál korábban hozzáadottakat újra hozzá kell adni.",
        ],
    ),
    (
        "Page shelf: {} documents, {} passages, {} with real pages",
        [
            "Étagère de pages : {} documents, {} passages, {} avec de vraies pages",
            "Scaffale con pagine: {} documenti, {} passaggi, {} con pagine reali",
            "Estante con páginas: {} documentos, {} pasajes, {} con páginas reales",
            "Estante com páginas: {} documentos, {} passagens, {} com páginas reais",
            "Seitenregal: {} Dokumente, {} Passagen, {} mit echten Seiten",
            "Oldalas polc: {} dokumentum, {} szövegrész, ebből {} valódi oldalakkal",
        ],
    ),
    (
        "Search with page numbers",
        [
            "Chercher avec les numéros de page",
            "Cerca con i numeri di pagina",
            "Buscar con números de página",
            "Pesquisar com números de página",
            "Mit Seitenzahlen suchen",
            "Keresés oldalszámokkal",
        ],
    ),
    (
        "Your question (quotes for an exact phrase)",
        [
            "Votre question (guillemets pour une expression exacte)",
            "La tua domanda (virgolette per una frase esatta)",
            "Tu pregunta (comillas para una frase exacta)",
            "A tua pergunta (aspas para uma expressão exata)",
            "Deine Frage (Anführungszeichen für eine exakte Wendung)",
            "A kérdésed (idézőjelek a pontos kifejezéshez)",
        ],
    ),
    (
        "no pages",
        [
            "sans pages",
            "senza pagine",
            "sin páginas",
            "sem páginas",
            "ohne Seiten",
            "oldalak nélkül",
        ],
    ),
    (
        "Provenance receipt",
        [
            "Reçu de provenance",
            "Ricevuta di provenienza",
            "Recibo de procedencia",
            "Recibo de proveniência",
            "Herkunftsbeleg",
            "Származási igazolás",
        ],
    ),
    (
        "Ties an answer to the passages found above (the last search): the question, the model, a fingerprint of the answer and of every passage, with its page. With a secret key the receipt is sealed, so anyone with the key can check it was not changed. Without a key it only shows that nothing was damaged by accident.",
        [
            "Relie une réponse aux passages trouvés ci-dessus (la dernière recherche) : la question, le modèle, une empreinte de la réponse et de chaque passage, avec sa page. Avec une clé secrète, le reçu est scellé : quiconque a la clé peut vérifier qu'il n'a pas été modifié. Sans clé, il montre seulement que rien n'a été abîmé par accident.",
            "Collega una risposta ai passaggi trovati sopra (l'ultima ricerca): la domanda, il modello, un'impronta della risposta e di ogni passaggio, con la sua pagina. Con una chiave segreta la ricevuta è sigillata: chiunque abbia la chiave può verificare che non sia stata modificata. Senza chiave dimostra solo che nulla si è rovinato per caso.",
            "Une una respuesta con los pasajes encontrados arriba (la última búsqueda): la pregunta, el modelo, una huella de la respuesta y de cada pasaje, con su página. Con una clave secreta el recibo queda sellado: quien tenga la clave puede comprobar que no se cambió. Sin clave solo muestra que nada se dañó por accidente.",
            "Liga uma resposta às passagens encontradas acima (a última pesquisa): a pergunta, o modelo, uma impressão digital da resposta e de cada passagem, com a sua página. Com uma chave secreta o recibo fica selado: quem tiver a chave pode verificar que não foi alterado. Sem chave, só mostra que nada se estragou por acidente.",
            "Verknüpft eine Antwort mit den oben gefundenen Passagen (die letzte Suche): die Frage, das Modell, ein Fingerabdruck der Antwort und jeder Passage samt Seite. Mit einem geheimen Schlüssel ist der Beleg versiegelt: Wer den Schlüssel hat, kann prüfen, dass er nicht verändert wurde. Ohne Schlüssel zeigt er nur, dass nichts versehentlich beschädigt wurde.",
            "Egy választ a fent talált szövegrészekhez köt (az utolsó keresés): a kérdést, a modellt, a válasz és minden szövegrész ujjlenyomatát, oldalszámmal. Titkos kulccsal az igazolás le van pecsételve: aki ismeri a kulcsot, ellenőrizheti, hogy nem változtatták meg. Kulcs nélkül csak azt mutatja, hogy véletlenül semmi sem sérült.",
        ],
    ),
    (
        "Key (optional)",
        [
            "Clé (facultatif)",
            "Chiave (facoltativa)",
            "Clave (opcional)",
            "Chave (opcional)",
            "Schlüssel (optional)",
            "Kulcs (nem kötelező)",
        ],
    ),
    (
        "The answer to tie to the receipt",
        [
            "La réponse à lier au reçu",
            "La risposta da legare alla ricevuta",
            "La respuesta que se une al recibo",
            "A resposta a ligar ao recibo",
            "Die Antwort, die an den Beleg gebunden wird",
            "A válasz, amelyet az igazoláshoz kötünk",
        ],
    ),
    (
        "Issue receipt",
        [
            "Émettre le reçu",
            "Emetti la ricevuta",
            "Emitir el recibo",
            "Emitir o recibo",
            "Beleg ausstellen",
            "Igazolás kiállítása",
        ],
    ),
    (
        "Copy receipt",
        [
            "Copier le reçu",
            "Copia la ricevuta",
            "Copiar el recibo",
            "Copiar o recibo",
            "Beleg kopieren",
            "Igazolás másolása",
        ],
    ),
    (
        "Search first: the receipt is tied to the passages found.",
        [
            "Cherchez d'abord : le reçu est lié aux passages trouvés.",
            "Cerca prima: la ricevuta è legata ai passaggi trovati.",
            "Busca primero: el recibo se une a los pasajes encontrados.",
            "Pesquisa primeiro: o recibo fica ligado às passagens encontradas.",
            "Such zuerst: Der Beleg wird an die gefundenen Passagen gebunden.",
            "Előbb keress: az igazolás a talált szövegrészekhez kötődik.",
        ],
    ),
    (
        "Check a receipt",
        [
            "Vérifier un reçu",
            "Verifica una ricevuta",
            "Comprobar un recibo",
            "Verificar um recibo",
            "Einen Beleg prüfen",
            "Igazolás ellenőrzése",
        ],
    ),
    (
        "Paste a receipt. It checks the fingerprint, the seal (if you give the key), the answer (if you paste it) and that every passage still exists unchanged in this collection.",
        [
            "Collez un reçu. On vérifie l'empreinte, le sceau (si vous donnez la clé), la réponse (si vous la collez) et que chaque passage existe encore, inchangé, dans cette collection.",
            "Incolla una ricevuta. Si controllano l'impronta, il sigillo (se dai la chiave), la risposta (se la incolli) e che ogni passaggio esista ancora, invariato, in questa raccolta.",
            "Pega un recibo. Se comprueba la huella, el sello (si das la clave), la respuesta (si la pegas) y que cada pasaje sigue existiendo, sin cambios, en esta colección.",
            "Cola um recibo. Verifica-se a impressão digital, o selo (se deres a chave), a resposta (se a colares) e que cada passagem ainda existe, sem alterações, nesta coleção.",
            "Füge einen Beleg ein. Geprüft werden der Fingerabdruck, das Siegel (wenn du den Schlüssel angibst), die Antwort (wenn du sie einfügst) und ob jede Passage in dieser Sammlung noch unverändert existiert.",
            "Illessz be egy igazolást. Ellenőrzi az ujjlenyomatot, a pecsétet (ha megadod a kulcsot), a választ (ha beilleszted), és hogy minden szövegrész még változatlanul megvan-e ebben a gyűjteményben.",
        ],
    ),
    (
        "The receipt (JSON)",
        [
            "Le reçu (JSON)",
            "La ricevuta (JSON)",
            "El recibo (JSON)",
            "O recibo (JSON)",
            "Der Beleg (JSON)",
            "Az igazolás (JSON)",
        ],
    ),
    (
        "The answer (optional)",
        [
            "La réponse (facultatif)",
            "La risposta (facoltativa)",
            "La respuesta (opcional)",
            "A resposta (opcional)",
            "Die Antwort (optional)",
            "A válasz (nem kötelező)",
        ],
    ),
    (
        "AI-use declaration",
        [
            "Déclaration d'usage de l'IA",
            "Dichiarazione d'uso dell'IA",
            "Declaración de uso de IA",
            "Declaração de uso de IA",
            "KI-Nutzungserklärung",
            "MI-használati nyilatkozat",
        ],
    ),
    (
        "A text for your paper, made from the saved receipts (the exports folder) and, if you like, one more pasted below: which tool and models you used, between which dates, how many questions and how many documents. It says nothing you did not choose to say.",
        [
            "Un texte pour votre travail, fait à partir des reçus enregistrés (le dossier exports) et, si vous voulez, d'un reçu de plus collé ci-dessous : quel outil et quels modèles vous avez utilisés, entre quelles dates, combien de questions et de documents. Il ne dit rien que vous n'ayez choisi de dire.",
            "Un testo per il tuo lavoro, fatto con le ricevute salvate (la cartella exports) e, se vuoi, con un'altra incollata qui sotto: quale strumento e quali modelli hai usato, tra quali date, quante domande e quanti documenti. Non dice nulla che tu non abbia scelto di dire.",
            "Un texto para tu trabajo, hecho con los recibos guardados (la carpeta exports) y, si quieres, con uno más pegado abajo: qué herramienta y qué modelos usaste, entre qué fechas, cuántas preguntas y cuántos documentos. No dice nada que no hayas elegido decir.",
            "Um texto para o teu trabalho, feito com os recibos guardados (a pasta exports) e, se quiseres, com mais um colado abaixo: que ferramenta e que modelos usaste, entre que datas, quantas perguntas e quantos documentos. Não diz nada que não tenhas escolhido dizer.",
            "Ein Text für deine Arbeit, erstellt aus den gespeicherten Belegen (Ordner exports) und, wenn du magst, einem weiteren, der unten eingefügt wird: welches Werkzeug und welche Modelle du benutzt hast, zwischen welchen Daten, wie viele Fragen und wie viele Dokumente. Er sagt nichts, was du nicht sagen wolltest.",
            "Egy szöveg a dolgozatodhoz, a mentett igazolásokból (az exports mappa) és, ha szeretnéd, egy lent beillesztett továbbiból: milyen eszközt és modelleket használtál, mely dátumok között, hány kérdést és hány dokumentumot. Nem mond semmit, amit nem akartál elmondani.",
        ],
    ),
    (
        "The model ran on my computer",
        [
            "Le modèle a tourné sur mon ordinateur",
            "Il modello è stato eseguito sul mio computer",
            "El modelo se ejecutó en mi ordenador",
            "O modelo correu no meu computador",
            "Das Modell lief auf meinem Computer",
            "A modell a saját gépemen futott",
        ],
    ),
    (
        "Text may have gone to an external service",
        [
            "Du texte a pu partir vers un service externe",
            "Del testo potrebbe essere stato inviato a un servizio esterno",
            "Es posible que texto saliera a un servicio externo",
            "Pode ter saído texto para um serviço externo",
            "Text könnte an einen externen Dienst gegangen sein",
            "Szöveg külső szolgáltatáshoz kerülhetett",
        ],
    ),
    (
        "Do not say where it ran",
        [
            "Ne pas préciser où il a tourné",
            "Non indicare dove è stato eseguito",
            "No indicar dónde se ejecutó",
            "Não indicar onde correu",
            "Nicht angeben, wo es lief",
            "Ne mondja meg, hol futott",
        ],
    ),
    (
        "One more receipt (optional)",
        [
            "Un reçu de plus (facultatif)",
            "Un'altra ricevuta (facoltativa)",
            "Un recibo más (opcional)",
            "Mais um recibo (opcional)",
            "Ein weiterer Beleg (optional)",
            "Még egy igazolás (nem kötelező)",
        ],
    ),
    (
        "Write the declaration",
        [
            "Écrire la déclaration",
            "Scrivi la dichiarazione",
            "Escribir la declaración",
            "Escrever a declaração",
            "Erklärung schreiben",
            "Nyilatkozat megírása",
        ],
    ),
    (
        "There is no receipt yet: issue one above.",
        [
            "Il n'y a pas encore de reçu : émettez-en un ci-dessus.",
            "Non c'è ancora nessuna ricevuta: emettine una qui sopra.",
            "Todavía no hay ningún recibo: emite uno arriba.",
            "Ainda não há nenhum recibo: emite um acima.",
            "Es gibt noch keinen Beleg: Stelle oben einen aus.",
            "Még nincs igazolás: állíts ki egyet fent.",
        ],
    ),
    (
        "{} receipts could not be read.",
        [
            "{} reçus n'ont pas pu être lus.",
            "{} ricevute non si sono potute leggere.",
            "{} recibos no se pudieron leer.",
            "{} recibos não puderam ser lidos.",
            "{} Belege konnten nicht gelesen werden.",
            "{} igazolás nem volt olvasható.",
        ],
    ),
    (
        "Measure the search",
        [
            "Mesurer la recherche",
            "Misura la ricerca",
            "Medir la búsqueda",
            "Medir a pesquisa",
            "Die Suche messen",
            "A keresés mérése",
        ],
    ),
    (
        "Write questions with the document (and page) that answers them, one per line, like {\"q\": \"the question\", \"doc\": \"part of the title\", \"page\": 3}. See how often the right passage comes first. It measures the search, not the quality of answers.",
        [
            "Écrivez des questions avec le document (et la page) qui y répond, une par ligne, comme {\"q\": \"la question\", \"doc\": \"partie du titre\", \"page\": 3}. Voyez à quelle fréquence le bon passage arrive en premier. Cela mesure la recherche, pas la qualité des réponses.",
            "Scrivi domande con il documento (e la pagina) che le risolve, una per riga, come {\"q\": \"la domanda\", \"doc\": \"parte del titolo\", \"page\": 3}. Vedi quanto spesso il passaggio giusto arriva per primo. Misura la ricerca, non la qualità delle risposte.",
            "Escribe preguntas con el documento (y la página) que las responde, una por línea, como {\"q\": \"la pregunta\", \"doc\": \"parte del título\", \"page\": 3}. Mira con qué frecuencia el pasaje correcto sale primero. Mide la búsqueda, no la calidad de las respuestas.",
            "Escreve perguntas com o documento (e a página) que as responde, uma por linha, como {\"q\": \"a pergunta\", \"doc\": \"parte do título\", \"page\": 3}. Vê com que frequência a passagem certa aparece primeiro. Mede a pesquisa, não a qualidade das respostas.",
            "Schreibe Fragen mit dem Dokument (und der Seite), das sie beantwortet, eine pro Zeile, etwa {\"q\": \"die Frage\", \"doc\": \"Teil des Titels\", \"page\": 3}. Sieh, wie oft die richtige Passage zuerst kommt. Gemessen wird die Suche, nicht die Qualität der Antworten.",
            "Írj kérdéseket a választ adó dokumentummal (és oldallal), soronként egyet, így: {\"q\": \"a kérdés\", \"doc\": \"a cím egy része\", \"page\": 3}. Nézd meg, milyen gyakran jön elsőnek a megfelelő szövegrész. A keresést méri, nem a válaszok minőségét.",
        ],
    ),
    (
        "Measure",
        [
            "Mesurer",
            "Misura",
            "Medir",
            "Medir",
            "Messen",
            "Mérés",
        ],
    ),
    (
        "Save as {}",
        [
            "Enregistrer en {}",
            "Salva come {}",
            "Guardar como {}",
            "Guardar como {}",
            "Als {} speichern",
            "Mentés mint {}",
        ],
    ),
    (
        "Find duplicates",
        [
            "Chercher les doublons",
            "Cerca i duplicati",
            "Buscar duplicados",
            "Procurar duplicados",
            "Dubletten suchen",
            "Duplikátumok keresése",
        ],
    ),
    (
        "Merge the sure duplicates",
        [
            "Fusionner les doublons sûrs",
            "Unisci i duplicati sicuri",
            "Unir los duplicados seguros",
            "Unir os duplicados seguros",
            "Sichere Dubletten zusammenführen",
            "A biztos duplikátumok egyesítése",
        ],
    ),
    (
        "Check identifiers",
        [
            "Vérifier les identifiants",
            "Verifica gli identificatori",
            "Comprobar los identificadores",
            "Verificar os identificadores",
            "Kennungen prüfen",
            "Azonosítók ellenőrzése",
        ],
    ),
    (
        "No DOI, ISBN, ISSN or ORCID in the text.",
        [
            "Aucun DOI, ISBN, ISSN ni ORCID dans le texte.",
            "Nessun DOI, ISBN, ISSN o ORCID nel testo.",
            "Ningún DOI, ISBN, ISSN ni ORCID en el texto.",
            "Nenhum DOI, ISBN, ISSN ou ORCID no texto.",
            "Kein DOI, ISBN, ISSN oder ORCID im Text.",
            "Nincs DOI, ISBN, ISSN vagy ORCID a szövegben.",
        ],
    ),
    (
        "valid",
        [
            "valide",
            "valido",
            "válido",
            "válido",
            "gültig",
            "érvényes",
        ],
    ),
    (
        "wrong check digit",
        [
            "chiffre de contrôle erroné",
            "cifra di controllo errata",
            "dígito de control erróneo",
            "dígito de controlo errado",
            "falsche Prüfziffer",
            "hibás ellenőrző számjegy",
        ],
    ),
    (
        "malformed",
        [
            "mal formé",
            "malformato",
            "mal formado",
            "mal formado",
            "falsch aufgebaut",
            "hibás szerkezetű",
        ],
    ),
    (
        "Citations in text",
        [
            "Citations dans le texte",
            "Citazioni nel testo",
            "Citas en el texto",
            "Citações no texto",
            "Zitate im Text",
            "Hivatkozások a szövegben",
        ],
    ),
    (
        "Paste a text with [@key, p. 3] citations and get the citations written in the chosen style, plus the reference list in order of citing. A key with no entry is left as written.",
        [
            "Collez un texte avec des citations [@clé, p. 3] et obtenez les citations écrites dans le style choisi, plus la liste de références dans l'ordre de citation. Une clé sans entrée reste telle quelle.",
            "Incolla un testo con citazioni [@chiave, p. 3] e ottieni le citazioni scritte nello stile scelto, più l'elenco dei riferimenti nell'ordine di citazione. Una chiave senza voce resta com'è.",
            "Pega un texto con citas [@clave, p. 3] y obtén las citas escritas en el estilo elegido, más la lista de referencias en orden de cita. Una clave sin entrada se deja como está.",
            "Cola um texto com citações [@chave, p. 3] e obtém as citações escritas no estilo escolhido, mais a lista de referências por ordem de citação. Uma chave sem entrada fica como está.",
            "Füge einen Text mit Zitaten [@Schlüssel, S. 3] ein und erhalte die Zitate im gewählten Stil sowie die Literaturliste in Zitierreihenfolge. Ein Schlüssel ohne Eintrag bleibt unverändert.",
            "Illessz be egy szöveget [@kulcs, p. 3] hivatkozásokkal, és megkapod a hivatkozásokat a választott stílusban, valamint a hivatkozási listát a hivatkozás sorrendjében. A bejegyzés nélküli kulcs változatlan marad.",
        ],
    ),
    (
        "Write the citations",
        [
            "Écrire les citations",
            "Scrivi le citazioni",
            "Escribir las citas",
            "Escrever as citações",
            "Zitate schreiben",
            "Hivatkozások megírása",
        ],
    ),
    (
        "Copy the text",
        [
            "Copier le texte",
            "Copia il testo",
            "Copiar el texto",
            "Copiar o texto",
            "Text kopieren",
            "A szöveg másolása",
        ],
    ),
    (
        "Copy the list",
        [
            "Copier la liste",
            "Copia l'elenco",
            "Copiar la lista",
            "Copiar a lista",
            "Liste kopieren",
            "A lista másolása",
        ],
    ),
    (
        "Use the real page numbers (research shelf)",
        [
            "Utiliser les vrais numéros de page (étagère de recherche)",
            "Usa i numeri di pagina reali (scaffale di ricerca)",
            "Usar los números de página reales (estante de investigación)",
            "Usar os números de página reais (estante de investigação)",
            "Die echten Seitenzahlen verwenden (Forschungsregal)",
            "A valódi oldalszámok használata (kutatási polc)",
        ],
    ),
    (
        "{} sentences read by the model, {} results changed.",
        [
            "{} phrases lues par le modèle, {} résultats modifiés.",
            "{} frasi lette dal modello, {} risultati cambiati.",
            "{} frases leídas por el modelo, {} resultados cambiados.",
            "{} frases lidas pelo modelo, {} resultados alterados.",
            "{} Sätze vom Modell gelesen, {} Ergebnisse geändert.",
            "{} mondatot olvasott el a modell, {} eredmény változott.",
        ],
    ),
    (
        "The model is reading…",
        [
            "Le modèle lit…",
            "Il modello sta leggendo…",
            "El modelo está leyendo…",
            "O modelo está a ler…",
            "Das Modell liest…",
            "A modell olvas…",
        ],
    ),
    (
        "A local model reads each sentence next to its passage: it can rescue a correct paraphrase or catch a negation that word counting misses. It can be wrong: every changed result says so. At most {} sentences, one call each.",
        [
            "Un modèle local lit chaque phrase à côté de son passage : il peut sauver une paraphrase correcte ou repérer une négation que le comptage des mots manque. Il peut se tromper : chaque résultat modifié le dit. Au plus {} phrases, un appel chacune.",
            "Un modello locale legge ogni frase accanto al suo passaggio: può salvare una parafrasi corretta o cogliere una negazione che il conteggio delle parole non vede. Può sbagliare: ogni risultato cambiato lo dice. Al massimo {} frasi, una chiamata ciascuna.",
            "Un modelo local lee cada frase junto a su pasaje: puede rescatar una paráfrasis correcta o detectar una negación que el recuento de palabras no ve. Puede equivocarse: cada resultado cambiado lo dice. Como máximo {} frases, una llamada cada una.",
            "Um modelo local lê cada frase junto da sua passagem: pode salvar uma paráfrase correta ou apanhar uma negação que a contagem de palavras não vê. Pode errar: cada resultado alterado di-lo. No máximo {} frases, uma chamada cada.",
            "Ein lokales Modell liest jeden Satz neben seiner Passage: Es kann eine korrekte Umschreibung retten oder eine Verneinung erkennen, die das Wortzählen übersieht. Es kann irren: Jedes geänderte Ergebnis sagt das. Höchstens {} Sätze, je ein Aufruf.",
            "Egy helyi modell minden mondatot a szövegrésze mellett olvas el: megmenthet egy helyes átfogalmazást, vagy észrevehet egy tagadást, amit a szószámlálás elmulaszt. Tévedhet: minden megváltozott eredmény ezt jelzi. Legfeljebb {} mondat, mindegyikhez egy hívás.",
        ],
    ),
    (
        "Second reading by the model",
        [
            "Seconde lecture par le modèle",
            "Seconda lettura con il modello",
            "Segunda lectura con el modelo",
            "Segunda leitura com o modelo",
            "Zweites Lesen durch das Modell",
            "Második olvasat a modellel",
        ],
    ),
    (
        "Start the model first: the server must be ready.",
        [
            "Démarrez d'abord le modèle : le serveur doit être prêt.",
            "Avvia prima il modello: il server deve essere pronto.",
            "Inicia primero el modelo: el servidor debe estar listo.",
            "Inicia primeiro o modelo: o servidor tem de estar pronto.",
            "Starte zuerst das Modell: Der Server muss bereit sein.",
            "Előbb indítsd el a modellt: a kiszolgálónak készen kell állnia.",
        ],
    ),
    (
        "Search by meaning",
        [
            "Chercher par le sens",
            "Cerca per significato",
            "Buscar por significado",
            "Pesquisar por significado",
            "Nach Bedeutung suchen",
            "Keresés jelentés alapján",
        ],
    ),
    (
        "Uses an embeddings server you start yourself (for example corbul serve --encoder). Only the text of the passages and of your question is sent, to the address below; use an address on this computer unless you trust the server.",
        [
            "Utilise un serveur d'embeddings que vous lancez vous-même (par exemple corbul serve --encoder). Seul le texte des passages et de votre question est envoyé, à l'adresse ci-dessous ; utilisez une adresse de cet ordinateur sauf si vous faites confiance au serveur.",
            "Usa un server di embeddings che avvii tu (per esempio corbul serve --encoder). Viene inviato solo il testo dei passaggi e della tua domanda, all'indirizzo qui sotto; usa un indirizzo di questo computer, a meno che ti fidi del server.",
            "Usa un servidor de embeddings que inicias tú (por ejemplo corbul serve --encoder). Solo se envía el texto de los pasajes y de tu pregunta, a la dirección de abajo; usa una dirección de este ordenador salvo que confíes en el servidor.",
            "Usa um servidor de embeddings que inicias tu (por exemplo corbul serve --encoder). Só é enviado o texto das passagens e da tua pergunta, para o endereço abaixo; usa um endereço deste computador, a menos que confies no servidor.",
            "Verwendet einen Embeddings-Server, den du selbst startest (zum Beispiel corbul serve --encoder). Gesendet wird nur der Text der Passagen und deiner Frage, an die Adresse unten; nimm eine Adresse auf diesem Computer, wenn du dem Server nicht vertraust.",
            "Egy általad indított embedding-kiszolgálót használ (például corbul serve --encoder). Csak a szövegrészek és a kérdésed szövege kerül elküldésre az alábbi címre; használj ezen a gépen lévő címet, hacsak nem bízol a kiszolgálóban.",
        ],
    ),
    (
        "Prepare the shelf",
        [
            "Préparer l'étagère",
            "Prepara lo scaffale",
            "Preparar la estantería",
            "Preparar a estante",
            "Regal vorbereiten",
            "Polc előkészítése",
        ],
    ),
    (
        "passages ready:",
        [
            "passages prêts :",
            "passaggi pronti:",
            "pasajes listos:",
            "passagens prontas:",
            "Passagen bereit:",
            "előkészített részek:",
        ],
    ),
    (
        "Use meaning in the search",
        [
            "Utiliser le sens dans la recherche",
            "Usa il significato nella ricerca",
            "Usar el significado en la búsqueda",
            "Usar o significado na pesquisa",
            "Bedeutung bei der Suche verwenden",
            "Jelentés használata a keresésben",
        ],
    ),
    (
        "Passages ready for search by meaning:",
        [
            "Passages prêts pour la recherche par le sens :",
            "Passaggi pronti per la ricerca per significato:",
            "Pasajes listos para la búsqueda por significado:",
            "Passagens prontas para a pesquisa por significado:",
            "Passagen bereit für die Bedeutungssuche:",
            "Jelentés alapú kereséshez előkészített részek:",
        ],
    ),
    (
        "Search by meaning failed; using keywords:",
        [
            "La recherche par le sens a échoué ; utilisation des mots-clés :",
            "La ricerca per significato non è riuscita; uso le parole chiave:",
            "La búsqueda por significado falló; uso las palabras clave:",
            "A pesquisa por significado falhou; uso as palavras-chave:",
            "Die Bedeutungssuche ist fehlgeschlagen; Stichwörter werden verwendet:",
            "A jelentés alapú keresés nem sikerült; kulcsszavakat használok:",
        ],
    ),
    (
        "The shelf changed while it was being prepared; press “Prepare the shelf” again.",
        [
            "L'étagère a changé pendant la préparation ; appuyez de nouveau sur « Préparer l'étagère ».",
            "Lo scaffale è cambiato durante la preparazione; premi di nuovo «Prepara lo scaffale».",
            "La estantería cambió durante la preparación; pulsa de nuevo «Preparar la estantería».",
            "A estante mudou durante a preparação; carrega de novo em «Preparar a estante».",
            "Das Regal hat sich während der Vorbereitung geändert; drücke erneut „Regal vorbereiten“.",
            "A polc megváltozott az előkészítés közben; nyomd meg újra a „Polc előkészítése” gombot.",
        ],
    ),
    (
        "The model changed: prepare the shelf again, or only the words are searched.",
        [
            "Le modèle a changé : préparez de nouveau l'étagère, sinon seuls les mots sont cherchés.",
            "Il modello è cambiato: prepara di nuovo lo scaffale, altrimenti si cercano solo le parole.",
            "El modelo cambió: prepara de nuevo la estantería o solo se buscarán las palabras.",
            "O modelo mudou: prepara de novo a estante, senão só se pesquisam as palavras.",
            "Das Modell hat sich geändert: Bereite das Regal neu vor, sonst werden nur die Wörter gesucht.",
            "A modell megváltozott: készítsd elő újra a polcot, különben csak a szavakat keresi.",
        ],
    ),
    (
        "Load models from a folder",
        [
            "Charger des modèles depuis un dossier",
            "Carica modelli da una cartella",
            "Cargar modelos desde una carpeta",
            "Carregar modelos de uma pasta",
            "Modelle aus einem Ordner laden",
            "Modellek betöltése mappából",
        ],
    ),
    (
        "Add a folder where you keep models (.gguf files or model folders). I look inside it and the folders under it. Models that colibri did not download show up in the list above. You can also drag a folder onto this window.",
        [
            "Ajoutez un dossier où vous gardez des modèles (fichiers .gguf ou dossiers de modèle). Je regarde dedans et dans les dossiers en dessous. Les modèles que colibri n'a pas téléchargés apparaissent dans la liste ci-dessus. Vous pouvez aussi glisser un dossier sur cette fenêtre.",
            "Aggiungi una cartella in cui tieni i modelli (file .gguf o cartelle di modello). Cerco al suo interno e nelle cartelle sotto. I modelli che colibri non ha scaricato compaiono nell'elenco qui sopra. Puoi anche trascinare una cartella su questa finestra.",
            "Añade una carpeta donde guardas modelos (archivos .gguf o carpetas de modelo). Busco dentro y en las carpetas de debajo. Los modelos que colibri no descargó aparecen en la lista de arriba. También puedes arrastrar una carpeta a esta ventana.",
            "Adiciona uma pasta onde guardas modelos (ficheiros .gguf ou pastas de modelo). Procuro lá dentro e nas pastas por baixo. Os modelos que o colibri não descarregou aparecem na lista acima. Também podes arrastar uma pasta para esta janela.",
            "Füge einen Ordner hinzu, in dem du Modelle aufbewahrst (.gguf-Dateien oder Modellordner). Ich suche darin und in den Ordnern darunter. Modelle, die colibri nicht heruntergeladen hat, erscheinen in der Liste oben. Du kannst auch einen Ordner auf dieses Fenster ziehen.",
            "Adj hozzá egy mappát, ahol modelleket tartasz (.gguf fájlok vagy modellmappák). Benne és az alatta lévő mappákban keresek. A modellek, amelyeket a colibri nem töltött le, a fenti listában jelennek meg. Mappát az ablakra is húzhatsz.",
        ],
    ),
    (
        "Folder path",
        [
            "Chemin du dossier",
            "Percorso della cartella",
            "Ruta de la carpeta",
            "Caminho da pasta",
            "Ordnerpfad",
            "A mappa elérési útja",
        ],
    ),
    (
        "Add folder",
        [
            "Ajouter le dossier",
            "Aggiungi la cartella",
            "Añadir la carpeta",
            "Adicionar a pasta",
            "Ordner hinzufügen",
            "Mappa hozzáadása",
        ],
    ),
    (
        "Looking for models…",
        [
            "Je cherche des modèles…",
            "Cerco modelli…",
            "Buscando modelos…",
            "A procurar modelos…",
            "Ich suche Modelle…",
            "Modellek keresése…",
        ],
    ),
    (
        "I found no .gguf files in these folders.",
        [
            "Je n'ai trouvé aucun fichier .gguf dans ces dossiers.",
            "Non ho trovato file .gguf in queste cartelle.",
            "No encontré archivos .gguf en estas carpetas.",
            "Não encontrei ficheiros .gguf nestas pastas.",
            "Ich habe in diesen Ordnern keine .gguf-Dateien gefunden.",
            "Nem találtam .gguf fájlt ezekben a mappákban.",
        ],
    ),
    (
        "GGUF files found (not converted yet)",
        [
            "Fichiers GGUF trouvés (pas encore convertis)",
            "File GGUF trovati (non ancora convertiti)",
            "Archivos GGUF encontrados (aún sin convertir)",
            "Ficheiros GGUF encontrados (ainda não convertidos)",
            "Gefundene GGUF-Dateien (noch nicht umgewandelt)",
            "Talált GGUF fájlok (még nincsenek átalakítva)",
        ],
    ),
    (
        "colibri converts them into a model folder beside them; it needs about as much free space as the model and can take a while.",
        [
            "colibri les convertit en un dossier de modèle à côté ; il faut à peu près autant d'espace libre que le modèle, et cela peut prendre du temps.",
            "colibri li converte in una cartella di modello accanto; serve circa tanto spazio libero quanto il modello e può richiedere tempo.",
            "colibri los convierte en una carpeta de modelo al lado; necesita casi tanto espacio libre como el modelo y puede tardar.",
            "O colibri converte-os numa pasta de modelo ao lado; precisa de quase tanto espaço livre como o modelo e pode demorar.",
            "colibri wandelt sie in einen Modellordner daneben um; dafür braucht es etwa so viel freien Platz wie das Modell, und es kann dauern.",
            "A colibri mellé egy modellmappává alakítja őket; nagyjából annyi szabad hely kell, mint a modell, és eltarthat egy ideig.",
        ],
    ),
    (
        "{} parts",
        [
            "{} parties",
            "{} parti",
            "{} partes",
            "{} partes",
            "{} Teile",
            "{} rész",
        ],
    ),
    (
        "Convert and use",
        [
            "Convertir et utiliser",
            "Converti e usa",
            "Convertir y usar",
            "Converter e usar",
            "Umwandeln und verwenden",
            "Átalakítás és használat",
        ],
    ),
    (
        "Local copy",
        [
            "Copie locale",
            "Copia locale",
            "Copia local",
            "Cópia local",
            "Lokale Kopie",
            "Helyi másolat",
        ],
    ),
    (
        "Unfinished copy",
        [
            "Copie inachevée",
            "Copia incompleta",
            "Copia sin terminar",
            "Cópia por terminar",
            "Unfertige Kopie",
            "Befejezetlen másolat",
        ],
    ),
    (
        "colibri did not download it, so I do not delete it.",
        [
            "colibri ne l'a pas téléchargé, donc je ne le supprime pas.",
            "colibri non l'ha scaricato, quindi non lo elimino.",
            "colibri no lo descargó, así que no lo borro.",
            "O colibri não o descarregou, por isso não o apago.",
            "colibri hat es nicht heruntergeladen, deshalb lösche ich es nicht.",
            "A colibri nem töltötte le, ezért nem törlöm.",
        ],
    ),
    (
        "That is not a folder that exists.",
        [
            "Ce n'est pas un dossier existant.",
            "Questa non è una cartella esistente.",
            "Esa no es una carpeta que exista.",
            "Essa não é uma pasta que exista.",
            "Das ist kein vorhandener Ordner.",
            "Ez nem létező mappa.",
        ],
    ),
    (
        "There are no conversations to export.",
        [
            "Vous n'avez aucune conversation à exporter.",
            "Non ci sono conversazioni da esportare.",
            "No hay conversaciones que exportar.",
            "Não há conversas para exportar.",
            "Es gibt keine Unterhaltungen zum Exportieren.",
            "Nincs exportálható beszélgetés.",
        ],
    ),
    (
        "History imported: {} new, {} updated, {} already here, {} skipped.",
        [
            "Historique importé : {} nouvelles, {} mises à jour, {} déjà présentes, {} ignorées.",
            "Cronologia importata: {} nuove, {} aggiornate, {} già presenti, {} saltate.",
            "Historial importado: {} nuevas, {} actualizadas, {} ya estaban, {} omitidas.",
            "Histórico importado: {} novas, {} atualizadas, {} já existiam, {} ignoradas.",
            "Verlauf importiert: {} neu, {} aktualisiert, {} schon vorhanden, {} übersprungen.",
            "Előzmények importálva: {} új, {} frissítve, {} már megvolt, {} kihagyva.",
        ],
    ),
    (
        "That file is not a chat history.",
        [
            "Ce fichier n'est pas un historique de conversations.",
            "Questo file non è una cronologia di conversazioni.",
            "Ese archivo no es un historial de conversaciones.",
            "Esse ficheiro não é um histórico de conversas.",
            "Diese Datei ist kein Unterhaltungsverlauf.",
            "Ez a fájl nem beszélgetési előzmény.",
        ],
    ),
    (
        "The file is too big.",
        [
            "Le fichier est trop volumineux.",
            "Il file è troppo grande.",
            "El archivo es demasiado grande.",
            "O ficheiro é demasiado grande.",
            "Die Datei ist zu groß.",
            "A fájl túl nagy.",
        ],
    ),
    (
        "The file comes from a newer version; update the app.",
        [
            "Le fichier vient d'une version plus récente ; mettez l'application à jour.",
            "Il file viene da una versione più recente; aggiorna l'app.",
            "El archivo viene de una versión más nueva; actualiza la aplicación.",
            "O ficheiro vem de uma versão mais recente; atualiza a aplicação.",
            "Die Datei stammt aus einer neueren Version; aktualisiere die App.",
            "A fájl újabb verzióból származik; frissítsd az alkalmazást.",
        ],
    ),
    (
        "History: export / import",
        [
            "Historique : export / import",
            "Cronologia: esporta / importa",
            "Historial: exportar / importar",
            "Histórico: exportar / importar",
            "Verlauf: Export / Import",
            "Előzmények: export / import",
        ],
    ),
    (
        "Export all (JSON)",
        [
            "Tout exporter (JSON)",
            "Esporta tutto (JSON)",
            "Exportar todo (JSON)",
            "Exportar tudo (JSON)",
            "Alles exportieren (JSON)",
            "Összes exportálása (JSON)",
        ],
    ),
    (
        "One file in Downloads, in an open format (docs/CHAT-HISTORY.md) that CartaColibri reads too",
        [
            "Un seul fichier dans Téléchargements, au format ouvert (docs/CHAT-HISTORY.md), que CartaColibri lit aussi",
            "Un solo file in Download, in un formato aperto (docs/CHAT-HISTORY.md) che legge anche CartaColibri",
            "Un solo archivo en Descargas, en un formato abierto (docs/CHAT-HISTORY.md) que CartaColibri también lee",
            "Um só ficheiro em Transferências, num formato aberto (docs/CHAT-HISTORY.md) que o CartaColibri também lê",
            "Eine Datei in Downloads, in einem offenen Format (docs/CHAT-HISTORY.md), das auch CartaColibri liest",
            "Egyetlen fájl a Letöltésekben, nyílt formátumban (docs/CHAT-HISTORY.md), amelyet a CartaColibri is olvas",
        ],
    ),
    (
        "Export all, with pictures",
        [
            "Tout exporter, avec les images",
            "Esporta tutto, con le immagini",
            "Exportar todo, con imágenes",
            "Exportar tudo, com imagens",
            "Alles exportieren, mit Bildern",
            "Összes exportálása képekkel",
        ],
    ),
    (
        "As above, plus the pictures you sent; the file can be big",
        [
            "Comme ci-dessus, avec les images envoyées ; le fichier peut être gros",
            "Come sopra, più le immagini inviate; il file può essere grande",
            "Como arriba, más las imágenes enviadas; el archivo puede ser grande",
            "Como acima, mais as imagens enviadas; o ficheiro pode ser grande",
            "Wie oben, plus die gesendeten Bilder; die Datei kann groß sein",
            "Mint fent, plusz az elküldött képek; a fájl nagy lehet",
        ],
    ),
    (
        "Export all (.md files)",
        [
            "Tout exporter (fichiers .md)",
            "Esporta tutto (file .md)",
            "Exportar todo (archivos .md)",
            "Exportar tudo (ficheiros .md)",
            "Alles exportieren (.md-Dateien)",
            "Összes exportálása (.md fájlok)",
        ],
    ),
    (
        "One Markdown file per conversation, in a new folder",
        [
            "Un fichier Markdown par conversation, dans un nouveau dossier",
            "Un file Markdown per conversazione, in una nuova cartella",
            "Un archivo Markdown por conversación, en una carpeta nueva",
            "Um ficheiro Markdown por conversa, numa pasta nova",
            "Eine Markdown-Datei pro Unterhaltung, in einem neuen Ordner",
            "Beszélgetésenként egy Markdown fájl, új mappában",
        ],
    ),
    (
        "Import: drop a history file here or type its path.",
        [
            "Importer : déposez un fichier d'historique ici ou saisissez son chemin.",
            "Importa: trascina qui un file di cronologia o scrivi il suo percorso.",
            "Importar: arrastra aquí un archivo de historial o escribe su ruta.",
            "Importar: arrasta aqui um ficheiro de histórico ou escreve o caminho.",
            "Import: Verlaufsdatei hierher ziehen oder den Pfad eintippen.",
            "Import: húzz ide egy előzményfájlt, vagy írd be az útvonalát.",
        ],
    ),
    (
        "Path of the .json file",
        [
            "Chemin du fichier .json",
            "Percorso del file .json",
            "Ruta del archivo .json",
            "Caminho do ficheiro .json",
            "Pfad der .json-Datei",
            "A .json fájl elérési útja",
        ],
    ),
    (
        "Import history",
        [
            "Importer l'historique",
            "Importa la cronologia",
            "Importar el historial",
            "Importar o histórico",
            "Verlauf importieren",
            "Előzmények importálása",
        ],
    ),
    (
        "The model folder is gone or has been moved.",
        [
            "Le dossier du modèle n'existe plus ou a été déplacé.",
            "La cartella del modello non esiste più o è stata spostata.",
            "La carpeta del modelo ya no existe o se ha movido.",
            "A pasta do modelo já não existe ou foi movida.",
            "Der Modellordner existiert nicht mehr oder wurde verschoben.",
            "A modell mappája már nincs meg, vagy áthelyezték.",
        ],
    ),
    (
        "Context packs (corbul)",
        [
            "Paquets de contexte (corbul)",
            "Pacchetti di contesto (corbul)",
            "Paquetes de contexto (corbul)",
            "Pacotes de contexto (corbul)",
            "Kontextpakete (corbul)",
            "Kontextuscsomagok (corbul)",
        ],
    ),
    (
        "Applies the next time corbul starts.",
        [
            "S'applique au prochain démarrage de corbul.",
            "Si applica al prossimo avvio di corbul.",
            "Se aplica la próxima vez que corbul arranque.",
            "Aplica-se na próxima vez que o corbul arrancar.",
            "Gilt beim nächsten Start von corbul.",
            "A corbul következő indításakor lép életbe.",
        ],
    ),
    (
        "Half-size packs (F16)",
        [
            "Paquets à moitié taille (F16)",
            "Pacchetti a metà dimensione (F16)",
            "Paquetes a mitad de tamaño (F16)",
            "Pacotes a metade do tamanho (F16)",
            "Pakete in halber Größe (F16)",
            "Fél méretű csomagok (F16)",
        ],
    ),
    (
        "Half the disk and memory; every row gets F16 rounding.",
        [
            "Moitié du disque et de la mémoire ; chaque ligne reçoit l'arrondi F16.",
            "Metà di disco e memoria; ogni riga riceve l'arrotondamento F16.",
            "La mitad de disco y memoria; cada fila recibe el redondeo F16.",
            "Metade do disco e da memória; cada linha recebe o arredondamento F16.",
            "Halber Platten- und Speicherbedarf; jede Zeile bekommt die F16-Rundung.",
            "Fele annyi lemez és memória; minden sor F16-kerekítést kap.",
        ],
    ),
    (
        "Nothing exists at “{}”. Check the name (with .gguf at the end) or drag the file onto the window.",
        [
            "Rien n'existe à « {} ». Vérifiez le nom (avec .gguf à la fin) ou faites glisser le fichier sur la fenêtre.",
            "Non esiste nulla in «{}». Controlla il nome (con .gguf alla fine) o trascina il file nella finestra.",
            "No hay nada en «{}». Comprueba el nombre (con .gguf al final) o arrastra el archivo a la ventana.",
            "Não existe nada em «{}». Verifique o nome (com .gguf no fim) ou arraste o ficheiro para a janela.",
            "Unter „{}“ gibt es nichts. Prüfen Sie den Namen (mit .gguf am Ende) oder ziehen Sie die Datei ins Fenster.",
            "Nincs semmi itt: „{}”. Ellenőrizd a nevet (.gguf végződéssel), vagy húzd a fájlt az ablakra.",
        ],
    ),
    (
        "That folder holds no .gguf file and no colibri model (config.json). Pick the .gguf file itself.",
        [
            "Ce dossier ne contient ni fichier .gguf ni modèle colibri (config.json). Choisissez le fichier .gguf lui-même.",
            "Quella cartella non contiene né file .gguf né modelli colibri (config.json). Scegli direttamente il file .gguf.",
            "Esa carpeta no contiene ningún archivo .gguf ni modelo colibri (config.json). Elige el propio archivo .gguf.",
            "Essa pasta não contém nenhum ficheiro .gguf nem modelo colibri (config.json). Escolha o próprio ficheiro .gguf.",
            "Dieser Ordner enthält weder eine .gguf-Datei noch ein colibri-Modell (config.json). Wählen Sie die .gguf-Datei selbst.",
            "Ebben a mappában nincs .gguf fájl, sem colibri modell (config.json). Válaszd magát a .gguf fájlt.",
        ],
    ),
    (
        "The folder holds several models; pick one: {}",
        [
            "Le dossier contient plusieurs modèles ; choisissez-en un : {}",
            "La cartella contiene più modelli; sceglierne uno: {}",
            "La carpeta contiene varios modelos; elige uno: {}",
            "A pasta contém vários modelos; escolha um: {}",
            "Der Ordner enthält mehrere Modelle; wählen Sie eines: {}",
            "A mappa több modellt tartalmaz; válassz egyet: {}",
        ],
    ),
    (
        "Shrink texts that are too long",
        [
            "Réduire les textes trop longs",
            "Riduci i testi troppo lunghi",
            "Reducir los textos demasiado largos",
            "Reduzir os textos demasiado longos",
            "Zu lange Texte verkleinern",
            "Túl hosszú szövegek zsugorítása",
        ],
    ),
    (
        "When the documents do not fit the model's window, corbul keeps the rows that matter most instead of refusing. It loses information; you can measure how much with the button below.",
        [
            "Si les documents ne tiennent pas dans la fenêtre du modèle, corbul garde les lignes les plus importantes au lieu de refuser. Cela perd de l'information ; vous pouvez le mesurer avec le bouton ci-dessous.",
            "Se i documenti non stanno nella finestra del modello, corbul tiene le righe più importanti invece di rifiutare. Si perde informazione; puoi misurarla con il pulsante qui sotto.",
            "Si los documentos no caben en la ventana del modelo, corbul conserva las filas más importantes en lugar de rechazar. Se pierde información; puedes medirlo con el botón de abajo.",
            "Se os documentos não couberem na janela do modelo, o corbul mantém as linhas mais importantes em vez de recusar. Perde-se informação; pode medi-la com o botão abaixo.",
            "Passen die Dokumente nicht in das Fenster des Modells, behält corbul die wichtigsten Zeilen, statt abzulehnen. Dabei geht Information verloren; Sie können es mit der Schaltfläche unten messen.",
            "Ha a dokumentumok nem férnek a modell ablakába, a corbul a legfontosabb sorokat megtartja az elutasítás helyett. Információ vész el; az alábbi gombbal megmérheted.",
        ],
    ),
    (
        "Compress packs",
        [
            "Compresser les paquets",
            "Comprimi i pacchetti",
            "Comprimir los paquetes",
            "Comprimir os pacotes",
            "Pakete komprimieren",
            "Csomagok tömörítése",
        ],
    ),
    (
        "Lossless; costs a little time on save and load.",
        [
            "Sans perte ; coûte un peu de temps à l'enregistrement et au chargement.",
            "Senza perdite; costa un po' di tempo nel salvataggio e nel caricamento.",
            "Sin pérdida; cuesta un poco de tiempo al guardar y al cargar.",
            "Sem perdas; custa um pouco de tempo ao guardar e ao carregar.",
            "Verlustfrei; kostet etwas Zeit beim Speichern und Laden.",
            "Veszteségmentes; kevés időbe kerül mentéskor és betöltéskor.",
        ],
    ),
    (
        "Measure cache shrinking…",
        [
            "Mesurer la réduction du cache…",
            "Misura la riduzione della cache…",
            "Medir la reducción de la caché…",
            "Medir a redução da cache…",
            "Cache-Verkleinerung messen…",
            "A gyorsítótár zsugorításának mérése…",
        ],
    ),
    (
        "Start a model with corbul first.",
        [
            "Lancez d'abord un modèle avec corbul.",
            "Avvia prima un modello con corbul.",
            "Inicia primero un modelo con corbul.",
            "Inicia primeiro um modelo com o corbul.",
            "Starte zuerst ein Modell mit corbul.",
            "Előbb indíts el egy modellt corbullal.",
        ],
    ),
    (
        "Measure cache shrinking",
        [
            "Mesurer la réduction du cache",
            "Misura la riduzione della cache",
            "Medir la reducción de la caché",
            "Medir a redução da cache",
            "Cache-Verkleinerung messen",
            "A gyorsítótár zsugorításának mérése",
        ],
    ),
    (
        "Keeps only part of a text's cache rows and compares the answer with the full cache, with and without refitting the values. It loads the model a second time (extra memory) and can take a while. Nothing changes in the model that is running.",
        [
            "Ne garde qu'une partie des lignes du cache d'un texte et compare la réponse avec le cache complet, avec et sans réajustement des valeurs. Charge le modèle une seconde fois (mémoire en plus) et peut prendre du temps. Rien ne change dans le modèle en cours.",
            "Tiene solo una parte delle righe della cache di un testo e confronta la risposta con la cache intera, con e senza messa a punto dei valori. Carica il modello una seconda volta (memoria in più) e può richiedere tempo. Nel modello in esecuzione non cambia nulla.",
            "Conserva solo una parte de las filas de la caché de un texto y compara la respuesta con la caché completa, con y sin reajuste de los valores. Carga el modelo una segunda vez (memoria extra) y puede tardar. No cambia nada en el modelo en ejecución.",
            "Mantém só uma parte das linhas da cache de um texto e compara a resposta com a cache completa, com e sem reajuste dos valores. Carrega o modelo uma segunda vez (memória extra) e pode demorar. Nada muda no modelo em execução.",
            "Behält nur einen Teil der Cache-Zeilen eines Textes und vergleicht die Antwort mit dem vollen Cache, mit und ohne Nachpassen der Werte. Lädt das Modell ein zweites Mal (zusätzlicher Speicher) und kann dauern. Am laufenden Modell ändert sich nichts.",
            "A szöveg gyorsítótár-soraiból csak egy részt tart meg, és összeveti a választ a teljes gyorsítótáréval, az értékek újraillesztésével és anélkül. A modellt másodszor is betölti (extra memória), és eltarthat egy ideig. A futó modellen nem változik semmi.",
        ],
    ),
    (
        "Model:",
        [
            "Modèle :",
            "Modello:",
            "Modelo:",
            "Modelo:",
            "Modell:",
            "Modell:",
        ],
    ),
    (
        "Path to a text file (UTF-8, at most 8 MiB)",
        [
            "Chemin d'un fichier texte (UTF-8, 8 Mio au plus)",
            "Percorso di un file di testo (UTF-8, al massimo 8 MiB)",
            "Ruta de un archivo de texto (UTF-8, como máximo 8 MiB)",
            "Caminho de um ficheiro de texto (UTF-8, no máximo 8 MiB)",
            "Pfad einer Textdatei (UTF-8, höchstens 8 MiB)",
            "Szövegfájl útvonala (UTF-8, legfeljebb 8 MiB)",
        ],
    ),
    (
        "The question",
        [
            "La question",
            "La domanda",
            "La pregunta",
            "A pergunta",
            "Die Frage",
            "A kérdés",
        ],
    ),
    (
        "Rows kept",
        [
            "Lignes conservées",
            "Righe tenute",
            "Filas conservadas",
            "Linhas mantidas",
            "Behaltene Zeilen",
            "Megtartott sorok",
        ],
    ),
    (
        "Type the path of an existing text file.",
        [
            "Saisissez le chemin d'un fichier texte existant.",
            "Scrivi il percorso di un file di testo esistente.",
            "Escribe la ruta de un archivo de texto existente.",
            "Escreve o caminho de um ficheiro de texto existente.",
            "Gib den Pfad einer vorhandenen Textdatei ein.",
            "Írd be egy létező szövegfájl útvonalát.",
        ],
    ),
    (
        "Type the question.",
        [
            "Saisissez la question.",
            "Scrivi la domanda.",
            "Escribe la pregunta.",
            "Escreve a pergunta.",
            "Gib die Frage ein.",
            "Írd be a kérdést.",
        ],
    ),
    (
        "Pick between 5% and 90%.",
        [
            "Choisissez entre 5 % et 90 %.",
            "Scegli tra 5% e 90%.",
            "Elige entre 5 % y 90 %.",
            "Escolhe entre 5 % e 90 %.",
            "Wähle zwischen 5 % und 90 %.",
            "Válassz 5% és 90% között.",
        ],
    ),
    (
        "It did not work:",
        [
            "Cela n'a pas fonctionné :",
            "Non ha funzionato:",
            "No ha funcionado:",
            "Não funcionou:",
            "Es hat nicht geklappt:",
            "Nem sikerült:",
        ],
    ),
    (
        "Reuse earlier work",
        [
            "Réutiliser le calcul",
            "Riusa il calcolo",
            "Reutilizar el cálculo",
            "Reaproveitar o cálculo",
            "Frühere Arbeit wiederverwenden",
            "Korábbi munka újrahasznosítása",
        ],
    ),
    (
        "Only with corbul started with --packs: the work done on each passage is kept and reused, in any order. With another engine the ordinary chat is used.",
        [
            "Uniquement avec corbul lancé avec --packs : le travail fait sur chaque passage est conservé et réutilisé, dans n'importe quel ordre. Avec un autre moteur, le chat ordinaire est utilisé.",
            "Solo con corbul avviato con --packs: il lavoro fatto su ogni brano viene conservato e riusato, in qualsiasi ordine. Con un altro motore si usa la chat normale.",
            "Solo con corbul iniciado con --packs: el trabajo hecho en cada pasaje se guarda y se reutiliza, en cualquier orden. Con otro motor se usa el chat normal.",
            "Só com o corbul iniciado com --packs: o trabalho feito em cada passagem é guardado e reaproveitado, em qualquer ordem. Com outro motor usa-se o chat normal.",
            "Nur mit corbul, das mit --packs gestartet wurde: Die Arbeit an jeder Passage wird gespeichert und in beliebiger Reihenfolge wiederverwendet. Mit einer anderen Engine wird der normale Chat benutzt.",
            "Csak a --packs kapcsolóval indított corbullal: az egyes szakaszokon végzett munka megmarad és tetszőleges sorrendben újrahasznosul. Más motorral a szokásos csevegés működik.",
        ],
    ),
    (
        "“{}” could not be used with colibri.",
        [
            "«{}» n'a pas pu être utilisé avec colibri.",
            "«{}» non ha potuto essere usato con colibri.",
            "«{}» no se pudo usar con colibri.",
            "«{}» não pôde ser usado com o colibri.",
            "„{}“ konnte mit colibri nicht verwendet werden.",
            "A(z) „{}” nem használható a colibrivel.",
        ],
    ),
    (
        "The file's architecture is “{}”. colibri only runs the families it implements (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…) and this one is not listed among them.",
        [
            "L'architecture du fichier est « {} ». colibri ne fait tourner que les familles qu'il implémente (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…) et celle-ci n'en fait pas partie.",
            "L'architettura del file è «{}». colibri esegue solo le famiglie che implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…) e questa non è tra quelle elencate.",
            "La arquitectura del archivo es «{}». colibri solo ejecuta las familias que implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…) y esta no figura entre ellas.",
            "A arquitetura do ficheiro é «{}». O colibri só executa as famílias que implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…) e esta não consta entre elas.",
            "Die Architektur der Datei ist „{}“. colibri führt nur die Familien aus, die es implementiert (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…); diese gehört nicht dazu.",
            "A fájl architektúrája „{}”. A colibri csak a megvalósított családokat futtatja (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo…), ez nincs közöttük.",
        ],
    ),
    (
        "Details: {}",
        [
            "Détails : {}",
            "Dettagli: {}",
            "Detalles: {}",
            "Detalhes: {}",
            "Einzelheiten: {}",
            "Részletek: {}",
        ],
    ),
    (
        "corbul was not found next to the app or on the PATH.",
        [
            "corbul est introuvable à côté de l'application ou dans le PATH.",
            "corbul non è stato trovato accanto all'app né nel PATH.",
            "No se encontró corbul junto a la aplicación ni en el PATH.",
            "O corbul não foi encontrado junto à aplicação nem no PATH.",
            "corbul wurde weder neben der App noch im PATH gefunden.",
            "A corbul nem található az alkalmazás mellett vagy a PATH-ban.",
        ],
    ),
    (
        "“{}” ({}) runs directly on Companion's own engine (corbul).",
        [
            "« {} » ({}) tourne directement sur le moteur propre de Companion (corbul).",
            "«{}» ({}) gira direttamente sul motore proprio di Companion (corbul).",
            "«{}» ({}) se ejecuta directamente en el motor propio de Companion (corbul).",
            "«{}» ({}) corre diretamente no motor próprio do Companion (corbul).",
            "„{}“ ({}) läuft direkt auf Companions eigener Engine (corbul).",
            "„{}” ({}) közvetlenül a Companion saját motorján (corbul) fut.",
        ],
    ),
    (
        "Trying Companion's own engine (corbul).",
        [
            "Essai avec le moteur propre de Companion (corbul).",
            "Provo con il motore proprio di Companion (corbul).",
            "Probando con el motor propio de Companion (corbul).",
            "A tentar com o motor próprio do Companion (corbul).",
            "Versuch mit Companions eigener Engine (corbul).",
            "Próbálkozás a Companion saját motorjával (corbul).",
        ],
    ),
    (
        "Pick a whole .gguf file, the first file of a split model, or a model folder.",
        [
            "Choisissez un fichier .gguf entier, le premier fichier d'un modèle fractionné ou un dossier de modèle.",
            "Scegli un file .gguf intero, il primo file di un modello diviso o una cartella di modello.",
            "Elige un archivo .gguf completo, el primer archivo de un modelo dividido o una carpeta de modelo.",
            "Escolha um ficheiro .gguf completo, o primeiro ficheiro de um modelo dividido ou uma pasta de modelo.",
            "Wählen Sie eine ganze .gguf-Datei, die erste Datei eines geteilten Modells oder einen Modellordner.",
            "Válassz egy teljes .gguf fájlt, egy felosztott modell első fájlját vagy egy modellmappát.",
        ],
    ),
    (
        "corbul could not be started",
        [
            "corbul n'a pas pu démarrer",
            "corbul non è partito",
            "corbul no pudo iniciarse",
            "O corbul não pôde iniciar",
            "corbul konnte nicht gestartet werden",
            "A corbul nem indítható",
        ],
    ),
    (
        "corbul stopped ({}).",
        [
            "corbul s'est arrêté ({}).",
            "corbul si è fermato ({}).",
            "corbul se detuvo ({}).",
            "O corbul parou ({}).",
            "corbul wurde beendet ({}).",
            "A corbul leállt ({}).",
        ],
    ),
    (
        "Run with corbul",
        [
            "Lancer avec corbul",
            "Esegui con corbul",
            "Ejecutar con corbul",
            "Executar com o corbul",
            "Mit corbul ausführen",
            "Futtatás corbullal",
        ],
    ),
    (
        "For files colibri cannot import (Gemma, for example). Slower than colibri on large models.",
        [
            "Pour les fichiers que colibri ne sait pas importer (Gemma, par exemple). Plus lent que colibri sur les grands modèles.",
            "Per i file che colibri non sa importare (Gemma, per esempio). Più lento di colibri sui modelli grandi.",
            "Para archivos que colibri no puede importar (Gemma, por ejemplo). Más lento que colibri en modelos grandes.",
            "Para ficheiros que o colibri não consegue importar (Gemma, por exemplo). Mais lento do que o colibri em modelos grandes.",
            "Für Dateien, die colibri nicht importieren kann (z. B. Gemma). Bei großen Modellen langsamer als colibri.",
            "Olyan fájlokhoz, amelyeket a colibri nem tud importálni (például Gemma). Nagy modelleknél lassabb a colibrinél.",
        ],
    ),
    (
        "Runs with corbul",
        [
            "Fonctionne avec corbul",
            "Funziona con corbul",
            "Funciona con corbul",
            "Funciona com o corbul",
            "Läuft mit corbul",
            "Fut a corbullal",
        ],
    ),
    (
        "Not supported yet: {}",
        [
            "Pas encore pris en charge : {}",
            "Non ancora supportato: {}",
            "Aún no compatible: {}",
            "Ainda não suportado: {}",
            "Noch nicht unterstützt: {}",
            "Még nem támogatott: {}",
        ],
    ),
    (
        "Needs {} at {} tokens of context",
        [
            "Nécessite {} pour {} jetons de contexte",
            "Richiede {} con {} token di contesto",
            "Necesita {} con {} tokens de contexto",
            "Precisa de {} com {} tokens de contexto",
            "Benötigt {} bei {} Token Kontext",
            "{} kell {} token kontextushoz",
        ],
    ),
    (
        "Fits the graphics card",
        [
            "Tient dans la carte graphique",
            "Sta nella scheda video",
            "Cabe en la tarjeta gráfica",
            "Cabe na placa gráfica",
            "Passt in die Grafikkarte",
            "Elfér a videókártyán",
        ],
    ),
    (
        "Fits in memory",
        [
            "Tient en mémoire",
            "Sta in memoria",
            "Cabe en la memoria",
            "Cabe na memória",
            "Passt in den Speicher",
            "Elfér a memóriában",
        ],
    ),
    (
        "Larger than free memory: reads from the disk",
        [
            "Plus grand que la mémoire libre : lit le disque",
            "Più grande della memoria libera: legge dal disco",
            "Mayor que la memoria libre: lee del disco",
            "Maior que a memória livre: lê do disco",
            "Größer als der freie Speicher: liest von der Platte",
            "Nagyobb a szabad memóriánál: a lemezről olvas",
        ],
    ),
    (
        "Estimated speed, tokens per second:",
        [
            "Vitesse estimée, jetons par seconde :",
            "Velocità stimata, token al secondo:",
            "Velocidad estimada, tokens por segundo:",
            "Velocidade estimada, tokens por segundo:",
            "Geschätzte Geschwindigkeit, Token pro Sekunde:",
            "Becsült sebesség, token másodpercenként:",
        ],
    ),
    (
        "no usable graphics card",
        [
            "aucune carte graphique utilisable",
            "nessuna scheda video utilizzabile",
            "ninguna tarjeta gráfica utilizable",
            "nenhuma placa gráfica utilizável",
            "keine nutzbare Grafikkarte",
            "nincs használható videókártya",
        ],
    ),
    (
        "An estimate from memory bandwidth, not a measurement of this model.",
        [
            "Une estimation d'après la bande passante mémoire, pas une mesure de ce modèle.",
            "Una stima dalla banda di memoria, non una misura di questo modello.",
            "Una estimación a partir del ancho de banda de memoria, no una medición de este modelo.",
            "Uma estimativa a partir da largura de banda da memória, não uma medição deste modelo.",
            "Eine Schätzung aus der Speicherbandbreite, keine Messung dieses Modells.",
            "A memória sávszélességéből számolt becslés, nem ennek a modellnek a mérése.",
        ],
    ),
    (
        "mixture of experts",
        [
            "mélange d'experts",
            "miscela di esperti",
            "mezcla de expertos",
            "mistura de especialistas",
            "Mixture of Experts",
            "szakértők keveréke",
        ],
    ),
    (
        "chat template",
        [
            "modèle de conversation",
            "modello di chat",
            "plantilla de chat",
            "modelo de conversa",
            "Chat-Vorlage",
            "csevegősablon",
        ],
    ),
    (
        "tool calls",
        [
            "appels d'outils",
            "chiamate a strumenti",
            "llamadas a herramientas",
            "chamadas de ferramentas",
            "Werkzeugaufrufe",
            "eszközhívások",
        ],
    ),
    (
        "vision projector beside it",
        [
            "projecteur de vision à côté",
            "proiettore visivo accanto",
            "proyector de visión al lado",
            "projetor de visão ao lado",
            "Vision-Projektor daneben",
            "látásprojektor mellette",
        ],
    ),
    (
        "Can do:",
        [
            "Peut :",
            "Può:",
            "Puede:",
            "Pode:",
            "Kann:",
            "Képes:",
        ],
    ),
    (
        "The graphics card is likely faster.",
        [
            "La carte graphique est probablement plus rapide.",
            "La scheda video è probabilmente più veloce.",
            "La tarjeta gráfica probablemente es más rápida.",
            "A placa gráfica provavelmente é mais rápida.",
            "Die Grafikkarte ist wahrscheinlich schneller.",
            "A videókártya valószínűleg gyorsabb.",
        ],
    ),
    (
        "{} of the weights fit on the card",
        [
            "{} des poids tiennent sur la carte",
            "{} dei pesi sta sulla scheda",
            "{} de los pesos caben en la tarjeta",
            "{} dos pesos cabem na placa",
            "{} der Gewichte passen auf die Karte",
            "A súlyok {}-a elfér a kártyán",
        ],
    ),
    (
        "Reading the headers…",
        [
            "Lecture des en-têtes…",
            "Lettura delle intestazioni…",
            "Leyendo las cabeceras…",
            "A ler os cabeçalhos…",
            "Header werden gelesen…",
            "Fejlécek olvasása…",
        ],
    ),
    (
        "Recommended for the corbul engine",
        [
            "Recommandés pour le moteur corbul",
            "Consigliati per il motore corbul",
            "Recomendados para el motor corbul",
            "Recomendados para o motor corbul",
            "Empfohlen für die corbul-Engine",
            "Ajánlott a corbul motorhoz",
        ],
    ),
    (
        "One model family that corbul runs, with a real file read from its page. Matched to this computer's memory. The download button fetches the files straight from the repository into the models folder set in Settings.",
        [
            "Une famille de modèles que corbul exécute, avec un vrai fichier lu sur sa page. Adaptée à la mémoire de cet ordinateur. Le bouton de téléchargement récupère les fichiers directement dans le dépôt, vers le dossier des modèles défini dans les Réglages.",
            "Una famiglia di modelli che corbul esegue, con un file reale letto dalla sua pagina. Adatta alla memoria di questo computer. Il pulsante di download scarica i file direttamente dal repository nella cartella dei modelli impostata nelle Impostazioni.",
            "Una familia de modelos que corbul ejecuta, con un archivo real leído de su página. Adaptada a la memoria de este equipo. El botón de descarga trae los archivos directamente del repositorio a la carpeta de modelos indicada en Ajustes.",
            "Uma família de modelos que o corbul executa, com um ficheiro real lido na sua página. Adaptada à memória deste computador. O botão de transferência traz os ficheiros diretamente do repositório para a pasta de modelos definida nas Definições.",
            "Eine Modellfamilie, die corbul ausführt, mit einer echten Datei von ihrer Seite. Passend zum Arbeitsspeicher dieses Computers. Die Schaltfläche zum Herunterladen holt die Dateien direkt aus dem Repository in den Modellordner aus den Einstellungen.",
            "Egy modellcsalád, amelyet a corbul futtat, a lapjáról leolvasott valódi fájllal. A számítógép memóriájához igazítva. A letöltés gomb a fájlokat közvetlenül a tárolóból hozza a Beállításokban megadott modellmappába.",
        ],
    ),
    (
        "Only what fits comfortably",
        [
            "Seulement ce qui tient confortablement",
            "Solo ciò che sta comodamente",
            "Solo lo que cabe cómodamente",
            "Apenas o que cabe confortavelmente",
            "Nur was bequem passt",
            "Csak ami kényelmesen elfér",
        ],
    ),
    (
        "Fits comfortably",
        [
            "Tient confortablement",
            "Sta comodamente",
            "Cabe cómodamente",
            "Cabe confortavelmente",
            "Passt bequem",
            "Kényelmesen elfér",
        ],
    ),
    (
        "Fits tightly",
        [
            "Tient juste",
            "Ci sta a malapena",
            "Cabe justo",
            "Cabe à justa",
            "Passt knapp",
            "Éppen elfér",
        ],
    ),
    (
        "Memory needed (minimum):",
        [
            "Mémoire nécessaire (minimum) :",
            "Memoria necessaria (minimo):",
            "Memoria necesaria (mínimo):",
            "Memória necessária (mínimo):",
            "Benötigter Speicher (Minimum):",
            "Szükséges memória (minimum):",
        ],
    ),
    (
        "Third-party repository (not by the model's author).",
        [
            "Dépôt tiers (pas de l'auteur du modèle).",
            "Repository di terzi (non dell'autore del modello).",
            "Repositorio de terceros (no del autor del modelo).",
            "Repositório de terceiros (não do autor do modelo).",
            "Drittanbieter-Repository (nicht vom Autor des Modells).",
            "Külső tároló (nem a modell szerzőjéé).",
        ],
    ),
    (
        "The file type was inferred from the size; it is not printed on the page.",
        [
            "Le type de fichier a été déduit de la taille ; il n'est pas indiqué sur la page.",
            "Il tipo di file è stato dedotto dalla dimensione; non è indicato nella pagina.",
            "El tipo de archivo se dedujo del tamaño; no aparece en la página.",
            "O tipo de ficheiro foi deduzido do tamanho; não está indicado na página.",
            "Der Dateityp wurde aus der Größe abgeleitet; er steht nicht auf der Seite.",
            "A fájltípust a méretből következtettük; az oldalon nincs feltüntetve.",
        ],
    ),
    (
        "Copy repository name",
        [
            "Copier le nom du dépôt",
            "Copia il nome del repository",
            "Copiar el nombre del repositorio",
            "Copiar o nome do repositório",
            "Repository-Namen kopieren",
            "Tároló nevének másolása",
        ],
    ),
    (
        "Name copied.",
        [
            "Nom copié.",
            "Nome copiato.",
            "Nombre copiado.",
            "Nome copiado.",
            "Name kopiert.",
            "A név másolva.",
        ],
    ),
    (
        "No family in the catalogue fits this memory tier.",
        [
            "Aucune famille du catalogue ne convient à ce palier de mémoire.",
            "Nessuna famiglia del catalogo si adatta a questa fascia di memoria.",
            "Ninguna familia del catálogo cabe en este nivel de memoria.",
            "Nenhuma família do catálogo cabe neste nível de memória.",
            "Keine Familie im Katalog passt zu dieser Speicherstufe.",
            "A katalógus egyik családja sem fér el ezen a memóriaszinten.",
        ],
    ),
    (
        "Families corbul runs, without a verified file yet",
        [
            "Familles exécutées par corbul, sans fichier vérifié pour l'instant",
            "Famiglie eseguite da corbul, ancora senza un file verificato",
            "Familias que corbul ejecuta, aún sin un archivo verificado",
            "Famílias que o corbul executa, ainda sem um ficheiro verificado",
            "Von corbul ausgeführte Familien, noch ohne geprüfte Datei",
            "A corbul által futtatott családok, még ellenőrzött fájl nélkül",
        ],
    ),
    (
        "Figures were read from the Hugging Face pages on",
        [
            "Les chiffres ont été lus sur les pages Hugging Face le",
            "Le cifre sono state lette dalle pagine Hugging Face il",
            "Las cifras se leyeron en las páginas de Hugging Face el",
            "Os números foram lidos nas páginas do Hugging Face em",
            "Die Zahlen wurden auf den Hugging-Face-Seiten gelesen am",
            "Az adatokat a Hugging Face oldalairól olvastuk le ekkor:",
        ],
    ),
    (
        "Nothing in the catalogue was run in corbul on a real computer; sizes are the ones printed, rounded by the page. Files are downloaded only when you press the button.",
        [
            "Rien du catalogue n'a été exécuté dans corbul sur un vrai ordinateur ; les tailles sont celles affichées, arrondies par la page. Les fichiers ne sont téléchargés que lorsque vous appuyez sur le bouton.",
            "Nulla del catalogo è stato eseguito in corbul su un computer reale; le dimensioni sono quelle stampate, arrotondate dalla pagina. I file vengono scaricati solo quando premi il pulsante.",
            "Nada del catálogo se ha ejecutado en corbul en un equipo real; los tamaños son los impresos, redondeados por la página. Los archivos se descargan solo cuando pulsas el botón.",
            "Nada do catálogo foi executado no corbul num computador real; os tamanhos são os impressos, arredondados pela página. Os ficheiros só são transferidos quando carrega no botão.",
            "Nichts aus dem Katalog wurde in corbul auf einem echten Computer ausgeführt; die Größen sind die angezeigten, von der Seite gerundet. Dateien werden nur heruntergeladen, wenn Sie die Schaltfläche drücken.",
            "A katalógusból semmit nem futtattak a corbulban valódi számítógépen; a méretek a kiírtak, az oldal kerekítésével. A fájlok csak a gomb megnyomásakor töltődnek le.",
        ],
    ),
    (
        "Archive of .gguf models, loaded from where they are (nothing is copied)",
        [
            "Archive de modèles .gguf, chargés là où ils se trouvent (rien n'est copié)",
            "Archivio di modelli .gguf, caricati da dove si trovano (nulla viene copiato)",
            "Archivo de modelos .gguf, cargados desde donde están (no se copia nada)",
            "Arquivo de modelos .gguf, carregados de onde estão (nada é copiado)",
            "Archiv mit .gguf-Modellen, von ihrem Ort geladen (nichts wird kopiert)",
            ".gguf modellek archívuma, ott töltve be, ahol vannak (semmi sem másolódik)",
        ],
    ),
    (
        "Tip: for small models prefer the Q8_0 or Q6_K quantisation. Q4 files are smaller but lose noticeably more quality.",
        [
            "Conseil : pour les petits modèles, préférez la quantification Q8_0 ou Q6_K. Les fichiers Q4 sont plus petits mais perdent nettement plus de qualité.",
            "Consiglio: per i modelli piccoli preferisci la quantizzazione Q8_0 o Q6_K. I file Q4 sono più piccoli ma perdono molta più qualità.",
            "Consejo: para los modelos pequeños, prefiere la cuantización Q8_0 o Q6_K. Los archivos Q4 son más pequeños pero pierden bastante más calidad.",
            "Dica: para modelos pequenos, prefira a quantização Q8_0 ou Q6_K. Os ficheiros Q4 são mais pequenos mas perdem bastante mais qualidade.",
            "Tipp: Bei kleinen Modellen lieber die Quantisierung Q8_0 oder Q6_K wählen. Q4-Dateien sind kleiner, verlieren aber deutlich mehr Qualität.",
            "Tipp: kis modelleknél a Q8_0 vagy Q6_K kvantálást válaszd. A Q4 fájlok kisebbek, de érezhetően több minőséget veszítenek.",
        ],
    ),
    (
        "Download without Ollama",
        [
            "Télécharger sans Ollama",
            "Scarica senza Ollama",
            "Descargar sin Ollama",
            "Transferir sem o Ollama",
            "Ohne Ollama herunterladen",
            "Letöltés Ollama nélkül",
        ],
    ),
    (
        "Fetches the GGUF file straight from Hugging Face, in the best quantisation that fits this computer's memory (Q8_0, else Q6_K, else Q4_K_M), and runs it with corbul; Ollama is not needed.",
        [
            "Récupère le fichier GGUF directement sur Hugging Face, dans la meilleure quantification qui tient dans la mémoire de cet ordinateur (Q8_0, sinon Q6_K, sinon Q4_K_M), et le lance avec corbul ; Ollama n'est pas nécessaire.",
            "Scarica il file GGUF direttamente da Hugging Face, nella migliore quantizzazione che entra nella memoria di questo computer (Q8_0, altrimenti Q6_K, altrimenti Q4_K_M), e lo avvia con corbul; Ollama non serve.",
            "Descarga el archivo GGUF directamente de Hugging Face, con la mejor cuantización que cabe en la memoria de este ordenador (Q8_0, si no Q6_K, si no Q4_K_M), y lo ejecuta con corbul; no hace falta Ollama.",
            "Transfere o ficheiro GGUF diretamente do Hugging Face, na melhor quantização que cabe na memória deste computador (Q8_0, senão Q6_K, senão Q4_K_M), e executa-o com o corbul; o Ollama não é necessário.",
            "Lädt die GGUF-Datei direkt von Hugging Face, in der besten Quantisierung, die in den Speicher dieses Computers passt (Q8_0, sonst Q6_K, sonst Q4_K_M), und startet sie mit corbul; Ollama wird nicht gebraucht.",
            "A GGUF fájlt közvetlenül a Hugging Face-ről tölti le, a legjobb olyan kvantálásban, amely elfér ennek a számítógépnek a memóriájában (Q8_0, különben Q6_K, különben Q4_K_M), és a corbullal futtatja; az Ollamára nincs szükség.",
        ],
    ),
];

fn index(lang: Lang) -> Option<usize> {
    match lang {
        Lang::Fr => Some(0),
        Lang::It => Some(1),
        Lang::Es => Some(2),
        Lang::Pt => Some(3),
        Lang::De => Some(4),
        Lang::Hu => Some(5),
        _ => None,
    }
}

/// Texts of the seventeen languages added later: one JSON file each, English text → translation.
/// A text missing from a file is shown in English.
static EXTRA_FILES: &[(Lang, &str)] = &[
    (Lang::Sq, include_str!("../i18n/sq.json")),
    (Lang::Bg, include_str!("../i18n/bg.json")),
    (Lang::Hr, include_str!("../i18n/hr.json")),
    (Lang::Cs, include_str!("../i18n/cs.json")),
    (Lang::El, include_str!("../i18n/el.json")),
    (Lang::Mk, include_str!("../i18n/mk.json")),
    (Lang::Pl, include_str!("../i18n/pl.json")),
    (Lang::Rom, include_str!("../i18n/rom.json")),
    (Lang::Ru, include_str!("../i18n/ru.json")),
    (Lang::Rue, include_str!("../i18n/rue.json")),
    (Lang::Sr, include_str!("../i18n/sr.json")),
    (Lang::Sk, include_str!("../i18n/sk.json")),
    (Lang::Crh, include_str!("../i18n/crh.json")),
    (Lang::Tr, include_str!("../i18n/tr.json")),
    (Lang::Uk, include_str!("../i18n/uk.json")),
    (Lang::Eo, include_str!("../i18n/eo.json")),
    (Lang::La, include_str!("../i18n/la.json")),
    (Lang::Hy, include_str!("../i18n/hy.json")),
    (Lang::Yi, include_str!("../i18n/yi.json")),
];

type ExtraMaps = Vec<(Lang, HashMap<String, String>)>;

fn extra(lang: Lang) -> Option<&'static HashMap<String, String>> {
    static MAPS: OnceLock<ExtraMaps> = OnceLock::new();
    let maps = MAPS.get_or_init(|| {
        EXTRA_FILES
            .iter()
            .map(|(l, json)| {
                let mut m: HashMap<String, String> = serde_json::from_str(json).unwrap_or_default();
                if l.is_rtl() {
                    // egui lays text out left to right: right-to-left texts are put in display order
                    for v in m.values_mut() {
                        *v = visual_order(v);
                    }
                }
                (*l, m)
            })
            .collect()
    });
    maps.iter().find(|(l, _)| *l == lang).map(|(_, m)| m)
}

/// A right-to-left text (Yiddish) rearranged into the order it is drawn in by a left-to-right
/// layout: runs of Hebrew letters are reversed, Latin words and numbers keep their letters and
/// the runs swap places. Each line is treated alone. `{}` stands for a value filled in later and
/// stays whole. This is a plain version of the Unicode bidirectional algorithm, enough for the
/// short labels of an interface; a long paragraph that wraps is still shown in logical order.
pub fn visual_order(text: &str) -> String {
    const SLOT: char = '\u{E000}';
    fn is_rtl(c: char) -> bool {
        matches!(c as u32, 0x0590..=0x05FF | 0xFB1D..=0xFB4F)
    }
    fn is_slot(c: char) -> bool {
        (SLOT..='\u{E0FF}').contains(&c)
    }
    fn is_ltr(c: char) -> bool {
        is_slot(c) || (c.is_alphanumeric() && !is_rtl(c))
    }
    fn mirror(c: char) -> char {
        match c {
            '(' => ')',
            ')' => '(',
            '[' => ']',
            ']' => '[',
            '«' => '»',
            '»' => '«',
            _ => c,
        }
    }
    text.split('\n')
        .map(|line| {
            // `{}` and `[WORD]` are filled in later by exact match: each stays whole, as one
            // left-to-right unit, and comes back unchanged
            let mut tokens: Vec<String> = Vec::new();
            let mut guarded = String::new();
            let mut rest = line;
            while let Some(at) = rest.find(['{', '[']) {
                let tail = &rest[at..];
                let len = if tail.starts_with("{}") {
                    2
                } else {
                    tail.find(']')
                        .filter(|&e| {
                            e > 1
                                && tail[1..e]
                                    .chars()
                                    .all(|c| c.is_ascii_uppercase() || c == '_')
                        })
                        .map_or(0, |e| e + 1)
                };
                guarded.push_str(&rest[..at]);
                if len == 0 {
                    guarded.push_str(&tail[..1]);
                    rest = &tail[1..];
                } else {
                    tokens.push(tail[..len].to_owned());
                    guarded.push(
                        char::from_u32(SLOT as u32 + tokens.len() as u32 - 1).unwrap_or(SLOT),
                    );
                    rest = &tail[len..];
                }
            }
            guarded.push_str(rest);
            let chars: Vec<char> = guarded.chars().collect();
            if !chars.iter().any(|c| is_rtl(*c)) {
                return line.to_owned();
            }
            // a run: (is_ltr, chars); neutral characters join the run of their right-to-left side
            let mut runs: Vec<(bool, Vec<char>)> = Vec::new();
            for (i, &c) in chars.iter().enumerate() {
                let ltr = if is_ltr(c) {
                    true
                } else if is_rtl(c) {
                    false
                } else {
                    // neutral: between two left-to-right characters it stays with them
                    let before = chars[..i].iter().rev().find(|x| is_ltr(**x) || is_rtl(**x));
                    let after = chars[i + 1..].iter().find(|x| is_ltr(**x) || is_rtl(**x));
                    matches!((before, after), (Some(b), Some(a)) if is_ltr(*b) && is_ltr(*a))
                };
                match runs.last_mut() {
                    Some((l, v)) if *l == ltr => v.push(c),
                    _ => runs.push((ltr, vec![c])),
                }
            }
            let mut out = String::new();
            for (ltr, v) in runs.into_iter().rev() {
                if ltr {
                    out.extend(v);
                } else {
                    out.extend(v.into_iter().rev().map(mirror));
                }
            }
            out.chars()
                .map(
                    |c| match tokens.get((c as usize).wrapping_sub(SLOT as usize)) {
                        Some(t) if is_slot(c) => t.clone(),
                        _ => c.to_string(),
                    },
                )
                .collect()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The translation of an English interface text, if there is one for this language.
pub fn lookup(lang: Lang, english: &str) -> Option<&'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static [&'static str; 6]>> = OnceLock::new();
    let map = MAP.get_or_init(|| TABLE.iter().map(|(k, v)| (*k, v)).collect());
    if lang.is_extra() {
        return extra(lang)?
            .get(english)
            .map(String::as_str)
            .filter(|t| !t.trim().is_empty());
    }
    let i = index(lang)?;
    map.get(english).map(|row| row[i])
}

/// The ready-made questions for comparing models, in the given language: Romanian and
/// Hungarian have their own sets; the other languages translate the English set line by line.
pub fn demo_set(lang: Lang) -> String {
    use companion_core::duel;
    match lang {
        Lang::Ro => return duel::demo_set("ro").to_string(),
        Lang::Hu => return duel::demo_set("hu").to_string(),
        Lang::En => return duel::demo_set("en").to_string(),
        _ => {}
    }
    let tr = |en: &str| lookup(lang, en).unwrap_or(en).to_string();
    duel::demo_set("en")
        .lines()
        .map(|line| match line.split_once(" | ") {
            Some((c, q)) => format!("{} | {}", tr(c.trim()), tr(q.trim())),
            None => line.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Texts that colibri itself produces in English (model summaries, reasons, warnings).
/// Row order: ro, fr, it, es, pt, de, hu. `{}` stands for a value that is copied over.
static ENGINE: &[(&str, [&str; 7])] = &[
    (
        "no {} engine for {}/{}",
        [
            "niciun motor {} pentru {}/{}",
            "aucun moteur {} pour {}/{}",
            "nessun motore {} per {}/{}",
            "no hay motor {} para {}/{}",
            "não há motor {} para {}/{}",
            "keine {}-Engine für {}/{}",
            "nincs {} motor ehhez: {}/{}",
        ],
    ),
    (
        "needs {} GB of RAM (dense part {} GB plus the expert cache); this machine has {} GB",
        [
            "are nevoie de {} GB de RAM (partea densă {} GB plus memoria-tampon pentru experți); acest calculator are {} GB",
            "nécessite {} GB de RAM (partie dense {} GB plus le cache des experts) ; cet ordinateur en a {} GB",
            "servono {} GB di RAM (parte densa {} GB più la cache degli esperti); questo computer ne ha {} GB",
            "necesita {} GB de RAM (parte densa {} GB más la caché de expertos); este ordenador tiene {} GB",
            "precisa de {} GB de RAM (parte densa {} GB mais a cache dos especialistas); este computador tem {} GB",
            "braucht {} GB RAM (dichter Teil {} GB plus Experten-Cache); dieser Computer hat {} GB",
            "{} GB RAM kell hozzá (sűrű rész: {} GB, plusz a szakértői gyorsítótár); ennek a gépnek {} GB van",
        ],
    ),
    (
        "needs {} GB free for the download; {} GB free there",
        [
            "are nevoie de {} GB liberi pentru descărcare; acolo sunt liberi {} GB",
            "nécessite {} GB libres pour le téléchargement ; {} GB libres à cet endroit",
            "servono {} GB liberi per il download; lì ce ne sono {} GB liberi",
            "necesita {} GB libres para la descarga; ahí hay {} GB libres",
            "precisa de {} GB livres para a transferência; aí há {} GB livres",
            "braucht {} GB freien Platz für den Download; dort sind {} GB frei",
            "{} GB szabad hely kell a letöltéshez; ott {} GB szabad",
        ],
    ),
    (
        "runs with a small expert cache (needs {} GB, runs best with {} GB)",
        [
            "rulează cu o memorie-tampon mică pentru experți (are nevoie de {} GB, merge cel mai bine cu {} GB)",
            "fonctionne avec un petit cache d'experts (nécessite {} GB, fonctionne mieux avec {} GB)",
            "funziona con una piccola cache degli esperti (servono {} GB, va meglio con {} GB)",
            "funciona con una caché de expertos pequeña (necesita {} GB, rinde mejor con {} GB)",
            "funciona com uma cache de especialistas pequena (precisa de {} GB, funciona melhor com {} GB)",
            "läuft mit kleinem Experten-Cache (braucht {} GB, läuft am besten mit {} GB)",
            "kis szakértői gyorsítótárral fut (kell hozzá {} GB, a legjobb {} GB-tal)",
        ],
    ),
    (
        "the whole model fits in RAM ({} GB)",
        [
            "tot modelul încape în RAM ({} GB)",
            "tout le modèle tient en RAM ({} GB)",
            "l'intero modello sta nella RAM ({} GB)",
            "todo el modelo cabe en la RAM ({} GB)",
            "o modelo inteiro cabe na RAM ({} GB)",
            "das ganze Modell passt in den RAM ({} GB)",
            "az egész modell elfér a RAM-ban ({} GB)",
        ],
    ),
    (
        "dense part {} GB stays in RAM, the experts stream from the SSD (a fast NVMe drive makes it faster)",
        [
            "partea densă de {} GB rămâne în RAM, experții se citesc de pe SSD (un disc NVMe rapid ajută)",
            "la partie dense ({} GB) reste en RAM, les experts sont lus depuis le SSD (un NVMe rapide aide)",
            "la parte densa ({} GB) resta in RAM, gli esperti vengono letti dall'SSD (un NVMe veloce aiuta)",
            "la parte densa ({} GB) se queda en la RAM, los expertos se leen del SSD (un NVMe rápido ayuda)",
            "a parte densa ({} GB) fica na RAM, os especialistas são lidos do SSD (um NVMe rápido ajuda)",
            "der dichte Teil ({} GB) bleibt im RAM, die Experten werden von der SSD gelesen (eine schnelle NVMe hilft)",
            "a sűrű rész ({} GB) a RAM-ban marad, a szakértőket az SSD-ről olvassa (egy gyors NVMe segít)",
        ],
    ),
    (
        "{} is a Windows drive seen from WSL: reading it is many times slower than the Linux disk, and the engine streams the model from it. Keep the model in the Linux home (for example ~/colibri-models).",
        [
            "{} este o unitate Windows văzută din WSL: citirea de pe ea este de multe ori mai lentă decât discul Linux, iar motorul citește modelul de acolo. Ține modelul în folderul personal Linux (de exemplu ~/colibri-models).",
            "{} est un lecteur Windows vu depuis WSL : le lire est bien plus lent que le disque Linux, et le moteur lit le modèle depuis cet endroit. Gardez le modèle dans le dossier personnel Linux (par exemple ~/colibri-models).",
            "{} è un'unità Windows vista da WSL: leggerla è molte volte più lento del disco Linux, e il motore legge il modello da lì. Tieni il modello nella home di Linux (ad esempio ~/colibri-models).",
            "{} es una unidad de Windows vista desde WSL: leerla es muchas veces más lento que el disco de Linux, y el motor lee el modelo desde ahí. Guarda el modelo en la carpeta personal de Linux (por ejemplo ~/colibri-models).",
            "{} é uma unidade do Windows vista a partir do WSL: lê-la é muitas vezes mais lento do que o disco do Linux, e o motor lê o modelo a partir daí. Guarda o modelo na pasta pessoal do Linux (por exemplo ~/colibri-models).",
            "{} ist ein Windows-Laufwerk, von WSL aus gesehen: Lesen davon ist um ein Vielfaches langsamer als die Linux-Festplatte, und die Engine liest das Modell von dort. Behalte das Modell im Linux-Home (zum Beispiel ~/colibri-models).",
            "{} egy Windows-meghajtó WSL-ből nézve: olvasása sokszor lassabb a Linux-lemeznél, a motor pedig onnan olvassa a modellt. Tartsd a modellt a Linux saját mappájában (például ~/colibri-models).",
        ],
    ),
    (
        "Qwen Research License: non-commercial use only",
        [
            "Licență Qwen Research: doar uz necomercial",
            "Licence Qwen Research : usage non commercial uniquement",
            "Licenza Qwen Research: solo uso non commerciale",
            "Licencia Qwen Research: solo uso no comercial",
            "Licença Qwen Research: apenas uso não comercial",
            "Qwen-Research-Lizenz: nur nicht kommerzielle Nutzung",
            "Qwen Research licenc: csak nem kereskedelmi felhasználás",
        ],
    ),
    (
        "text to image (pictures, not chat)",
        [
            "text în imagine (imagini, nu conversație)",
            "texte vers image (images, pas de conversation)",
            "da testo a immagine (immagini, non chat)",
            "texto a imagen (imágenes, no chat)",
            "texto para imagem (imagens, não conversa)",
            "Text-zu-Bild (Bilder, kein Chat)",
            "szövegből kép (képek, nem csevegés)",
        ],
    ),
    (
        "pruned DeepSeek V4 Flash (132 of 256 experts), official fp4/fp8 weights",
        [
            "DeepSeek V4 Flash redus (132 din 256 de experți), ponderi oficiale fp4/fp8",
            "DeepSeek V4 Flash élagué (132 experts sur 256), poids officiels fp4/fp8",
            "DeepSeek V4 Flash sfoltito (132 esperti su 256), pesi ufficiali fp4/fp8",
            "DeepSeek V4 Flash podado (132 de 256 expertos), pesos oficiales fp4/fp8",
            "DeepSeek V4 Flash podado (132 de 256 especialistas), pesos oficiais fp4/fp8",
            "beschnittenes DeepSeek V4 Flash (132 von 256 Experten), offizielle fp4/fp8-Gewichte",
            "megtisztított DeepSeek V4 Flash (256 szakértőből 132), hivatalos fp4/fp8 súlyok",
        ],
    ),
    (
        "284B, official checkpoint, no conversion",
        [
            "284B, punct de control oficial, fără conversie",
            "284B, checkpoint officiel, sans conversion",
            "284B, checkpoint ufficiale, senza conversione",
            "284B, checkpoint oficial, sin conversión",
            "284B, checkpoint oficial, sem conversão",
            "284B, offizieller Checkpoint, ohne Konvertierung",
            "284B, hivatalos checkpoint, átalakítás nélkül",
        ],
    ),
    (
        "{} with vision and tools, official checkpoint",
        [
            "{} cu viziune și instrumente, punct de control oficial",
            "{} avec vision et outils, checkpoint officiel",
            "{} con visione e strumenti, checkpoint ufficiale",
            "{} con visión y herramientas, checkpoint oficial",
            "{} com visão e ferramentas, checkpoint oficial",
            "{} mit Bildverständnis und Werkzeugen, offizieller Checkpoint",
            "{} látással és eszközökkel, hivatalos checkpoint",
        ],
    ),
    (
        "125B + 51B n-gram, official FP8 checkpoint (pinned revision)",
        [
            "125B + 51B n-gram, punct de control oficial FP8 (revizie fixată)",
            "125B + 51B n-gram, checkpoint officiel FP8 (révision figée)",
            "125B + 51B n-gram, checkpoint ufficiale FP8 (revisione fissata)",
            "125B + 51B n-gram, checkpoint oficial FP8 (revisión fijada)",
            "125B + 51B n-gram, checkpoint oficial FP8 (revisão fixada)",
            "125B + 51B n-Gramm, offizieller FP8-Checkpoint (festgelegte Revision)",
            "125B + 51B n-gram, hivatalos FP8 checkpoint (rögzített revízió)",
        ],
    ),
    (
        "744B, int4-gs64, no MTP head (no speculative decoding)",
        [
            "744B, int4-gs64, fără cap MTP (fără decodare speculativă)",
            "744B, int4-gs64, sans tête MTP (sans décodage spéculatif)",
            "744B, int4-gs64, senza testa MTP (senza decodifica speculativa)",
            "744B, int4-gs64, sin cabeza MTP (sin decodificación especulativa)",
            "744B, int4-gs64, sem cabeça MTP (sem descodificação especulativa)",
            "744B, int4-gs64, ohne MTP-Kopf (ohne spekulatives Decoding)",
            "744B, int4-gs64, MTP-fej nélkül (spekulatív dekódolás nélkül)",
        ],
    ),
    (
        "744B, the reference model; int4-gs64 with the int8 MTP head",
        [
            "744B, modelul de referință; int4-gs64 cu capul MTP int8",
            "744B, le modèle de référence ; int4-gs64 avec tête MTP int8",
            "744B, il modello di riferimento; int4-gs64 con testa MTP int8",
            "744B, el modelo de referencia; int4-gs64 con cabeza MTP int8",
            "744B, o modelo de referência; int4-gs64 com cabeça MTP int8",
            "744B, das Referenzmodell; int4-gs64 mit int8-MTP-Kopf",
            "744B, a referenciamodell; int4-gs64 int8 MTP-fejjel",
        ],
    ),
    (
        "975B, int4 experts with bf16 dense weights",
        [
            "975B, experți int4 cu ponderi dense bf16",
            "975B, experts int4 avec poids denses bf16",
            "975B, esperti int4 con pesi densi bf16",
            "975B, expertos int4 con pesos densos bf16",
            "975B, especialistas int4 com pesos densos bf16",
            "975B, int4-Experten mit dichten bf16-Gewichten",
            "975B, int4 szakértők bf16 sűrű súlyokkal",
        ],
    ),
    (
        "2.8T, original checkpoint with native MXFP4 experts",
        [
            "2.8T, punct de control original cu experți MXFP4 nativi",
            "2.8T, checkpoint original avec experts MXFP4 natifs",
            "2.8T, checkpoint originale con esperti MXFP4 nativi",
            "2.8T, checkpoint original con expertos MXFP4 nativos",
            "2.8T, checkpoint original com especialistas MXFP4 nativos",
            "2.8T, originaler Checkpoint mit nativen MXFP4-Experten",
            "2.8T, eredeti checkpoint natív MXFP4 szakértőkkel",
        ],
    ),
    (
        "not started: {}",
        [
            "nu a pornit: {}",
            "non démarrée : {}",
            "non avviata: {}",
            "no se inició: {}",
            "não iniciada: {}",
            "nicht gestartet: {}",
            "nem indult el: {}",
        ],
    ),
    (
        "stopped by the person",
        [
            "oprită de persoană",
            "arrêtée par la personne",
            "fermata dalla persona",
            "detenida por la persona",
            "parada pela pessoa",
            "von der Person gestoppt",
            "a felhasználó leállította",
        ],
    ),
    (
        "step {}/{}: fetch {}",
        [
            "pasul {}/{}: preia {}",
            "étape {}/{} : récupérer {}",
            "passo {}/{}: scarica {}",
            "paso {}/{}: obtener {}",
            "passo {}/{}: obter {}",
            "Schritt {}/{}: {} abrufen",
            "{}/{}. lépés: letöltés: {}",
        ],
    ),
    (
        "step {}/{}: read folder {}",
        [
            "pasul {}/{}: citește dosarul {}",
            "étape {}/{} : lire le dossier {}",
            "passo {}/{}: leggi la cartella {}",
            "paso {}/{}: leer la carpeta {}",
            "passo {}/{}: ler a pasta {}",
            "Schritt {}/{}: Ordner {} lesen",
            "{}/{}. lépés: mappa olvasása: {}",
        ],
    ),
    (
        "step {}/{}: read file {}",
        [
            "pasul {}/{}: citește fișierul {}",
            "étape {}/{} : lire le fichier {}",
            "passo {}/{}: leggi il file {}",
            "paso {}/{}: leer el archivo {}",
            "passo {}/{}: ler o ficheiro {}",
            "Schritt {}/{}: Datei {} lesen",
            "{}/{}. lépés: fájl olvasása: {}",
        ],
    ),
    (
        "step {}/{}: repository file {}",
        [
            "pasul {}/{}: fișier din depozit {}",
            "étape {}/{} : fichier du dépôt {}",
            "passo {}/{}: file del repository {}",
            "paso {}/{}: archivo del repositorio {}",
            "passo {}/{}: ficheiro do repositório {}",
            "Schritt {}/{}: Repository-Datei {}",
            "{}/{}. lépés: tárolófájl: {}",
        ],
    ),
    (
        "step {}/{}: ask the model: {}",
        [
            "pasul {}/{}: întreabă modelul: {}",
            "étape {}/{} : demander au modèle : {}",
            "passo {}/{}: chiedi al modello: {}",
            "paso {}/{}: preguntar al modelo: {}",
            "passo {}/{}: perguntar ao modelo: {}",
            "Schritt {}/{}: Modell fragen: {}",
            "{}/{}. lépés: kérdés a modellhez: {}",
        ],
    ),
    (
        "step {}/{}: save as {}",
        [
            "pasul {}/{}: salvează ca {}",
            "étape {}/{} : enregistrer sous {}",
            "passo {}/{}: salva come {}",
            "paso {}/{}: guardar como {}",
            "passo {}/{}: guardar como {}",
            "Schritt {}/{}: speichern als {}",
            "{}/{}. lépés: mentés ezen a néven: {}",
        ],
    ),
    (
        "step {}/{}: send to {}",
        [
            "pasul {}/{}: trimite la {}",
            "étape {}/{} : envoyer à {}",
            "passo {}/{}: invia a {}",
            "paso {}/{}: enviar a {}",
            "passo {}/{}: enviar para {}",
            "Schritt {}/{}: senden an {}",
            "{}/{}. lépés: küldés ide: {}",
        ],
    ),
    (
        "step {}/{}: show the result",
        [
            "pasul {}/{}: arată rezultatul",
            "étape {}/{} : afficher le résultat",
            "passo {}/{}: mostra il risultato",
            "paso {}/{}: mostrar el resultado",
            "passo {}/{}: mostrar o resultado",
            "Schritt {}/{}: Ergebnis anzeigen",
            "{}/{}. lépés: az eredmény megjelenítése",
        ],
    ),
    (
        "step {} failed: {}",
        [
            "pasul {} a eșuat: {}",
            "l'étape {} a échoué : {}",
            "il passo {} è fallito: {}",
            "el paso {} falló: {}",
            "o passo {} falhou: {}",
            "Schritt {} ist fehlgeschlagen: {}",
            "a(z) {}. lépés nem sikerült: {}",
        ],
    ),
    (
        "the limit of {} model calls is reached",
        [
            "limita de {} apeluri către model a fost atinsă",
            "la limite de {} appels au modèle est atteinte",
            "il limite di {} chiamate al modello è stato raggiunto",
            "se alcanzó el límite de {} llamadas al modelo",
            "o limite de {} chamadas ao modelo foi atingido",
            "das Limit von {} Modellaufrufen ist erreicht",
            "elérte a(z) {} modellhívásos korlátot",
        ],
    ),
    (
        "the model answered nothing",
        [
            "modelul nu a răspuns nimic",
            "le modèle n'a rien répondu",
            "il modello non ha risposto nulla",
            "el modelo no respondió nada",
            "o modelo não respondeu nada",
            "das Modell hat nichts geantwortet",
            "a modell nem válaszolt semmit",
        ],
    ),
    (
        "model call failed: {}",
        [
            "apelul către model a eșuat: {}",
            "l'appel au modèle a échoué : {}",
            "la chiamata al modello è fallita: {}",
            "la llamada al modelo falló: {}",
            "a chamada ao modelo falhou: {}",
            "Modellaufruf fehlgeschlagen: {}",
            "a modellhívás nem sikerült: {}",
        ],
    ),
    (
        "the model did not answer after {} retries",
        [
            "modelul nu a răspuns după {} reîncercări",
            "le modèle n'a pas répondu après {} nouvelles tentatives",
            "il modello non ha risposto dopo {} tentativi",
            "el modelo no respondió tras {} reintentos",
            "o modelo não respondeu após {} novas tentativas",
            "das Modell hat nach {} Wiederholungen nicht geantwortet",
            "a modell {} újrapróbálkozás után sem válaszolt",
        ],
    ),
    (
        "retry {}/{}",
        [
            "reîncercare {}/{}",
            "nouvelle tentative {}/{}",
            "nuovo tentativo {}/{}",
            "reintento {}/{}",
            "nova tentativa {}/{}",
            "Wiederholung {}/{}",
            "újrapróbálkozás {}/{}",
        ],
    ),
    (
        "not a usable file name: {}",
        [
            "nu e un nume de fișier utilizabil: {}",
            "nom de fichier inutilisable : {}",
            "nome di file non utilizzabile: {}",
            "nombre de archivo no utilizable: {}",
            "nome de ficheiro não utilizável: {}",
            "kein verwendbarer Dateiname: {}",
            "nem használható fájlnév: {}",
        ],
    ),
    (
        "saved: {}",
        [
            "salvat: {}",
            "enregistré : {}",
            "salvato: {}",
            "guardado: {}",
            "guardado: {}",
            "gespeichert: {}",
            "mentve: {}",
        ],
    ),
    (
        "sending is never done without a person present; run this by hand",
        [
            "nu se trimite nimic fără o persoană de față; rulează asta manual",
            "l'envoi ne se fait jamais sans personne présente ; lancez ceci à la main",
            "l'invio non avviene mai senza una persona presente; avvialo a mano",
            "nunca se envía nada sin una persona presente; ejecútalo a mano",
            "nunca se envia nada sem uma pessoa presente; execute isto manualmente",
            "Gesendet wird nie ohne anwesende Person; starte das von Hand",
            "küldés soha nem történik jelenlévő személy nélkül; futtasd ezt kézzel",
        ],
    ),
    (
        "the address is not allowed: {}",
        [
            "adresa nu este permisă: {}",
            "l'adresse n'est pas autorisée : {}",
            "l'indirizzo non è consentito: {}",
            "la dirección no está permitida: {}",
            "o endereço não é permitido: {}",
            "die Adresse ist nicht erlaubt: {}",
            "a cím nem engedélyezett: {}",
        ],
    ),
    (
        "not sent: the person said no",
        [
            "netrimis: persoana a spus nu",
            "non envoyé : la personne a refusé",
            "non inviato: la persona ha detto no",
            "no enviado: la persona dijo que no",
            "não enviado: a pessoa disse não",
            "nicht gesendet: Die Person hat abgelehnt",
            "nem lett elküldve: a felhasználó nemet mondott",
        ],
    ),
    (
        "done",
        [
            "gata",
            "terminé",
            "fatto",
            "hecho",
            "concluído",
            "fertig",
            "kész",
        ],
    ),
    (
        "the automation has no name",
        [
            "automatizarea nu are nume",
            "l'automatisation n'a pas de nom",
            "l'automazione non ha un nome",
            "la automatización no tiene nombre",
            "a automação não tem nome",
            "die Automatisierung hat keinen Namen",
            "az automatizálásnak nincs neve",
        ],
    ),
    (
        "the automation has no steps",
        [
            "automatizarea nu are pași",
            "l'automatisation n'a aucune étape",
            "l'automazione non ha passaggi",
            "la automatización no tiene pasos",
            "a automação não tem passos",
            "die Automatisierung hat keine Schritte",
            "az automatizálásnak nincsenek lépései",
        ],
    ),
    (
        "at most {} steps",
        [
            "cel mult {} pași",
            "au plus {} étapes",
            "al massimo {} passaggi",
            "como máximo {} pasos",
            "no máximo {} passos",
            "höchstens {} Schritte",
            "legfeljebb {} lépés",
        ],
    ),
    (
        "at most {} model calls",
        [
            "cel mult {} apeluri către model",
            "au plus {} appels au modèle",
            "al massimo {} chiamate al modello",
            "como máximo {} llamadas al modelo",
            "no máximo {} chamadas ao modelo",
            "höchstens {} Modellaufrufe",
            "legfeljebb {} modellhívás",
        ],
    ),
    (
        "step {}: no path",
        [
            "pasul {}: nicio cale",
            "étape {} : aucun chemin",
            "passo {}: nessun percorso",
            "paso {}: ninguna ruta",
            "passo {}: nenhum caminho",
            "Schritt {}: kein Pfad",
            "{}. lépés: nincs útvonal",
        ],
    ),
    (
        "step {}: empty question",
        [
            "pasul {}: întrebare goală",
            "étape {} : question vide",
            "passo {}: domanda vuota",
            "paso {}: pregunta vacía",
            "passo {}: pergunta vazia",
            "Schritt {}: leere Frage",
            "{}. lépés: üres kérdés",
        ],
    ),
    (
        "step {}: not a usable file name",
        [
            "pasul {}: nu e un nume de fișier utilizabil",
            "étape {} : nom de fichier inutilisable",
            "passo {}: nome di file non utilizzabile",
            "paso {}: nombre de archivo no utilizable",
            "passo {}: nome de ficheiro não utilizável",
            "Schritt {}: kein verwendbarer Dateiname",
            "{}. lépés: nem használható fájlnév",
        ],
    ),
    (
        "The capture holds no routing rows: this engine may not write them, or the run was too short.",
        [
            "Înregistrarea nu conține rânduri de rutare: este posibil ca acest motor să nu le scrie sau rularea a fost prea scurtă.",
            "L'enregistrement ne contient aucune ligne de routage : ce moteur ne les écrit peut-être pas, ou l'exécution était trop courte.",
            "La registrazione non contiene righe di instradamento: questo motore potrebbe non scriverle, o l'esecuzione era troppo breve.",
            "La grabación no contiene filas de enrutamiento: puede que este motor no las escriba, o que la ejecución fuera demasiado corta.",
            "A gravação não contém linhas de encaminhamento: este motor pode não as escrever, ou a execução foi demasiado curta.",
            "Die Aufzeichnung enthält keine Routing-Zeilen: Diese Engine schreibt sie vielleicht nicht, oder der Lauf war zu kurz.",
            "A rögzítés nem tartalmaz útválasztási sorokat: lehet, hogy ez a motor nem írja ki őket, vagy túl rövid volt a futás.",
        ],
    ),
    (
        "Only {} tokens were captured (at least 200 are needed): treat every number below as indicative.",
        [
            "S-au înregistrat doar {} jetoane (sunt necesare cel puțin 200): consideră fiecare număr de mai jos orientativ.",
            "Seulement {} jetons ont été enregistrés (il en faut au moins 200) : considère chaque chiffre ci-dessous comme indicatif.",
            "Sono stati registrati solo {} token (ne servono almeno 200): considera ogni numero qui sotto indicativo.",
            "Solo se grabaron {} tokens (hacen falta al menos 200): considera cada número de abajo como orientativo.",
            "Foram gravados apenas {} tokens (são precisos pelo menos 200): considera cada número abaixo como indicativo.",
            "Nur {} Token wurden aufgezeichnet (mindestens 200 sind nötig): Betrachte jede Zahl unten als Richtwert.",
            "Csak {} tokent rögzítettünk (legalább 200 kell): minden alábbi számot tekints tájékoztató jellegűnek.",
        ],
    ),
    (
        "The capture was longer than the size limit: only its start was analysed.",
        [
            "Înregistrarea a depășit limita de mărime: s-a analizat doar începutul ei.",
            "L'enregistrement dépassait la limite de taille : seul son début a été analysé.",
            "La registrazione superava il limite di dimensione: è stato analizzato solo l'inizio.",
            "La grabación superó el límite de tamaño: solo se analizó su comienzo.",
            "A gravação excedeu o limite de tamanho: só o início foi analisado.",
            "Die Aufzeichnung war länger als das Größenlimit: Nur ihr Anfang wurde ausgewertet.",
            "A rögzítés meghaladta a méretkorlátot: csak az elejét elemeztük.",
        ],
    ),
    (
        "Pinning the most used experts would serve {} of loads from a 10% cache against {} for plain LRU: the learning cache (PIN) is worth using.",
        [
            "Fixarea celor mai folosiți experți ar servi {} din încărcări dintr-un cache de 10%, față de {} pentru LRU simplu: merită folosit cache-ul care învață (PIN).",
            "Fixer les experts les plus utilisés servirait {} des chargements depuis un cache de 10 %, contre {} pour un simple LRU : le cache qui apprend (PIN) vaut la peine.",
            "Fissare gli esperti più usati servirebbe {} dei caricamenti da una cache del 10%, contro {} del semplice LRU: la cache che impara (PIN) vale la pena.",
            "Fijar los expertos más usados serviría {} de las cargas desde una caché del 10%, frente a {} del LRU simple: merece la pena usar la caché que aprende (PIN).",
            "Fixar os especialistas mais usados serviria {} dos carregamentos a partir de uma cache de 10%, contra {} do LRU simples: vale a pena usar a cache que aprende (PIN).",
            "Das Festhalten der meistgenutzten Experten würde {} der Ladevorgänge aus einem 10-%-Cache bedienen, gegenüber {} beim einfachen LRU: Der lernende Cache (PIN) lohnt sich.",
            "A leggyakrabban használt szakértők rögzítése a betöltések {}-át szolgálná ki 10%-os gyorsítótárból, szemben az egyszerű LRU {}-ával: érdemes a tanuló gyorsítótárat (PIN) használni.",
        ],
    ),
    (
        "LRU already serves {} of loads from a 10% cache and pinning adds little ({}): the cache policy is not the bottleneck.",
        [
            "LRU servește deja {} din încărcări dintr-un cache de 10%, iar fixarea adaugă puțin ({}): politica cache-ului nu este blocajul.",
            "Le LRU sert déjà {} des chargements depuis un cache de 10 % et la fixation apporte peu ({}) : la politique de cache n'est pas le goulot.",
            "L'LRU serve già {} dei caricamenti da una cache del 10% e il fissaggio aggiunge poco ({}): la politica di cache non è il collo di bottiglia.",
            "El LRU ya sirve {} de las cargas desde una caché del 10% y fijar aporta poco ({}): la política de caché no es el cuello de botella.",
            "O LRU já serve {} dos carregamentos a partir de uma cache de 10% e fixar acrescenta pouco ({}): a política de cache não é o estrangulamento.",
            "LRU bedient bereits {} der Ladevorgänge aus einem 10-%-Cache, und Festhalten bringt wenig ({}): Die Cache-Strategie ist nicht der Engpass.",
            "Az LRU már a betöltések {}-át kiszolgálja 10%-os gyorsítótárból, a rögzítés keveset ad ({}): nem a gyorsítótár-szabály a szűk keresztmetszet.",
        ],
    ),
    (
        "Even the best of those leaves {} points to the theoretical ceiling at a 10% cache: a smarter policy or prefetching could still gain, but the ceiling cannot be reached.",
        [
            "Chiar și cea mai bună lasă {} puncte până la limita teoretică la un cache de 10%: o politică mai isteață sau încărcarea anticipată ar mai putea câștiga, dar limita nu poate fi atinsă.",
            "Même la meilleure laisse {} points avant le plafond théorique avec un cache de 10 % : une politique plus fine ou le préchargement pourrait encore gagner, mais le plafond est inatteignable.",
            "Anche la migliore lascia {} punti dal limite teorico con una cache del 10%: una politica più intelligente o il precaricamento potrebbe ancora guadagnare, ma il limite non è raggiungibile.",
            "Incluso la mejor deja {} puntos hasta el techo teórico con una caché del 10%: una política más lista o la precarga aún podrían ganar, pero el techo es inalcanzable.",
            "Mesmo a melhor deixa {} pontos até ao teto teórico com uma cache de 10%: uma política mais inteligente ou a pré-carga ainda poderiam ganhar, mas o teto não pode ser atingido.",
            "Selbst die beste lässt {} Punkte bis zur theoretischen Obergrenze bei einem 10-%-Cache: Eine klügere Strategie oder Vorabladen könnte noch etwas bringen, aber die Obergrenze ist nicht erreichbar.",
            "Még a legjobb is {} százalékpontra marad az elméleti felső határtól 10%-os gyorsítótárnál: okosabb szabállyal vagy előtöltéssel még nyerhetnél, de a határt nem lehet elérni.",
        ],
    ),
    (
        "Layers are correlated: a next-layer predictor would have {} of loads ready in time against {} from popularity alone, so cross-layer prefetching can pay off: colibri already has it (PILOT, or COUPLE with a table built from this capture by c/tools/route_pairs.py).",
        [
            "Straturile sunt corelate: un predictor al stratului următor ar avea {} din încărcări gata la timp, față de {} doar din popularitate, deci încărcarea anticipată între straturi poate merita: colibri o are deja (PILOT, sau COUPLE cu un tabel construit din această înregistrare cu c/tools/route_pairs.py).",
            "Les couches sont corrélées : un prédicteur de la couche suivante aurait {} des chargements prêts à temps contre {} avec la seule popularité, donc le préchargement entre couches peut payer : colibri l'a déjà (PILOT, ou COUPLE avec une table construite à partir de cet enregistrement par c/tools/route_pairs.py).",
            "I livelli sono correlati: un predittore del livello successivo avrebbe {} dei caricamenti pronti in tempo contro {} con la sola popolarità, quindi il precaricamento tra livelli può convenire: colibri ce l'ha già (PILOT, o COUPLE con una tabella costruita da questa registrazione con c/tools/route_pairs.py).",
            "Las capas están correlacionadas: un predictor de la capa siguiente tendría {} de las cargas listas a tiempo frente a {} solo por popularidad, así que la precarga entre capas puede compensar: colibri ya la tiene (PILOT, o COUPLE con una tabla creada a partir de esta grabación con c/tools/route_pairs.py).",
            "As camadas estão correlacionadas: um preditor da camada seguinte teria {} dos carregamentos prontos a tempo contra {} só por popularidade, por isso a pré-carga entre camadas pode compensar: o colibri já a tem (PILOT, ou COUPLE com uma tabela criada a partir desta gravação com c/tools/route_pairs.py).",
            "Die Schichten sind korreliert: Ein Vorhersager für die nächste Schicht hätte {} der Ladevorgänge rechtzeitig bereit, gegenüber {} allein nach Beliebtheit, daher kann Vorabladen über Schichten hinweg sich lohnen: colibri hat das bereits (PILOT, oder COUPLE mit einer aus dieser Aufzeichnung erzeugten Tabelle per c/tools/route_pairs.py).",
            "A rétegek korrelálnak: a következő réteg előrejelzője a betöltések {}-át időben készen tartaná, szemben a csak népszerűség alapú {}-kal, így a rétegek közötti előtöltés megtérülhet: a colibri már tudja (PILOT, vagy COUPLE a c/tools/route_pairs.py-vel ebből a rögzítésből készített táblával).",
        ],
    ),
    (
        "Little correlation between layers was found ({} against {} from popularity alone): prefetching by prediction (PILOT, COUPLE) would not help much.",
        [
            "S-a găsit puțină corelație între straturi ({} față de {} doar din popularitate): încărcarea anticipată prin predicție (PILOT, COUPLE) nu ar ajuta prea mult.",
            "Peu de corrélation entre les couches ({} contre {} avec la seule popularité) : le préchargement par prédiction (PILOT, COUPLE) n'aiderait pas beaucoup.",
            "Poca correlazione tra i livelli ({} contro {} con la sola popolarità): il precaricamento per previsione (PILOT, COUPLE) non aiuterebbe molto.",
            "Poca correlación entre capas ({} frente a {} solo por popularidad): la precarga por predicción (PILOT, COUPLE) no ayudaría mucho.",
            "Pouca correlação entre camadas ({} contra {} só por popularidade): a pré-carga por previsão (PILOT, COUPLE) não ajudaria muito.",
            "Zwischen den Schichten wurde wenig Korrelation gefunden ({} gegenüber {} allein nach Beliebtheit): Vorabladen per Vorhersage (PILOT, COUPLE) würde nicht viel helfen.",
            "Kevés korrelációt találtunk a rétegek között ({} a csak népszerűség alapú {} ellenében): az előrejelzéses előtöltés (PILOT, COUPLE) nem sokat segítene.",
        ],
    ),
    (
        "Verifying {} drafted tokens per pass at {} acceptance would cut expert loads per token from {} to {}: speculative decoding could pay off.",
        [
            "Verificarea a {} jetoane schițate per trecere, la {} acceptare, ar reduce încărcările de experți per jeton de la {} la {}: decodarea speculativă ar putea merita.",
            "Vérifier {} jetons proposés par passe avec {} d'acceptation réduirait les chargements d'experts par jeton de {} à {} : le décodage spéculatif pourrait payer.",
            "Verificare {} token proposti per passaggio con {} di accettazione ridurrebbe i caricamenti di esperti per token da {} a {}: la decodifica speculativa potrebbe convenire.",
            "Verificar {} tokens propuestos por pasada con {} de aceptación reduciría las cargas de expertos por token de {} a {}: la decodificación especulativa podría compensar.",
            "Verificar {} tokens propostos por passagem com {} de aceitação reduziria os carregamentos de especialistas por token de {} para {}: a descodificação especulativa poderia compensar.",
            "Das Prüfen von {} vorgeschlagenen Token pro Durchgang bei {} Akzeptanz würde die Experten-Ladevorgänge pro Token von {} auf {} senken: Spekulatives Decodieren könnte sich lohnen.",
            "{} javasolt token ellenőrzése menetenként {} elfogadás mellett a tokenenkénti szakértő-betöltéseket {}-ról {}-ra csökkentené: a spekulatív dekódolás megérhetné.",
        ],
    ),
    (
        "Verifying several drafted tokens per pass would not reduce expert loads on this capture: speculative decoding is not a gain for the drive.",
        [
            "Verificarea mai multor jetoane schițate per trecere nu ar reduce încărcările de experți în această înregistrare: decodarea speculativă nu aduce câștig pentru disc.",
            "Vérifier plusieurs jetons proposés par passe ne réduirait pas les chargements d'experts sur cet enregistrement : le décodage spéculatif n'apporte rien pour le disque.",
            "Verificare più token proposti per passaggio non ridurrebbe i caricamenti di esperti in questa registrazione: la decodifica speculativa non porta vantaggi al disco.",
            "Verificar varios tokens propuestos por pasada no reduciría las cargas de expertos en esta grabación: la decodificación especulativa no supone ganancia para el disco.",
            "Verificar vários tokens propostos por passagem não reduziria os carregamentos de especialistas nesta gravação: a descodificação especulativa não traz ganho para o disco.",
            "Das Prüfen mehrerer vorgeschlagener Token pro Durchgang würde die Experten-Ladevorgänge in dieser Aufzeichnung nicht senken: Spekulatives Decodieren bringt dem Laufwerk keinen Gewinn.",
            "Több javasolt token ellenőrzése menetenként nem csökkentené a szakértő-betöltéseket ebben a rögzítésben: a spekulatív dekódolás nem nyereség a meghajtónak.",
        ],
    ),
    (
        "These are cost models over your own routing, not speed measurements.",
        [
            "Acestea sunt modele de cost aplicate rutării tale, nu măsurători de viteză.",
            "Ce sont des modèles de coût appliqués à ton propre routage, pas des mesures de vitesse.",
            "Sono modelli di costo applicati al tuo instradamento, non misurazioni di velocità.",
            "Son modelos de coste sobre tu propio enrutamiento, no mediciones de velocidad.",
            "São modelos de custo sobre o teu próprio encaminhamento, não medições de velocidade.",
            "Das sind Kostenmodelle über dein eigenes Routing, keine Geschwindigkeitsmessungen.",
            "Ezek költségmodellek a saját útválasztásodon, nem sebességmérések.",
        ],
    ),
    (
        "The capture uses expert {} but {} experts per layer were given: {} were assumed instead.",
        [
            "Înregistrarea folosește expertul {}, dar s-au indicat {} experți per strat: s-au presupus {}.",
            "L'enregistrement utilise l'expert {} mais {} experts par couche ont été indiqués : {} ont été supposés à la place.",
            "La registrazione usa l'esperto {} ma erano indicati {} esperti per livello: ne sono stati presunti {}.",
            "La grabación usa el experto {} pero se indicaron {} expertos por capa: se supusieron {}.",
            "A gravação usa o especialista {} mas foram indicados {} especialistas por camada: foram assumidos {}.",
            "Die Aufzeichnung nutzt Experte {}, aber es wurden {} Experten pro Schicht angegeben: Stattdessen wurden {} angenommen.",
            "A rögzítés a(z) {}. szakértőt használja, de rétegenként {} szakértőt adtak meg: helyette {}-et feltételeztünk.",
        ],
    ),
    (
        "{} line(s) were not valid routing rows and were ignored.",
        [
            "{} rând(uri) nu erau rânduri de rutare valide și au fost ignorate.",
            "{} ligne(s) n'étaient pas des lignes de routage valides et ont été ignorées.",
            "{} riga/righe non erano righe di instradamento valide e sono state ignorate.",
            "{} fila(s) no eran filas de enrutamiento válidas y se ignoraron.",
            "{} linha(s) não eram linhas de encaminhamento válidas e foram ignoradas.",
            "{} Zeile(n) waren keine gültigen Routing-Zeilen und wurden ignoriert.",
            "{} sor nem volt érvényes útválasztási sor, ezeket figyelmen kívül hagytuk.",
        ],
    ),
    (
        "Only the first {} of {} tokens were analysed.",
        [
            "S-au analizat doar primele {} din {} de jetoane.",
            "Seuls les {} premiers des {} jetons ont été analysés.",
            "Sono stati analizzati solo i primi {} dei {} token.",
            "Solo se analizaron los primeros {} de {} tokens.",
            "Apenas os primeiros {} dos {} tokens foram analisados.",
            "Nur die ersten {} von {} Token wurden ausgewertet.",
            "Csak az első {} tokent elemeztük a(z) {} közül.",
        ],
    ),
    (
        "The model did not stop, so the search was not started.",
        [
            "Modelul nu s-a oprit, deci căutarea nu a pornit.",
            "Le modèle ne s'est pas arrêté, la recherche n'a donc pas démarré.",
            "Il modello non si è fermato, quindi la ricerca non è partita.",
            "El modelo no se detuvo, así que la búsqueda no se inició.",
            "O modelo não parou, por isso a pesquisa não foi iniciada.",
            "Das Modell wurde nicht gestoppt, daher wurde die Suche nicht gestartet.",
            "A modell nem állt le, ezért a keresés nem indult el.",
        ],
    ),
    (
        "The settings search stopped unexpectedly; the model was started again.",
        [
            "Căutarea de setări s-a oprit neașteptat; modelul a fost pornit din nou.",
            "La recherche de réglages s'est arrêtée de façon inattendue ; le modèle a été redémarré.",
            "La ricerca delle impostazioni si è interrotta in modo imprevisto; il modello è stato riavviato.",
            "La búsqueda de ajustes se detuvo de forma inesperada; el modelo se volvió a iniciar.",
            "A pesquisa de definições parou inesperadamente; o modelo foi iniciado de novo.",
            "Die Einstellungssuche wurde unerwartet beendet; das Modell wurde neu gestartet.",
            "A beállításkeresés váratlanul leállt; a modellt újraindítottuk.",
        ],
    ),
    (
        "Could not restore the context length: {}",
        [
            "Lungimea contextului nu a putut fi restabilită: {}",
            "Impossible de rétablir la longueur du contexte : {}",
            "Impossibile ripristinare la lunghezza del contesto: {}",
            "No se pudo restaurar la longitud del contexto: {}",
            "Não foi possível repor o comprimento do contexto: {}",
            "Die Kontextlänge konnte nicht wiederhergestellt werden: {}",
            "A környezet hosszát nem sikerült visszaállítani: {}",
        ],
    ),
];

/// Splits `text` along the `{}` slots of `template`; `None` when it does not match.
fn capture<'a>(template: &str, text: &'a str) -> Option<Vec<&'a str>> {
    let parts: Vec<&str> = template.split("{}").collect();
    let mut rest = text.strip_prefix(parts[0])?;
    let mut values = Vec::new();
    for (i, lit) in parts.iter().enumerate().skip(1) {
        let end = if i == parts.len() - 1 {
            if lit.is_empty() {
                rest.len()
            } else {
                rest.strip_suffix(lit).map(|r| r.len())?
            }
        } else {
            rest.find(lit)?
        };
        values.push(&rest[..end]);
        rest = &rest[end + lit.len()..];
    }
    rest.is_empty().then_some(values)
}

/// A text from colibri, in the interface language when it is a known one; otherwise unchanged.
pub fn engine_text(lang: Lang, text: &str) -> String {
    if lang.is_extra() {
        let Some(map) = extra(lang) else {
            return text.to_owned();
        };
        for (template, _) in ENGINE {
            if let Some(values) = capture(template, text) {
                let Some(row) = map.get(*template).filter(|r| !r.trim().is_empty()) else {
                    return text.to_owned();
                };
                let mut out = String::new();
                let mut values = values.into_iter();
                for (i, piece) in row.split("{}").enumerate() {
                    if i > 0 {
                        out.push_str(values.next().unwrap_or(""));
                    }
                    out.push_str(piece);
                }
                return out;
            }
        }
        return text.to_owned();
    }
    let col = match lang {
        Lang::En => return text.to_owned(),
        Lang::Ro => 0,
        Lang::Fr => 1,
        Lang::It => 2,
        Lang::Es => 3,
        Lang::Pt => 4,
        Lang::De => 5,
        Lang::Hu => 6,
        _ => return text.to_owned(),
    };
    for (template, rows) in ENGINE {
        if let Some(values) = capture(template, text) {
            let mut out = String::new();
            let mut values = values.into_iter();
            for (i, piece) in rows[col].split("{}").enumerate() {
                if i > 0 {
                    out.push_str(values.next().unwrap_or(""));
                }
                out.push_str(piece);
            }
            return out;
        }
    }
    text.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_complete_and_keep_their_structure() {
        for (key, row) in TABLE {
            for text in row {
                assert!(!text.trim().is_empty(), "empty translation for {key:?}");
                assert_eq!(
                    text.matches("{}").count(),
                    key.matches("{}").count(),
                    "placeholder mismatch in {text:?}"
                );
                assert_eq!(
                    text.matches('\n').count(),
                    key.matches('\n').count(),
                    "line breaks differ in {text:?}"
                );
            }
        }
        let mut seen = std::collections::HashSet::new();
        assert!(TABLE.iter().all(|(k, _)| seen.insert(*k)), "duplicate key");
    }

    /// Writes the English texts to translate: `cargo test -p colibri-companion dump_keys -- --ignored`.
    #[test]
    #[ignore]
    fn dump_keys() {
        let mut keys: Vec<&str> = TABLE.iter().map(|(k, _)| *k).collect();
        keys.extend(ENGINE.iter().map(|(k, _)| *k));
        let json = serde_json::to_string_pretty(&keys).unwrap();
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/i18n/keys.json"), json).unwrap();
    }

    #[test]
    fn every_extra_language_translates_every_key() {
        let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/i18n/keys.json"))
            .unwrap();
        let keys: Vec<String> = serde_json::from_str(&file).unwrap();
        for lang in Lang::UI.into_iter().filter(|l| l.is_extra()) {
            let map = extra(lang).unwrap();
            let missing = keys.iter().filter(|k| !map.contains_key(*k)).count();
            assert_eq!(missing, 0, "{lang:?} lacks {missing} texts");
        }
    }

    #[test]
    fn keys_json_lists_every_text_to_translate() {
        let mut keys: Vec<&str> = TABLE.iter().map(|(k, _)| *k).collect();
        keys.extend(ENGINE.iter().map(|(k, _)| *k));
        let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/i18n/keys.json"))
            .unwrap();
        let listed: Vec<String> = serde_json::from_str(&file).unwrap();
        assert_eq!(
            listed, keys,
            "keys.json is out of date: run `cargo test -p colibri-companion dump_keys -- --ignored`"
        );
    }

    #[test]
    fn right_to_left_text_is_put_in_display_order() {
        // two Hebrew words: the second one is drawn on the left, each with its letters reversed
        assert_eq!(visual_order("אב גד"), "דג בא");
        // a Latin word keeps its letters and sits where it belongs in the reading order
        assert_eq!(visual_order("אב corbul גד"), "דג corbul בא");
        assert_eq!(visual_order("אב {}"), "{} בא");
        // placeholders filled in later by exact match come back whole and unmirrored
        assert_eq!(visual_order("אב [WORDS] גד"), "דג [WORDS] בא");
        assert_eq!(visual_order("אב {} גד {}"), "{} דג {} בא");
        assert_eq!(visual_order("plain text"), "plain text");
        assert_eq!(visual_order("אב\nגד"), "בא\nדג");
    }

    #[test]
    fn lookup_works_and_falls_back() {
        assert_eq!(lookup(Lang::De, "Send"), Some("Senden"));
        assert_eq!(lookup(Lang::Hu, "Settings"), Some("Beállítások"));
        assert_eq!(lookup(Lang::En, "Send"), None);
        assert_eq!(lookup(Lang::Fr, "no such text"), None);
    }

    /// The tour texts are in a table, not in `t(..)` calls, so the scan above cannot see them.
    #[test]
    fn the_tour_is_translated() {
        for lang in [Lang::Fr, Lang::It, Lang::Es, Lang::Pt, Lang::De, Lang::Hu] {
            for (_, en, _, ten) in crate::guide_ui::TOUR {
                for text in [en, ten] {
                    assert!(lookup(lang, text).is_some(), "{lang:?}: {text}");
                }
            }
        }
    }

    /// Every `t("romanian", "english")` in the sources must have all six translations.
    #[test]
    fn every_interface_text_is_translated() {
        fn literal(s: &str) -> Option<(String, &str)> {
            let s = s.trim_start().strip_prefix('"')?;
            let (mut out, mut chars) = (String::new(), s.char_indices());
            while let Some((i, c)) = chars.next() {
                match c {
                    '"' => return Some((out, &s[i + 1..])),
                    '\\' => match chars.next()?.1 {
                        'n' => out.push('\n'),
                        other => out.push(other),
                    },
                    c => out.push(c),
                }
            }
            None
        }
        let sources = [
            include_str!("app.rs"),
            include_str!("chat_ui.rs"),
            include_str!("screens.rs"),
            include_str!("windows.rs"),
            include_str!("models_ui.rs"),
            include_str!("resources_ui.rs"),
            include_str!("advice_ui.rs"),
            include_str!("guide_ui.rs"),
            include_str!("prompts_ui.rs"),
            include_str!("online_ui.rs"),
            include_str!("studio_ui.rs"),
            include_str!("duel_ui.rs"),
            include_str!("access_ui.rs"),
            include_str!("flows_ui.rs"),
            include_str!("memory_ui.rs"),
            include_str!("docs_ui.rs"),
            include_str!("mcp_ui.rs"),
            include_str!("sheets_ui.rs"),
            include_str!("speed_tools_ui.rs"),
            include_str!("light_ui.rs"),
            include_str!("corbul_ui.rs"),
            include_str!("verify_ui.rs"),
            include_str!("research_ui.rs"),
            include_str!("bib_ui.rs"),
            include_str!("cite_ui.rs"),
            include_str!("meter_ui.rs"),
            include_str!("ocr_ui.rs"),
        ];
        let (mut checked, mut missing) = (0, Vec::new());
        for src in sources {
            for (pos, _) in src.match_indices("t(") {
                if src[..pos].ends_with(|c: char| c.is_alphanumeric() || c == '_')
                    && !src[..pos].ends_with("self.")
                {
                    // `format!(`, `print(` and similar: only `t(` and `self.t(` count
                    if !src[..pos].ends_with('.') {
                        continue;
                    }
                }
                let rest = &src[pos + 2..];
                let Some((_ro, rest)) = literal(rest) else {
                    continue;
                };
                let Some(rest) = rest.trim_start().strip_prefix(',') else {
                    continue;
                };
                let Some((en, _)) = literal(rest) else {
                    continue;
                };
                checked += 1;
                for lang in [Lang::Fr, Lang::It, Lang::Es, Lang::Pt, Lang::De, Lang::Hu] {
                    if lookup(lang, &en).is_none() {
                        missing.push(format!("{lang:?}: {en}"));
                    }
                }
            }
        }
        assert!(
            checked > 150,
            "only {checked} texts found; the scanner is broken"
        );
        assert!(
            missing.is_empty(),
            "untranslated texts:\n{}",
            missing.join("\n")
        );
    }

    /// Every English text that the core hands over (platforms, prompts, catalogue, automations,
    /// connection errors, demo prompts), so none is left in two languages only.
    fn core_texts() -> Vec<String> {
        use companion_core::{connect, duel, flows, platforms, prompts, studio};
        let mut v: Vec<String> = Vec::new();
        for p in platforms::ALL {
            v.push(p.en.to_string());
        }
        for l in platforms::Level::ALL {
            v.push(platforms::level_text(l, false).to_string());
        }
        for m in studio::ALL {
            v.push(m.en.to_string());
        }
        for r in studio::RUNNERS {
            v.push(r.en.to_string());
        }
        for p in prompts::builtin(false) {
            v.push(p.category);
            v.push(p.title);
            v.push(p.text);
        }
        for f in flows::templates(false) {
            v.push(f.name.clone());
            for st in &f.steps {
                if let flows::Step::Ask { prompt } = st {
                    v.push(prompt.clone());
                }
            }
        }
        v.extend(connect::EXPLAIN_KEYS.iter().map(|s| s.to_string()));
        v.extend(connect::DETAIL_KEYS.iter().map(|s| s.to_string()));
        for line in duel::demo_set("en").lines() {
            if let Some((c, q)) = line.split_once(" | ") {
                v.push(c.trim().to_string());
                v.push(q.trim().to_string());
            }
        }
        v.sort();
        v.dedup();
        v.retain(|s| !s.trim().is_empty());
        v
    }

    #[test]
    fn core_texts_are_translated() {
        let all = core_texts();
        assert!(
            all.len() > 200,
            "{} texts; the collector is broken",
            all.len()
        );
        let mut missing: Vec<&String> = Vec::new();
        for t in &all {
            if lookup(Lang::Fr, t).is_none() {
                missing.push(t);
            }
        }
        if let Ok(path) = std::env::var("DUMP_MISSING") {
            std::fs::write(path, serde_json::to_string_pretty(&missing).unwrap()).unwrap();
        }
        assert!(
            missing.is_empty(),
            "{} untranslated core texts, first: {:?}",
            missing.len(),
            missing.iter().take(3).collect::<Vec<_>>()
        );
    }

    #[test]
    fn demo_sets_and_journal_lines_follow_the_language() {
        let fr = demo_set(Lang::Fr);
        assert!(fr.contains("Raisonnement | "), "{fr}");
        assert_eq!(
            fr.lines().count(),
            companion_core::duel::demo_set("en").lines().count()
        );
        assert!(demo_set(Lang::Ro).contains("Cunoștințe"));
        assert_eq!(
            engine_text(Lang::De, "step 2/5: ask the model: Hello"),
            "Schritt 2/5: Modell fragen: Hello"
        );
        assert_eq!(engine_text(Lang::Hu, "done"), "kész");
        assert_eq!(engine_text(Lang::Es, "retry 2/3"), "reintento 2/3");
    }

    #[test]
    fn engine_texts_are_translated() {
        let t =
            "needs 16 GB of RAM (dense part 7.9 GB plus the expert cache); this machine has 8.4 GB";
        assert_eq!(
            engine_text(Lang::Fr, t),
            "nécessite 16 GB de RAM (partie dense 7.9 GB plus le cache des experts) ; cet ordinateur en a 8.4 GB"
        );
        assert_eq!(
            engine_text(Lang::De, "1.02T with vision and tools, official checkpoint"),
            "1.02T mit Bildverständnis und Werkzeugen, offizieller Checkpoint"
        );
        assert_eq!(engine_text(Lang::En, t), t);
        assert_eq!(engine_text(Lang::Hu, "something new"), "something new");
        assert!(
            engine_text(Lang::Ro, "the whole model fits in RAM (4 GB)").contains("tot modelul")
        );
    }
    #[test]
    fn every_engine_row_keeps_its_slots() {
        for (key, rows) in ENGINE {
            for r in rows {
                assert_eq!(r.matches("{}").count(), key.matches("{}").count(), "{r}");
            }
        }
    }

    /// The texts colibri 's real catalog produced when this was written all have translations.
    #[test]
    fn real_catalog_texts_are_covered() {
        let texts = [
            "runs with a small expert cache (needs 8 GB, runs best with 18 GB)",
            "needs 10 GB of RAM (dense part 3.5 GB plus the expert cache); this machine has 8.4 GB",
            "needs 120 GB of RAM (dense part 49.4 GB plus the expert cache); this machine has 8.4 GB",
            "needs 23 GB free for the download; 5 GB free there",
            "the whole model fits in RAM (16 GB)",
            "dense part 7.9 GB stays in RAM, the experts stream from the SSD (a fast NVMe drive makes it faster)",
            "Qwen Research License: non-commercial use only",
            "text to image (pictures, not chat)",
            "pruned DeepSeek V4 Flash (132 of 256 experts), official fp4/fp8 weights",
            "284B, official checkpoint, no conversion",
            "309B with vision and tools, official checkpoint",
            "1.02T with vision and tools, official checkpoint",
            "125B + 51B n-gram, official FP8 checkpoint (pinned revision)",
            "744B, int4-gs64, no MTP head (no speculative decoding)",
            "744B, the reference model; int4-gs64 with the int8 MTP head",
            "975B, int4 experts with bf16 dense weights",
            "2.8T, original checkpoint with native MXFP4 experts",
            "/mnt/c/models is a Windows drive seen from WSL: reading it is many times slower than the Linux disk, and the engine streams the model from it. Keep the model in the Linux home (for example ~/colibri-models).",
        ];
        for lang in [
            Lang::Ro,
            Lang::Fr,
            Lang::It,
            Lang::Es,
            Lang::Pt,
            Lang::De,
            Lang::Hu,
        ] {
            for t in texts {
                assert_ne!(engine_text(lang, t), t, "{lang:?}: {t}");
            }
        }
    }

    /// Every document in `docs/` exists in all 27 languages, with the same headings, table
    /// rows and code blocks (so a translation cannot silently lose a section).
    #[test]
    fn every_document_exists_in_eight_languages() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
        let shape = |p: &std::path::Path| {
            let t = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let n = |f: &dyn Fn(&str) -> bool| t.lines().filter(|l| f(l)).count();
            (
                n(&|l| l.starts_with("## ")),
                n(&|l| l.starts_with('|')),
                n(&|l| l.starts_with("```")),
            )
        };
        let mut found = 0;
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".md") else {
                continue;
            };
            if stem
                .rsplit_once('.')
                .is_some_and(|(_, l)| (2..=3).contains(&l.len()))
            {
                continue; // a translation, checked from its English original
            }
            found += 1;
            let want = shape(&e.path());
            for l in [
                "ro", "fr", "it", "es", "pt", "de", "hu", "sq", "hy", "bg", "hr", "cs", "el", "yi",
                "mk", "pl", "rom", "ru", "rue", "sr", "sk", "crh", "tr", "uk", "eo", "la",
            ] {
                let p = dir.join(format!("{stem}.{l}.md"));
                assert_eq!(
                    shape(&p),
                    want,
                    "{} differs in structure from {name}",
                    p.display()
                );
            }
        }
        assert!(found >= 4, "only {found} documents found");
    }
}
