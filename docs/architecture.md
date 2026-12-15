# Architecture de VisionInspect AI

Ce document décrit le graphe LangGraph, l'état partagé et le contrat de chacun des 5 agents.

## 1. Vue d'ensemble

```
┌──────────────┐   HTTP (JSON, multipart)   ┌──────────────────────────────────────────┐
│ Angular 21   │ ─────────────────────────► │ FastAPI                                   │
│ upload       │ ◄───────────────────────── │  routes_inspections.py                    │
│ suivi        │      polling 2 s           │        │                                  │
│ résultat     │                            │        ▼                                  │
│ historique   │                            │  InspectionService ── SQLite (historique) │
└──────────────┘                            │        │  tâche de fond (BackgroundTasks) │
                                            │        ▼                                  │
                                            │  Graphe LangGraph (workflow.py)           │
                                            │   vision → classification → rag →         │
                                            │   evaluation ─┬─► report                  │
                                            │               └─► classification | rag    │
                                            └──────────────────────────────────────────┘
                     Dépendances partagées (Components, chargées une fois) :
                     Detector (YOLO | OpenCV) · VLMClient (Claude | mock) ·
                     Retriever (VectorStore Chroma | FAISS | mémoire + Embedder) · SeverityRules
```

Chaque agent est une classe appelable `agent(state) -> dict` : il reçoit l'état complet et
renvoie **uniquement les clés qu'il modifie**. Ses dépendances (détecteur, client LLM,
retriever, règles) sont injectées au constructeur : aucun état global caché, chaque agent se
teste isolément avec des dépendances simulées.

## 2. État partagé (`app/graph/state.py`)

| Clé | Écrite par | Contenu |
|---|---|---|
| `inspection_id`, `image_path`, `output_dir`, `source_filename` | service | Entrées |
| `image_size` | vision | (largeur, hauteur) de l'image prétraitée, référence des coordonnées |
| `detections` | vision | `Detection` : id, label, confidence, bbox, area_px, length_px |
| `image_description` | vision | Description VLM (texte non fiable) |
| `annotated_image_path` | vision, report | Image annotée (neutre, puis colorée par gravité) |
| `anomalies` | classification | `Anomaly` = détection + severity + severity_reason (+ timestamp en vidéo) |
| `references` | rag | `{id_anomalie: [Reference(source, page, excerpt, score)]}` |
| `recommendations` | rag | action, délai, priorité, sources, citation, grounded |
| `evaluation` | evaluation | `{valid, issues[], target, action, attempt}` |
| `retry_count`, `low_confidence` | evaluation | Compteur de retours arrière, drapeau de faible confiance |
| `report_html_path`, `report_pdf_path` | report | Rapport |
| `errors` | tous | Incidents non bloquants (ex. VLM indisponible) |

## 3. Les agents

### 3.1 Vision Agent

1. Chargement sûr (`np.fromfile` + `cv2.imdecode`) ; une image illisible lève `ImageLoadError` avec un message clair.
2. Prétraitement : redimensionnement (1280 px max), CLAHE sur la luminance (espace LAB).
3. Détection :
   - **YOLO** (Ultralytics) si `models/best.pt` existe. Les classes RDD2022 sont converties : D00 en `longitudinal_crack`, D10 en `transverse_crack`, D20 en `alligator_crack`, D40 en `pothole`.
   - Sinon, **détecteur heuristique OpenCV** : les zones sombres compactes donnent des nids-de-poule ; les structures fines (black-hat + seuil adaptatif) donnent des fissures, orientées selon leur boîte ; un réseau dense (squelette plus de 2 fois plus long que la diagonale) donne du faïençage.
4. Mesures : longueur des fissures par squelettisation morphologique, aire par masque ou boîte.
5. Image annotée, puis description VLM. Un échec du VLM n'est pas bloquant : il est consigné dans `errors`.

### 3.2 Classification Agent (hybride)

1. Les **règles** de `config/severity_rules.yaml` calculent une métrique par type (`length_ratio` ou `area_ratio`), des seuils `medium`, `high` et `critical`, et un plancher `min_severity`.
2. Un cas est **limite** si la métrique est à moins de 15 % d'un seuil, ou si la confiance est inférieure à 0,5.
3. Un **seul appel LLM** traite toutes les anomalies. Il rédige les justifications et peut ajuster les cas limites d'**au plus un niveau** (contrainte appliquée côté code par `SeverityRules.clamp`, quelle que soit la réponse du modèle).
4. Lors d'un retour arrière, les anomalies signalées par l'évaluation reviennent strictement au niveau des règles, et les problèmes relevés sont transmis au LLM.

### 3.3 RAG Agent

- **Ingestion** (`rag/ingest.py`) : documents MD, TXT et PDF ; découpage en chunks d'environ 600 tokens (500 à 800) avec 80 tokens de chevauchement, sans couper les paragraphes ; métadonnées `source` et `page`.
- **Interface `VectorStore`** : `ChromaStore` (par défaut, persistant, distance cosinus), `FaissStore` et `MemoryStore`. On en change par configuration sans toucher aux agents.
- **Retriever** : top-k = 4, seuil de score absolu (0,25) et seuil relatif (70 % du meilleur score) pour écarter le bruit des termes génériques.
- **Recommandation** : le LLM ne reçoit que les extraits numérotés et doit renvoyer `action`, `delay`, une `quote` copiée mot pour mot et les indices des `sources`. Les indices invalides sont filtrés.
- **Règle stricte** : aucun extrait pertinent, ou `action = null`, produit « Aucune référence trouvée dans la base documentaire… » avec `grounded = false` (et sans appel au LLM).

### 3.4 Evaluation Agent

| # | Contrôle | Bloquant | Cible |
|---|---|---|---|
| 1 | Gravité cohérente avec les mesures (écart d'au moins 2 niveaux avec les règles), ou « critical » justifié par une « micro-fissure » | oui | classification |
| 2 | Chaque recommandation fondée cite au moins une source présente dans `references` | oui | rag |
| 3 | La citation figure réellement dans un extrait (comparaison normalisée : accents, Markdown, espaces) | oui | rag |
| 4 | Aucune anomalie sans gravité, aucune anomalie sans recommandation | oui | classification / rag |
| 5 | Cohérence YOLO / VLM (dégradations décrites mais rien détecté, ou l'inverse) | non (avertissement) | — |

Routage (`route_after_evaluation`) :

- si l'évaluation est valide, on passe au `report` ;
- sinon, tant que `retry_count < MAX_EVAL_RETRIES`, `retry_count` est incrémenté et le graphe repart vers la cible. La cible `classification` a priorité, car le RAG est rejoué derrière elle ;
- au-delà de la limite, on passe au `report` avec `low_confidence = true`, et un avertissement figure dans le rapport et dans l'interface.

### 3.5 Report Agent

Il ré-annote l'image avec les couleurs de gravité, puis produit le rapport avec un template Jinja2 (`reports/templates/report.html.j2`, échappement automatique activé) : en-tête, image annotée (intégrée en base64), description, tableau des anomalies (type, gravité, zone 3×3, mesures, justification), actions triées par priorité, références citées (extrait centré sur la citation), note de confiance et limites. Le PDF est produit par WeasyPrint si ses bibliothèques système sont présentes, sinon par xhtml2pdf.

## 4. Service, API et persistance

- `POST /api/inspections` : vérification du type MIME déclaré **et** de la signature réelle du fichier, décodage OpenCV, taille limitée ; le fichier est renommé avec un UUID. La réponse 202 est immédiate et le graphe s'exécute en tâche de fond.
- Chaque nœud est enveloppé par le service pour mettre à jour `current_step` et `steps_completed` en base : c'est ce que le frontend interroge toutes les 2 secondes.
- En cas d'exception, le statut passe à `failed` avec un message lisible (« Échec à l'étape « rag » : … »), et **les résultats déjà produits sont conservés**.
- Au démarrage, les inspections restées `pending` ou `running` sont marquées en échec ; une migration minimale ajoute les colonnes manquantes à la base SQLite.

## 5. Vidéo (phase 9)

`services/video.py` : extraction d'1 image par seconde (12 au maximum), exécution du graphe sur chaque image (sans rapport individuel), puis agrégation. Les anomalies sont renommées `T03-A1` et horodatées, les références et recommandations sont remappées, les problèmes sont préfixés par `[t = 2.0 s]`. Une planche des images les plus graves sert d'image du rapport unique. Une image en échec est ignorée et signalée, sans interrompre l'analyse.

## 6. Sécurité

- Aucune clé en dur : configuration par `.env` (`pydantic-settings`).
- Uploads : type réel vérifié par signature, taille limitée (lecture bornée, vidéo écrite par blocs), nom remplacé par un UUID.
- Contenu VLM et RAG traité comme **non fiable** : il est délimité dans les prompts (`<<< >>>`), le système rappelle de n'exécuter aucune instruction qu'il contiendrait, il est échappé dans le HTML (Jinja2 et Angular), et il n'est jamais exécuté ni évalué.
- La gravité proposée par le LLM est bornée par les règles, et ses sources sont filtrées sur les extraits réellement fournis.
- Les logs sont structurés en JSON par agent (durée, résumé des entrées et sorties), sans contenu d'image ni secret.
- CORS limité aux origines de développement configurées.

## 7. Mode simulé

Avec `USE_MOCK_LLM=true`, `MockVLMClient` remplace Claude :

- la description de scène est calculée à partir de statistiques réelles de l'image (luminosité, densité de fissures, zones sombres), donc indépendante du détecteur ;
- `classify` reprend la gravité des règles et rédige une justification chiffrée ;
- `recommend` recherche, dans les extraits fournis, la ligne « Gravité <niveau> » et en tire l'action, le délai et la citation exacte.

Les réponses restent donc fondées sur les documents, ce qui permet de tester toute la chaîne (y compris l'évaluation des citations) sans réseau.
