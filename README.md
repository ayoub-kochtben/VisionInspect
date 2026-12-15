# VisionInspect AI

Inspection automatique de chaussées à partir de photos (et de vidéos de drone) par **5 agents IA orchestrés avec LangGraph** : détection des dégradations, classification de leur gravité, recherche de références techniques (RAG), contrôle de cohérence et génération d'un rapport HTML/PDF.

> Projet de démonstration technique (portfolio). Il fonctionne **sans clé API ni GPU** grâce au mode simulé (`USE_MOCK_LLM=true`).

![Résultat d'une inspection](docs/screenshots/resultat.jpg)

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Démarrage rapide (Docker)](#démarrage-rapide-docker)
- [Installation pour le développement](#installation-pour-le-développement)
- [Utilisation](#utilisation)
- [Configuration](#configuration)
- [Tests et qualité](#tests-et-qualité)
- [Choix effectués et écarts au cahier des charges](#choix-effectués-et-écarts-au-cahier-des-charges)
- [Limites connues](#limites-connues)

## Fonctionnalités

- **Upload** d'une image (JPEG, PNG ou WEBP, 10 Mo max) par glisser-déposer, avec aperçu.
- **Suivi en temps réel** des 5 étapes (polling toutes les 2 s).
- **Résultat** : image annotée (couleurs par gravité : vert, jaune, orange, rouge), anomalies avec mesures et justification, recommandations triées par priorité, références documentaires citées, téléchargement du rapport **PDF** et **HTML**.
- **Historique** des inspections (SQLite).
- **Boucle de correction** : l'agent d'évaluation renvoie le travail à l'agent fautif (2 fois maximum), sinon le rapport est marqué « faible confiance ».
- **RAG sourcé** : chaque recommandation cite ses sources ; sans extrait pertinent, le système répond « aucune référence trouvée dans la base » au lieu d'inventer.
- **Vidéo / drone** (phase 9) : extraction d'1 image par seconde, analyse de chaque image, rapport unique avec position temporelle des anomalies.

| Vidéo de drone analysée | Recommandations et références | Historique |
|---|---|---|
| ![Vidéo](docs/screenshots/video.jpg) | ![Recommandations](docs/screenshots/recommandations.jpg) | ![Historique](docs/screenshots/historique.jpg) |

## Architecture

```
Angular (UI)  ──HTTP──►  FastAPI  ──►  Graphe LangGraph
                                          │
        ┌─────────────────────────────────┤
        ▼            ▼            ▼       ▼            ▼
   Vision Agent  Classification  RAG   Evaluation   Report
   (YOLO+OpenCV   Agent          Agent   Agent       Agent
    +VLM)         (règles YAML    │        │         (Jinja2 →
                   + LLM)         ▼        └─ boucle  HTML/PDF)
                              ChromaDB        de correction
```

```
START → vision → classification → rag → evaluation ─┬─(valide)──────────────► report → END
                                                    └─(invalide, ≤ 2 retours)─► classification | rag
```

| Agent | Rôle | Fichier |
|---|---|---|
| Vision | CLAHE OpenCV, détection YOLO (ou repli OpenCV), mesures (aire, longueur par squelettisation), annotation, description VLM | `backend/app/agents/vision_agent.py` |
| Classification | Règles déterministes (`config/severity_rules.yaml`) + affinage LLM borné à ±1 niveau sur les cas limites | `backend/app/agents/classification_agent.py` |
| RAG | Requête par anomalie (top-k = 4, seuil de score), recommandation produite uniquement à partir des extraits | `backend/app/agents/rag_agent.py` |
| Évaluation | 5 contrôles de cohérence, routage vers l'agent fautif, limite de 2 itérations | `backend/app/agents/evaluation_agent.py` |
| Rapport | Image annotée par gravité, rapport HTML (Jinja2) et PDF | `backend/app/agents/report_agent.py` |

Le détail (état partagé, contrats de chaque agent, sécurité) est dans [docs/architecture.md](docs/architecture.md).

## Démarrage rapide (Docker)

```bash
docker compose up --build
```

- Interface : <http://localhost:8080>
- API et documentation OpenAPI : <http://localhost:8000/docs>

Si un port est déjà occupé : `FRONTEND_PORT=8081 BACKEND_PORT=8001 docker compose up --build`.

Par défaut, l'image backend est légère (mode simulé, détecteur OpenCV, embeddings par hachage). Pour inclure YOLO et sentence-transformers (torch CPU, image d'environ 2 Go) :

```bash
INSTALL_ML=true docker compose up --build
```

Pour utiliser Claude au lieu des réponses simulées, créez un fichier `.env` à la racine (voir `.env.example`) :

```
USE_MOCK_LLM=false
ANTHROPIC_API_KEY=sk-ant-...
```

Ou, sans clé API ni coût, avec des modèles locaux via [Ollama](https://ollama.com) (Qwen2.5-VL décrit l'image, Qwen2.5 traite les tâches texte) :

```bash
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:7b
```

```
USE_MOCK_LLM=false
LLM_PROVIDER=ollama
```

## Installation pour le développement

Prérequis : Python 3.11+, Node.js 20+ et Angular CLI.

```bash
# Backend
cd backend
python -m venv .venv
.venv/Scripts/activate            # Windows ; sous Linux/macOS : source .venv/bin/activate
pip install -e ".[dev]"           # ajouter ,ml pour YOLO + sentence-transformers
python scripts/generate_samples.py   # régénère les images et la vidéo d'exemple
python scripts/ingest_docs.py        # indexe data/docs (fait aussi automatiquement au démarrage)
uvicorn app.main:app --reload --port 8000

# Frontend (autre terminal)
cd frontend
npm install
npm start                         # http://localhost:4200 (proxy /api vers :8000)
```

## Utilisation

1. Ouvrez l'interface et déposez une image : de préférence une photo réelle de `backend/data/samples/real/` (8 photos RDD2022 de 6 pays, voir [SOURCES.md](backend/data/samples/real/SOURCES.md)), ou une image synthétique de `backend/data/samples/` (ou la vidéo `road_drive.mp4`).
2. Cliquez sur « Lancer l'inspection » : la page de suivi affiche l'avancement des 5 agents.
3. La page de résultat s'ouvre automatiquement. Survolez une anomalie pour la mettre en évidence sur l'image.
4. Téléchargez le rapport PDF ou HTML.

### API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/api/inspections` | Upload d'une image (multipart, champ `file`). Retourne `{id, status}` |
| `POST` | `/api/inspections/video` | Upload d'une vidéo MP4/MOV/AVI/WEBM (100 Mo max) |
| `GET` | `/api/inspections/{id}` | Statut (`pending`, `running`, `done`, `failed`), `current_step` et résultat JSON |
| `GET` | `/api/inspections/{id}/image` | Image annotée |
| `GET` | `/api/inspections/{id}/report?format=pdf\|html` | Rapport |
| `GET` | `/api/inspections` | Historique |
| `GET` | `/api/health` | Santé (mode, détecteur, nombre de chunks indexés) |

```bash
curl -F "file=@backend/data/samples/road_pothole_transverse.jpg;type=image/jpeg" http://localhost:8000/api/inspections
```

### Entraîner YOLO sur RDD2022

```bash
pip install -e ".[ml]"
python scripts/train_yolo.py --convert-voc <xml_rdd2022> datasets/rdd2022/labels/train
python scripts/train_yolo.py --data datasets/rdd2022 --model yolov8n.pt --epochs 50
```

Les poids sont copiés dans `backend/models/best.pt` et utilisés automatiquement au prochain démarrage.

## Configuration

Toutes les options passent par des variables d'environnement (ou `.env`) ; aucune clé n'est écrite dans le code. Voir [.env.example](.env.example).

| Variable | Défaut | Rôle |
|---|---|---|
| `USE_MOCK_LLM` | `true` | Réponses VLM/LLM simulées et déterministes |
| `ANTHROPIC_API_KEY` | — | Clé API Claude (ou profil `ant auth login`) |
| `LLM_PROVIDER` | `claude` | `claude` (API) ou `ollama` (modèles locaux) quand `USE_MOCK_LLM=false` |
| `VLM_MODEL` / `LLM_MODEL` | `claude-opus-5-5` (Ollama : `qwen2.5vl:3b` / `qwen2.5:7b`) | Modèle de vision / modèle texte |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Adresse du serveur Ollama |
| `OLLAMA_TIMEOUT_S` | `300` | Délai maximal d'une réponse Ollama (secondes) |
| `YOLO_WEIGHTS_PATH` | `models/best.pt` | Poids YOLO ; détecteur OpenCV de repli s'ils sont absents |
| `YOLO_CONF_THRESHOLD` | `0.35` | Seuil de confiance des détections |
| `VLM_FALLBACK_DETECTION` | `true` | Si le détecteur ne trouve rien, Qwen2.5-VL (Ollama) localise les dégradations ; affichées « détecté par le modèle de vision » |
| `VECTORSTORE` | `chroma` | `chroma`, `faiss` ou `memory` |
| `EMBEDDING_BACKEND` | `auto` | `sentence-transformers` si installé, sinon hachage |
| `RAG_TOP_K` / `RAG_SCORE_THRESHOLD` | `4` / `0.25` | Recherche documentaire |
| `MAX_EVAL_RETRIES` | `2` | Retours arrière maximum de l'évaluation |
| `MAX_UPLOAD_MB` | `10` | Taille maximale d'une image |

Les seuils de gravité se règlent sans toucher au code dans [backend/config/severity_rules.yaml](backend/config/severity_rules.yaml).

## Tests et qualité

```bash
cd backend
pytest --cov=app          # 95 tests, couverture ≈ 93 %
ruff check app tests scripts && black --check app tests scripts

cd frontend
npx ng test --watch=false # 21 tests (Vitest)
```

Tests notables :

- `test_evaluation_report.py` provoque volontairement une incohérence : le graphe revient deux fois vers la classification, puis produit un rapport « faible confiance » ; d'autres tests vérifient la récupération après une correction et le retour direct vers le RAG en cas de citation inventée.
- `test_api.py` : parcours complet image → rapport PDF en mode simulé, validation des uploads (faux fichier, mauvais type, taille), conservation des résultats partiels en cas d'échec d'un agent.
- `test_rag.py` : la requête « fissure longitudinale gravité élevée » retrouve la bonne fiche ; une requête hors sujet ne renvoie rien.

## Choix effectués et écarts au cahier des charges

En cas d'ambiguïté, l'option la plus simple a été retenue :

- **Détecteur de repli OpenCV** : aucun poids RDD2022 pré-entraîné n'est distribué avec le dépôt. Un détecteur heuristique (morphologie OpenCV) sert de modèle de repli pour la démo ; YOLO est utilisé dès que `models/best.pt` existe.
- **Images d'exemple synthétiques** : générées par `scripts/generate_samples.py` (texture d'enrobé + dégradations dessinées), utilisées par les tests. Pour la démo, préférer les **8 photos réelles** de `backend/data/samples/real/` (partie test de RDD2022, CC BY-SA 4.0, jamais vues par le modèle YOLO à l'entraînement).
- **Documents RAG rédigés pour la démo** : 5 fiches Markdown non normatives (fissures, nids-de-poule, faïençage, affaissement, orniérage), marquées comme telles. Leurs délais et seuils sont indicatifs.
- **Embeddings par hachage** par défaut quand sentence-transformers n'est pas installé : déterministes et instantanés, mais sans compréhension des synonymes.
- **Évaluation déterministe** : les 5 contrôles sont des règles (reproductibles et testables) plutôt qu'un appel LLM.
- **PDF** : WeasyPrint quand ses bibliothèques système sont présentes (image Docker), sinon repli automatique sur xhtml2pdf (Windows).
- **Tests frontend avec Vitest** (lanceur par défaut d'Angular 21, API compatible Jest) plutôt que Karma.
- **Appels Claude** : `output_config.effort = "low"` (tâches courtes) et repli serveur `fallbacks="default"` activé en cas de refus d'un classifieur de sécurité.

## Limites connues

- Le détecteur de repli est calibré sur des vues plongeantes nettes ; sur des photos réelles, entraînez YOLO sur RDD2022.
- Les mesures sont en pixels : sans calibration (échelle, altitude), elles ne donnent pas de dimensions réelles. Les seuils de gravité sont donc relatifs à l'image.
- Pas d'authentification ni de multi-utilisateurs (hors périmètre v1) ; ne pas exposer l'API publiquement en l'état.
- Les tâches de fond tournent dans le processus FastAPI : une inspection en cours est marquée « échec » si le serveur redémarre.
- La vidéo est analysée à cadence fixe (1 image/s, 12 images max par défaut), sans détection de changement de scène ni déduplication des anomalies vues sur plusieurs images.
