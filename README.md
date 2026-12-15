# VisionInspect AI

**Inspection automatique de chaussées par 5 agents IA orchestrés avec LangGraph.**
On dépose une photo (ou une vidéo de drone) d'une route : le système repère les dégradations
(fissures, faïençage, nids-de-poule), évalue leur gravité, cherche les réparations adaptées dans
une base documentaire, vérifie la cohérence de l'ensemble et produit un rapport HTML/PDF.

> Projet de démonstration technique (portfolio). Il tourne **entièrement en local et
> gratuitement** (YOLO + Qwen via Ollama), avec Claude en option, et dispose d'un **mode simulé**
> qui fonctionne sans GPU, sans modèle et sans clé API.

![Résultat d'une inspection : fissure longitudinale sur une vraie route](docs/screenshots/resultat.jpg)

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Comment ça marche : les 5 agents](#comment-ça-marche--les-5-agents)
- [Modèles utilisés](#modèles-utilisés)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Configuration](#configuration)
- [Tests et qualité](#tests-et-qualité)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites connues](#limites-connues)
- [Crédits et licences](#crédits-et-licences)

## Fonctionnalités

- **Upload** d'une image (JPEG, PNG, WEBP, 10 Mo max) par glisser-déposer, ou d'une **vidéo**
  (MP4, MOV, AVI, WEBM : 1 image analysée par seconde, rapport unique horodaté).
- **Suivi en temps réel** des 5 étapes de l'analyse.
- **Résultat** : image annotée (couleur par gravité), anomalies avec mesures et justification,
  actions recommandées triées par priorité, extraits de documents utilisés, rapport **PDF** et **HTML**.
- **Historique** des inspections (SQLite).
- **Fiabilité** : boucle de correction entre agents, recommandations toujours sourcées
  (« aucune référence trouvée » plutôt qu'une invention), chiffres écrits par le code et non par le LLM.

| Nid-de-poule en gros plan | Recommandations et références | Historique |
|---|---|---|
| ![Nid-de-poule en gros plan](docs/screenshots/gros_plan.jpg) | ![Recommandations](docs/screenshots/recommandations.jpg) | ![Historique](docs/screenshots/historique.jpg) |

## Comment ça marche : les 5 agents

```
Angular (UI)  ──HTTP──►  FastAPI  ──►  Graphe LangGraph

START → Vision → Classification → RAG → Évaluation ─┬─(valide)───────────────► Rapport → END
                                                    └─(incohérent, ≤ 2 retours)─► Classification | RAG
```

| # | Agent | Ce qu'il fait | Outils |
|---|---|---|---|
| 1 | **Vision** | Trouve *où* sont les défauts (cadres, mesures) et décrit la scène en texte. Si le détecteur ne trouve rien (ex. gros plan), le modèle de vision localise lui-même les défauts. | YOLOv8s RDD2022, OpenCV, Qwen2.5-VL |
| 2 | **Classification** | Donne une gravité (faible → critique) par règles de seuils ; le LLM ne peut l'ajuster que d'un cran vers un seuil tout proche et ajoute un commentaire. | `severity_rules.yaml`, Qwen2.5 |
| 3 | **RAG** | Cherche dans les fiches techniques les extraits correspondant au défaut et à sa gravité, puis rédige l'action et le délai à partir de ces seuls extraits. | ChromaDB, Qwen2.5 |
| 4 | **Évaluation** | Contrôle la cohérence (gravité / mesures, sources réelles, citations mot pour mot, accord YOLO / description) et renvoie le travail à l'agent fautif. | règles en code |
| 5 | **Rapport** | Image annotée par gravité et rapport HTML / PDF. | Jinja2, xhtml2pdf / WeasyPrint |

Le détail (état partagé, contrat de chaque agent, sécurité) est dans
[docs/architecture.md](docs/architecture.md).

## Modèles utilisés

| Rôle | Modèle par défaut | Où il tourne |
|---|---|---|
| Détection des défauts | [YOLOv8s entraîné sur RDD2022](https://huggingface.co/dronefreak/rdd2022-yolov8s) (mAP@50 ≈ 61 %) | local (CPU ou GPU) |
| Description de l'image + localisation de repli | Qwen2.5-VL 3B | local, via [Ollama](https://ollama.com) |
| Tâches texte (gravité, recommandations) | Qwen2.5 7B | local, via Ollama |
| Alternative | Claude (API Anthropic) | cloud, clé API |
| Mode simulé | réponses déterministes + détecteur OpenCV | local, sans modèle |

YOLO reconnaît 4 classes : fissure longitudinale, fissure transversale, faïençage, nid-de-poule.
Il a appris sur des vues de route prises depuis un véhicule ; sur un **gros plan**, c'est
Qwen2.5-VL qui prend le relais (défaut marqué « détecté par le modèle de vision »).

## Installation

### Option 1 : Docker (mode simulé, le plus rapide)

```bash
docker compose up --build
```

- Interface : <http://localhost:8080>
- API et documentation OpenAPI : <http://localhost:8000/docs>

Pour inclure YOLO et sentence-transformers (image d'environ 2 Go) :
`INSTALL_ML=true docker compose up --build`.

### Option 2 : installation locale complète (YOLO + Qwen)

Prérequis : Python 3.11+, Node.js 20+, [Ollama](https://ollama.com).

```bash
# 1. Backend
cd backend
python -m venv .venv
.venv/Scripts/activate              # Windows ; Linux/macOS : source .venv/bin/activate
pip install -e ".[dev,ml]"

# 2. Poids YOLO RDD2022 (22 Mo, non versionnés)
curl -L -o models/best.pt https://huggingface.co/dronefreak/rdd2022-yolov8s/resolve/main/best.pt

# 3. Modèles locaux
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:7b
```

Créez un fichier `.env` à la racine du dépôt (voir [.env.example](.env.example)) :

```
USE_MOCK_LLM=false
LLM_PROVIDER=ollama
```

Puis lancez les deux serveurs :

```bash
# Backend
cd backend
uvicorn app.main:app --port 8000

# Frontend (autre terminal)
cd frontend
npm install
npm start                           # http://localhost:4200
```

Pour utiliser **Claude** à la place de Qwen : `LLM_PROVIDER=claude` et `ANTHROPIC_API_KEY=sk-ant-...`.

## Utilisation

1. Ouvrez <http://localhost:4200> et déposez une image. Des **photos réelles** sont fournies dans
   [backend/data/samples/real/](backend/data/samples/real/) : 8 photos RDD2022 de 6 pays
   (Inde, Japon, Norvège, Rép. tchèque, Chine en voiture, moto et drone), avec les 4 types de
   dégradation et une route saine.
2. Cliquez sur « Lancer l'inspection » et suivez les 5 étapes (environ 1 minute avec Qwen en local).
3. Consultez le résultat et téléchargez le rapport PDF ou HTML.

### API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/api/inspections` | Upload d'une image (multipart, champ `file`) → `{id, status}` |
| `POST` | `/api/inspections/video` | Upload d'une vidéo (100 Mo max) |
| `GET` | `/api/inspections/{id}` | Statut, étape en cours et résultat JSON |
| `GET` | `/api/inspections/{id}/image` | Image annotée |
| `GET` | `/api/inspections/{id}/report?format=pdf\|html` | Rapport |
| `GET` | `/api/inspections` | Historique |
| `GET` | `/api/health` | Mode, détecteur, modèles, documents indexés |

```bash
curl -F "file=@backend/data/samples/real/Japan_012178.jpg;type=image/jpeg" http://localhost:8000/api/inspections
```

### Ré-entraîner YOLO

```bash
python scripts/train_yolo.py --convert-voc <xml_rdd2022> datasets/rdd2022/labels/train
python scripts/train_yolo.py --data datasets/rdd2022 --model yolov8s.pt --epochs 50
```

Les poids obtenus sont copiés dans `backend/models/best.pt` et utilisés au prochain démarrage.

## Configuration

Tout se règle par variables d'environnement ou `.env` ; aucune clé n'est écrite dans le code.

| Variable | Défaut | Rôle |
|---|---|---|
| `USE_MOCK_LLM` | `true` | Réponses simulées, sans modèle |
| `LLM_PROVIDER` | `claude` | `ollama` (local) ou `claude` (API) quand `USE_MOCK_LLM=false` |
| `VLM_MODEL` / `LLM_MODEL` | Ollama : `qwen2.5vl:3b` / `qwen2.5:7b` ; Claude : `claude-opus-5-5` | Modèle de vision / modèle texte |
| `ANTHROPIC_API_KEY` | — | Clé API Claude |
| `OLLAMA_BASE_URL` / `OLLAMA_TIMEOUT_S` | `http://localhost:11434` / `300` | Serveur Ollama |
| `YOLO_WEIGHTS_PATH` | `models/best.pt` | Poids YOLO ; détecteur OpenCV de repli s'ils sont absents |
| `YOLO_CONF_THRESHOLD` | `0.35` | Seuil de confiance des détections |
| `VLM_FALLBACK_DETECTION` | `true` | Localisation par Qwen2.5-VL quand YOLO ne trouve rien |
| `VECTORSTORE` | `chroma` | `chroma`, `faiss` ou `memory` |
| `EMBEDDING_BACKEND` | `auto` | `sentence-transformers` si installé, sinon hachage |
| `RAG_TOP_K` / `RAG_SCORE_THRESHOLD` | `4` / `0.25` | Nombre maximal d'extraits et score minimal |
| `MAX_EVAL_RETRIES` | `2` | Retours arrière maximum de l'évaluation |

Les seuils de gravité se modifient sans toucher au code dans
[backend/config/severity_rules.yaml](backend/config/severity_rules.yaml).

## Tests et qualité

```bash
cd backend
pytest                                   # 128 tests (agents, graphe, API, clients LLM simulés)
ruff check app tests && black --check app tests

cd frontend
npx ng test --watch=false                # 22 tests (Vitest)
```

Les tests n'ont besoin ni de GPU, ni d'Ollama, ni de clé API : les modèles sont simulés,
y compris les réponses réelles problématiques rencontrées avec Qwen (mot chinois, boucle
« @@@@ », boîtes hors cadre, justification chiffrée fausse).

## Structure du dépôt

```
backend/
  app/agents/        les 5 agents + règles de gravité
  app/graph/         état partagé et graphe LangGraph
  app/vision/        détecteurs (YOLO, OpenCV), prétraitement, clients VLM (Claude, Ollama, mock)
  app/rag/           découpage, embeddings, base vectorielle
  app/reports/       modèle Jinja2 et génération PDF
  config/            severity_rules.yaml
  data/docs/         fiches techniques (base du RAG)
  data/samples/      images synthétiques (tests) et photos réelles (real/)
  scripts/           ingestion des documents, génération d'exemples, entraînement YOLO
  tests/
frontend/            application Angular (upload, suivi, résultat, historique)
docs/                architecture et captures d'écran
```

## Limites connues

- **Fissures fines et vues de drone** : YOLO en manque une partie (≈ 55 % de mAP sur les fissures).
- **Qwen2.5-VL 3B** est un petit modèle : il décrit souvent le revêtement comme du « béton » et
  sa localisation de repli est fiable surtout pour les défauts évidents (nids-de-poule).
- **Mesures en pixels** : sans calibration (échelle, altitude), les seuils de gravité sont relatifs à l'image.
- **Fiches techniques rédigées pour la démo** : 5 fiches non normatives, délais indicatifs.
- **Pas d'authentification** : ne pas exposer l'API publiquement en l'état.
- Les analyses tournent dans le processus FastAPI : une inspection en cours échoue si le serveur redémarre.

## Crédits et licences

- Photos de `backend/data/samples/real/` : jeu de données **RDD2022** (Arya et al., 2022),
  licence **CC BY-SA 4.0**, détail dans [SOURCES.md](backend/data/samples/real/SOURCES.md).
- Poids YOLO : [dronefreak/rdd2022-yolov8s](https://huggingface.co/dronefreak/rdd2022-yolov8s),
  licence AGPL-3.0, téléchargés séparément (non inclus dans le dépôt).
- Modèles Qwen2.5 et Qwen2.5-VL : Alibaba Cloud, distribués via Ollama.
