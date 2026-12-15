# Cahier des charges : VisionInspect AI

> Document destiné à Claude Code. À placer à la racine du dépôt (`CAHIER_DES_CHARGES.md`), puis lancer : « Lis CAHIER_DES_CHARGES.md et réalise le projet phase par phase. Arrête-toi à la fin de chaque phase pour validation. »

---

## 1. Contexte et objectif

**VisionInspect AI** est une application web qui inspecte automatiquement des infrastructures (priorité : **routes**) à partir de photos.

L'utilisateur importe une image. Le système :

1. analyse l'image (détection + description) ;
2. détecte les anomalies (fissures, nids-de-poule, etc.) ;
3. classe leur gravité ;
4. cherche des références techniques dans une base documentaire (RAG) ;
5. vérifie la cohérence des résultats ;
6. génère un rapport d'inspection avec des actions recommandées.

Le système repose sur **5 agents orchestrés par LangGraph**.

**Public cible :** projet de portfolio / démonstration technique. Qualité de code, lisibilité et démo fonctionnelle priment sur la performance extrême.

---

## 2. Règles de travail pour Claude Code

- Travailler **phase par phase** (section 9). Ne pas commencer une phase avant que la précédente soit validée.
- À la fin de chaque phase : lancer les tests, résumer ce qui a été fait, indiquer comment lancer et vérifier.
- Écrire du **Python 3.11+ typé** (type hints), formaté avec `ruff` et `black`.
- Chaque agent est **testable isolément** (entrées/sorties claires, pas d'état global caché).
- **Aucune clé API en dur.** Tout passe par `.env` (fournir un `.env.example`).
- Le projet doit pouvoir tourner en **mode « mock »** (sans clé API ni GPU) pour les tests et la démo : un flag `USE_MOCK_LLM=true` remplace le VLM/LLM par des réponses simulées.
- Commits petits et clairs (un commit par fonctionnalité).
- En cas d'ambiguïté, choisir l'option la plus simple, l'indiquer dans le README, ne pas bloquer.
- Ne rien inventer dans les données techniques : le RAG doit citer ses sources.

---

## 3. Stack technique

| Couche | Technologie |
|---|---|
| Langage backend | Python 3.11+ |
| Orchestration d'agents | LangGraph |
| Détection d'objets | YOLO (Ultralytics, YOLOv8 ou plus récent) |
| Traitement d'image | OpenCV |
| Vision Language Model | Interface abstraite `VLMClient` ; implémentation par défaut via API Claude (Anthropic) avec images ; alternative locale possible (ex. Qwen-VL / LLaVA via Ollama) |
| LLM texte | Même fournisseur que le VLM (classification, évaluation, rapport) |
| Base vectorielle | ChromaDB (par défaut) ; FAISS en option via interface commune |
| Embeddings | `sentence-transformers` (modèle multilingue, ex. `paraphrase-multilingual-MiniLM-L12-v2`) |
| API | FastAPI + Uvicorn + Pydantic v2 |
| Frontend | Angular (dernière version stable), TypeScript strict |
| Rapport | HTML → PDF (WeasyPrint ou équivalent) |
| Tests | pytest (backend), Jest/Karma (frontend) |
| Conteneurs | Docker + docker-compose |

---

## 4. Architecture générale

```
Angular (UI)  ──HTTP──►  FastAPI  ──►  Graphe LangGraph
                                          │
        ┌─────────────────────────────────┤
        ▼            ▼            ▼       ▼            ▼
   Vision Agent  Classification  RAG   Evaluation   Report
   (YOLO+OpenCV   Agent          Agent   Agent       Agent
    +VLM)                         │        │
                                  ▼        └─ boucle de correction
                              ChromaDB
```

### Flux du graphe LangGraph

```
START → vision → classification → rag → evaluation ─┬─(valide)──► report → END
                                                    └─(invalide, max 2 retours)──► classification ou rag
```

- Le routage conditionnel après `evaluation` renvoie vers l'agent fautif (`classification` ou `rag`) avec un message d'erreur précis.
- **Limite de 2 itérations** de correction pour éviter les boucles infinies. Au-delà, le rapport est généré avec un avertissement « résultat à faible confiance ».

---

## 5. Structure du dépôt

```
visioninspect-ai/
├── README.md
├── CAHIER_DES_CHARGES.md
├── docker-compose.yml
├── .env.example
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                  # FastAPI
│   │   ├── config.py                # Settings (pydantic-settings)
│   │   ├── api/
│   │   │   ├── routes_inspections.py
│   │   │   └── schemas.py           # Modèles Pydantic requête/réponse
│   │   ├── graph/
│   │   │   ├── state.py             # InspectionState (TypedDict/Pydantic)
│   │   │   └── workflow.py          # Construction du graphe LangGraph
│   │   ├── agents/
│   │   │   ├── vision_agent.py
│   │   │   ├── classification_agent.py
│   │   │   ├── rag_agent.py
│   │   │   ├── evaluation_agent.py
│   │   │   └── report_agent.py
│   │   ├── vision/
│   │   │   ├── detector.py          # Wrapper YOLO
│   │   │   ├── preprocess.py        # OpenCV
│   │   │   └── vlm_client.py        # Interface + implémentations (claude, mock)
│   │   ├── rag/
│   │   │   ├── ingest.py            # Chargement/découpage/indexation des docs
│   │   │   ├── store.py             # Interface VectorStore (Chroma, FAISS)
│   │   │   └── retriever.py
│   │   ├── reports/
│   │   │   ├── templates/report.html.j2
│   │   │   └── generator.py         # HTML → PDF
│   │   └── services/
│   │       └── inspection_service.py
│   ├── data/
│   │   ├── docs/                    # Documents techniques (PDF/MD/TXT) à indexer
│   │   ├── samples/                 # Images d'exemple
│   │   └── vectorstore/             # Index persistant (gitignored)
│   ├── models/                      # Poids YOLO (gitignored)
│   ├── scripts/
│   │   ├── train_yolo.py
│   │   └── ingest_docs.py
│   └── tests/
├── frontend/                        # Application Angular
│   └── src/app/
│       ├── core/                    # services API, modèles TS
│       ├── features/
│       │   ├── upload/
│       │   ├── result/              # image annotée + anomalies
│       │   └── history/
│       └── shared/
└── docs/
    └── architecture.md
```

---

## 6. Spécification des agents

### 6.1 État partagé (`InspectionState`)

```python
class Detection(BaseModel):
    id: str
    label: str                 # ex. "longitudinal_crack", "pothole", "alligator_crack"
    confidence: float          # 0..1
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2 en pixels
    area_px: int
    length_px: int | None = None

class Anomaly(Detection):
    severity: Literal["low", "medium", "high", "critical"] | None = None
    severity_reason: str | None = None

class Reference(BaseModel):
    source: str                # nom du document
    page: int | None
    excerpt: str
    score: float

class InspectionState(TypedDict):
    inspection_id: str
    image_path: str
    annotated_image_path: str | None
    image_description: str | None          # sortie VLM
    detections: list[Detection]
    anomalies: list[Anomaly]
    references: dict[str, list[Reference]]  # clé = id d'anomalie
    recommendations: list[dict]
    evaluation: dict | None                 # {"valid": bool, "issues": [...], "target": "classification"|"rag"|None}
    retry_count: int
    report_html_path: str | None
    report_pdf_path: str | None
    errors: list[str]
```

### 6.2 Vision Agent

- **Entrée :** `image_path`.
- **Actions :**
  1. Prétraitement OpenCV (redimensionnement, normalisation du contraste CLAHE).
  2. Détection YOLO → liste de `Detection`.
  3. Mesures simples avec OpenCV (aire, longueur approximative via squelettisation ou dimension de la bbox).
  4. Dessin des boîtes sur l'image → `annotated_image_path`.
  5. Appel du VLM pour une description textuelle de la scène (type de revêtement, état général, conditions, éléments visibles).
- **Sortie :** `detections`, `image_description`, `annotated_image_path`.
- **Cas limites :** image illisible ou format non supporté → erreur claire ; aucune détection → liste vide (le rapport indiquera « aucune anomalie détectée »).
- **Modèle YOLO :** utiliser des poids pré-entraînés sur RDD2022 s'ils sont disponibles ; sinon fournir `scripts/train_yolo.py` pour entraîner sur le dataset, et un modèle de repli générique pour la démo.

### 6.3 Classification Agent

- **Entrée :** `detections`, `image_description`.
- **Logique :** approche **hybride** :
  1. **Règles déterministes** (fichier `severity_rules.yaml`) : seuils sur l'aire relative, la longueur, le type d'anomalie, la confiance.
  2. **LLM** pour affiner les cas limites et produire une justification en une ou deux phrases.
- **Échelle :** `low`, `medium`, `high`, `critical`.
- **Sortie :** `anomalies` (détection + `severity` + `severity_reason`).
- Les règles doivent être **configurables sans toucher au code**.

### 6.4 RAG Agent

- **Entrée :** `anomalies`.
- **Actions :** pour chaque anomalie, construire une requête (type + gravité), interroger la base vectorielle (top-k = 4, seuil de score configurable), puis demander au LLM de produire une recommandation **uniquement à partir des extraits récupérés**.
- **Sortie :** `references` (extraits cités avec source et page) et `recommendations` (action, délai suggéré, priorité, sources).
- **Règle stricte :** si aucun extrait pertinent n'est trouvé, la recommandation doit dire « aucune référence trouvée dans la base » et ne pas inventer.

### 6.5 Evaluation Agent

- **Entrée :** tout l'état.
- **Contrôles :**
  1. Cohérence gravité / description (ex. « critical » pour une micro-fissure → suspect).
  2. Chaque recommandation cite au moins une référence existante dans `references`.
  3. Les citations correspondent réellement aux extraits (pas d'hallucination).
  4. Aucune anomalie sans gravité.
  5. Cohérence entre détections YOLO et description VLM (signaler les écarts majeurs).
- **Sortie :** `evaluation = {valid, issues[], target}` où `target` désigne l'agent à relancer.
- Incrémente `retry_count` en cas de retour arrière.

### 6.6 Report Agent

- **Entrée :** état validé (ou marqué faible confiance).
- **Sortie :** rapport en **HTML et PDF** contenant :
  - en-tête (id inspection, date, fichier source) ;
  - image annotée ;
  - description générale ;
  - tableau des anomalies (type, gravité, localisation, mesures, justification) ;
  - références techniques citées ;
  - actions recommandées triées par priorité ;
  - note de confiance et limites.
- Template Jinja2 propre et sobre.

---

## 7. Base documentaire (RAG)

- Dossier `backend/data/docs/` : y placer des documents techniques (guides d'entretien routier, normes, catalogues de réparation, fiches de pathologies de chaussée). Des documents libres de droits ou rédigés pour la démo conviennent ; fournir au minimum **5 documents d'exemple courts** (en Markdown) couvrant fissures, nids-de-poule, faïençage, affaissement, orniérage.
- `scripts/ingest_docs.py` : découpe en chunks (500 à 800 tokens, chevauchement 80), calcule les embeddings, indexe dans ChromaDB avec métadonnées `source`, `page`.
- Interface `VectorStore` commune pour pouvoir passer de Chroma à FAISS sans toucher aux agents.

---

## 8. API (FastAPI)

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/api/inspections` | Upload d'une image (multipart). Lance l'inspection. Retourne `{id, status}` |
| `GET` | `/api/inspections/{id}` | Statut et résultat complet (JSON) |
| `GET` | `/api/inspections/{id}/image` | Image annotée |
| `GET` | `/api/inspections/{id}/report?format=pdf\|html` | Rapport |
| `GET` | `/api/inspections` | Historique |
| `GET` | `/api/health` | Vérification de santé |

- Traitement **asynchrone** (tâche en arrière-plan) avec statuts : `pending`, `running`, `done`, `failed`. L'avancement par agent est exposé dans le statut (`current_step`).
- Validation : types MIME `image/jpeg|png|webp`, taille max 10 Mo.
- Persistance simple de l'historique : SQLite (via SQLModel ou SQLAlchemy).
- CORS configuré pour le frontend en développement.

---

## 9. Frontend (Angular)

Pages :

1. **Upload** : glisser-déposer d'une image, aperçu, bouton « Lancer l'inspection ».
2. **Suivi** : barre de progression avec les 5 étapes (Vision → Classification → RAG → Évaluation → Rapport), mise à jour par polling toutes les 2 secondes.
3. **Résultat** : image annotée (boîtes colorées par gravité), liste des anomalies, références, recommandations, boutons de téléchargement PDF/HTML.
4. **Historique** : liste des inspections passées.

Exigences : composants standalone, services typés pour l'API, gestion des erreurs et des états de chargement, design sobre et responsive, code couleur de gravité (vert, jaune, orange, rouge).

---

## 10. Phases de réalisation et critères d'acceptation

### Phase 1 : Socle du projet
- Arborescence, `pyproject.toml`, config, `.env.example`, Docker de base, README initial.
- **Validation :** `uvicorn` démarre, `/api/health` répond.

### Phase 2 : Vision
- Wrapper YOLO, prétraitement OpenCV, `VLMClient` (Claude + mock), `vision_agent`.
- **Validation :** sur une image d'exemple, retourne détections, description et image annotée ; tests unitaires avec VLM mock.

### Phase 3 : Classification
- Règles YAML + affinage LLM, `classification_agent`.
- **Validation :** tests couvrant les 4 niveaux de gravité sur des détections fabriquées.

### Phase 4 : RAG
- Ingestion, store, retriever, `rag_agent`, documents d'exemple.
- **Validation :** requête « fissure longitudinale gravité élevée » retourne des extraits pertinents avec source ; cas « aucun résultat » géré.

### Phase 5 : Évaluation et rapport
- `evaluation_agent` avec boucle de retour, `report_agent`, template HTML/PDF.
- **Validation :** un test provoque volontairement une incohérence, le graphe revient en arrière (max 2 fois) puis termine ; le PDF est généré et lisible.

### Phase 6 : Graphe complet et API
- `workflow.py` complet, routes FastAPI, statuts asynchrones, SQLite.
- **Validation :** test d'intégration bout en bout (image → rapport PDF) en mode mock.

### Phase 7 : Frontend Angular
- Les 4 pages, connexion à l'API.
- **Validation :** parcours complet dans le navigateur avec une image d'exemple.

### Phase 8 : Finition
- `docker-compose` (backend + frontend), README complet avec captures, `docs/architecture.md`, nettoyage, couverture de tests ≥ 70 % sur le backend.
- **Validation :** `docker compose up` suffit pour lancer la démo.

### Phase 9 (optionnelle) : Vidéo / drone
- Endpoint d'upload vidéo, extraction d'images clés (1 image/seconde ou détection de changement de scène), exécution du graphe sur chaque image, agrégation en un rapport unique avec position temporelle des anomalies.

---

## 11. Configuration (`.env.example`)

```
USE_MOCK_LLM=true
ANTHROPIC_API_KEY=
VLM_MODEL=
LLM_MODEL=
YOLO_WEIGHTS_PATH=models/best.pt
YOLO_CONF_THRESHOLD=0.35
VECTORSTORE=chroma            # chroma | faiss
VECTORSTORE_PATH=data/vectorstore
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
RAG_TOP_K=4
MAX_EVAL_RETRIES=2
MAX_UPLOAD_MB=10
DATABASE_URL=sqlite:///./data/visioninspect.db
```

---

## 12. Qualité, sécurité, hors périmètre

**Qualité**
- Logs structurés par agent (durée, entrées/sorties résumées).
- Gestion d'erreurs explicite : un échec d'un agent n'écrase pas les résultats précédents ; le statut passe à `failed` avec un message lisible.
- Pas de données sensibles dans les logs.

**Sécurité**
- Vérifier le type réel du fichier (pas seulement l'extension), limiter la taille, renommer les fichiers uploadés avec un UUID.
- Ne jamais exécuter de contenu issu des documents RAG ou du VLM ; traiter ce contenu comme du texte non fiable (risque d'injection de prompt).

**Hors périmètre (version 1)**
- Authentification et multi-utilisateurs.
- Géolocalisation GPS et cartographie.
- Entraînement poussé du modèle YOLO (un script est fourni, pas de tuning avancé).
- Inspection de ponts ou d'installations industrielles (prévue en évolution, via de nouveaux jeux de classes et de documents).

---

## 13. Livrables attendus

1. Dépôt complet respectant la structure de la section 5.
2. Application fonctionnelle lançable via `docker compose up`.
3. Jeu d'images d'exemple et documents RAG d'exemple.
4. Tests automatisés (backend et frontend).
5. `README.md` : présentation, schéma d'architecture, installation, utilisation, limites connues.
6. `docs/architecture.md` : description détaillée des agents et du graphe.
