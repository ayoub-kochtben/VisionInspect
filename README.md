# VisionInspect AI

**Automated road inspection by 5 AI agents orchestrated with LangGraph.**
Upload a photo (or a drone video) of a road: the system spots the damage (cracks, alligator
cracking, potholes), assesses its severity, looks up the appropriate repairs in a document
knowledge base, checks the overall consistency and produces an HTML/PDF report.

> Technical demo project (portfolio). It runs **fully locally and for free** (YOLO + Qwen via
> Ollama), with Claude as an option, and has a **mock mode** that works without a GPU, without
> any model and without an API key.

![Inspection result: longitudinal crack on a real road](docs/screenshots/resultat.jpg)

## Demo

Full run on a real street photo, with YOLO and Qwen running locally: upload → the 5 agents →
annotated result (longitudinal crack, high severity, located by the vision model) → recommended
action and the technical document it is based on.

![Demo: upload, analysis by the 5 agents, result](docs/screenshots/demo.gif)

## Table of contents

- [Demo](#demo)

- [Features](#features)
- [How it works: the 5 agents](#how-it-works-the-5-agents)
- [Models used](#models-used)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Tests and quality](#tests-and-quality)
- [Repository structure](#repository-structure)
- [Known limitations](#known-limitations)
- [Credits and licenses](#credits-and-licenses)

## Features

- **Upload** an image (JPEG, PNG, WEBP, 10 MB max) by drag and drop, or a **video**
  (MP4, MOV, AVI, WEBM: 1 frame analysed per second, single timestamped report).
- **Real-time tracking** of the 5 analysis steps.
- **Result**: annotated image (color by severity), anomalies with measurements and justification,
  recommended actions sorted by priority, document excerpts used, **PDF** and **HTML** report.
- **History** of inspections (SQLite).
- **Reliability**: correction loop between agents, recommendations always sourced
  ("no reference found" rather than an invention), figures written by the code, not by the LLM.

| Close-up pothole | Recommendations and references | History |
|---|---|---|
| ![Close-up pothole](docs/screenshots/gros_plan.jpg) | ![Recommendations](docs/screenshots/recommandations.jpg) | ![History](docs/screenshots/historique.jpg) |

> The user interface is in French.

## How it works: the 5 agents

```
Angular (UI)  ──HTTP──►  FastAPI  ──►  LangGraph graph

START → Vision → Classification → RAG → Evaluation ─┬─(valid)─────────────────────► Report → END
                                                    └─(inconsistent, ≤ 2 retries)─► Classification | RAG
```

| # | Agent | What it does | Tools |
|---|---|---|---|
| 1 | **Vision** | Finds *where* the defects are (boxes, measurements) and describes the scene in text. If the detector finds nothing (e.g. a close-up), the vision model locates the defects itself. | YOLOv8s RDD2022, OpenCV, Qwen2.5-VL |
| 2 | **Classification** | Assigns a severity (low → critical) from threshold rules; the LLM may only adjust it by one level towards a nearby threshold and adds a comment. | `severity_rules.yaml`, Qwen2.5 |
| 3 | **RAG** | Searches the technical sheets for the excerpts matching the defect and its severity, then writes the action and the deadline from those excerpts only. | ChromaDB, Qwen2.5 |
| 4 | **Evaluation** | Checks consistency (severity vs. measurements, real sources, word-for-word quotes, agreement between YOLO and the description) and sends the work back to the faulty agent. | rules in code |
| 5 | **Report** | Severity-colored annotated image and HTML / PDF report. | Jinja2, xhtml2pdf / WeasyPrint |

Details (shared state, contract of each agent, security) are in
[docs/architecture.md](docs/architecture.md) (in French).

## Models used

| Role | Default model | Where it runs |
|---|---|---|
| Defect detection | [YOLOv8s trained on RDD2022](https://huggingface.co/dronefreak/rdd2022-yolov8s) (mAP@50 ≈ 61 %) | local (CPU or GPU) |
| Image description + fallback localization | Qwen2.5-VL 3B | local, via [Ollama](https://ollama.com) |
| Text tasks (severity, recommendations) | Qwen2.5 7B | local, via Ollama |
| Alternative | Claude (Anthropic API) | cloud, API key |
| Mock mode | deterministic answers + OpenCV detector | local, no model |

YOLO recognizes 4 classes: longitudinal crack, transverse crack, alligator cracking, pothole.
It was trained on road views taken from a vehicle; on a **close-up**, Qwen2.5-VL takes over
(defect labelled « détecté par le modèle de vision », i.e. "detected by the vision model").

## Installation

### Option 1: Docker (mock mode, the fastest)

```bash
docker compose up --build
```

- Interface: <http://localhost:8080>
- API and OpenAPI documentation: <http://localhost:8000/docs>

To include YOLO and sentence-transformers (image of about 2 GB):
`INSTALL_ML=true docker compose up --build`.

### Option 2: full local installation (YOLO + Qwen)

Prerequisites: Python 3.11+, Node.js 20+, [Ollama](https://ollama.com).

```bash
# 1. Backend
cd backend
python -m venv .venv
.venv/Scripts/activate              # Windows; Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ml]"

# 2. YOLO RDD2022 weights (22 MB, not versioned)
curl -L -o models/best.pt https://huggingface.co/dronefreak/rdd2022-yolov8s/resolve/main/best.pt

# 3. Local models
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:7b
```

Create a `.env` file at the root of the repository (see [.env.example](.env.example)):

```
USE_MOCK_LLM=false
LLM_PROVIDER=ollama
```

Then start both servers:

```bash
# Backend
cd backend
uvicorn app.main:app --port 8000

# Frontend (another terminal)
cd frontend
npm install
npm start                           # http://localhost:4200
```

To use **Claude** instead of Qwen: `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY=sk-ant-...`.

## Usage

1. Open <http://localhost:4200> and drop an image. **Real photos** are provided in
   [backend/data/samples/real/](backend/data/samples/real/): 8 RDD2022 photos from 6 countries
   (India, Japan, Norway, Czech Republic, China by car, motorbike and drone), covering the 4 damage
   types and a healthy road.
2. Click « Lancer l'inspection » (start the inspection) and follow the 5 steps (about 1 minute
   with Qwen running locally).
3. Review the result and download the PDF or HTML report.

### API

| Method | Route | Description |
|---|---|---|
| `POST` | `/api/inspections` | Upload an image (multipart, `file` field) → `{id, status}` |
| `POST` | `/api/inspections/video` | Upload a video (100 MB max) |
| `GET` | `/api/inspections/{id}` | Status, current step and JSON result |
| `GET` | `/api/inspections/{id}/image` | Annotated image |
| `GET` | `/api/inspections/{id}/report?format=pdf\|html` | Report |
| `GET` | `/api/inspections` | History |
| `GET` | `/api/health` | Mode, detector, models, indexed documents |

```bash
curl -F "file=@backend/data/samples/real/Japan_012178.jpg;type=image/jpeg" http://localhost:8000/api/inspections
```

### Retraining YOLO

```bash
python scripts/train_yolo.py --convert-voc <xml_rdd2022> datasets/rdd2022/labels/train
python scripts/train_yolo.py --data datasets/rdd2022 --model yolov8s.pt --epochs 50
```

The resulting weights are copied to `backend/models/best.pt` and used at the next start.

## Configuration

Everything is set through environment variables or `.env`; no key is written in the code.

| Variable | Default | Role |
|---|---|---|
| `USE_MOCK_LLM` | `true` | Mock answers, no model |
| `LLM_PROVIDER` | `claude` | `ollama` (local) or `claude` (API) when `USE_MOCK_LLM=false` |
| `VLM_MODEL` / `LLM_MODEL` | Ollama: `qwen2.5vl:3b` / `qwen2.5:7b`; Claude: `claude-opus-5-5` | Vision model / text model |
| `ANTHROPIC_API_KEY` | — | Claude API key |
| `OLLAMA_BASE_URL` / `OLLAMA_TIMEOUT_S` | `http://localhost:11434` / `300` | Ollama server |
| `YOLO_WEIGHTS_PATH` | `models/best.pt` | YOLO weights; fallback OpenCV detector if missing |
| `YOLO_CONF_THRESHOLD` | `0.35` | Detection confidence threshold |
| `VLM_FALLBACK_DETECTION` | `true` | Localization by Qwen2.5-VL when YOLO finds nothing |
| `VECTORSTORE` | `chroma` | `chroma`, `faiss` or `memory` |
| `EMBEDDING_BACKEND` | `auto` | `sentence-transformers` if installed, otherwise hashing |
| `RAG_TOP_K` / `RAG_SCORE_THRESHOLD` | `4` / `0.25` | Maximum number of excerpts and minimum score |
| `MAX_EVAL_RETRIES` | `2` | Maximum number of evaluation retries |

Severity thresholds can be changed without touching the code in
[backend/config/severity_rules.yaml](backend/config/severity_rules.yaml).

## Tests and quality

```bash
cd backend
pytest                                   # 128 tests (agents, graph, API, mocked LLM clients)
ruff check app tests && black --check app tests

cd frontend
npx ng test --watch=false                # 22 tests (Vitest)
```

The tests need no GPU, no Ollama and no API key: the models are mocked, including the problematic
real answers encountered with Qwen (Chinese word, « @@@@ » loop, out-of-frame boxes, wrong
numeric justification).

## Repository structure

```
backend/
  app/agents/        the 5 agents + severity rules
  app/graph/         shared state and LangGraph graph
  app/vision/        detectors (YOLO, OpenCV), preprocessing, VLM clients (Claude, Ollama, mock)
  app/rag/           chunking, embeddings, vector store
  app/reports/       Jinja2 template and PDF generation
  config/            severity_rules.yaml
  data/docs/         technical sheets (RAG knowledge base)
  data/samples/      synthetic images (tests) and real photos (real/)
  scripts/           document ingestion, sample generation, YOLO training
  tests/
frontend/            Angular application (upload, tracking, result, history)
docs/                architecture and screenshots
```

## Known limitations

- **Thin cracks and drone views**: YOLO misses some of them (≈ 55 % mAP on cracks).
- **Qwen2.5-VL 3B** is a small model: it often describes the surface as « concrete » and its
  fallback localization is reliable mainly for obvious defects (potholes).
- **Measurements in pixels**: without calibration (scale, altitude), severity thresholds are relative to the image.
- **Technical sheets written for the demo**: 5 non-normative sheets (in French), indicative deadlines.
- **No authentication**: do not expose the API publicly as is.
- Analyses run inside the FastAPI process: an ongoing inspection fails if the server restarts.

## Credits and licenses

- Photos in `backend/data/samples/real/`: **RDD2022** dataset (Arya et al., 2022),
  **CC BY-SA 4.0** license, details in [SOURCES.md](backend/data/samples/real/SOURCES.md).
- YOLO weights: [dronefreak/rdd2022-yolov8s](https://huggingface.co/dronefreak/rdd2022-yolov8s),
  AGPL-3.0 license, downloaded separately (not included in the repository).
- Qwen2.5 and Qwen2.5-VL models: Alibaba Cloud, distributed via Ollama.
