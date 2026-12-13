# Anjali — Bharatanatyam Learning Platform

Anjali is a learning platform for exploring Bharatanatyam hasta (hand gestures)
and Navarasa (the nine emotional flavours), with optional camera-based
recognition for personal practice.

The React frontend calls a FastAPI backend for Mudra and Navarasa predictions.
Authentication, saved progress, and MongoDB persistence are **not implemented**.
Navarasa recognition is experimental; neither model output nor its probability
is a verification of performance or correctness.

## Current features

- Responsive landing page and navigation.
- Introductory study cards for six single-hand gestures and all nine Navarasas.
- Practice page with optional live camera preview, explicit capture-and-predict
  for Mudra or Navarasa, permission/error states, and local target selection.
- Login and registration forms that do not send or store credentials.
- Learning and profile pages that clearly state persistence is not available.
- FastAPI welcome (`/`) and health (`/health`) routes, plus image-upload
  recognition endpoints for Mudra and experimental Navarasa.
- Vite development proxy for `/api` and `/health`.
- Offline ML baseline experiments and feature-validation reports under `ml/`.

The gesture notes are introductory summaries, not expert-verified instruction.
Forms and interpretations can vary by lineage and context; study technique with
a qualified Bharatanatyam teacher. Navarasa reflection prompts are not a
technical assessment. Recognition results are model predictions, not verified
instruction or performance evaluations.

## Technology

- Frontend: React, Vite, JavaScript, React Router, Axios.
- Backend: Python, FastAPI, Uvicorn, MediaPipe, OpenCV, NumPy, and
  scikit-learn.
- MongoDB Atlas configuration is not currently used by the application.

## Project layout

```text
.
├── backend/
│   ├── app/
│   │   └── main.py
│   └── requirements.txt
├── docs/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── data/
│   │   ├── pages/
│   │   └── services/
│   └── package.json
├── ml/
├── .env.example
└── README.md
```

## Requirements

- Node.js 20.19+ (or 22.12+) and npm, as required by the installed Vite line.
- Python 3.12 (selected for the pinned MediaPipe and scientific Python wheels).
- A modern browser for the camera preview.
- MongoDB is **not required** for the current phase.

## Setup

### 1. Configure environment

Copy `.env.example` to `.env` at the project root for Vite. Leave
`VITE_API_BASE_URL` empty during local development to use the Vite `/api` proxy.
For a deployed frontend, set it to the backend origin without an `/api` suffix.
Set `CORS_ALLOWED_ORIGINS` in the backend process environment (or Render's
environment settings) to the exact frontend origin; FastAPI does not load the
root `.env` file. Do not put database credentials or other secrets in frontend
variables.

### 2. Install frontend dependencies

```powershell
cd frontend
npm install
```

### 3. Install backend dependencies

```powershell
cd ..\backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run locally

Start the backend from the repository root in one terminal:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation
is at `http://127.0.0.1:8000/docs`.

Start the frontend in a second terminal:

```powershell
cd frontend
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). Camera
access works on localhost or HTTPS and requires explicit browser permission.
Live video is previewed locally; only a still image is uploaded after explicit
capture.

## Checks

From `frontend/`:

```powershell
npm run lint
npm run build
```

Backend smoke check:

```powershell
.\backend\.venv\Scripts\python.exe -c "from backend.app.main import app; print(app.title)"
```

## API (current)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Welcome message |
| GET | `/health` | Health status (inference assets are initialized at startup) |
| POST | `/api/recognition/mudra` | Predict from one image uploaded as multipart `file` |
| POST | `/api/recognition/navarasa` | Experimental prediction from one image uploaded as multipart `file` |

FastAPI's OpenAPI schema and Swagger UI are available at `/openapi.json` and
`/docs`.

## Offline ML models

The prepared feature arrays and source manifests are under `ml/dataset_output/`.
To validate prepared features and train the selected models from the project
root:

```powershell
python -m pip install -r .\ml\requirements-ml.txt
python .\ml\train_baselines.py --validate-only
python .\ml\train_models.py --task mudra
python .\ml\train_models.py --task navarasa
```

Validation reports, test metrics, per-class reports, and confusion matrices are
written under `ml/reports/`; selected scikit-learn pipelines and class mappings
are written under `ml/models/mudra/` and `ml/models/navarasa/`. The selected
model includes its scaler pipeline; a separate scaler file is not needed.
Failed MediaPipe detections remain in the manifests and are excluded from
fitting/scoring without imputation. Metrics are conditional on landmark
detection.

The prediction helpers are `ml/predict_mudra.py` and
`ml/predict_navarasa.py`. Mudra uses 63 hand-landmark values. Navarasa expects a
combined 1,486-value vector ordered as 1,434 face-landmark values followed by
52 blendshape scores.

The Navarasa filename-prefix groups are not verified performer identities.
Exact-duplicate grouping does not guarantee performer-independent or
near-duplicate-independent evaluation. Do not treat these baseline results as
product accuracy claims.

## Roadmap and limitations

- **Phase 1–2:** project setup and learning UI.
- **Phase 3:** recognition APIs and configurable CORS are implemented;
  authentication, persistence, and MongoDB integration are not.
- **Phase 4–5 (in progress):** improve dataset provenance, establish
  performer-independent evaluation, review near duplicates, and develop
  expert-reviewed recognition systems.
- **Phase 6:** local backend/frontend recognition integration is implemented;
  public deployment remains pending.

Authentication forms are interface-only and do not submit passwords. Practice
progress is not persisted. Camera images are sent only after the user explicitly
captures an image. The Navarasa model is experimental. Mudra reference artwork
is not included; current cards are clearly identified as study notes, not
hand-shape references.
