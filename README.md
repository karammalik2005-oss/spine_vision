# Spine Vision

A capstone web app for analyzing lateral lumbar spine X-rays. You upload a lateral radiograph, the backend runs segmentation to outline vertebrae `L1–L5` and disc gaps `G1–G4`, checks five lumbar conditions using geometry plus trained ML models, and builds a structured report you can inspect alongside the visual overlays and a follow-up Q&A panel.

> Educational and research prototype only — not cleared for clinical diagnosis.

---

## What it checks

| Condition | Script | How it measures | Test Set (`Pos` / `Ctrl`) | Accuracy |
| --- | --- | --- | --- | --- |
| **Lumbar Lordosis** | `ml/scripts/diagnose_lordosis.py` | Endplate Cobb angle + centroid-spline curvature ensemble (`lordosis_classifier.json`) + `> 48°` hyperlordosis band | 243 (`139` / `104`) | **84.36%** |
| **Spondylolisthesis** | `ml/scripts/diagnose_spondylolisthesis.py` | Endplate-aligned posterior-wall Meyerding offset + `SoftArgmaxCornerNet` (`s1_softargmax.pt`) for `L5–S1` + translation ensemble (`spond_classifier.json`) | 204 (`100` / `104`) | **82.84%** (`83.66%` measurable) |
| **Compression Fracture** | `ml/scripts/diagnose_compression_fracture.py` | Column-matched Genant & Eastell anterior/middle/posterior vertebral height ratios with adaptive multi-scale segmentation recovery | 116 (`12` / `104`) | **94.83%** (`95.65%` measurable) |
| **Disc Degeneration** | `ml/scripts/diagnose_disc_degeneration.py` | `1:1` Farfan optical disc height index (including `L5–S1`), endplate sclerosis/osteophyte/vacuum Z-scores, and disc-corridor MIL ConvNets (`disc_corridor_net.pt`, `disc_classifiers.json`) | 303 (`100` / `203`) | **81.19%** (`80.53%` per-fold nested OOF) |
| **Herniated Disc** | `ml/scripts/diagnose_herniated_disc.py` | Auto-facing bilateral posterior vertebral alignment, focal contour curvature, segmental wedging, and calibrated corridor/radiomics ensemble | 251 (`48` / `203`) | **88.84%** |

All reported accuracies come from 5-fold stratified out-of-fold validation (strict nested CV for disc models, plus disjoint pretraining cohorts for `s1_softargmax.pt` and auxiliary VinDr pretraining). Full citations, dataset sources, per-image logs, and parameter tuning notes are in:
- [`ml/validation/REFERENCES.md`](ml/validation/REFERENCES.md) (vertebral geometry cohorts)
- [`ml/validation/DISC_REFERENCES.md`](ml/validation/DISC_REFERENCES.md) (disc cohorts & full source URLs)
- [`ml/validation/DISC_TUNING_LOG.md`](ml/validation/DISC_TUNING_LOG.md)

---

## How the pipeline fits together

1. **Frontend (`frontend/`):** React 18 + Vite + Tailwind app with JWT login/registration, drag-and-drop X-ray upload (plus an optional developer mode to attach custom masks), step-by-step scan progress polling, interactive zoomable overlay viewer, light/dark mode, report export (`html2pdf.js`), and a Q&A dock.
2. **Backend (`backend/`):** Node/Express API (port `5001`) backed by MongoDB (runs either against your own Mongo instance or an embedded `mongodb-memory-server` out of the box). On upload it creates a background job (`pipelineRunner.js`) that runs segmentation, launches all five Python scripts in `ml/scripts/`, and passes only structured metrics and script caveats to an OpenAI-compatible LLM (`llmReportService.js`, with a deterministic template fallback when no API key is configured).
3. **ML layer (`ml/`):** Python workers called via `execFile`. `ml/segment.py` runs YOLO11 segmentation (`models/best.pt` for vertebral bodies with padded/CLAHE fallback when crops are tight, and `models/disc_gap.pt` for intervertebral spaces `G1–G4`), then each diagnostic script reads the image + masks and writes an annotated PNG overlay and one JSON payload to stdout.

---

## Folder layout

```text
spine_vision/
├── backend/                  # Express REST API, auth, Mongo models, ML bridges, LLM service
│   ├── config/               # Env loader and Mongo connection (embedded or external)
│   ├── controllers/          # Auth, scan upload/status, LLM report & Q&A endpoints
│   ├── middleware/           # JWT auth, Joi validation, multer uploads, error & rate handling
│   ├── models/               # Mongoose schemas (User, Scan)
│   └── services/             # pipelineRunner, segmentationBridge, diagnosisBridge, llm services
├── frontend/                 # React + Vite SPA
│   └── src/
│       ├── api/              # Axios client & endpoints
│       ├── components/       # Upload zone, dashboard stepper, overlay gallery, AskDock, theme toggle
│       ├── pages/            # Login, Register, Dashboard
│       └── stores/           # Zustand auth, diagnosis, and theme stores
├── ml/                       # Python segmentation, feature extraction, diagnostic scripts & models
│   ├── models/               # YOLO weights (best.pt, disc_gap.pt) + calibrated ML models
│   ├── scripts/              # 5 independent diagnostic CLI scripts
│   ├── utils/                # io_helpers.py (COCO/SV mask loading, facing detection) & ml_models.py
│   └── validation/           # Reproducible training/validation harnesses, references & tuning logs
└── Dockerfile
```

---

## Running locally

### Prerequisites
- Node.js 20+
- Python 3.10+ (conda or venv) with dependencies from `ml/requirements.txt`

### 1. Python environment
```bash
cd ml
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Make sure `ml/models/best.pt` and `ml/models/disc_gap.pt` are present (the trained `lordosis_classifier.json`, `s1_softargmax.pt`, `spond_classifier.json`, `disc_corridor_net.pt`, and `disc_classifiers.json` files are already included in `ml/models/`).

### 2. Backend
```bash
cd backend
cp .env.example .env
```

Open `backend/.env` and set:
- `JWT_SECRET` and `JWT_REFRESH_SECRET` (random hex strings, e.g. `node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"`)
- `PYTHON_PATH` pointing to your Python binary (for example `../ml/venv/bin/python3`)
- Optionally `OPENAI_API_KEY` (and `OPENAI_BASE_URL` if using a custom provider); if left blank, the backend generates reports cleanly using the built-in template fallback.
- By default `USE_EMBEDDED_MONGO=true` starts a local MongoDB instance automatically on port `27018`.

Install packages and start the server:
```bash
npm install
npm run dev
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Known notes & caveats

- Designed for **lateral lumbar radiographs** (`PNG` / `JPEG`). The upload filter accepts `.dcm` MIME/extension entries, though downstream OpenCV decoding expects standard image formats rather than raw DICOM pixel data.
- `report` text is strictly grounded in the JSON metrics and caveats emitted by each Python script — the language model never inspects raw X-ray pixels directly.
- Radiographic disc herniation screening relies on silhouette margins, posterior protrusion, endplate wedging, and canal radiomics; soft-tissue herniation always requires MRI for definitive confirmation.
