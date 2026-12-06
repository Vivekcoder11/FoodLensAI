# Food Lens AI

An end-to-end local food journal and machine-learning computer vision project. No LLM, RAG, generative AI, API keys or paid AI service. The frontend uses React with a quiet cream-and-forest-green editorial design: serif headings, traditional borders and straightforward forms.

## What works before training

- Upload and preview a food photo (JPG/PNG/WebP); manual food selection and editable portions.
- Nutrition calculations using an explicitly illustrative 40-food catalog, including Indian dishes.
- Nearest-neighbor nutrition recommendations, meal history and deletion, SQLite by default, PostgreSQL configurable.
- FastAPI interactive API documentation and model-file status. Without weights the API never fabricates classifications.

## What requires training

| Module | Algorithm | Artifact |
|---|---|---|
| Single-food recognition | EfficientNet-B0 transfer learning | `models/classifier.pt` |
| Multiple food detection / segmentation | YOLOv8, custom data | `models/detector.pt` |
| Portion estimate from mask and plate diameter | Random Forest | `models/portion.joblib` |
| Optional appearance-based freshness | EfficientNet-B0 | `models/freshness.pt` |

Models are loaded locally. Multi-food detection takes precedence; classifier fallback predicts one food. If no regression estimate is available, known foods receive a clearly labeled default serving that you must confirm/edit. The starter catalog does not cover every classifier class; unmatched food is explicitly flagged as missing, not assumed zero nutrition.

## Quick start (Windows PowerShell)

Install Python 3.11 or 3.12 and Node.js 20.19+ or 22+. Extract the ZIP, open its `food-lens-ai` directory in VS Code, and open the terminal there.

**Terminal 1 — backend**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --reload
```

If PowerShell blocks activation, run commands using `.\.venv\Scripts\python.exe` in place of `python`, without activating the environment, or use a CMD terminal. API: http://127.0.0.1:8000/docs .

**Terminal 2 — frontend** (from project root)

```powershell
cd frontend
npm install
npm run dev
```

Visit http://localhost:5173 . Click **Add a food** and **Calculate nutrition** or **Save meal** even without ML models. You may select an image first. Use the camera app on your phone or computer to take a photo and upload it; continuous webcam inference is not implemented.

## Train actual ML models (from project root, active venv)

```powershell
python -m pip install -r backend/requirements-ml.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Use matching PyTorch/torchvision versions for your system; for NVIDIA CUDA installation see https://pytorch.org/get-started/locally/ . CPU training works but can be slow. Food-101 is a multi-GB download and not included.

### 1. Food classification

```powershell
python -m backend.ml.train_classifier --dataset food101 --download --epochs 5 --batch 16 --mlflow
```

The first run downloads Food-101 and ImageNet transfer-learning weights. Use `--no-pretrained` for training from scratch. For a curated Indian-food dataset, arrange images in `data/custom/train/<class>/`, `val/<class>/`, `test/<class>/` with identical class folder names; use nutrition IDs like `chapati` and `paneer_curry`. Then:

```powershell
python -m backend.ml.train_classifier --dataset folder --data data/custom --epochs 10 --batch 16
```

This saves the checkpoint selected by validation macro F1, evaluates on a separate held-out test set, and writes `models/classifier.metrics.json`. Restart the API after training. No accuracy is promised or pre-filled.

### 2. Multi-item detection and segmentation

Prepare annotated data yourself (or use a licensed dataset converted to YOLO format). Copy `data/yolo.example.yaml` to `data/yolo.yaml`, update the absolute path and class mapping. Include `images/train`, `images/val`, `images/test` and corresponding `labels/` folders. Detection annotations use class + normalized center x/y/width/height; segmentation uses class + normalized polygon coordinates. Do not use detection labels for segmentation.

```powershell
python -m backend.ml.train_detector --data data/yolo.yaml --task segment --epochs 50 --batch 8 --test
```

Or use `--task detect` for boxes only. Add `--device cpu` or `--device 0` as needed. This produces `models/detector.pt` and actual validation or held-out test metrics. Generic COCO weights are only a starting point, not a trained Indian food detector. Restart the API.

### 3. Portion regression

Fill `data/portion_template.csv` and save a copy as `data/measurements.csv`. Each row must have a meal ID, food label, normalized mask area / full image area (0–1), plate diameter in cm (10–50), and scale-measured grams (1–2000). Collect consistent overhead photos with consistent framing; mask area alone does not provide volume. Use at least 30 measured rows across 5 distinct meals as a script minimum, preferably hundreds across varied meals.

```powershell
python -m backend.ml.train_portion --csv data/measurements.csv
```

The group-split test metrics are saved in `models/portion.metrics.json`. At inference use a segmentation checkpoint and provide plate diameter. Restart API. Treat estimates as approximate; confirm portions manually.

### 4. Optional freshness model

Prepare `data/freshness/train`, `val` and `test` folders with identical appearance class folders (e.g., `fresh_apple`, `spoiled_apple`).

```powershell
python -m backend.ml.train_classifier --dataset folder --data data/freshness --output models/freshness.pt --epochs 10
```

Restart API to expose the freshness control. This is a visual label classifier and cannot certify food safety.

## Replace the illustrative nutrition catalog with actual source records

Download USDA FoodData Central CSV data from https://fdc.nal.usda.gov/download-datasets/ . Fill `data/fdc_mapping_template.csv` with your label ID, display name, corresponding FDC ID and serving grams (select the actual recipe in FoodData Central). Save as `data/fdc_mapping.csv`. Back up the starter CSV before replacing it:

```powershell
python -m backend.ml.import_nutrition --fdc-dir path/to/extracted/csv --mapping data/fdc_mapping.csv --output data/nutrition_verified.csv
```

Inspect resulting values and coverage, then replace `data/nutrition.csv` with the verified catalog and restart backend. The importer requires standard nutrient IDs 1008, 1003, 1005, 1004 and fails for incomplete entries. It does not invent missing values. Make sure source units are kcal and grams per 100g. Starter values are example approximations, not verified FDC records.

## MLOps

`--mlflow` records the classifier's training/validation history and test metrics. Open tracking UI with `mlflow ui` (from project root). To use DVC, initialize Git and DVC if not already initialized, then track actual data and trained weights:

```powershell
git init
dvc init
dvc add data/custom models/classifier.pt
git add .dvc .dvcignore data/custom.dvc models/classifier.pt.dvc
```

Add an appropriate DVC remote before `dvc push` (optional). This is local experiment tracking and data versioning support, not a deployed CI/CD system. See `docs/ML_WORKFLOW.md` for dataset sources and evaluation design.

## PostgreSQL and Docker

SQLite is created automatically for local use. To use an existing PostgreSQL DB, copy `.env.example` to `.env`, uncomment and update DATABASE_URL to your credentials, and create the database first. SQLAlchemy creates the initial table automatically. Or run Docker Desktop and from root:

```powershell
docker compose up --build
```

This launches PostgreSQL, FastAPI and Nginx serving the React production build at http://localhost:5173 . By default the image is lightweight manual mode. To enable already-trained model artifacts, put them in `models/`, and build with:

```powershell
$env:INSTALL_ML="true"
docker compose up --build
```

This ML image can be large; CPU inference by default. Docker GPU pass-through is not configured. Compose binds services to localhost and uses a development database password. Change it for any nonlocal environment. This app is a single-user local prototype, without authentication, so do not expose it to the public internet without authentication, authorization and rate limiting. Uploaded images are processed in memory; saved meals store food labels and nutrition, not images.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Model-file availability |
| GET | `/api/catalog` | Nutrition reference catalog |
| POST | `/api/analyze` | Multipart image + optional plate diameter |
| POST | `/api/freshness` | Optional visual freshness classifier |
| POST | `/api/nutrition` | Calculate meal + KNN recommendations |
| POST | `/api/meals` | Save meal |
| GET | `/api/meals` | Recent history |
| DELETE | `/api/meals/{id}` | Remove meal |

Example request JSON for `/api/nutrition`: `{"items":[{"label":"rice","grams":150},{"label":"dal","grams":100}],"goal":"similar"}`.

## Tests

From the project root:

```powershell
python -m pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q
```

Training and external dependencies require downloads. The project is not a medical or food-safety product. Always review estimates; food photographs cannot reveal hidden ingredients, allergens, exact calories, or microbial safety.
