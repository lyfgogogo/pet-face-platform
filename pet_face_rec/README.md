# PetFace Rec

`pet_face_rec` is the standalone codebase for the pet-face identification
platform. Its active code, runtime paths, and product flow are fully centered
on pet and cat identification.

## Active Scope

- quality pre-check
- cat-face detection with `Faster R-CNN`
- embedding extraction with `PetFaceNetCBAM`
- vector retrieval with JSON fallback or `Milvus`
- FastAPI AI service and business backend
- Docker Compose local and WSL deployment
- Kaggle GPU training workflow for `Cat Individual Images`

## Active Entry Points

- AI service: `api/ai_service.py`
- Backend service: `api/backend_service.py`
- CLI inference and gallery builder: `infer_with_detector.py`
- Recognizer training: `train_cbam_official.py`
- Detector training: `train_detector.py`
- Kaggle runner: `kaggle_train_cat_individual.py`

## Project Layout

```text
pet_face_rec/
  api/
  checkpoints/
    detector_petface/
    petface_training/
  configs/
  data/
    petface_cat/
    petface_detection/
  docker/
  docs/
  models/
    arcface.py
    cbam.py
    center_loss.py
    petfacenet_cbam.py
  uploads/
  build_gallery.py
  infer_with_detector.py
  quality_check.py
  train_cbam_official.py
  train_detector.py
  kaggle_train_cat_individual.py
  docker-compose.yml
```

## Local Services

```powershell
uvicorn api.ai_service:app --host 0.0.0.0 --port 8001
uvicorn api.backend_service:app --host 0.0.0.0 --port 8000
python -m api.retry_worker
```

## Baseline Execution

Use these commands to execute the current next-step checklist directly:

```powershell
python baseline_report.py
python smoke_test_platform.py
python kaggle_train_cat_individual.py --dataset-root /kaggle/input/cat-individuals
python promote_kaggle_run.py --run-dir /path/to/petface_cat_individual_run --identity-root /path/to/identity_root
```

What each command does:

- `baseline_report.py`: snapshots the current repo/runtime state, including dirty git state, checkpoints, dataset shape, and bootstrap-vs-identity inference.
- `smoke_test_platform.py`: runs a real AI-service health check and a mocked backend/retry-worker end-to-end smoke flow.
- `kaggle_train_cat_individual.py`: launches the real identity training path on Kaggle.
- `promote_kaggle_run.py`: copies a finished identity run into `checkpoints/petface_training` and rebuilds `gallery.json`.

## Docker

```powershell
docker compose up --build
```

Port settings are read from `.env`. The checked local fallback on this machine is:

```text
PETFACE_WEB_PORT=18082
```

## Kaggle Training

Use the attached dataset:

- [timost1234/cat-individuals](https://www.kaggle.com/datasets/timost1234/cat-individuals)

Main runner:

```bash
python kaggle_train_cat_individual.py --dataset-root /kaggle/input/cat-individuals
```

The notebook templates in `docs/` now auto-discover common Kaggle mount
variants, including nested dataset paths.
