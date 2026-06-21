# PetFace Platform Runbook

## Active Project

- Windows path: `C:\Users\lyf\Desktop\寻宠平台\pet_face_rec`
- WSL path: `/home/lyf/workspace/pet-platform/pet_face_rec`
- Runtime target: `cat` as the first supported pet species

## Local Python Services

### Install dependencies

```powershell
pip install -r requirements.txt
```

### Snapshot the current baseline

```powershell
python baseline_report.py
```

This prints the current dirty repo summary, checkpoint presence, dataset shape,
and an inferred statement about whether the recognizer is still bootstrap-grade
or already looks like an identity-trained candidate.

### Start the AI service

```powershell
uvicorn api.ai_service:app --host 0.0.0.0 --port 8001
```

### Start the business backend

```powershell
uvicorn api.backend_service:app --host 0.0.0.0 --port 8000
```

### Start the retry worker

```powershell
python -m api.retry_worker
```

### Run the local smoke suite

```powershell
python smoke_test_platform.py
```

This covers two paths:

- real AI-service lifespan load plus `/health` and `/quality_check`
- mocked backend registration, lost-report, clue matching, feedback, and retry-worker compensation

## CLI Utilities

### Build a local gallery

```powershell
python infer_with_detector.py build --data_dir data/petface_cat
```

### Recognize a single photo or a folder

```powershell
python infer_with_detector.py recognize --input path\\to\\image.jpg
python infer_with_detector.py recognize --input path\\to\\folder
```

### Promote a finished Kaggle identity run

```powershell
python promote_kaggle_run.py --run-dir path\\to\\petface_cat_individual_run --identity-root path\\to\\identity_root
```

This copies the finished checkpoint set into `checkpoints/petface_training`,
copies the run summary, and rebuilds `gallery.json` against the supplied
identity dataset root.

## Docker Compose Stack

```powershell
docker compose up --build
```

Compose reads host port bindings from `.env`. On this machine, the stack was
re-verified on 2026-04-19 with:

```text
PETFACE_WEB_PORT=18082
```

Included services:

- `nginx`
- `backend`
- `retry-worker`
- `ai`
- `mysql`
- `redis`
- `minio`
- `milvus`

## WSL Ubuntu 24.04

- Recommended to keep the project inside the Linux filesystem, not under `/mnt/c/...`
- Run `docker compose` and Python services from the Ubuntu shell
- GPU training or inference in WSL still requires NVIDIA + WSL CUDA support on the Windows side

### Verified stack shape

- nginx: `http://localhost:18082/health`
- backend: `http://localhost:18000/health`
- ai: `http://localhost:18001/health`
- ai through nginx: `http://localhost:18082/ai/health`

### Published ports

- `18082 -> nginx`
- `18000 -> backend`
- `18001 -> ai`
- `19000 -> minio api`
- `19001 -> minio console`
- `13306 -> mysql`

## Current Model State

- active detector checkpoint:
  - `checkpoints/detector_petface/best.pth`
- active recognizer checkpoint:
  - `checkpoints/petface_training/best_model.pth`
- bootstrap gallery:
  - `checkpoints/petface_training/gallery.json`

## Important Caveat

The current local weights are a bootstrap cat-domain baseline. They are useful
for pipeline bring-up, but they are not yet the final identity-grade production
model. The next high-value training step remains the Kaggle `Cat Individual
Images` identity dataset and later owner-labeled real-world platform data.

## Current Execution Order

Use this order for the current project mainline:

1. `python baseline_report.py`
2. `python smoke_test_platform.py`
3. `python kaggle_train_cat_individual.py --dataset-root /kaggle/input/cat-individuals`
4. `python promote_kaggle_run.py --run-dir ... --identity-root ...`
5. Re-run `python smoke_test_platform.py`
