# PetFace Rec Development Log

## 2026-03-29 Standalone Mainline

- Active project directory finalized as `pet_face_rec`.
- The project is treated as a standalone pet-face platform.
- Active Windows path:
  - `C:\Users\lyf\Desktop\寻宠平台\pet_face_rec`
- Active WSL target path:
  - `/home/lyf/workspace/pet-platform/pet_face_rec`

## 2026-03-29 Active Mainline Definition

- Active detector:
  - `Faster R-CNN`
- Active recognizer:
  - `PetFaceNetCBAM`
- Active retrieval:
  - JSON fallback for local development
  - `Milvus` for service deployment
- Active services:
  - `api/ai_service.py`
  - `api/backend_service.py`
- Active CLI:
  - `infer_with_detector.py`

## 2026-03-29 Naming Sweep

- Active mainline wording has been unified to `pet` / `pet_face_rec`.
- Activity-facing docs describe only the current pet platform runtime.

## 2026-03-30 Kaggle Single-File Final

- Added the preferred one-cell Kaggle Notebook handoff document:
  - `docs/KAGGLE_NOTEBOOK_CAT_INDIVIDUAL_SINGLEFILE_FINAL.md`
- This file is now the clearest direct-copy option when the user wants a
  Kaggle-ready single-file training flow for `cat-individuals`.

## 2026-03-29 Kaggle Workflow

- Main identity dataset:
  - [timost1234/cat-individuals](https://www.kaggle.com/datasets/timost1234/cat-individuals)
- Kaggle runner:
  - `kaggle_train_cat_individual.py`
- Notebook templates:
  - `docs/KAGGLE_NOTEBOOK_CAT_INDIVIDUAL_READY.md`
  - `docs/KAGGLE_NOTEBOOK_CAT_INDIVIDUAL_MULTICELL.md`
- Kaggle mount compatibility improved to support:
  - `/kaggle/input/cat-individuals`
  - `/kaggle/input/datasets/timost1234/cat-individuals`
  - `/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset`

## 2026-03-29 Bootstrap Cat Baseline

- Bootstrap data source:
  - `Oxford-IIIT Pet` cats
- Generated checkpoints:
  - `checkpoints/detector_petface/best.pth`
  - `checkpoints/petface_training/best_model.pth`
- Current quality statement:
  - service-ready baseline
  - not yet final identity-grade production quality

## 2026-03-29 Service Stack

- Local and WSL stack includes:
  - `nginx`
  - `backend`
  - `ai`
  - `mysql`
  - `redis`
  - `minio`
  - `milvus`

## 2026-03-29 Ongoing Rule

- Ongoing project changes are recorded in this development log.

## 2026-03-30 Kaggle Single-File Final

- Preferred direct-copy Kaggle handoff now exists at:
  - `docs/KAGGLE_NOTEBOOK_CAT_INDIVIDUAL_SINGLEFILE_FINAL.md`
- A script-only companion now also exists for direct copy/paste:
  - `kaggle_singlefile_cat_individual_final.py`
- Both handoff files keep the current project contract:
  - use `kaggle_train_cat_individual.py` as the training entry
  - auto-discover Kaggle dataset mount variants for `cat-individuals`
  - auto-discover the identity root
  - export run summary and zip artifacts
- After the first Kaggle runtime report, the script-only companion was upgraded
  from a repo wrapper into a fully standalone single-file training script that
  no longer requires mounting the repository in Kaggle.
- `train_cbam_official.py` was corrected to optimize the `ArcFace` head along
  with the trainable backbone layers.
- Current observed utilization note:
  - the standalone Kaggle script now auto-enables `DataParallel` when
    multiple CUDA devices are available
  - the effective batch size is auto-scaled with GPU count
  - DataLoader workers are also auto-tuned for multi-GPU runs
  - utilization can still be limited by the current small 112x112 recognizer
    workload and image decode / augmentation overhead
- After a Kaggle dual-T4 runtime hit `CUDA error: misaligned address`, the
  standalone script was hardened so that:
  - validation runs on the unwrapped primary model instead of `DataParallel`
  - gallery export also runs on the unwrapped primary model
  - AMP is disabled automatically under `DataParallel`
  - `cudnn.benchmark` stays disabled for multi-GPU runs

## 2026-04-09 Review Fixes

- Closed all currently reported review findings on the active training path.
- `train_detector.py`
  - fixed empty-target generation for images without valid annotations so
    `boxes` is now shaped `(0, 4)` instead of `(0,)`
- `train_cbam_official.py`
  - Stage A now auto-disables when no warm-start checkpoint is actually loaded
  - relative pretrained checkpoint paths are now resolved from the repo root
  - train and validation loaders now use separate batch sizes
- `kaggle_singlefile_cat_individual_final.py`
  - train and validation loaders now use separate batch sizes
  - validation now uses the base per-device batch size instead of the
    multi-GPU scaled train batch size
- Verification:
  - `python -m compileall train_detector.py train_cbam_official.py`
  - `python -m compileall kaggle_singlefile_cat_individual_final.py`
  - all passed locally

## 2026-04-09 Current Project Snapshot

- Active mainline remains `pet_face_rec` with cat as the first supported
  species.
- Stable runtime contract:
  - detector `Faster R-CNN`
  - recognizer `PetFaceNetCBAM`
  - retrieval `json` fallback locally / `Milvus` in deployment
  - service stack `nginx + backend + ai + mysql + redis + minio + milvus`
- Current local checkpoints exist:
  - `checkpoints/detector_petface/best.pth`
  - `checkpoints/petface_training/best_model.pth`
  - `checkpoints/petface_training/gallery.json`
- Current recognizer checkpoint is still a bootstrap Oxford-based cat-domain
  baseline rather than the final identity-grade pet model.
- The repo working tree still has many uncommitted deletions and new
  pet-platform files not yet consolidated into a clean committed snapshot.
- The highest-value next training target remains Kaggle `cat-individuals`.

## 2026-04-09 Plan Reconfirmation

- Reconfirmed the intended V1 delivery plan for the active mainline:
  - this is a standalone `pet_face_rec` platform
  - first supported species is `cat`
  - online runtime path remains:
    quality check -> face detection -> embedding extraction -> retrieval ->
    threshold-based result handling
  - training priority remains:
    Oxford bootstrap -> Kaggle `cat-individuals` identity training ->
    detector strengthening -> open-set calibration

## 2026-04-09 Next Step Priority

- The immediate next step is to finish a real Kaggle identity training run on
  `cat-individuals` and replace the current bootstrap recognizer baseline with
  a formal identity-trained checkpoint.
- After the Kaggle run completes, the integration order should be:
  - update `checkpoints/petface_training`
  - rebuild `gallery.json`
  - smoke test CLI and service inference
  - then move on to detector strengthening and open-set calibration

## 2026-04-09 Auto-Resume Upgrade

- `kaggle_singlefile_cat_individual_final.py` was upgraded for interruption-safe
  training:
  - it no longer deletes the work directory by default
  - it now reuses an existing `split.json` when resuming
  - it now auto-loads `latest_model.pth` with fallback to `best_model.pth`
  - it restores model, ArcFace, CenterLoss, optimizer, scheduler, scaler,
    history, best-state, and RNG state
  - it resumes from the interrupted epoch inside the interrupted stage
  - it supports manual resume source override through
    `RESUME_CHECKPOINT_OVERRIDE`
- `train_cbam_official.py` now mirrors the same resume semantics for local or
  non-Kaggle runs:
  - `--resume auto|none|<path>`
  - `--reset_output_dir`
- Verification:
  - `python -m compileall kaggle_singlefile_cat_individual_final.py`
  - `python -m compileall train_cbam_official.py`
  - both passed locally
- Important caveat:
  - automatic continuation works as long as the checkpoint files are still
    present
  - a fully recycled Kaggle runtime still requires reattaching a prior output
    checkpoint path to the next session

## 2026-04-21 Execution Surface

- Added `baseline_report.py` to turn the current repo/runtime state into a
  direct JSON audit instead of a manual `git status` + file inspection pass.
- Added `smoke_test_platform.py` to cover:
  - real AI-service health and quality-check bring-up
  - mocked backend registration, lost-report, clue flow, feedback, and
    retry-worker compensation
- Added `promote_kaggle_run.py` to promote a finished identity training run
  into `checkpoints/petface_training` and rebuild `gallery.json`.
- Expanded `.env.example` so local runtime, gallery backend, thresholds, and
  retry settings now have an executable template instead of only Docker ports.
- Updated the main README and runbook so the current next-step checklist is now
  mapped to concrete commands.

## 2026-06-01 Phase 2 Body Recognition Plan

- Created comprehensive Phase 2 implementation plan:
  - `docs/plans/2026-06-01-phase2-body-recognition.md`
- Architecture: dual-channel pipeline (face primary, body fallback)
- 9 tasks:
  1. YOLOv8 body detector integration (`PetBodyDetector` class)
  2. Body crop extraction script (`extract_body_crops.py`)
  3. Kaggle body recognition training script (`kaggle_body_recognition.py`)
  4. Body gallery backend (separate Milvus collection `petface_body_gallery`)
  5. Dual-channel search pipeline (`detect_and_recognize_dual`)
  6. AI service body endpoints (`/search_body`, `/search_dual`)
  7. Backend integration (dual-channel clue search)
  8. Kaggle training execution
  9. End-to-end verification
- Full stack verified running: 9/9 containers healthy on ports 28200/28100/28101/28400

## 2026-06-01 Phase 2 Implementation Progress (7/8 tasks)

- T1-T7 code complete, all files compile.
- Created `kaggle_body_recognition.py` (standalone Kaggle script):
  - Phase 1: YOLOv8 body crop extraction from cat-individuals
  - Phase 2: ResNet-18 + ArcFace + CenterLoss training on body crops
  - ImageNet normalization, 224x224 input, 512-dim embeddings
  - Auto-resume, DataParallel, gallery export
- AI service updated with volume mounts (no Docker rebuild for code changes)
- Body detection gracefully disabled when ultralytics not installed
- Remaining: T9 (E2E verification after Kaggle training produces checkpoint)
