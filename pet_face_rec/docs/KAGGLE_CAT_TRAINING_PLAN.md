# Kaggle Cat Training Plan

## Goal

Use public cat datasets in Kaggle to build the early-stage training pipeline for:

- cat-face detector
- cat-face recognizer
- future alignment / keypoint branch

The current project target remains:

- detection: `Faster R-CNN`
- recognition: `PetFaceNetCBAM + ArcFace + CenterLoss`
- retrieval: `Milvus`

## Dataset Roles

### 1. Cat Individual Images

Kaggle source:

- [timost1234/cat-individuals](https://www.kaggle.com/datasets/timost1234/cat-individuals)

Best use:

- main identity dataset for individual cat recognition
- threshold calibration
- Top-K evaluation

Use it for:

- `data/petface_cat/<cat_id>/*.jpg`
- generating `split.json`
- real recognizer fine-tuning

Do not use it as:

- the only detector dataset unless it already contains boxes or can be cropped reliably

### 2. NexData cat keypoint dataset

Best use:

- high-precision face alignment / landmark model
- future detector refinement
- harder real-scene facial localization

Use it for:

- a future keypoint branch
- deriving tighter face boxes if needed

Not required for the current V1 mainline:

- the current codebase does not yet depend on a keypoint model to train the recognizer

### 3. CAT Dataset

Best use:

- early face-alignment pretraining
- deriving rough face boxes from landmarks
- detector auxiliary data

Use it for:

- pretraining an alignment model
- converting landmarks into face boxes for detector augmentation

### 4. Oxford-IIIT Pet

Best use:

- bootstrap cat-domain adaptation
- detector warm-up
- breed-supervised pretraining

Use it for:

- early cat-face detector bootstrapping
- early recognizer cat-domain adaptation

Do not treat it as:

- the final identity-recognition dataset

## Recommended Training Order

### Stage 0. Bootstrap on public cat-domain data

Purpose:

- warm-start the current pet platform in the cat domain

Recommended data:

- `Oxford-IIIT Pet`
- optional CAT-derived face boxes

Outputs:

- detector bootstrap checkpoint
- recognizer bootstrap checkpoint

### Stage 1. Real identity training

Purpose:

- train the recognizer for individual cat retrieval

Recommended data:

- `Cat Individual Images`

Data layout:

```text
data/petface_cat/
  cat_0001/
    img1.jpg
    img2.jpg
  cat_0002/
    img3.jpg
    img4.jpg
```

Generate split file:

```powershell
python prepare_identity_split.py --data_root data/petface_cat --val_per_id 2 --open_set_ratio 0.15
```

Then train:

```powershell
python train_cbam_official.py --data_dir data/petface_cat --split_file data/petface_cat/split.json --batch_size 16 --stage_a_epochs 3 --stage_b_epochs 20 --stage_c_epochs 5 --output_dir checkpoints/petface_training
```

### Stage 2. Detector strengthening

Purpose:

- improve detection robustness on side face, blur, clutter, shelter photos, and mobile uploads

Recommended data:

- Oxford boxes
- CAT-derived boxes
- NexData keypoints converted to boxes
- manually selected real mobile photos

Target layout:

```text
data/petface_detection/
  images/
    train/
    val/
  annotations/
    train.json
    val.json
```

Train command:

```powershell
python train_detector.py --train_images data/petface_detection/images/train --val_images data/petface_detection/images/val --train_annotations data/petface_detection/annotations/train.json --val_annotations data/petface_detection/annotations/val.json --epochs 30 --batch_size 2 --lr 0.0005 --output checkpoints/detector_petface/best.pth
```

### Stage 3. Open-set calibration

Purpose:

- decide when the system should return `Unknown`
- separate:
  - auto notify
  - manual review
  - reject

Recommended rule:

- reserve around `10%~20%` of cat IDs as unseen open-set identities
- do not include these IDs in recognizer training

This is why `prepare_identity_split.py` creates an `open_set` section.

## Kaggle Execution Strategy

### Quick start with the new runner

If the `Cat Individual Images` dataset has already been attached to the Kaggle
Notebook, you can run:

```bash
python kaggle_train_cat_individual.py \
  --dataset-root /kaggle/input/cat-individuals \
  --batch-size 32 \
  --stage-a-epochs 3 \
  --stage-b-epochs 20 \
  --stage-c-epochs 5
```

If auto-discovery cannot find the identity folder, pass it explicitly:

```bash
python kaggle_train_cat_individual.py \
  --dataset-root /kaggle/input/cat-individuals \
  --identity-root /kaggle/input/cat-individuals/<actual_identity_folder>
```

Common Kaggle mount variants now supported automatically:

- `/kaggle/input/cat-individuals`
- `/kaggle/input/datasets/timost1234/cat-individuals`
- `/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset`

The project runner and notebook templates now search these variants before
failing, so most nested Kaggle mounts no longer need manual edits.

## Notebook 1: Data preparation

Tasks:

- unzip input datasets
- convert them into project layout
- generate `split.json`

Recommended outputs:

- `prepared_petface_cat.zip`
- `prepared_petface_detection.zip`

## Notebook 2: Recognizer training

Inputs:

- project code
- prepared identity dataset
- optional bootstrap warm-start checkpoint

Outputs:

- `best_model.pth`
- `latest_model.pth`
- `training_summary.json`

## Notebook 3: Detector training

Inputs:

- project code
- prepared detection dataset

Outputs:

- `best.pth`
- `latest.pth`

## Notebook 4: Evaluation and export

Tasks:

- build gallery
- run validation retrieval
- estimate similarity thresholds
- export deployment-ready checkpoints

## Practical Rules

- A dataset with only breed labels is useful for cat-domain adaptation, not final identity recognition.
- A dataset with per-cat IDs is the real recognizer training source.
- Detection and recognition should remain separate even if they come from the same public dataset.
- Always keep an unseen-ID open-set split for threshold calibration.
- Kaggle is best used for model training and evaluation, not as the long-term source of truth for gallery data.

## What To Do Next

When you download `Cat Individual Images`, the fastest project-aligned path is:

1. extract it into `data/petface_cat/<cat_id>/*.jpg`
2. run `prepare_identity_split.py`
3. run `train_cbam_official.py`
4. build gallery with `infer_with_detector.py build`
5. sync `best_model.pth` into WSL and rebuild the AI service
