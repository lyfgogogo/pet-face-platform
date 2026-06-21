# Kaggle Notebook Multi-Cell Version

This is the full multi-cell Kaggle Notebook version for training the cat
recognizer with the Kaggle dataset:

- [timost1234/cat-individuals](https://www.kaggle.com/datasets/timost1234/cat-individuals)

It is split into clear cells for:

- environment check
- repo preparation
- dataset inspection
- split generation
- training
- validation
- gallery export
- artifact packaging

The target output is:

- `best_model.pth`
- `latest_model.pth`
- `training_summary.json`
- `gallery.json`
- one downloadable zip package under `/kaggle/working`

---

## Cell 1. GPU and path setup

```python
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CAT_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]
CAT_DATASET_ROOT = None
WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "pet_face_rec"
RUN_DIR = WORK_ROOT / "petface_cat_individual_run"

REPO_GIT_URL = ""   # optional
REPO_BRANCH = ""    # optional

REPO_DATASET_CANDIDATES = [
    Path("/kaggle/input/pet-face-rec"),
    Path("/kaggle/input/pet_face_rec"),
]

BATCH_SIZE = 32
VAL_PER_ID = 2
OPEN_SET_RATIO = 0.15
MIN_IMAGES = 4
STAGE_A_EPOCHS = 3
STAGE_B_EPOCHS = 20
STAGE_C_EPOCHS = 5
SEED = 42
SKIP_GALLERY = False

def run(cmd, cwd=None, env=None):
    print("\n[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)

def resolve_cat_dataset_root():
    if CAT_DATASET_ROOT is not None and Path(CAT_DATASET_ROOT).exists():
        return Path(CAT_DATASET_ROOT)

    for candidate in CAT_DATASET_CANDIDATES:
        if candidate.exists():
            return candidate

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        discovered = []
        for path in kaggle_input.rglob("*"):
            if not path.is_dir():
                continue
            name = path.name.lower()
            if "cat-individual" in name or "cat_individual" in name:
                discovered.append(path)
        if discovered:
            discovered.sort(key=lambda p: (len(p.parts), str(p)))
            return discovered[0]

    raise FileNotFoundError(
        "Could not auto-discover the Kaggle cat-individuals dataset mount. "
        "Set CAT_DATASET_ROOT manually if needed."
    )

run(["nvidia-smi"])
CAT_DATASET_ROOT = resolve_cat_dataset_root()
print("CAT_DATASET_ROOT =", CAT_DATASET_ROOT)
print("WORK_ROOT =", WORK_ROOT)
```

---

## Cell 2. Prepare project code

```python
def ensure_repo():
    if REPO_DIR.exists():
        print(f"[INFO] Repo already exists: {REPO_DIR}")
        return

    for candidate in REPO_DATASET_CANDIDATES:
        if candidate.exists():
            print(f"[INFO] Copying repo from dataset mount: {candidate}")
            shutil.copytree(candidate, REPO_DIR)
            return

    if REPO_GIT_URL:
        cmd = ["git", "clone", REPO_GIT_URL, str(REPO_DIR)]
        if REPO_BRANCH:
            cmd = ["git", "clone", "-b", REPO_BRANCH, REPO_GIT_URL, str(REPO_DIR)]
        run(cmd)
        return

    raise FileNotFoundError(
        "Project repo not found. Attach the repo as a Kaggle dataset or fill REPO_GIT_URL."
    )

ensure_repo()
print(REPO_DIR)
```

---

## Cell 3. Install or verify runtime dependencies

```python
def ensure_python_deps():
    try:
        import torch  # noqa
        import torchvision  # noqa
        from PIL import Image  # noqa
        print("[INFO] Core dependencies already available.")
    except Exception:
        run([sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision", "pillow"])

ensure_python_deps()

os.chdir(REPO_DIR)
print("cwd =", Path.cwd())
```

---

## Cell 4. Inspect the Kaggle dataset structure

```python
print("Top-level paths:")
for item in sorted(CAT_DATASET_ROOT.iterdir())[:50]:
    print(item)
```

---

## Cell 5. Auto-discover the identity folder

```python
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def count_images_in_dir(path: Path) -> int:
    return sum(1 for file in path.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)

def discover_identity_root(dataset_root: Path, min_id_dirs: int = 20) -> Path:
    candidates = []
    search_roots = [dataset_root]
    search_roots.extend(path for path in dataset_root.rglob("*") if path.is_dir())

    for path in search_roots:
        try:
            subdirs = [child for child in path.iterdir() if child.is_dir()]
        except OSError:
            continue
        if not subdirs:
            continue

        identity_dirs = 0
        image_count = 0
        for child in subdirs:
            n = count_images_in_dir(child)
            if n > 0:
                identity_dirs += 1
                image_count += n

        if identity_dirs >= min_id_dirs:
            candidates.append((identity_dirs, image_count, path))

    if not candidates:
        raise FileNotFoundError("Could not auto-discover the identity root.")

    candidates.sort(key=lambda x: (x[0], x[1], -len(x[2].parts)), reverse=True)
    return candidates[0][2]

IDENTITY_ROOT = discover_identity_root(CAT_DATASET_ROOT)
print("IDENTITY_ROOT =", IDENTITY_ROOT)

sample_ids = [p for p in sorted(IDENTITY_ROOT.iterdir()) if p.is_dir()][:10]
print("Sample identity folders:")
for p in sample_ids:
    print(p.name, count_images_in_dir(p))
```

If auto-discovery gets the wrong folder, manually override it:

```python
# IDENTITY_ROOT = Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset")
```

---

## Cell 6. Generate `split.json`

```python
RUN_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_PATH = RUN_DIR / "split.json"

run([
    sys.executable,
    "prepare_identity_split.py",
    "--data_root", str(IDENTITY_ROOT),
    "--output", str(SPLIT_PATH),
    "--min_images", str(MIN_IMAGES),
    "--val_per_id", str(VAL_PER_ID),
    "--open_set_ratio", str(OPEN_SET_RATIO),
    "--seed", str(SEED),
], cwd=str(REPO_DIR))

print(SPLIT_PATH.read_text(encoding="utf-8")[:2000])
```

---

## Cell 7. Inspect split statistics

```python
split_payload = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))

print("num_classes =", split_payload["num_classes"])
print("train_samples =", len(split_payload["train"]))
print("val_samples =", len(split_payload["val"]))
print("open_set_samples =", len(split_payload.get("open_set", [])))
print("open_set_ratio =", split_payload["meta"]["open_set_ratio"])
```

---

## Cell 8. Decide whether to use the optional bootstrap warm-start checkpoint

```python
PRETRAINED = REPO_DIR / "checkpoints" / "bootstrap_pretrained" / "best_model.pth"
USE_STAGE_A = PRETRAINED.exists()
print("PRETRAINED =", PRETRAINED)
print("USE_STAGE_A =", USE_STAGE_A)
```

---

## Cell 9. Launch recognizer training

```python
CKPT_DIR = RUN_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

train_cmd = [
    sys.executable,
    "train_cbam_official.py",
    "--data_dir", str(IDENTITY_ROOT),
    "--split_file", str(SPLIT_PATH),
    "--batch_size", str(BATCH_SIZE),
    "--stage_a_epochs", str(STAGE_A_EPOCHS if USE_STAGE_A else 0),
    "--stage_b_epochs", str(STAGE_B_EPOCHS),
    "--stage_c_epochs", str(STAGE_C_EPOCHS),
    "--output_dir", str(CKPT_DIR),
]

if USE_STAGE_A:
    train_cmd += ["--pretrained", str(PRETRAINED)]

run(train_cmd, cwd=str(REPO_DIR))
```

---

## Cell 10. Read training summary

```python
training_summary_path = CKPT_DIR / "training_summary.json"
summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
print(json.dumps(summary, ensure_ascii=False, indent=2))
```

---

## Cell 11. Verify output files exist

```python
expected_files = [
    CKPT_DIR / "best_model.pth",
    CKPT_DIR / "latest_model.pth",
    CKPT_DIR / "training_summary.json",
]

for file in expected_files:
    print(file, "EXISTS" if file.exists() else "MISSING", file.stat().st_size if file.exists() else "")
```

---

## Cell 12. Build JSON gallery from the trained checkpoint

```python
GALLERY_PATH = RUN_DIR / "gallery.json"

if not SKIP_GALLERY:
    env = os.environ.copy()
    env["PETFACE_GALLERY_JSON"] = str(GALLERY_PATH)
    env["PETFACE_GALLERY_BACKEND"] = "json"
    run([
        sys.executable,
        "infer_with_detector.py",
        "build",
        "--data_dir", str(IDENTITY_ROOT),
        "--ckpt", str(CKPT_DIR / "best_model.pth"),
        "--gallery_backend", "json",
    ], cwd=str(REPO_DIR), env=env)

print("GALLERY_PATH =", GALLERY_PATH)
print("exists =", GALLERY_PATH.exists())
```

---

## Cell 13. Quick gallery sanity check

```python
if GALLERY_PATH.exists():
    gallery_payload = json.loads(GALLERY_PATH.read_text(encoding="utf-8"))
    print("gallery backend =", gallery_payload.get("backend"))
    print("gallery record_count =", gallery_payload.get("record_count"))
    print("first record =", gallery_payload["records"][0]["pet_id"] if gallery_payload.get("records") else None)
```

---

## Cell 14. Optional quick validation sample listing

```python
val_preview = split_payload["val"][:10]
for item in val_preview:
    print(item)
```

---

## Cell 15. Write run summary for deployment handoff

```python
run_summary = {
    "dataset_root": str(CAT_DATASET_ROOT),
    "identity_root": str(IDENTITY_ROOT),
    "repo_dir": str(REPO_DIR),
    "run_dir": str(RUN_DIR),
    "split_file": str(SPLIT_PATH),
    "checkpoint_dir": str(CKPT_DIR),
    "gallery_path": str(GALLERY_PATH) if GALLERY_PATH.exists() else None,
    "training_summary": summary,
}

RUN_SUMMARY_PATH = RUN_DIR / "kaggle_run_summary.json"
RUN_SUMMARY_PATH.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(RUN_SUMMARY_PATH.read_text(encoding="utf-8"))
```

---

## Cell 16. Package the useful outputs into a zip

```python
ZIP_BASE = WORK_ROOT / "petface_cat_individual_artifacts"
if ZIP_BASE.with_suffix(".zip").exists():
    ZIP_BASE.with_suffix(".zip").unlink()

shutil.make_archive(str(ZIP_BASE), "zip", root_dir=RUN_DIR)
print("ZIP =", ZIP_BASE.with_suffix(".zip"))
```

---

## Cell 17. Final file listing

```python
for path in sorted(RUN_DIR.rglob("*")):
    if path.is_file():
        print(path, path.stat().st_size)

print("\nDownload this file from the Kaggle output panel:")
print(WORK_ROOT / "petface_cat_individual_artifacts.zip")
```

---

## Cell 18. What to download after the run

Download these files if you want to sync the trained model back into the local
project or WSL deployment:

- `/kaggle/working/petface_cat_individual_run/checkpoints/best_model.pth`
- `/kaggle/working/petface_cat_individual_run/checkpoints/latest_model.pth`
- `/kaggle/working/petface_cat_individual_run/checkpoints/training_summary.json`
- `/kaggle/working/petface_cat_individual_run/gallery.json`
- `/kaggle/working/petface_cat_individual_run/kaggle_run_summary.json`
- `/kaggle/working/petface_cat_individual_artifacts.zip`

---

## Practical notes

- The notebook now auto-discovers common Kaggle mount variants, including:
  - `/kaggle/input/cat-individuals`
  - `/kaggle/input/datasets/timost1234/cat-individuals`
  - `/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset`
- If the dataset structure is nested, the auto-discovery cell usually handles it.
- If you already know the correct identity root, override `IDENTITY_ROOT`
  manually in Cell 5.
- If Kaggle runtime resets, rerun from Cell 1.
- If you only want weights and do not want to spend time on gallery export,
  set `SKIP_GALLERY = True` in Cell 1.
