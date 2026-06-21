# Kaggle Notebook Ready Version

This page gives you a single Python cell that can be pasted into the first
cell of a Kaggle Notebook and run directly.

It assumes:

- the Kaggle dataset `timost1234/cat-individuals` is attached
- your project code is available either:
  - as a Kaggle dataset mount, or
  - via a Git URL that you fill in

## All-in-one first cell

```python
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# =========================
# User configuration
# =========================

REPO_GIT_URL = ""  # optional: fill this if you want Kaggle to clone the repo
REPO_BRANCH = ""   # optional

REPO_DATASET_CANDIDATES = [
    Path("/kaggle/input/pet-face-rec"),
    Path("/kaggle/input/pet_face_rec"),
]

CAT_DATASET_CANDIDATES = [
    Path("/kaggle/input/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals"),
    Path("/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset"),
]
CAT_DATASET_ROOT = None
WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "pet_face_rec"
RUN_DIR = WORK_ROOT / "petface_cat_individual_run"

BATCH_SIZE = 32
VAL_PER_ID = 2
OPEN_SET_RATIO = 0.15
MIN_IMAGES = 4
STAGE_A_EPOCHS = 3
STAGE_B_EPOCHS = 20
STAGE_C_EPOCHS = 5
SEED = 42
SKIP_GALLERY = False

# =========================
# Helper functions
# =========================

def run(cmd, cwd=None, env=None):
    print("\n[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)

def ensure_repo():
    if REPO_DIR.exists():
        print(f"[INFO] Repo already exists: {REPO_DIR}")
        return

    for candidate in REPO_DATASET_CANDIDATES:
        if candidate.exists():
            print(f"[INFO] Copying repo from Kaggle dataset mount: {candidate}")
            shutil.copytree(candidate, REPO_DIR)
            return

    if REPO_GIT_URL:
        clone_cmd = ["git", "clone", REPO_GIT_URL, str(REPO_DIR)]
        if REPO_BRANCH:
            clone_cmd = ["git", "clone", "-b", REPO_BRANCH, REPO_GIT_URL, str(REPO_DIR)]
        run(clone_cmd)
        return

    raise FileNotFoundError(
        "Could not find the project repo. "
        "Attach the repo as a Kaggle dataset or fill REPO_GIT_URL."
    )

def ensure_python_deps():
    # Kaggle GPU images already include torch/torchvision/cuda.
    # Only install lightweight extras if needed later.
    try:
        import torch  # noqa
        import torchvision  # noqa
        from PIL import Image  # noqa
        print("[INFO] Core training dependencies already available.")
    except Exception:
        run([sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision", "pillow"])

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

def print_gpu_info():
    print("=" * 80)
    print("GPU INFO")
    print("=" * 80)
    try:
        run(["nvidia-smi"])
    except Exception as exc:
        print("[WARN] nvidia-smi failed:", exc)

def verify_dataset():
    dataset_root = resolve_cat_dataset_root()
    print("=" * 80)
    print("DATASET ROOT")
    print("=" * 80)
    print(dataset_root)
    for path in sorted(dataset_root.iterdir())[:20]:
        print(path)
    return dataset_root

# =========================
# Main flow
# =========================

print_gpu_info()
CAT_DATASET_ROOT = verify_dataset()
ensure_repo()
ensure_python_deps()

os.chdir(REPO_DIR)
print("=" * 80)
print("REPO DIR")
print("=" * 80)
print(REPO_DIR)

cmd = [
    sys.executable,
    "kaggle_train_cat_individual.py",
    "--dataset-root", str(CAT_DATASET_ROOT),
    "--work-dir", str(RUN_DIR),
    "--val-per-id", str(VAL_PER_ID),
    "--open-set-ratio", str(OPEN_SET_RATIO),
    "--min-images", str(MIN_IMAGES),
    "--batch-size", str(BATCH_SIZE),
    "--stage-a-epochs", str(STAGE_A_EPOCHS),
    "--stage-b-epochs", str(STAGE_B_EPOCHS),
    "--stage-c-epochs", str(STAGE_C_EPOCHS),
    "--seed", str(SEED),
]
if SKIP_GALLERY:
    cmd.append("--skip-gallery")

run(cmd, cwd=str(REPO_DIR))

summary_path = RUN_DIR / "kaggle_run_summary.json"
print("=" * 80)
print("TRAINING SUMMARY")
print("=" * 80)
if summary_path.exists():
    print(summary_path.read_text(encoding="utf-8"))
else:
    print("[WARN] Summary file not found:", summary_path)

print("=" * 80)
print("OUTPUT FILES")
print("=" * 80)
for path in sorted(RUN_DIR.rglob("*")):
    if path.is_file():
        print(path)
```

## Notes

- If your repo is not attached as a Kaggle dataset, fill `REPO_GIT_URL`.
- The notebook now auto-discovers common Kaggle mount variants, including
  nested mounts such as:
  - `/kaggle/input/datasets/timost1234/cat-individuals/cat_individuals_dataset`
- If the `cat-individuals` dataset has an extra nested directory, the helper
  script will still auto-discover the actual identity root.
- All outputs go to `/kaggle/working/petface_cat_individual_run`.
- The resulting checkpoint of interest is usually:
  - `/kaggle/working/petface_cat_individual_run/checkpoints/best_model.pth`
