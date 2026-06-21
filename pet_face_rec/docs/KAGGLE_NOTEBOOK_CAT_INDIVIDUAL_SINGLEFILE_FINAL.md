# Kaggle Cat Individuals Single-File Final

Use the standalone script below as the authoritative direct-copy Kaggle version:

- `pet_face_rec/kaggle_singlefile_cat_individual_final.py`

What changed:

- The earlier wrapper version expected the repository to be mounted in Kaggle.
- The current version is fully standalone and no longer requires `REPO_GIT_URL`
  or a repo dataset mount.
- It keeps the current project contract:
  - `cat-individuals` dataset auto-discovery
  - identity root auto-discovery
  - `PetFaceNetCBAM + ArcFace + CenterLoss`
  - three-stage training
  - automatic `DataParallel` on multi-GPU Kaggle runtimes
  - effective batch auto-scaling for multi-GPU runs
  - JSON gallery export
  - summary and zip artifact export

Recommended Kaggle usage:

1. Create a new Kaggle Notebook.
2. Attach `timost1234/cat-individuals`.
3. Open `pet_face_rec/kaggle_singlefile_cat_individual_final.py`.
4. Paste the whole file into a single Kaggle cell and run it.
