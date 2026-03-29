# Cube inverse design (release)

This repository learns a neural forward map from patch-based design parameters to structural descriptors (RDF, bond-orientational order, Voronoi statistics), evaluates it on held-out data, and runs gradient-based inverse design toward target descriptor vectors.

## Prerequisites

- **Python** 3.10 or newer (3.11 recommended).
- **Packages:** install from this directory with `pip install -r requirements.txt` (PyTorch, NumPy, pandas, scikit-learn, Matplotlib). A CUDA-enabled PyTorch build is optional but speeds up training and inverse design.

## Layout

- `data/datasets/` — training/test CSVs (`dataset_x_*_{train,test}.csv`, `dataset_y_*_{train,test}.csv`)
- `data/targets/` — `target_y_<descriptor>.csv` for inverse design
- `models/` — `best_params_<descriptor>.txt` plus trained runs under `models/<descriptor>/neurons_*_layers_*/` (`best_model.pt`, `scaler_y.pkl`, …)

**Publishing to GitHub:** include `data/` (and, if you want others to skip training, the trained checkpoint directories). Cloners then only clone, create a venv, and `pip install -r requirements.txt` — they do **not** run `sync_from_repo.sh`.

**`sync_from_repo.sh`** is only for maintainers who keep a larger monorepo elsewhere and want to copy CSVs and `best_params_*.txt` from that tree into `cube_inv/` once; it is not part of the normal user workflow.

## Setup

```bash
cd cube_inv
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run all commands from `cube_inv/` so imports resolve.

## Workflow

1. **Train** — `python train.py` trains one descriptor (see the list in `__main__`). For a full architecture sweep and updated `best_params_*.txt`, run `python hyperparameter_sweeping.py`.
2. **Evaluate** — `python forward_predict.py` scores the test split and writes metrics/plots; requires `best_model.pt` and `scaler_y.pkl` under the directory named in `models/best_params_<descriptor>.txt`.
3. **Inverse design** — `python inverse_evaluate.py` optimizes designs toward rows in `data/targets/` using the same checkpoints.

If you publish without pretrained weights, users train first (step 1), then steps 2–3.
