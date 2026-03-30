# Inverse design for patchy tiles

This repo trains a forward model that maps discrete patch configurations to structural descriptors (e.g., radial distribution function (RDF), bond-orientational order (BO), Voronoi cell area (VC)), and uses neural-adjoint optimization with Gumbel–Softmax relaxation to search a mixed combinatorial/continuous design space. It evaluates on held-out data and performs gradient-based inverse design to recover patch designs that assemble into complex tilings.

## Prerequisites

- **Python** 3.10 or newer (3.11 recommended).
- **Packages:** install from this directory with `pip install -r requirements.txt` (PyTorch, NumPy, pandas, scikit-learn, Matplotlib). A CUDA-enabled PyTorch build is optional but speeds up training and inverse design.

## Layout

- `data/datasets/` — training/test CSVs (`dataset_x_<descriptor>_{train,test}.csv`, `dataset_y_<descriptor>_{train,test}.csv`)
- `data/targets/` — `target_y_<descriptor>.csv` for inverse design
- `models/` — `best_params_<descriptor>.txt` plus trained runs under `models/<descriptor>/neurons_*_layers_*/` (`best_model.pt`, `scaler_y.pkl`, …)

## Setup

```bash
cd dNA
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# For a CUDA-enabled installation:

pip install --index-url https://download.pytorch.org/whl/cu121 torch

# CPU-only installation
# pip install --index-url https://download.pytorch.org/whl/cpu torch

pip install -r requirements.txt
```

## Workflow

1. **Train** — `python train.py` trains one descriptor (see the list in `__main__`). For a full architecture sweep and updated `best_params_*.txt`, run `python hyperparameter_sweeping.py`.
2. **Evaluate** — `python forward_predict.py` scores the test split and writes metrics/plots; requires `best_model.pt` and `scaler_y.pkl` under the directory named in `models/best_params_<descriptor>.txt`.
3. **Inverse design** — `python inverse_evaluate.py` optimizes designs toward rows in `data/targets/` using the same checkpoints.

