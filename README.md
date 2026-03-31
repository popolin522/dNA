# Inverse Design for Patchy Tiles

Trains a forward model (MLP) that maps discrete patch configurations to structural descriptors, then uses neural-adjoint optimization with Gumbel–Softmax relaxation to search a mixed combinatorial/continuous design space.

## Setup

```bash
# Create and activate virtual environment
python -m venv .venv && source .venv/bin/activate

# Install PyTorch (CUDA 12.1 — change to cpu url for CPU-only)
pip install --index-url https://download.pytorch.org/whl/cu121 torch

# Install remaining dependencies
pip install -r requirements.txt
```

Verify GPU access:
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## Workflow

### 1. Train

Train a single descriptor (edit `descriptor_list` in `train.py`'s `__main__` first):

```bash
python train.py
```

For a full architecture sweep across neuron counts and layer depths, then update `best_params_*.txt` for all descriptors:

```bash
python hyperparameter_sweeping.py
```

The sweep tests 8 neuron counts (100–4000) × 11 layer counts (5–15) per descriptor and records the best validation loss configuration.

### 2. Evaluate

```bash
python forward_predict.py
```

Loads the trained model from `models/<descriptor>/neurons_N_layers_L/` (or from `best_params_*.txt` if sweeping has been run), evaluates on the held-out test set, and writes:
- `test_results/<descriptor>/test_results.json` — per-output and overall MSE/RMSE/MAE/R²
- `test_results/<descriptor>/test_error_collage_<descriptor>.pdf` — best/avg/worst case plots + error histogram

### 3. Inverse Design

```bash
python inverse_evaluate.py
```

Optimizes patch designs to match target descriptors in `data/targets/target_y_*.csv`. Results are saved to `solutions/<descriptor>/` as `_x.csv` (top-100 designs) and `_y.csv` (predicted descriptors), plus optimization trajectory archives.

## Project Structure

```
dNA/
├── model.py              — ForwardModel MLP (configurable hidden dims, activation)
├── train.py              — Training loop, augmentation, scaling, early stopping
├── forward_predict.py     — Test evaluation, metrics, PDF plots
├── inverse_evaluate.py    — InverseDesigner: Gumbel-Softmax + batched gradient opt.
├── optimizer.py           — Optimizer registry (Adam, Momentum, RMSprop, LBFGS, ...)
├── paths.py              — Repository root and data directory paths
├── hyperparameter_sweeping.py  — Full architecture sweep
├── data/
│   ├── datasets/          — train/test CSVs: dataset_{x,y}_{descriptor}_{train,test}.csv
│   └── targets/           — target_y_{descriptor}.csv for inverse design
└── models/
    ├── best_params_*.txt  — Best architecture per descriptor (from sweep)
    └── <descriptor>/
        └── neurons_N_layers_L/  — Checkpoints: best_model.pt, scaler_y.pkl
```

## Descriptors

| Descriptor | Output Dim | Description |
|------------|-----------|-------------|
| RDF | 18 | Radial distribution function |
| BO | 140 | Bond-orientational order (7 groups × 20 features, BO₂–BO₈) |
| VC | 35 | Voronoi cell area |
| Combined | sum | e.g., `RDF+BO+VC` = 193 total outputs |

## Key Design Decisions

**Discrete + continuous design space:** Each design has 12 binary patch-type dimensions and 1 continuous dimension (edge length, bounded in [0.1, 1.0]). The Gumbel-Softmax relaxation (temperature 10→1) allows gradient-based optimization of the discrete part.

**Symmetry augmentation:** Training data is 4×-augmented via square rotation symmetry (`np.roll` on patch blocks), applied before scaling.

**Inverse design optimization:** Uses Adam (lr=0.01, 500 iterations by default) with a boundary loss term that penalizes continuous values far from the training data distribution.

## Common Issues

**`CUDA out of memory` during training** — Reduce `batch_size` in the config (e.g., from 256 to 128) or use CPU.

**Inverse design produces constant continuous values** — Ensure the model checkpoint exists at the expected path. Run `python train.py` for the target descriptor first.

**Plots show misaligned ticks** — The BO descriptor is hardcoded as 7 groups × 20 features. If your data differs, update `DESCRIPTOR_DIMS` in `forward_predict.py` or call `validate_descriptor_dimensions()`.

**Hyperparameter sweep skips all jobs** — Delete `models/<descriptor>/neurons_N_layers_L/training_history.json` for the configurations you want to retrain; the sweep skips any directory that already has a history file.
