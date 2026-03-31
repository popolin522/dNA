# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Inverse design for patchy tiles using neural-adjoint optimization. The system trains a forward model (MLP) that maps discrete patch configurations to structural descriptors (RDF, BO, VC), then uses gradient-based inverse design with Gumbel–Softmax relaxation to search a mixed combinatorial/continuous design space.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train a single descriptor (edit descriptor_list in __main__ first)
python train.py

# Full architecture sweep + update best_params_*.txt
python hyperparameter_sweeping.py

# Evaluate on held-out test set
python forward_predict.py

# Inverse design optimization
python inverse_evaluate.py
```

## Architecture

**Forward Model** (`model.py`): MLP with configurable hidden layers and activation functions (relu/tanh/elu/leaky_relu). Supports Jacobian computation for adjoint-style gradient calculations.

**Training** (`train.py`): Handles data loading, train/val split (80/20), symmetry-based augmentation (4× via square rotation symmetry), MinMax scaling on targets, and early stopping. `train.py` and `hyperparameter_sweeping.py` both use `rd_seed=10` so validation splits and best-architecture selection are consistent across both workflows. Checkpoints best model by validation loss.

**Inverse Design** (`inverse_evaluate.py`): `InverseDesigner` class optimizes 12 discrete binary dims + 1 continuous dim (edge length, [0.1, 1.0]). Uses Gumbel-Softmax relaxation for discrete dimensions with temperature annealing (10→1). Supports multiple optimizers via `optimizer.py` registry (Adam, Momentum, RMSprop, LBFGS, Adagrad). A boundary loss term penalizes continuous values far from the training data distribution.

**Optimizer framework** (`optimizer.py`): All optimizers (Adam, Momentum, RMSprop, LBFGS, Adagrad, vanilla GD) are fully implemented and called via `optimizer.step()` — not manual gradient subtraction. The optimizer registry in `get_optimizer()` is used by `inverse_evaluate.py`.

**Descriptors**: RDF (radial distribution function, 18 features), BO (bond-orientational order, 140 features across 7 groups), VC (Voronoi cell area, 35 features). Combined descriptors use `+` separator (e.g., `RDF+BO+VC`).

## Data Layout

- `data/datasets/dataset_{x,y}_{descriptor}_{train,test}.csv` — training/test splits
- `data/targets/target_y_{descriptor}.csv` — inverse design target descriptors
- `models/best_params_{descriptor}.txt` — best architecture from sweeping (if run)
- `models/{descriptor}/neurons_N_layers_L/` — trained model checkpoints (`best_model.pt`, `scaler_y.pkl`)

## Key Files

| File | Purpose |
|------|---------|
| `paths.py` | Repository root and data directory paths |
| `optimizer.py` | Optimizer registry (gd, momentum, adam, lbfgs, rmsprop, adagrad) |
| `train.py` | Training loop, data augmentation, early stopping |
| `model.py` | ForwardModel MLP architecture |
| `inverse_evaluate.py` | InverseDesigner with Gumbel-Softmax, batched optimization |
| `forward_predict.py` | Test set evaluation, best/avg/worst case analysis, plotting |

## Descriptor Output Dimensions

- RDF: 18
- BO: 140 (20 per group × 7 groups: BO₂ through BO₈)
- VC: 35

These are codified in `DESCRIPTOR_DIMS` in `forward_predict.py` and validated at runtime via `validate_descriptor_dimensions()`.

## Design Invariants

These constraints are enforced by the code and should not be changed without careful consideration:

- **Inverse design**: 12 discrete dims (binary) + 1 continuous dim (edge length, [0.1, 1.0]). The continuous dim is always the last dimension of the design vector.
- **Training**: `rd_seed=10` for `train_test_split` — must match across `train.py` and `hyperparameter_sweeping.py`. **Note:** Checkpoints trained before commit `b740d0e` (which changed seed from 42→10) use a different train/val split and are incompatible with `scaler_y.pkl` files from the current code.
- **Augmentation**: 4-fold square rotation symmetry; the last feature column (protrusion indicator) is excluded from rotation.
- **Scaling**: Only targets (`y`) are MinMax-scaled; inputs (`X`) are not scaled.
- **Early stopping**: Counter increments when `val_loss > best_loss + min_delta` (standard patience-based early stopping).
