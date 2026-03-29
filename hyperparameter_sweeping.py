import json
import os
from pathlib import Path

import numpy as np

from paths import MODELS_DIR
from train import load_split_scale_data, train_forward_model

DESCRIPTOR_LIST = ["RDF+BO+VC", "RDF+BO", "RDF+VC", "BO+VC", "BO", "RDF", "VC"]
NEURONS_PER_LAYER = [100, 200, 400, 600, 800, 1000, 2000, 4000]
NUM_LAYERS_RANGE = range(5, 16)
RANDOM_SEED = 10

TRAINING_CONFIG = {
    "activation": "relu",
    "learning_rate": 1e-3,
    "batch_size": 256,
    "epochs": 300,
    "weight_decay": 1e-5,
}


def run_sweep():
    for descriptor in DESCRIPTOR_LIST:
        for neurons in NEURONS_PER_LAYER:
            for num_layers in NUM_LAYERS_RANGE:
                save_dir = MODELS_DIR / descriptor / f"neurons_{neurons}_layers_{num_layers}"
                history_path = save_dir / "training_history.json"
                if history_path.is_file():
                    print(f"Skipping {save_dir} (already trained)")
                    continue
                save_dir.mkdir(parents=True, exist_ok=True)
                config = {**TRAINING_CONFIG, "hidden_dims": [neurons] * num_layers}
                X_train, X_val, y_train, y_val = load_split_scale_data(
                    descriptor, RANDOM_SEED, str(save_dir)
                )
                train_forward_model(X_train, y_train, X_val, y_val, config, save_dir=str(save_dir))


def save_best_params():
    for descriptor in DESCRIPTOR_LIST:
        best_val_loss = float("inf")
        best_params = None
        for neurons in NEURONS_PER_LAYER:
            for num_layers in NUM_LAYERS_RANGE:
                save_dir = MODELS_DIR / descriptor / f"neurons_{neurons}_layers_{num_layers}"
                history_path = save_dir / "training_history.json"
                if not history_path.is_file():
                    continue
                with open(history_path) as f:
                    history = json.load(f)
                val_loss = np.min(history["val_loss"])
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = f"neurons_{neurons}_layers_{num_layers}"
        if best_params is not None:
            out_path = MODELS_DIR / f"best_params_{descriptor}.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(best_params)
            print(f"Best for {descriptor}: {best_params} (val_loss={best_val_loss:.6f})")


if __name__ == "__main__":
    run_sweep()
    save_best_params()
