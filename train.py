import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from model import ForwardModel
from paths import DATASETS_DIR, MODELS_DIR


class DesignDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss + self.min_delta:
            # No significant improvement over best loss — count toward early stop.
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # val_loss <= best_loss + min_delta: either improved or within tolerance.
            self.best_loss = val_loss
            self.counter = 0


def train_forward_model(X_train, y_train, X_val, y_val, config, save_dir="models"):
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1] if len(y_train.shape) > 1 else 1
    if output_dim == 1:
        y_train = y_train.reshape(-1, 1)
        y_val = y_val.reshape(-1, 1)

    hidden_dims = config.get("hidden_dims", [1000, 1000, 1000])
    activation = config.get("activation", "relu")
    learning_rate = config.get("learning_rate", 1e-3)
    batch_size = config.get("batch_size", 32)
    epochs = config.get("epochs", 300)
    weight_decay = config.get("weight_decay", 1e-5)

    train_dataset = DesignDataset(X_train, y_train)
    val_dataset = DesignDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ForwardModel(input_dim, hidden_dims, output_dim, activation).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    early_stopping = EarlyStopping(patience=25)

    history = {"train_loss": [], "val_loss": []}
    print(f"Training on device: {device}")
    print(f"Input dim: {input_dim}, Output dim: {output_dim}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    best_val_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_dataset)

        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "config": config,
                },
                os.path.join(save_dir, "best_model.pt"),
            )

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch+1}")
            break

    checkpoint = torch.load(
        os.path.join(save_dir, "best_model.pt"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    with open(os.path.join(save_dir, "training_history.json"), "w") as f:
        json.dump(history, f)

    print(f"\nTraining completed. Best val loss: {best_val_loss:.6f}")
    return model, history


def symmetry_based_data_augmentation(X, y, edge_length=3, patch_type=2, symmetry_type=4):
    """Rotate patch blocks (square symmetry): design [p1..p4] -> roll for each symmetry copy."""
    X_no_protrusion = X[:, :-1]
    n_samples, n_features = X_no_protrusion.shape
    bits_per_patch = int(np.log2(patch_type)) if patch_type == 2 else int(np.log(patch_type) / np.log(3))
    n_patches = n_features // (edge_length * bits_per_patch)

    rotations = [X]
    label_rotations = [y] * symmetry_type
    for _ in range(symmetry_type - 1):
        X_rot = np.zeros_like(X)
        for i in range(n_samples):
            sample = X_no_protrusion[i].reshape(n_patches, edge_length * bits_per_patch)
            rotated = np.roll(sample, 1, axis=0)
            X_rot_no_protrusion = rotated.flatten()
            X_rot[i] = np.array([*X_rot_no_protrusion, X[i][-1]])
        rotations.append(X_rot)
        X = X_rot

    X_aug = np.vstack(rotations)
    y_aug = np.vstack(label_rotations)
    return X_aug, y_aug


def load_split_scale_data(descriptor, rd_seed, save_dir, do_scaling=True):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    X = pd.read_csv(DATASETS_DIR / f"dataset_x_{descriptor}_train.csv").to_numpy()
    y = pd.read_csv(DATASETS_DIR / f"dataset_y_{descriptor}_train.csv").to_numpy()
    X = X[:, :-1].astype(np.float32)
    y = y.astype(np.float32)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=rd_seed)

    if do_scaling:
        scaler_y = MinMaxScaler()
        y_train = scaler_y.fit_transform(y_train)
        y_val = scaler_y.transform(y_val)
        with open(os.path.join(save_dir, "scaler_y.pkl"), "wb") as f:
            pickle.dump(scaler_y, f, pickle.HIGHEST_PROTOCOL)

    print("data shape before augmentation:")
    print(f"X_train: {X_train.shape}")
    X_train, y_train = symmetry_based_data_augmentation(X_train, y_train)
    print("data shape after augmentation:")
    print(f"X_train: {X_train.shape}")
    print(f"X_val: {X_val.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_val: {y_val.shape}")

    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    rd_seed = 10  # Must match hyperparameter_sweeping.py RANDOM_SEED for comparable val loss
    np.random.seed(rd_seed)
    torch.manual_seed(rd_seed)
    n_neurons = 1000
    n_layers = 8
    config = {"hidden_dims": [n_neurons] * n_layers, "activation": "relu", "learning_rate": 1e-3, "batch_size": 256, "epochs": 100, "weight_decay": 1e-5}
    descriptor_list = ["RDF+BO+VC", "RDF+BO", "RDF+VC", "BO+VC", "BO", "RDF", "VC"]
    descriptor = descriptor_list[3] #pick a descriptor here
    save_dir = str(MODELS_DIR / descriptor / f"neurons_{n_neurons}_layers_{n_layers}")
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_train, y_val = load_split_scale_data(descriptor, rd_seed, save_dir)

    train_forward_model(X_train, y_train, X_val, y_val, config, save_dir=save_dir)
