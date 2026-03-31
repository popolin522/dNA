"""Evaluate trained forward models on the held-out test set and optional error plots."""
import os
import json
import pickle
from collections import OrderedDict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from model import ForwardModel
from paths import DATASETS_DIR, ROOT
from train import DesignDataset

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42


def evaluate_model(model, X, y, device="cuda"):
    model.eval()
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)
    loader = DataLoader(DesignDataset(X, y), batch_size=128, shuffle=False)
    # Respect the caller's device choice; only fall back to CPU if the requested
    # device is unavailable (e.g., user requests CUDA but it is not installed).
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    device = torch.device(device)
    model = model.to(device)
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y_batch.numpy())
    predictions = np.vstack(all_preds)
    targets = np.vstack(all_targets)
    metrics = {}
    output_dim = predictions.shape[1]
    for i in range(output_dim):
        mse = mean_squared_error(targets[:, i], predictions[:, i])
        metrics[f"output_{i}"] = {
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(targets[:, i], predictions[:, i])),
            "r2": float(r2_score(targets[:, i], predictions[:, i])),
        }
    overall_mse = mean_squared_error(targets, predictions)
    metrics["overall"] = {
        "mse": float(overall_mse),
        "rmse": float(np.sqrt(overall_mse)),
        "mae": float(mean_absolute_error(targets, predictions)),
    }
    return metrics, predictions


def evaluate_on_held_out_set(model_path, X_test, y_test, save_dir="test_results"):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    input_dim = X_test.shape[1]
    output_dim = y_test.shape[1] if len(y_test.shape) > 1 else 1
    model = ForwardModel(input_dim, config["hidden_dims"], output_dim, config["activation"])
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, predictions = evaluate_model(model, X_test, y_test)
    results = {
        "metrics": metrics,
        "predictions": predictions.tolist(),
        "targets": y_test.tolist() if len(y_test.shape) == 1 else y_test.tolist(),
    }
    with open(os.path.join(save_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n{'='*50}\nHeld-out test\n{'='*50}")
    print(f"Overall RMSE: {metrics['overall']['rmse']:.6f}")
    print(f"Overall MAE: {metrics['overall']['mae']:.6f}")
    for key in metrics:
        if key.startswith("output_"):
            print(f"\n{key}: RMSE {metrics[key]['rmse']:.6f}, MAE {metrics[key]['mae']:.6f}, R2 {metrics[key]['r2']:.6f}")
    return metrics, predictions


def extract_name_segments(model_name):
    keywords = ["RDF", "BO", "VC"]
    return [k for k in keywords if k in model_name]


# Descriptor output dimensions. These are hardcoded here (instead of deriving
# from data) so that define_labels_separation_in_plot can define tick positions
# before any data is loaded. If the actual data dimensions differ, the mismatch
# will be caught at the validate_descriptor_dimensions() call in forward_predict.py.
DESCRIPTOR_DIMS = {"RDF": 18, "VC": 35, "BO": 140}  # BO = 7 groups × 20 features


def validate_descriptor_dimensions(descriptor, actual_output_dim):
    """Ensure actual model output dim matches the hardcoded descriptor regions."""
    expected_dim = sum(DESCRIPTOR_DIMS.get(seg, 0) for seg in extract_name_segments(descriptor))
    if actual_output_dim != expected_dim:
        raise ValueError(
            f"Descriptor '{descriptor}' output dim mismatch: "
            f"expected {expected_dim} (from {dict(extract_name_segments(descriptor))}) "
            f"but actual model output is {actual_output_dim}. "
            f"Update DESCRIPTOR_DIMS in forward_predict.py to match the data."
        )


def define_labels_separation_in_plot(descriptor):
    name_segments = extract_name_segments(descriptor)
    regions = OrderedDict()
    start = 0
    print(f"name_segments: {name_segments}")
    for name in name_segments:
        if name == "RDF":
            regions[name] = (start, start + DESCRIPTOR_DIMS["RDF"])
            start += DESCRIPTOR_DIMS["RDF"]
        elif name == "BO":
            bo_group_dim = DESCRIPTOR_DIMS["BO"] // 7  # 20 per group
            bo_groups = [r"BO$_2$", r"BO$_3$", r"BO$_4$", r"BO$_5$", r"BO$_6$", r"BO$_7$", r"BO$_8$"]
            for bo_label in bo_groups:
                regions[bo_label] = (start, start + bo_group_dim)
                start += bo_group_dim
        elif name == "VC":
            regions[name] = (start, start + DESCRIPTOR_DIMS["VC"])
            start += 35
        else:
            raise ValueError(f"Unknown segment: {name}")
    return regions


def compare_truth_pred(pred, truth, find_best_avg_worst_case=True):
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    if truth.ndim == 1:
        truth = truth.reshape(-1, 1)
    if pred.shape != truth.shape:
        raise ValueError(f"pred and truth shape mismatch: {pred.shape} vs {truth.shape}")
    sq_err = (pred - truth) ** 2
    abs_err = np.abs(pred - truth)
    with np.errstate(all="ignore"):
        mse_per_sample = np.nanmean(sq_err, axis=1)
        mae_per_sample = np.nanmean(abs_err, axis=1)
    nan_mask = np.isnan(mse_per_sample)
    if np.any(nan_mask):
        mse_per_sample[nan_mask] = np.nanmax(mse_per_sample[~nan_mask]) if np.any(~nan_mask) else np.inf
        mae_per_sample[np.isnan(mae_per_sample)] = (
            np.nanmax(mae_per_sample[~nan_mask]) if np.any(~nan_mask) else np.inf
        )
    if not find_best_avg_worst_case:
        return mae_per_sample, mse_per_sample
    best_index = int(np.nanargmin(mse_per_sample))
    worst_index = int(np.nanargmax(mse_per_sample))
    mean_mse = np.nanmean(mse_per_sample)
    average_index = int(np.argmin(np.abs(mse_per_sample - mean_mse)))
    return mae_per_sample, mse_per_sample, best_index, average_index, worst_index


def plot_mse_best_avg_worst(
    pred_file,
    truth_file,
    descriptor,
    scaler_y,
    save_dir="data/",
    plot_error_val=True,
    plot_y_lim_0_1=False,
):
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    if isinstance(pred_file, str):
        try:
            pred = np.loadtxt(pred_file, delimiter=" ")
        except Exception:
            pred = np.loadtxt(pred_file, delimiter=",")
        try:
            truth = np.loadtxt(truth_file, delimiter=" ")
        except Exception:
            truth = np.loadtxt(truth_file, delimiter=",")
    elif isinstance(pred_file, np.ndarray):
        pred, truth = pred_file, truth_file
    else:
        raise TypeError("pred_file/truth_file must be paths or arrays")
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    mae, mse, best_index, average_index, worst_index = compare_truth_pred(
        pred, truth, find_best_avg_worst_case=True
    )
    dummy_idx = range(pred.shape[1]) if pred.ndim == 2 else range(len(pred[0]))
    matplotlib.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(7, 5))
    regions_map = define_labels_separation_in_plot(descriptor)
    regions = [(s, e) for s, e in regions_map.values()]
    tick_positions = [(s + e) / 2 for s, e in regions_map.values()]
    tick_labels = list(regions_map.keys())

    def mse_to_sci_string(value):
        digits, exp = f"{value:.2e}".split("e")
        return r"${}\times 10^{{{}}}$".format(digits, int(exp))

    truth = scaler_y.inverse_transform(truth)
    pred = scaler_y.inverse_transform(pred)

    axs[0, 1].plot(dummy_idx, truth[best_index], color="#FF4C4C")
    axs[0, 1].plot(dummy_idx, pred[best_index], color="#0F67B1")
    axs[0, 1].set_title("Best case")
    plt.setp(axs[0, 1].get_xticklabels(), rotation=30, horizontalalignment="right")
    axs[0, 1].set_xlabel("Descriptor index $i$")
    axs[0, 1].set_ylabel("$y_i$")
    axs[0, 1].set_xticks(tick_positions)
    axs[0, 1].set_xticklabels(tick_labels)
    for start, end in regions:
        axs[0, 1].axvline(x=start, color="black", linestyle="--", alpha=0.5, zorder=-1)
    axs[0, 1].set_xlim((0, regions[-1][1] - 1))
    if plot_y_lim_0_1:
        axs[0, 1].set_ylim((0, 1))
    if plot_error_val:
        axs[0, 1].legend(title=f"test MSE = {mse_to_sci_string(mse[best_index])}", loc="upper right")

    axs[1, 0].plot(dummy_idx, truth[average_index], color="#FF4C4C")
    axs[1, 0].plot(dummy_idx, pred[average_index], color="#0F67B1")
    axs[1, 0].set_title("Average case")
    plt.setp(axs[1, 0].get_xticklabels(), rotation=30, horizontalalignment="right")
    axs[1, 0].set_xlabel("Descriptor index $i$")
    axs[1, 0].set_ylabel("$y_i$")
    axs[1, 0].set_xticks(tick_positions)
    axs[1, 0].set_xticklabels(tick_labels)
    for start, end in regions:
        axs[1, 0].axvline(x=start, color="black", linestyle="--", alpha=0.5, zorder=-1)
    axs[1, 0].set_xlim((0, regions[-1][1] - 1))
    if plot_y_lim_0_1:
        axs[1, 0].set_ylim((0, 1))
    if plot_error_val:
        axs[1, 0].legend(title=f"test MSE = {mse_to_sci_string(mse[average_index])}", loc="upper right")

    axs[1, 1].plot(dummy_idx, truth[worst_index], color="#FF4C4C")
    axs[1, 1].plot(dummy_idx, pred[worst_index], color="#0F67B1")
    axs[1, 1].set_title("Worst case")
    plt.setp(axs[1, 1].get_xticklabels(), rotation=30, horizontalalignment="right")
    axs[1, 1].set_xlabel("Descriptor index $i$")
    axs[1, 1].set_xticks(tick_positions)
    axs[1, 1].set_xticklabels(tick_labels)
    for start, end in regions:
        axs[1, 1].axvline(x=start, color="black", linestyle="--", alpha=0.5, zorder=-1)
    axs[1, 1].set_xlim((0, regions[-1][1] - 1))
    if plot_y_lim_0_1:
        axs[1, 1].set_ylim((0, 1))
    if plot_error_val:
        axs[1, 1].legend(title=f"test MSE = {mse_to_sci_string(mse[worst_index])}", loc="upper right")

    axs[0, 0].hist(mse, bins=30, alpha=0.6, edgecolor="black", color="#758694")
    p95 = np.percentile(mse, 95)
    axs[0, 0].axvline(p95, color="grey", linestyle="--", alpha=0.5, label="95% Line")
    axs[0, 0].set_xlabel("MSE")
    axs[0, 0].set_ylabel("Count")
    axs[0, 0].set_title("Test error distribution")
    mean_mse = np.mean(mse)
    axs[0, 0].legend(title=f"Mean test MSE = {mse_to_sci_string(mean_mse)}", loc="upper right", edgecolor="none")
    ax_inset = axs[0, 0].inset_axes([0.45, 0.15, 0.52, 0.38])
    tail_data = mse[mse > p95]
    ax_inset.hist(tail_data, bins=15, alpha=0.6, edgecolor="black", color="#758694")
    ax_inset.axvline(p95, color="grey", linestyle="--", alpha=0.5)
    ax_inset.text(0.97, 0.95, "Tail (>95%)", transform=ax_inset.transAxes, fontsize=9, ha="right", va="top")
    ax_inset.tick_params(labelsize=5)

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"test_error_collage_{descriptor}.pdf")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def load_scale_test_data(descriptor, save_dir):
    X_test = pd.read_csv(DATASETS_DIR / f"dataset_x_{descriptor}_test.csv").to_numpy()
    y_test = pd.read_csv(DATASETS_DIR / f"dataset_y_{descriptor}_test.csv").to_numpy()
    X_test = X_test[:, :-1].astype(np.float32)
    y_test = y_test.astype(np.float32)
    with open(os.path.join(save_dir, "scaler_y.pkl"), "rb") as f:
        scaler_y = pickle.load(f)
    y_test = scaler_y.transform(y_test)
    return X_test, y_test, scaler_y


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    descriptor_list = ["BO+VC"]
    #descriptor_list = ["RDF+BO+VC", "RDF+BO", "RDF+VC", "BO+VC", "BO", "RDF", "VC"]
    for descriptor in descriptor_list:
        # True if using best params from hyperparameter sweeping
        if os.path.exists(ROOT / "models" / f"best_params_{descriptor}.txt"):
            with open(ROOT / "models" / f"best_params_{descriptor}.txt") as f:
                best_params = f.read().strip()
            save_dir = str(ROOT / "models" / descriptor / best_params)
        else:
            n_neurons = 1000 #defualt
            n_layers = 8 #default
            save_dir = str(ROOT / "models" / descriptor / f"neurons_{n_neurons}_layers_{n_layers}")
        X_test, y_test, scaler_y = load_scale_test_data(descriptor, save_dir)
        print(f"{descriptor}: X_test {X_test.shape}, y_test {y_test.shape}")
        validate_descriptor_dimensions(descriptor, y_test.shape[1])
        _, predictions = evaluate_on_held_out_set(
            str(Path(save_dir) / "best_model.pt"), X_test, y_test, save_dir=f"test_results/{descriptor}"
        )
        pred_arr = np.asarray(predictions)
        target_arr = np.asarray(y_test)
        _, _, best_index, average_index, worst_index = compare_truth_pred(
            pred_arr, target_arr, find_best_avg_worst_case=True
        )
        results_subdir = f"test_results/{descriptor}"
        Path(results_subdir).mkdir(parents=True, exist_ok=True)
        x_out_path = os.path.join(results_subdir, "predicted_best_avg_worst_x.txt")
        with open(x_out_path, "w") as f:
            f.write("# best_index, average_index, worst_index\n")
            f.write(f"# {best_index}, {average_index}, {worst_index}\n")
            np.savetxt(f, np.vstack([X_test[best_index], X_test[average_index], X_test[worst_index]]))
        print(f"Saved {x_out_path}")
        out_plot = plot_mse_best_avg_worst(
            pred_arr, target_arr, descriptor, scaler_y, save_dir=results_subdir
        )
        print(f"Saved {out_plot}")
