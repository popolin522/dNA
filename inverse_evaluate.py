"""
Inverse design: optimize design x to match target y with a trained forward model.
Discrete dims (default 12) are binary; one continuous dim in [0.1, 1].
"""
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import ForwardModel
from optimizer import get_optimizer
from paths import MODELS_DIR, ROOT, TARGETS_DIR
from train import load_split_scale_data

N_DISCRETE_DIMS = 12
N_CATEGORIES_PER_DIM = 2
CONTINUOUS_LB = 0.1
CONTINUOUS_UB = 1.0


def round_design_to_forward_input(x, n_discrete, continuous_lb=CONTINUOUS_LB, continuous_ub=CONTINUOUS_UB):
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    out[:, :n_discrete] = (x[:, :n_discrete] >= 0.5).astype(np.float64)
    out[:, n_discrete:] = np.clip(x[:, n_discrete:], continuous_lb, continuous_ub)
    return out


def gumbel_softmax(logits, temperature=1.0, hard=False):
    gumbels = -torch.empty_like(logits).exponential_().log()
    gumbels = (logits + gumbels) / temperature
    y_soft = F.softmax(gumbels, dim=-1)
    if hard:
        index = y_soft.argmax(dim=-1, keepdim=True)
        y_hard = torch.zeros_like(logits)
        y_hard.scatter_(-1, index, 1.0)
        return y_hard - y_soft.detach() + y_soft
    return y_soft


class InverseDesigner:
    def __init__(
        self,
        forward_model,
        optimizer,
        device="cuda",
        use_gumbel_softmax=False,
        n_discrete_dims=12,
        n_categories_per_dim=2,
        initial_temp=10.0,
        final_temp=1.0,
        training_data_mean=None,
        training_data_range=None,
        boundary_loss_weight=1.0,
        continuous_bounds=(CONTINUOUS_LB, CONTINUOUS_UB),
    ):
        self.forward_model = forward_model
        self.optimizer = optimizer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.forward_model.to(self.device)
        self.use_gumbel_softmax = use_gumbel_softmax
        self.n_discrete_dims = n_discrete_dims
        self.n_categories_per_dim = n_categories_per_dim
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.boundary_loss_weight = boundary_loss_weight
        self.continuous_bounds = continuous_bounds
        if training_data_mean is not None:
            self.training_data_mean = (
                torch.FloatTensor(training_data_mean).to(self.device)
                if isinstance(training_data_mean, np.ndarray)
                else training_data_mean.to(self.device)
            )
        else:
            self.training_data_mean = None
        if training_data_range is not None:
            self.training_data_range = (
                torch.FloatTensor(training_data_range).to(self.device)
                if isinstance(training_data_range, np.ndarray)
                else training_data_range.to(self.device)
            )
        else:
            self.training_data_range = None
        for p in self.forward_model.parameters():
            p.requires_grad = False
        self.forward_model.eval()

    def apply_gumbel_softmax(self, design_params, temperature):
        if not self.use_gumbel_softmax:
            return design_params
        batch_size = design_params.shape[0]
        logits_flat = design_params[:, : self.n_discrete_dims * self.n_categories_per_dim]
        logits = logits_flat.view(batch_size, self.n_discrete_dims, self.n_categories_per_dim)
        continuous_part = design_params[:, self.n_discrete_dims * self.n_categories_per_dim :]
        discrete_soft = gumbel_softmax(logits, temperature=temperature, hard=False)
        if self.n_categories_per_dim == 2:
            discrete_values = discrete_soft[:, :, 1]
        else:
            class_indices = torch.arange(
                self.n_categories_per_dim, device=discrete_soft.device, dtype=discrete_soft.dtype
            )
            discrete_values = (discrete_soft * class_indices).sum(dim=-1)
        return torch.cat([discrete_values, continuous_part], dim=1)

    def compute_boundary_loss(self, design_params, reduction="mean"):
        if self.training_data_mean is None or self.training_data_range is None:
            if reduction == "mean":
                return torch.tensor(0.0, device=design_params.device, dtype=design_params.dtype)
            return torch.zeros(design_params.shape[0], device=design_params.device, dtype=design_params.dtype)
        n_cont = design_params.shape[1] - self.n_discrete_dims
        if n_cont <= 0:
            if reduction == "mean":
                return torch.tensor(0.0, device=design_params.device, dtype=design_params.dtype)
            return torch.zeros(design_params.shape[0], device=design_params.device, dtype=design_params.dtype)
        mean_cont = self.training_data_mean[-n_cont:]
        range_cont = self.training_data_range[-n_cont:]
        design_cont = design_params[:, -n_cont:]
        diff = torch.abs(design_cont - mean_cont)
        threshold = 0.5 * range_cont
        boundary_loss_per_dim = F.relu(diff - threshold)
        boundary_loss_per_sample = boundary_loss_per_dim.sum(dim=-1)
        if reduction == "mean":
            return boundary_loss_per_sample.mean()
        if reduction == "none":
            return boundary_loss_per_sample
        raise ValueError(f"Unknown reduction: {reduction}")

    def compute_loss(
        self,
        design_params,
        target_y,
        loss_type="mse",
        reduction="mean",
        temperature=None,
        include_boundary_loss=True,
    ):
        design_params_for_forward = design_params
        if self.use_gumbel_softmax and temperature is not None:
            design_params_for_forward = self.apply_gumbel_softmax(design_params, temperature)
        predicted = self.forward_model(design_params_for_forward)
        if len(target_y.shape) == 1:
            target_y = target_y.unsqueeze(0)
        target_y = target_y.expand(predicted.shape[0], -1)
        if loss_type == "mse":
            loss = (predicted - target_y) ** 2
        elif loss_type == "mae":
            loss = torch.abs(predicted - target_y)
        elif loss_type == "huber":
            delta = 1.0
            error = predicted - target_y
            loss = torch.where(
                torch.abs(error) < delta, 0.5 * error**2, delta * (torch.abs(error) - 0.5 * delta)
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        loss = loss.mean(dim=-1) if len(loss.shape) > 1 else loss
        if include_boundary_loss and self.boundary_loss_weight > 0:
            boundary_loss_per_sample = self.compute_boundary_loss(design_params_for_forward, reduction="none")
            loss = loss + self.boundary_loss_weight * boundary_loss_per_sample
        if reduction == "mean":
            return loss.mean()
        if reduction == "none":
            return loss
        raise ValueError(f"Unknown reduction: {reduction}")

    def compute_adjoint_gradient(
        self,
        design_params,
        target_y,
        loss_type="mse",
        per_sample=False,
        temperature=None,
        include_boundary_loss=True,
    ):
        design_params.requires_grad_(True)
        if design_params.grad is not None:
            design_params.grad.zero_()
        if per_sample:
            loss_per_sample = self.compute_loss(
                design_params,
                target_y,
                loss_type,
                reduction="none",
                temperature=temperature,
                include_boundary_loss=include_boundary_loss,
            )
            gradients = torch.autograd.grad(
                outputs=loss_per_sample,
                inputs=design_params,
                grad_outputs=torch.ones_like(loss_per_sample),
                retain_graph=False,
                create_graph=False,
            )[0]
            return gradients, loss_per_sample.detach()
        loss = self.compute_loss(
            design_params,
            target_y,
            loss_type,
            reduction="mean",
            temperature=temperature,
            include_boundary_loss=include_boundary_loss,
        )
        gradient = torch.autograd.grad(loss, design_params, create_graph=False)[0]
        return gradient, loss.item()

    def add_constraints(self, design_params, bounds=None, constraints=None):
        if bounds is not None:
            lower, upper = bounds
            design_params = torch.clamp(design_params, lower, upper)
        if constraints is not None:
            design_params = constraints(design_params)
        return design_params

    def optimize_batched(
        self,
        initial_design,
        target_y,
        bounds=None,
        constraints=None,
        loss_type="mse",
        verbose=True,
    ):
        if isinstance(initial_design, np.ndarray):
            design_params = torch.FloatTensor(initial_design).to(self.device)
        else:
            design_params = initial_design.clone().to(self.device)
        target = (
            torch.FloatTensor(target_y).to(self.device)
            if isinstance(target_y, np.ndarray)
            else target_y.clone().to(self.device)
        )
        if len(design_params.shape) == 1:
            design_params = design_params.unsqueeze(0)
        batch_size = design_params.shape[0]

        if self.use_gumbel_softmax:
            logits_flat = torch.randn(
                batch_size,
                self.n_discrete_dims * self.n_categories_per_dim,
                device=self.device,
            )
            continuous_part = design_params[:, self.n_discrete_dims :]
            design_params = torch.cat([logits_flat, continuous_part], dim=1)

        if verbose:
            print(f"Starting batched optimization for {batch_size} samples")
            print(f"Max iterations: {self.optimizer.max_iterations}")
            print(f"Learning rate: {self.optimizer.learning_rate}")
            if self.use_gumbel_softmax:
                print(f"Using Gumbel-softmax for first {self.n_discrete_dims} dimensions")
                print(f"Temperature annealing: {self.initial_temp} -> {self.final_temp}")
            if self.boundary_loss_weight > 0 and self.training_data_mean is not None:
                print(f"Boundary loss enabled with weight: {self.boundary_loss_weight}")

        best_losses = torch.full((batch_size,), float("inf"), device=self.device)
        best_designs = design_params.clone()
        loss_history = [] if verbose else None
        mse_history = [] if verbose else None
        boundary_history = [] if verbose else None
        temperature_history = [] if verbose and self.use_gumbel_softmax else None
        x_history = [] if verbose else None

        for iteration in range(self.optimizer.max_iterations):
            if self.use_gumbel_softmax:
                progress = iteration / max(self.optimizer.max_iterations - 1, 1)
                temperature = self.final_temp * (self.initial_temp / self.final_temp) ** (1 - progress)
            else:
                temperature = None
            design_params_copy = design_params.detach().clone().requires_grad_(True)
            gradients, loss_per_sample = self.compute_adjoint_gradient(
                design_params_copy, target, loss_type, per_sample=True, temperature=temperature
            )
            improved_mask = loss_per_sample < best_losses
            if improved_mask.any():
                best_losses[improved_mask] = loss_per_sample[improved_mask]
                # Clone design_params and apply constraints BEFORE recording as best.
                # This fixes iteration-0 bug: on the first iteration, optimizer.step()
                # has not yet been called, so design_params is pre-step and unclamped.
                best_raw = design_params[improved_mask].detach().clone()
                if self.use_gumbel_softmax:
                    n_logits = self.n_discrete_dims * self.n_categories_per_dim
                    best_raw[:, n_logits:] = best_raw[:, n_logits:].clamp_(
                        self.continuous_bounds[0], self.continuous_bounds[1]
                    )
                else:
                    best_raw = torch.clamp(best_raw, bounds[0], bounds[1])
                best_designs[improved_mask] = best_raw
            avg_loss = loss_per_sample.mean().item()

            if verbose:
                loss_history.append(loss_per_sample.detach().cpu().numpy())
                with torch.no_grad():
                    mse_loss_per_sample = self.compute_loss(
                        design_params_copy,
                        target,
                        loss_type,
                        reduction="none",
                        temperature=temperature,
                        include_boundary_loss=False,
                    )
                    mse_history.append(mse_loss_per_sample.detach().cpu().numpy())
                    if self.boundary_loss_weight > 0:
                        if self.use_gumbel_softmax and temperature is not None:
                            design_params_for_boundary = self.apply_gumbel_softmax(design_params_copy, temperature)
                        else:
                            design_params_for_boundary = design_params_copy
                        boundary_loss_per_sample = self.compute_boundary_loss(
                            design_params_for_boundary, reduction="none"
                        )
                        boundary_history.append(
                            (self.boundary_loss_weight * boundary_loss_per_sample).detach().cpu().numpy()
                        )
                    else:
                        boundary_history.append(np.zeros(batch_size))
                    if self.use_gumbel_softmax:
                        temperature_history.append(temperature)
                    if self.use_gumbel_softmax:
                        logits_flat = design_params_copy[
                            :, : self.n_discrete_dims * self.n_categories_per_dim
                        ]
                        logits = logits_flat.view(
                            batch_size, self.n_discrete_dims, self.n_categories_per_dim
                        )
                        probs = F.softmax(logits, dim=-1)
                        if self.n_categories_per_dim == 2:
                            discrete_values = probs[:, :, 1]
                        else:
                            class_indices = torch.arange(
                                self.n_categories_per_dim, device=probs.device, dtype=probs.dtype
                            )
                            discrete_values = (probs * class_indices).sum(dim=-1)
                        continuous_part = design_params_copy[
                            :, self.n_discrete_dims * self.n_categories_per_dim :
                        ]
                        x_in_prob_space = torch.cat([discrete_values, continuous_part], dim=1)
                    else:
                        x_in_prob_space = design_params_copy
                    x_history.append(x_in_prob_space.detach().cpu().numpy())

            if avg_loss < self.optimizer.tolerance:
                if verbose:
                    print(f"Converged at iteration {iteration+1}")
                break

            with torch.no_grad():
                if self.use_gumbel_softmax:
                    # For Gumbel-softmax: logits are updated by optimizer (via step()),
                    # but continuous dims need explicit constraint clamping after the optimizer touch.
                    n_logits = self.n_discrete_dims * self.n_categories_per_dim
                    design_params = self.optimizer.step(design_params, gradients.detach())
                    continuous_part = design_params[:, n_logits:].clone()
                    continuous_part = torch.clamp(continuous_part, self.continuous_bounds[0], self.continuous_bounds[1])
                    design_params = torch.cat([design_params[:, :n_logits], continuous_part], dim=1)
                else:
                    # For standard continuous optimization: optimizer handles the full update + constraints.
                    design_params = self.optimizer.step(design_params, gradients.detach())
                    design_params = self.add_constraints(design_params, bounds, constraints)

            if verbose and (iteration + 1) % 50 == 0:
                grad_norm = torch.norm(gradients, dim=-1).mean().item()
                loss_mean = loss_per_sample.mean().item()
                loss_min = loss_per_sample.min().item()
                loss_max = loss_per_sample.max().item()
                temp_str = f", Temp: {temperature:.3f}" if temperature is not None else ""
                n_logits = self.n_discrete_dims * self.n_categories_per_dim
                grad_discrete = gradients[:, :n_logits]
                grad_continuous = gradients[:, n_logits:]
                grad_norm_discrete = torch.norm(grad_discrete, dim=-1).mean().item()
                grad_norm_continuous = torch.norm(grad_continuous, dim=-1).mean().item()
                discrete_probs = x_in_prob_space[:, : self.n_discrete_dims]
                prob_std = discrete_probs.std().item()
                prob_mean_abs = (discrete_probs - 0.5).abs().mean().item()
                print(
                    f"Iter {iteration+1}/{self.optimizer.max_iterations} - "
                    f"Loss: {loss_mean:.6f} [{loss_min:.6f}, {loss_max:.6f}], "
                    f"Grad norm: {grad_norm:.6f} (discrete: {grad_norm_discrete:.6f}, "
                    f"continuous: {grad_norm_continuous:.6f}){temp_str}"
                )

        if self.use_gumbel_softmax:
            logits_flat = best_designs[:, : self.n_discrete_dims * self.n_categories_per_dim]
            logits = logits_flat.view(batch_size, self.n_discrete_dims, self.n_categories_per_dim)
            probs = F.softmax(logits, dim=-1)
            if self.n_categories_per_dim == 2:
                discrete_values = probs[:, :, 1]
            else:
                class_indices = torch.arange(
                    self.n_categories_per_dim, device=probs.device, dtype=probs.dtype
                )
                discrete_values = (probs * class_indices).sum(dim=-1)
            continuous_part = best_designs[:, self.n_discrete_dims * self.n_categories_per_dim :]
            best_designs = torch.cat([discrete_values, continuous_part], dim=1)

        if verbose:
            print("\nOptimization complete!")
            print(
                f"Final loss: {best_losses.mean().item():.6f} "
                f"[{best_losses.min().item():.6f}, {best_losses.max().item():.6f}]"
            )

        if verbose:
            loss_history_array = np.array(loss_history)
            mse_history_array = np.array(mse_history)
            boundary_history_array = np.array(boundary_history)
            x_history_array = np.array(x_history)
            temperature_history_array = (
                np.array(temperature_history) if temperature_history is not None else None
            )
        else:
            loss_history_array = None
            mse_history_array = None
            boundary_history_array = None
            x_history_array = None
            temperature_history_array = None

        return (
            best_designs.detach().cpu().numpy(),
            best_losses.detach().cpu().numpy(),
            loss_history_array,
            x_history_array,
            mse_history_array,
            boundary_history_array,
            temperature_history_array,
        )


def load_scale_target_data(descriptor, save_dir):
    df = pd.read_csv(TARGETS_DIR / f"target_y_{descriptor}.csv")
    if df.shape[1] > 1:
        target_names = df.iloc[:, 0].values
        y = df.iloc[:, 1:].to_numpy()
    else:
        target_names = None
        y = df.to_numpy()
    y = y.astype(np.float32)
    with open(os.path.join(save_dir, "scaler_y.pkl"), "rb") as f:
        scaler_y = pickle.load(f)
    return scaler_y.transform(y), target_names


def dNA(descriptor, n_initializations=1000, rd_seed=42):
    use_gumbel_softmax = True
    initial_temp = 10.0
    final_temp = 1.0

    neurons_per_layer, num_layers = 1000, 8 #default, use if no hyperparameter sweeping has been done
    save_dir = str(MODELS_DIR / descriptor / f"neurons_{neurons_per_layer}_layers_{num_layers}")

    # if one has done hyperparameter sweeping, use the best params
    best_params_path = MODELS_DIR / f"best_params_{descriptor}.txt"
    if best_params_path.exists():
        best_params = best_params_path.read_text(encoding="utf-8").strip()
        save_dir = str(MODELS_DIR / descriptor / best_params)
        parts = best_params.split("_")
        if len(parts) == 4 and parts[0] == "neurons" and parts[2] == "layers":
            neurons_per_layer, num_layers = int(parts[1]), int(parts[3])

    X_train, _, y_train, _ = load_split_scale_data(descriptor, rd_seed, save_dir)

    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    hidden_dims = [neurons_per_layer] * num_layers

    model = ForwardModel(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=output_dim,
        activation="relu",
    )
    checkpoint = torch.load(
        os.path.join(save_dir, "best_model.pt"),
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    targets, target_names = load_scale_target_data(descriptor, save_dir)
    n_targets = targets.shape[0]
    print(f"Loaded {n_targets} targets; shape {targets.shape}")

    initial_x = X_train[np.random.choice(len(X_train), n_initializations, replace=False)]
    optimizer = get_optimizer("adam", learning_rate=0.01, max_iterations=500)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    X_train_mean = X_train.mean(axis=0)
    X_train_max = X_train.max(axis=0)
    X_train_min = X_train.min(axis=0)
    X_train_range = X_train_max - X_train_min

    designer = InverseDesigner(
        model,
        optimizer,
        device=device,
        use_gumbel_softmax=use_gumbel_softmax,
        n_discrete_dims=N_DISCRETE_DIMS,
        n_categories_per_dim=N_CATEGORIES_PER_DIM,
        initial_temp=initial_temp,
        final_temp=final_temp,
        training_data_mean=X_train_mean,
        training_data_range=X_train_range,
        boundary_loss_weight=1.0,
    )
    bounds = (CONTINUOUS_LB, CONTINUOUS_UB)

    descriptor_safe = descriptor.replace("+", "_").replace("/", "_").replace("\\", "_")
    solutions_dir = ROOT / "solutions" / descriptor_safe
    solutions_dir.mkdir(parents=True, exist_ok=True)

    for target_idx in range(n_targets):
        target_y = targets[target_idx].reshape(1, -1)
        if target_names is not None:
            target_name_raw = str(target_names[target_idx])
            target_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in target_name_raw)
        else:
            target_name = f"target_{target_idx}"

        print(f"\n{'='*60}")
        print(f"Processing target {target_idx+1}/{n_targets}: {target_name}")
        print(f"{'='*60}")

        optimized_x, final_losses, loss_history, x_history, mse_history, boundary_history, temperature_history = (
            designer.optimize_batched(
                initial_design=initial_x,
                target_y=target_y,
                bounds=bounds,
                loss_type="mse",
                verbose=True,
            )
        )

        optimized_x_rounded = round_design_to_forward_input(
            optimized_x, N_DISCRETE_DIMS, CONTINUOUS_LB, CONTINUOUS_UB
        )
        model.eval()
        with torch.no_grad():
            opt_tensor = torch.FloatTensor(optimized_x_rounded).to(device)
            predicted_y = model(opt_tensor).cpu().numpy()

        target_y_flat = target_y.flatten()
        errors = (
            np.mean((predicted_y - target_y_flat) ** 2, axis=1)
            if len(predicted_y.shape) > 1
            else (predicted_y - target_y_flat) ** 2
        )
        top_100_indices = np.argsort(errors)[:100]
        top_100_x = optimized_x_rounded[top_100_indices]
        top_100_y = predicted_y[top_100_indices]
        top_100_errors = errors[top_100_indices]
        print(f"Best error: {top_100_errors[0]:.6f}")

        x_filename = solutions_dir / f"{target_name}_x.csv"
        y_filename = solutions_dir / f"{target_name}_y.csv"

        if loss_history is not None and x_history is not None:
            loss_history_filename = solutions_dir / f"{target_name}_loss_history.npz"
            save_dict = {
                "loss_history": loss_history,
                "mse_history": mse_history,
                "boundary_history": boundary_history,
                "n_iterations": loss_history.shape[0],
                "n_samples": loss_history.shape[1],
                "final_loss_mean": float(np.mean(final_losses)),
                "final_loss_min": float(np.min(final_losses)),
                "final_loss_max": float(np.max(final_losses)),
            }
            if temperature_history is not None:
                save_dict["temperature_history"] = temperature_history
            np.savez_compressed(loss_history_filename, **save_dict)
            x_history_filename = solutions_dir / f"{target_name}_x_history.npz"
            np.savez_compressed(
                x_history_filename,
                x_history=x_history,
                n_iterations=x_history.shape[0],
                n_samples=x_history.shape[1],
                input_dim=x_history.shape[2],
            )
            print(f"  {loss_history_filename}")
            print(f"  {x_history_filename}")

        pd.DataFrame(top_100_x).to_csv(x_filename, index=False, header=False)
        top_100_y_2d = top_100_y.reshape(-1, 1) if len(top_100_y.shape) == 1 else top_100_y
        pd.DataFrame(top_100_y_2d).to_csv(y_filename, index=False, header=False)
        print(f"Saved top 100 solutions to:\n  {x_filename}\n  {y_filename}")

    print(f"\n{'='*60}\nCompleted {n_targets} targets -> {solutions_dir}\n{'='*60}")


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)
    n_initializations = 5000
    descriptor_list = ["BO+VC"]
    #descriptor_list = ["RDF+BO+VC", "RDF+BO", "RDF+VC", "BO+VC", "BO", "RDF", "VC"]
    for descriptor in descriptor_list:
        dNA(descriptor, n_initializations)
