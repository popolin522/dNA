import torch
import torch.nn as nn


class ForwardModel(nn.Module):
    """MLP mapping design parameters to descriptor targets."""

    def __init__(self, input_dim, hidden_dims, output_dim, activation="relu"):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(self._activation(activation))
            layers.append(nn.BatchNorm1d(dims[i + 1]))
        layers.append(nn.Linear(dims[-1], output_dim))
        self.network = nn.Sequential(*layers)

    def _activation(self, name):
        if name == "relu":
            return nn.ReLU()
        if name == "tanh":
            return nn.Tanh()
        if name == "elu":
            return nn.ELU()
        if name == "leaky_relu":
            return nn.LeakyReLU()
        raise ValueError(f"Unknown activation: {name}")

    def forward(self, x):
        return self.network(x)

    def compute_jacobian(self, x):
        """Jacobian (batch, output_dim, input_dim) for adjoint-style use."""
        x = x.requires_grad_(True)
        outputs = self.forward(x)
        jacobians = []
        for i in range(self.output_dim):
            grad_outputs = torch.zeros_like(outputs)
            grad_outputs[:, i] = 1
            grads = torch.autograd.grad(
                outputs=outputs,
                inputs=x,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
            )[0]
            jacobians.append(grads.unsqueeze(1))
        return torch.cat(jacobians, dim=1)
