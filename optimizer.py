import torch
from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.history = {"loss": [], "design_params": [], "gradients": []}

    @abstractmethod
    def step(self, design_params, gradient):
        pass

    def reset_history(self):
        self.history = {"loss": [], "design_params": [], "gradients": []}


class GradientDescent(BaseOptimizer):
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        super().__init__(learning_rate, max_iterations, tolerance)

    def step(self, design_params, gradient):
        return design_params - self.learning_rate * gradient


class MomentumOptimizer(BaseOptimizer):
    def __init__(self, learning_rate=0.01, momentum=0.9, max_iterations=1000, tolerance=1e-6):
        super().__init__(learning_rate, max_iterations, tolerance)
        self.momentum = momentum
        self.velocity = None

    def step(self, design_params, gradient):
        if self.velocity is None:
            self.velocity = torch.zeros_like(gradient)
        self.velocity = self.momentum * self.velocity + gradient
        return design_params - self.learning_rate * self.velocity

    def reset_history(self):
        super().reset_history()
        self.velocity = None


class AdamOptimizer(BaseOptimizer):
    def __init__(
        self,
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        max_iterations=1000,
        tolerance=1e-6,
    ):
        super().__init__(learning_rate, max_iterations, tolerance)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def step(self, design_params, gradient):
        if self.m is None:
            self.m = torch.zeros_like(gradient)
            self.v = torch.zeros_like(gradient)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        return design_params - self.learning_rate * m_hat / (torch.sqrt(v_hat) + self.epsilon)

    def reset_history(self):
        super().reset_history()
        self.m = None
        self.v = None
        self.t = 0


class LBFGSOptimizer(BaseOptimizer):
    def __init__(self, learning_rate=1.0, max_iterations=1000, tolerance=1e-6, history_size=10):
        super().__init__(learning_rate, max_iterations, tolerance)
        self.history_size = history_size
        self.s_history = []  # List of (design_params_{k+1} - design_params_k)
        self.y_history = []  # List of (gradient_{k+1} - gradient_k)
        self.prev_params = None
        self.prev_grad = None

    def step(self, design_params, gradient):
        # L-BFGS two-loop recursion for direction computation.
        # This updates in-place using the standard L-BFGS curvature pair history.
        if len(self.s_history) == 0:
            # No history yet: fall back to gradient descent direction scaled by lr.
            return design_params - self.learning_rate * gradient

        # Two-loop recursion to compute q (reusing gradient as working vector).
        q = gradient.clone()
        for alpha in reversed(range(len(self.s_history))):
            s_k = self.s_history[alpha]
            y_k = self.y_history[alpha]
            denom = torch.sum(y_k * s_k)
            if denom.abs() < 1e-10:
                alpha_k = 0.0
            else:
                alpha_k = torch.sum(s_k * q) / denom
            q = q - alpha_k * y_k

        # Scale by initial Hessian approximation (identity).
        z = q * self.learning_rate

        # Second loop: accumulate the step direction.
        for alpha, (s_k, y_k) in enumerate(zip(self.s_history, self.y_history)):
            denom = torch.sum(y_k * s_k)
            if denom.abs() < 1e-10:
                beta_k = 0.0
            else:
                beta_k = torch.sum(y_k * z) / denom
            z = z + s_k * (alpha_k - beta_k)

        # Update design_params in the negative gradient direction (minimization).
        design_params = design_params - z

        # Maintain history: s_k = params_{k+1} - params_k, y_k = grad_{k+1} - grad_k.
        if self.prev_params is not None:
            s_new = design_params - self.prev_params
            y_new = gradient - self.prev_grad  # gradient here is grad_k (the incoming arg)
            # Only record if curvature condition is satisfied: s^T y > 0.
            if torch.sum(s_new * y_new) > 0:
                self.s_history.append(s_new)
                self.y_history.append(y_new)
                # Keep only the most recent history_size pairs.
                if len(self.s_history) > self.history_size:
                    self.s_history.pop(0)
                    self.y_history.pop(0)

        self.prev_params = design_params.detach().clone()
        self.prev_grad = gradient.detach().clone()
        return design_params


class RMSpropOptimizer(BaseOptimizer):
    def __init__(self, learning_rate=0.01, alpha=0.99, epsilon=1e-8, max_iterations=1000, tolerance=1e-6):
        super().__init__(learning_rate, max_iterations, tolerance)
        self.alpha = alpha
        self.epsilon = epsilon
        self.square_avg = None

    def step(self, design_params, gradient):
        if self.square_avg is None:
            self.square_avg = torch.zeros_like(gradient)
        self.square_avg = self.alpha * self.square_avg + (1 - self.alpha) * gradient**2
        return design_params - self.learning_rate * gradient / (torch.sqrt(self.square_avg) + self.epsilon)

    def reset_history(self):
        super().reset_history()
        self.square_avg = None


class AdagradOptimizer(BaseOptimizer):
    def __init__(self, learning_rate=0.01, epsilon=1e-8, max_iterations=1000, tolerance=1e-6):
        super().__init__(learning_rate, max_iterations, tolerance)
        self.epsilon = epsilon
        self.sum_squared_grads = None

    def step(self, design_params, gradient):
        if self.sum_squared_grads is None:
            self.sum_squared_grads = torch.zeros_like(gradient)
        self.sum_squared_grads += gradient**2
        return design_params - self.learning_rate * gradient / (
            torch.sqrt(self.sum_squared_grads) + self.epsilon
        )

    def reset_history(self):
        super().reset_history()
        self.sum_squared_grads = None


def get_optimizer(name, **kwargs):
    registry = {
        "gd": GradientDescent,
        "momentum": MomentumOptimizer,
        "adam": AdamOptimizer,
        "lbfgs": LBFGSOptimizer,
        "rmsprop": RMSpropOptimizer,
        "adagrad": AdagradOptimizer,
    }
    key = name.lower()
    if key not in registry:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(registry.keys())}")
    return registry[key](**kwargs)
