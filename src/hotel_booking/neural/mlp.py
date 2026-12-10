"""Neural networks for the hotel-booking tasks.

Why NumPy: this project targets Python 3.14+/3.15 and its virtualenv has no
``pip`` and no PyTorch wheel available, so the network is implemented directly
on NumPy/BLAS. That keeps the full requested control surface explicit and
auditable:

* depth (number of hidden layers) and width (nodes per layer, bottlenecks);
* ``relu`` / ``gelu`` / ``silu`` / ``tanh`` activations;
* ``layer`` / ``batch`` normalization, or none;
* per-layer dropout (random node deactivation during training);
* L2 weight decay (decoupled for AdamW, coupled for SGD);
* ``adamw`` and ``sgd`` + momentum;
* ``none`` / ``cosine`` / ``plateau`` learning-rate schedules;
* mini-batch size, global-norm gradient clipping, He/Xavier/uniform init;
* early stopping on validation loss with best-weight restoration;
* MSE / Huber (Smooth L1) regression losses;
* BCEWithLogits with ``pos_weight`` for the imbalanced classification target.

Everything the model learns (weights, running batch-norm statistics, the best
epoch's parameter snapshot) lives on the instance, so a model fitted on a CV
training fold cannot see the validation fold or the holdout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ACTIVATIONS: tuple[str, ...] = ("relu", "gelu", "silu", "tanh")
NORMS: tuple[str, ...] = ("none", "layer", "batch")
OPTIMIZERS: tuple[str, ...] = ("adamw", "sgd")
SCHEDULERS: tuple[str, ...] = ("none", "cosine", "plateau")
INITS: tuple[str, ...] = ("he", "xavier", "uniform")
LOSSES: tuple[str, ...] = ("mse", "huber", "bce")


@dataclass
class MLPConfig:
    """Hyperparameters of one network."""

    task: str = "regression"  # "regression" | "classification"
    hidden: tuple[int, ...] = (128, 64)
    activation: str = "relu"
    norm: str = "none"
    dropout: float = 0.0
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    lr: float = 1e-3
    momentum: float = 0.9
    scheduler: str = "none"
    batch_size: int = 256
    epochs: int = 80
    patience: int = 8
    grad_clip: float | None = 1.0
    init: str = "he"
    loss: str = "mse"  # regression: mse | huber
    huber_delta: float = 1.0
    pos_weight: float | None = None
    layer_dropout: tuple[float, ...] | None = None  # per-layer override
    seed: int = 42
    eps: float = 1e-5
    # "float64" for gradient checks, "float32" for large-matrix throughput.
    dtype: str = "float64"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in ("regression", "classification"):
            raise ValueError(f"Unsupported task {self.task!r}.")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation {self.activation!r}.")
        if self.norm not in NORMS:
            raise ValueError(f"Unsupported norm {self.norm!r}.")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {self.optimizer!r}.")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(f"Unsupported scheduler {self.scheduler!r}.")
        if self.init not in INITS:
            raise ValueError(f"Unsupported init {self.init!r}.")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'.")
        self.hidden = tuple(int(width) for width in self.hidden)
        if not self.hidden:
            raise ValueError("hidden must contain at least one layer.")

    def as_params(self) -> dict[str, Any]:
        """Flatten the config for logging (tuples become lists)."""
        return {
            "hidden": list(self.hidden),
            "activation": self.activation,
            "norm": self.norm,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "lr": self.lr,
            "momentum": self.momentum,
            "scheduler": self.scheduler,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "patience": self.patience,
            "grad_clip": self.grad_clip,
            "init": self.init,
            "loss": self.loss,
            "pos_weight": self.pos_weight,
        }


def _sigmoid(values: np.ndarray, dtype: Any = None) -> np.ndarray:
    """Numerically stable logistic; output follows the model dtype."""
    target_dtype = dtype if dtype is not None else getattr(values, "dtype", np.float64)
    if not np.issubdtype(np.dtype(target_dtype), np.floating):
        target_dtype = np.float64
    out = np.empty_like(values, dtype=target_dtype)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    out[~positive] = exponent / (1.0 + exponent)
    return out


def _activate(name: str, z: np.ndarray, dtype: Any = None) -> np.ndarray:
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "tanh":
        return np.tanh(z)
    if name == "silu":
        return z * _sigmoid(z, dtype)
    if name == "gelu":
        # tanh approximation of GELU (same formula used in the gradient below).
        return 0.5 * z * (1.0 + np.tanh(0.7978845608028654 * (z + 0.044715 * z**3)))
    raise ValueError(f"Unsupported activation {name!r}.")


def _activation_grad(
    name: str, z: np.ndarray, activated: np.ndarray, dtype: Any = None
) -> np.ndarray:
    target_dtype = dtype if dtype is not None else getattr(z, "dtype", np.float64)
    if not np.issubdtype(np.dtype(target_dtype), np.floating):
        target_dtype = np.float64
    if name == "relu":
        return (z > 0).astype(target_dtype)
    if name == "tanh":
        return 1.0 - activated**2
    if name == "silu":
        sigmoid = _sigmoid(z, target_dtype)
        return sigmoid + z * sigmoid * (1.0 - sigmoid)
    if name == "gelu":
        inner = 0.7978845608028654 * (z + 0.044715 * z**3)
        tanh_inner = np.tanh(inner)
        d_inner = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * z**2)
        return 0.5 * (1.0 + tanh_inner) + 0.5 * z * (1.0 - tanh_inner**2) * d_inner
    raise ValueError(f"Unsupported activation {name!r}.")


class MLP:
    """A fully connected network with an explicit training loop."""

    def __init__(self, config: MLPConfig | None = None) -> None:
        self.config = config or MLPConfig()
        self._fitted = False

    # ------------------------------------------------------------------ init
    def _init_params(self, n_features: int, rng: np.random.Generator) -> None:
        widths = [n_features, *self.config.hidden, 1]
        self.n_layers = len(widths) - 1
        self.dtype = np.float32 if self.config.dtype == "float32" else np.float64
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.g: list[np.ndarray] = []
        self.beta: list[np.ndarray] = []
        self.running_mean: list[np.ndarray] = []
        self.running_var: list[np.ndarray] = []
        for layer in range(self.n_layers):
            fan_in, fan_out = widths[layer], widths[layer + 1]
            if self.config.init == "he":
                std = np.sqrt(2.0 / fan_in)
                weight = rng.normal(0.0, std, size=(fan_in, fan_out))
            elif self.config.init == "xavier":
                std = np.sqrt(2.0 / (fan_in + fan_out))
                weight = rng.normal(0.0, std, size=(fan_in, fan_out))
            else:  # uniform
                limit = 1.0 / np.sqrt(fan_in)
                weight = rng.uniform(-limit, limit, size=(fan_in, fan_out))
            self.W.append(weight.astype(self.dtype))
            self.b.append(np.zeros(fan_out, dtype=self.dtype))
            self.g.append(np.ones(fan_out, dtype=self.dtype))
            self.beta.append(np.zeros(fan_out, dtype=self.dtype))
            self.running_mean.append(np.zeros(fan_out, dtype=self.dtype))
            self.running_var.append(np.ones(fan_out, dtype=self.dtype))
        # Normalization is applied to the pre-activation of every hidden layer.
        self._norm = [
            self.config.norm if layer < self.n_layers - 1 else "none"
            for layer in range(self.n_layers)
        ]
        self._dropout = [
            (
                self.config.layer_dropout[layer]
                if self.config.layer_dropout
                else self.config.dropout
            )
            if layer < self.n_layers - 1
            else 0.0
            for layer in range(self.n_layers)
        ]

    def initialize(self, n_features: int, seed: int | None = None) -> MLP:
        """Allocate parameters without training (used by the gradient check)."""
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        self._init_params(int(n_features), rng)
        self._fitted = True
        return self

    # --------------------------------------------------------------- forward
    def _forward(self, X: np.ndarray, training: bool, rng: np.random.Generator | None):
        cache: list[dict[str, Any]] = []
        h = X
        for layer in range(self.n_layers):
            z_linear = h @ self.W[layer] + self.b[layer]
            entry: dict[str, Any] = {"h_in": h, "z_linear": z_linear}
            if self._norm[layer] == "layer":
                mean = z_linear.mean(axis=1, keepdims=True)
                var = z_linear.var(axis=1, keepdims=True)
                inv_std = 1.0 / np.sqrt(var + self.config.eps)
                z_hat = (z_linear - mean) * inv_std
                z_eff = z_hat * self.g[layer] + self.beta[layer]
                entry.update(
                    {"mean": mean, "inv_std": inv_std, "z_hat": z_hat, "mode": "layer"}
                )
            elif self._norm[layer] == "batch":
                if training:
                    mean = z_linear.mean(axis=0, keepdims=True)
                    var = z_linear.var(axis=0, keepdims=True)
                    momentum = 0.9
                    self.running_mean[layer] = (
                        momentum * self.running_mean[layer] + (1 - momentum) * mean.ravel()
                    )
                    self.running_var[layer] = (
                        momentum * self.running_var[layer] + (1 - momentum) * var.ravel()
                    )
                else:
                    mean = self.running_mean[layer].reshape(1, -1)
                    var = self.running_var[layer].reshape(1, -1)
                inv_std = 1.0 / np.sqrt(var + self.config.eps)
                z_hat = (z_linear - mean) * inv_std
                z_eff = z_hat * self.g[layer] + self.beta[layer]
                entry.update(
                    {
                        "mean": mean,
                        "inv_std": inv_std,
                        "z_hat": z_hat,
                        "mode": "batch",
                        # Only an in-batch statistic propagates through the
                        # mean/variance in the backward pass. In eval mode the
                        # layer is a fixed affine map.
                        "stats_from_batch": bool(training),
                    }
                )
            else:
                z_eff = z_linear
                entry["mode"] = "none"

            if layer < self.n_layers - 1:
                activated = _activate(self.config.activation, z_eff, self.dtype)
                dropout = self._dropout[layer]
                if training and dropout > 0.0:
                    keep = 1.0 - dropout
                    mask = (rng.random(activated.shape) < keep).astype(self.dtype) / keep
                    activated = activated * mask
                    entry["mask"] = mask
                entry["activated"] = activated
                entry["z_eff"] = z_eff
                h = activated
            else:
                entry["activated"] = z_eff
                entry["z_eff"] = z_eff
                output = z_eff
            cache.append(entry)
        return output, cache

    # ---------------------------------------------------------------- losses
    def _loss_and_grad(
        self, output: np.ndarray, target: np.ndarray
    ) -> tuple[float, np.ndarray]:
        n_rows = max(target.shape[0], 1)
        if self.config.task == "classification":
            pos_weight = self.config.pos_weight or 1.0
            weights = np.where(target > 0.5, pos_weight, 1.0)
            # Numerically stable BCEWithLogits.
            loss = np.maximum(output, 0) - output * target + np.log1p(np.exp(-np.abs(output)))
            loss = float(np.mean(weights * loss))
            grad = weights * (_sigmoid(output, self.dtype) - target) / n_rows
            return loss, grad.reshape(-1, 1)

        residual = output.reshape(-1) - target.reshape(-1)
        if self.config.loss == "huber":
            delta = float(self.config.huber_delta)
            quadratic = np.minimum(np.abs(residual), delta)
            linear = np.abs(residual) - quadratic
            loss = float(np.mean(0.5 * quadratic**2 + delta * linear))
            grad = np.where(np.abs(residual) <= delta, residual, delta * np.sign(residual))
        else:
            loss = float(np.mean(residual**2))
            grad = 2.0 * residual
        return loss, (grad / n_rows).reshape(-1, 1)

    # -------------------------------------------------------------- backward
    def _backward(self, cache: list[dict[str, Any]], d_output: np.ndarray, n_rows: int):
        dW: list[np.ndarray] = [None] * self.n_layers  # type: ignore[list-item]
        db: list[np.ndarray] = [None] * self.n_layers  # type: ignore[list-item]
        dg: list[np.ndarray] = [np.zeros_like(param) for param in self.g]
        dbeta: list[np.ndarray] = [np.zeros_like(param) for param in self.beta]

        d_z_eff = d_output
        for layer in range(self.n_layers - 1, -1, -1):
            entry = cache[layer]
            if layer < self.n_layers - 1:
                z_eff = entry["z_eff"]
                # Recompute the pre-dropout activation instead of dividing by the
                # dropout mask (which would divide 0 by 0 on deactivated nodes).
                base = _activate(self.config.activation, z_eff, self.dtype)
                d_z_eff = (
                    d_z_eff
                    * _activation_grad(self.config.activation, z_eff, base, self.dtype)
                    * entry.get("mask", 1.0)
                )

            mode = entry.get("mode", "none")
            if mode == "layer":
                z_hat = entry["z_hat"]
                inv_std = entry["inv_std"]
                dg[layer] = (d_z_eff * z_hat).sum(axis=0)
                dbeta[layer] = d_z_eff.sum(axis=0)
                d_z_hat = d_z_eff * self.g[layer]
                dim = z_hat.shape[1]
                d_z_linear = inv_std / dim * (
                    dim * d_z_hat
                    - d_z_hat.sum(axis=1, keepdims=True)
                    - z_hat * (d_z_hat * z_hat).sum(axis=1, keepdims=True)
                )
            elif mode == "batch":
                z_hat = entry["z_hat"]
                inv_std = entry["inv_std"]
                dg[layer] = (d_z_eff * z_hat).sum(axis=0)
                dbeta[layer] = d_z_eff.sum(axis=0)
                d_z_hat = d_z_eff * self.g[layer]
                if entry.get("stats_from_batch", False):
                    batch = d_z_hat.shape[0]
                    d_z_linear = inv_std / batch * (
                        batch * d_z_hat
                        - d_z_hat.sum(axis=0, keepdims=True)
                        - z_hat * (d_z_hat * z_hat).sum(axis=0, keepdims=True)
                    )
                else:
                    # Running statistics are constants with respect to the input.
                    d_z_linear = inv_std * d_z_hat
            else:
                d_z_linear = d_z_eff

            dW[layer] = entry["h_in"].T @ d_z_linear
            db[layer] = d_z_linear.sum(axis=0)
            if layer > 0:
                d_z_eff = d_z_linear @ self.W[layer].T
        return dW, db, dg, dbeta

    # -------------------------------------------------------------- training
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train with mini-batches, validation monitoring and early stopping."""
        rng = np.random.default_rng(self.config.seed)
        self._init_params(np.asarray(X).shape[1], rng)
        X = np.asarray(X, dtype=self.dtype)
        target = np.asarray(y, dtype=self.dtype).reshape(-1, 1)
        if X.shape[0] != target.shape[0]:
            raise ValueError("X and y have inconsistent lengths.")

        use_validation = X_val is not None and y_val is not None
        if use_validation:
            val_X = np.asarray(X_val, dtype=self.dtype)
            val_target = np.asarray(y_val, dtype=self.dtype).reshape(-1, 1)

        # BatchNorm running statistics are learned state too: restoring only
        # W/b/g/beta would keep the last epoch's running mean/var, so the
        # "best epoch" model would normalise with statistics it never saw.
        state_keys = ("W", "b", "g", "beta", "running_mean", "running_var")
        best_state = self._snapshot(state_keys)
        best_val = float("inf")
        best_epoch = 0
        history: dict[str, Any] = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "epochs_run": 0,
            "best_epoch": 0,
            "best_val_loss": float("nan"),
            "stopped_early": False,
        }

        moments = {
            "m": [np.zeros_like(param) for param in self.W]
            + [np.zeros_like(param) for param in self.b]
            + [np.zeros_like(param) for param in self.g]
            + [np.zeros_like(param) for param in self.beta],
            "v": [np.zeros_like(param) for param in self.W]
            + [np.zeros_like(param) for param in self.b]
            + [np.zeros_like(param) for param in self.g]
            + [np.zeros_like(param) for param in self.beta],
        }
        step = 0
        lr = float(self.config.lr)
        plateau_best = float("inf")
        plateau_wait = 0
        epochs_without_improvement = 0

        for epoch in range(int(self.config.epochs)):
            permutation = rng.permutation(X.shape[0])
            epoch_loss = 0.0
            batches = 0
            for start in range(0, X.shape[0], int(self.config.batch_size)):
                index = permutation[start : start + int(self.config.batch_size)]
                batch_X, batch_y = X[index], target[index]
                output, cache = self._forward(batch_X, training=True, rng=rng)
                loss, d_output = self._loss_and_grad(output, batch_y)
                if not np.isfinite(loss):
                    continue
                dW, db, dg, dbeta = self._backward(cache, d_output, batch_X.shape[0])

                grads = dW + db + dg + dbeta
                if self.config.grad_clip is not None:
                    total_norm = np.sqrt(sum(float(np.sum(grad**2)) for grad in grads))
                    if total_norm > float(self.config.grad_clip):
                        scale = float(self.config.grad_clip) / (total_norm + 1e-12)
                        grads = [grad * scale for grad in grads]
                        dW = grads[: self.n_layers]
                        db = grads[self.n_layers : 2 * self.n_layers]
                        dg = grads[2 * self.n_layers : 3 * self.n_layers]
                        dbeta = grads[3 * self.n_layers :]

                step += 1
                params = self.W + self.b + self.g + self.beta
                self._step(params, grads, moments, step, lr)
                epoch_loss += loss
                batches += 1

            train_loss = epoch_loss / max(batches, 1)
            history["train_loss"].append(train_loss)
            history["lr"].append(lr)

            if use_validation:
                val_output, _ = self._forward(val_X, training=False, rng=None)
                val_loss, _ = self._loss_and_grad(val_output, val_target)
                history["val_loss"].append(val_loss)
                monitored = val_loss
            else:
                monitored = train_loss

            if monitored < best_val - 1e-8:
                best_val = monitored
                best_epoch = epoch
                best_state = self._snapshot(state_keys)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            history["epochs_run"] = epoch + 1
            history["best_epoch"] = best_epoch

            if self.config.scheduler == "cosine":
                lr = self._cosine_lr(epoch + 1)
            elif self.config.scheduler == "plateau":
                if monitored < plateau_best - 1e-4:
                    plateau_best = monitored
                    plateau_wait = 0
                else:
                    plateau_wait += 1
                    if plateau_wait >= 2:
                        lr = max(lr * 0.5, 1e-6)
                        plateau_wait = 0

            if epochs_without_improvement >= int(self.config.patience):
                history["stopped_early"] = True
                break

        self._restore(best_state, state_keys)
        history["best_val_loss"] = float(best_val) if np.isfinite(best_val) else float("nan")
        self._fitted = True
        return history

    def _cosine_lr(self, epoch: int) -> float:
        minimum = float(self.config.lr) * 0.01
        total = max(int(self.config.epochs), 1)
        progress = min(epoch / total, 1.0)
        return minimum + 0.5 * (float(self.config.lr) - minimum) * (
            1.0 + np.cos(np.pi * progress)
        )

    def _step(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
        moments: dict[str, list[np.ndarray]],
        step: int,
        lr: float,
    ) -> None:
        beta1, beta2 = 0.9, 0.999
        n_weights = self.n_layers
        if self.config.optimizer == "adamw":
            for index, (param, grad) in enumerate(zip(params, grads, strict=False)):
                moments["m"][index] = beta1 * moments["m"][index] + (1 - beta1) * grad
                moments["v"][index] = beta2 * moments["v"][index] + (1 - beta2) * grad**2
                m_hat = moments["m"][index] / (1 - beta1**step)
                v_hat = moments["v"][index] / (1 - beta2**step)
                update = m_hat / (np.sqrt(v_hat) + 1e-8)
                if index < n_weights:
                    update = update + float(self.config.weight_decay) * param
                param -= lr * update
        else:  # sgd with momentum (coupled L2)
            for index, (param, grad) in enumerate(zip(params, grads, strict=False)):
                if index < n_weights:
                    grad = grad + float(self.config.weight_decay) * param
                moments["v"][index] = float(self.config.momentum) * moments["v"][index] + grad
                param -= lr * moments["v"][index]

    # ----------------------------------------------------------------- state
    def _snapshot(self, keys: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
        return {
            key: [array.copy() for array in getattr(self, key)] for key in keys
        }

    def _restore(self, state: dict[str, list[np.ndarray]], keys: tuple[str, ...]) -> None:
        for key in keys:
            setattr(self, key, [array.copy() for array in state[key]])

    # ------------------------------------------------------------ prediction
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit before predicting.")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        output, _ = self._forward(
            np.asarray(X, dtype=getattr(self, "dtype", np.float64)), training=False, rng=None
        )
        return np.asarray(output, dtype=np.float64).reshape(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        positive = _sigmoid(scores)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        if self.config.task == "classification":
            return (scores >= 0.0).astype(int)
        return scores

    def numeric_gradient(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epsilon: float = 1e-6,
        max_checks: int = 8,
        training: bool = False,
    ) -> list[tuple[float, float]]:
        """Finite-difference gradient check (used by the test suite).

        Returns ``(analytic, numerical)`` pairs for a sample of entries of every
        parameter block. ``training=True`` checks the in-batch normalisation and
        dropout-free training path; dropout must be zero because its masks are
        resampled on every forward pass.
        """
        if training and self.config.dropout > 0.0:
            raise ValueError("A gradient check cannot run with dropout enabled.")
        rng = np.random.default_rng(0)
        X_arr = np.asarray(X, dtype=np.float64)
        target = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        output, cache = self._forward(X_arr, training=training, rng=rng)
        _, d_output = self._loss_and_grad(output, target)
        dW, db, dg, dbeta = self._backward(cache, d_output, X_arr.shape[0])
        analytic = dW + db + dg + dbeta
        params = self.W + self.b + self.g + self.beta

        def total_loss() -> float:
            out, _ = self._forward(X_arr, training=training, rng=np.random.default_rng(0))
            loss, _ = self._loss_and_grad(out, target)
            return loss

        pairs: list[tuple[float, float]] = []
        rng = np.random.default_rng(0)
        for param, grad in zip(params, analytic, strict=False):
            flat_grad = grad.reshape(-1)
            flat_param = param.reshape(-1)
            for position in rng.choice(
                flat_param.size, min(max_checks, flat_param.size), replace=False
            ):
                original = flat_param[position]
                flat_param[position] = original + epsilon
                plus = total_loss()
                flat_param[position] = original - epsilon
                minus = total_loss()
                flat_param[position] = original
                pairs.append((float(flat_grad[position]), float((plus - minus) / (2 * epsilon))))
        return pairs
