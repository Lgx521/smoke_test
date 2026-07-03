import argparse
import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import wandb
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


DEFAULT_PROJECT = "auto-research-mlp-smoke-test"
DATASET_NAME = "California housing"
ARCHITECTURE = "Linear(8 -> hidden) -> ReLU -> Linear(hidden -> 1)"


class TwoLayerMLP:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator) -> None:
        self.params = {
            "w1": rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "w2": rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, 1)),
            "b2": np.zeros(1),
        }

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.params["w1"] + self.params["b1"]
        a1 = np.maximum(z1, 0.0)
        y_pred = a1 @ self.params["w2"] + self.params["b2"]
        return y_pred[:, 0], {"x": x, "z1": z1, "a1": a1}

    def predict(self, x: np.ndarray) -> np.ndarray:
        y_pred, _ = self.forward(x)
        return y_pred

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        y_pred, cache = self.forward(x)
        diff = y_pred - y
        loss = float(np.mean(diff * diff))

        batch_size = x.shape[0]
        grad_output = (2.0 / batch_size) * diff[:, None]
        grad_w2 = cache["a1"].T @ grad_output
        grad_b2 = grad_output.sum(axis=0)
        grad_a1 = grad_output @ self.params["w2"].T
        grad_z1 = grad_a1 * (cache["z1"] > 0.0)
        grad_w1 = cache["x"].T @ grad_z1
        grad_b1 = grad_z1.sum(axis=0)

        return loss, {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}


class Adam:
    def __init__(
        self,
        params: dict[str, np.ndarray],
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params = params
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.step_count += 1
        for name, grad in grads.items():
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[name] / (1.0 - self.beta1**self.step_count)
            v_hat = self.v[name] / (1.0 - self.beta2**self.step_count)
            self.params[name] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


def standardize_from_train(x_train: np.ndarray, x_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (x_train - mean) / std, (x_val - mean) / std


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    mse = float(np.mean(errors * errors))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(mse))
    total_sum_squares = float(np.sum((y_true - y_true.mean()) ** 2))
    residual_sum_squares = float(np.sum(errors * errors))
    r2 = 1.0 - residual_sum_squares / total_sum_squares
    return {"loss": mse, "rmse": rmse, "mae": mae, "r2": r2}


def iter_minibatches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    indices = rng.permutation(x.shape[0])
    for start in range(0, x.shape[0], batch_size):
        batch_indices = indices[start : start + batch_size]
        yield x[batch_indices], y[batch_indices]


def write_report(
    report_path: Path,
    project: str,
    run_url: str,
    epochs: int,
    final_metrics: dict[str, float],
    train_time_sec: float,
    linear_update_possible: str,
    blocker: str,
    wandb_entity_status: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "# California Housing MLP Smoke Test Report\n\n"
        "- Code path used: `scripts/mlp_california_housing/train.py`\n"
        f"- W&B project: `{project}`\n"
        f"- W&B run URL: {run_url or 'unavailable'}\n"
        f"- Dataset name: {DATASET_NAME}\n"
        f"- Model architecture: {ARCHITECTURE}\n"
        f"- Epochs completed: {epochs}\n"
        f"- val_rmse: {final_metrics['val/rmse']:.6f}\n"
        f"- val_mae: {final_metrics['val/mae']:.6f}\n"
        f"- val_r2: {final_metrics['val/r2']:.6f}\n"
        f"- train_time_sec: {train_time_sec:.6f}\n"
        f"- Linear update was possible: {linear_update_possible}\n"
        f"- W&B entity status: {wandb_entity_status}\n"
        f"- Blocker encountered: {blocker}\n",
        encoding="utf-8",
    )


def wandb_run_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "architecture": ARCHITECTURE,
        "batch_size": args.batch_size,
        "dataset": DATASET_NAME,
        "epochs": args.epochs,
        "hidden_units": args.hidden_units,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "test_size": args.test_size,
        "trainer": "custom_numpy_two_layer_mlp",
    }


def init_wandb_run(args: argparse.Namespace) -> tuple[wandb.sdk.wandb_run.Run, str]:
    config = wandb_run_config(args)
    try:
        run = wandb.init(project=args.project, entity=args.entity, config=config)
        status = "configured entity used" if args.entity else "authenticated default entity used"
        return run, status
    except wandb.errors.CommError:
        if not args.entity:
            raise
        print("Configured W&B entity unavailable; retrying with authenticated default entity.")
        os.environ.pop("WANDB_ENTITY", None)
        teardown = getattr(wandb, "teardown", None)
        if teardown is not None:
            teardown()
        run = wandb.init(
            project=args.project,
            entity=None,
            config={**config, "configured_wandb_entity_unavailable": True},
        )
        return run, "configured entity unavailable; authenticated default entity used"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY") or None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--report-path", default="reports/mlp_california_housing_smoke_test_report.md")
    parser.add_argument("--linear-update-possible", default="yes")
    parser.add_argument("--blocker", default="none")
    args = parser.parse_args()

    if not os.getenv("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY")

    rng = np.random.default_rng(args.seed)
    data = fetch_california_housing()
    x_train, x_val, y_train, y_val = train_test_split(
        data.data,
        data.target,
        test_size=args.test_size,
        random_state=args.seed,
    )
    x_train, x_val = standardize_from_train(x_train.astype(np.float64), x_val.astype(np.float64))
    y_train = y_train.astype(np.float64)
    y_val = y_val.astype(np.float64)

    model = TwoLayerMLP(input_dim=x_train.shape[1], hidden_dim=args.hidden_units, rng=rng)
    optimizer = Adam(model.params, learning_rate=args.learning_rate)

    run, wandb_entity_status = init_wandb_run(args)

    train_start = time.perf_counter()
    final_logged_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        for batch_x, batch_y in iter_minibatches(x_train, y_train, args.batch_size, rng):
            _, grads = model.loss_and_grads(batch_x, batch_y)
            optimizer.step(grads)

        train_pred = model.predict(x_train)
        val_pred = model.predict(x_val)
        train_metrics = regression_metrics(y_train, train_pred)
        val_metrics = regression_metrics(y_val, val_pred)
        elapsed = time.perf_counter() - train_start

        final_logged_metrics = {
            "train/loss": train_metrics["loss"],
            "val/loss": val_metrics["loss"],
            "val/rmse": val_metrics["rmse"],
            "val/mae": val_metrics["mae"],
            "val/r2": val_metrics["r2"],
            "train/train_time_sec": elapsed,
        }
        wandb.log({"epoch": epoch, **final_logged_metrics}, step=epoch)

    run_url = run.url if run is not None else ""
    train_time_sec = final_logged_metrics["train/train_time_sec"]
    write_report(
        Path(args.report_path),
        args.project,
        run_url,
        args.epochs,
        final_logged_metrics,
        train_time_sec,
        args.linear_update_possible,
        args.blocker,
        wandb_entity_status,
    )

    print(
        {
            "report_path": args.report_path,
            "wandb_run_url": run_url,
            "epochs_completed": args.epochs,
            "val_rmse": final_logged_metrics["val/rmse"],
            "val_mae": final_logged_metrics["val/mae"],
            "val_r2": final_logged_metrics["val/r2"],
            "train_time_sec": train_time_sec,
        }
    )

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
