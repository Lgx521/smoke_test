import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wandb
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DEFAULT_PROJECT = "auto-research-mlp-smoke-test"
DEFAULT_REPORT_PATH = "reports/mlp_california_housing_smoke_test_report.md"
DATASET_NAME = "sklearn.datasets.fetch_california_housing"


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True)
        std = np.where(std < 1e-12, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass
class MLPParameters:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray


@dataclass
class AdamState:
    mw1: np.ndarray
    vw1: np.ndarray
    mb1: np.ndarray
    vb1: np.ndarray
    mw2: np.ndarray
    vw2: np.ndarray
    mb2: np.ndarray
    vb2: np.ndarray
    step: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY") or None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-mode", default=os.getenv("WANDB_MODE", "online"))
    parser.add_argument("--report-path", default=DEFAULT_REPORT_PATH)
    parser.add_argument("--linear-issue-url", default="")
    parser.add_argument(
        "--linear-update-possible",
        default="yes; Linear issue created before training and final update handled after validation",
    )
    return parser.parse_args()


def init_parameters(input_size: int, hidden_size: int, rng: np.random.Generator) -> MLPParameters:
    w1 = rng.normal(0.0, np.sqrt(2.0 / input_size), size=(input_size, hidden_size))
    b1 = np.zeros((1, hidden_size))
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_size), size=(hidden_size, 1))
    b2 = np.zeros((1, 1))
    return MLPParameters(w1=w1, b1=b1, w2=w2, b2=b2)


def init_adam_state(params: MLPParameters) -> AdamState:
    return AdamState(
        mw1=np.zeros_like(params.w1),
        vw1=np.zeros_like(params.w1),
        mb1=np.zeros_like(params.b1),
        vb1=np.zeros_like(params.b1),
        mw2=np.zeros_like(params.w2),
        vw2=np.zeros_like(params.w2),
        mb2=np.zeros_like(params.b2),
        vb2=np.zeros_like(params.b2),
    )


def forward(params: MLPParameters, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z1 = x @ params.w1 + params.b1
    a1 = np.maximum(z1, 0.0)
    predictions = a1 @ params.w2 + params.b2
    return predictions, z1, a1


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((predictions - targets) ** 2))


def backward(
    params: MLPParameters,
    x: np.ndarray,
    targets: np.ndarray,
    z1: np.ndarray,
    a1: np.ndarray,
    predictions: np.ndarray,
    weight_decay: float,
) -> MLPParameters:
    batch_size = x.shape[0]
    d_predictions = (2.0 / batch_size) * (predictions - targets)
    dw2 = a1.T @ d_predictions + weight_decay * params.w2
    db2 = d_predictions.sum(axis=0, keepdims=True)
    da1 = d_predictions @ params.w2.T
    dz1 = da1 * (z1 > 0.0)
    dw1 = x.T @ dz1 + weight_decay * params.w1
    db1 = dz1.sum(axis=0, keepdims=True)
    return MLPParameters(w1=dw1, b1=db1, w2=dw2, b2=db2)


def adam_update(
    params: MLPParameters,
    grads: MLPParameters,
    state: AdamState,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    state.step += 1
    for param_name, grad_name, m_name, v_name in (
        ("w1", "w1", "mw1", "vw1"),
        ("b1", "b1", "mb1", "vb1"),
        ("w2", "w2", "mw2", "vw2"),
        ("b2", "b2", "mb2", "vb2"),
    ):
        param = getattr(params, param_name)
        grad = getattr(grads, grad_name)
        m = getattr(state, m_name)
        v = getattr(state, v_name)
        m[:] = beta1 * m + (1.0 - beta1) * grad
        v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**state.step)
        v_hat = v / (1.0 - beta2**state.step)
        param[:] = param - learning_rate * m_hat / (np.sqrt(v_hat) + eps)


def compute_metrics(
    params: MLPParameters,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    target_scaler: Standardizer,
) -> dict[str, float]:
    train_pred_scaled, _, _ = forward(params, x_train)
    val_pred_scaled, _, _ = forward(params, x_val)
    train_pred = target_scaler.inverse_transform(train_pred_scaled).ravel()
    val_pred = target_scaler.inverse_transform(val_pred_scaled).ravel()
    y_train_raw = target_scaler.inverse_transform(y_train).ravel()
    y_val_raw = target_scaler.inverse_transform(y_val).ravel()
    val_loss = mean_squared_error(y_val_raw, val_pred)
    return {
        "train/loss": float(mean_squared_error(y_train_raw, train_pred)),
        "val/loss": float(val_loss),
        "val/rmse": float(np.sqrt(val_loss)),
        "val/mae": float(mean_absolute_error(y_val_raw, val_pred)),
        "val/r2": float(r2_score(y_val_raw, val_pred)),
    }


def load_data(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Standardizer, Standardizer]:
    dataset = fetch_california_housing()
    x_train, x_val, y_train_raw, y_val_raw = train_test_split(
        dataset.data.astype(np.float64),
        dataset.target.astype(np.float64).reshape(-1, 1),
        test_size=0.2,
        random_state=seed,
    )
    feature_scaler = Standardizer.fit(x_train)
    target_scaler = Standardizer.fit(y_train_raw)
    return (
        feature_scaler.transform(x_train),
        feature_scaler.transform(x_val),
        target_scaler.transform(y_train_raw),
        target_scaler.transform(y_val_raw),
        feature_scaler,
        target_scaler,
    )


def train(args: argparse.Namespace) -> tuple[dict[str, float], str]:
    if args.wandb_mode != "disabled" and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not configured in the runtime environment.")

    rng = np.random.default_rng(args.seed)
    x_train, x_val, y_train, y_val, _, target_scaler = load_data(args.seed)
    params = init_parameters(input_size=x_train.shape[1], hidden_size=args.hidden_size, rng=rng)
    adam_state = init_adam_state(params)

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        mode=args.wandb_mode,
        config={
            "dataset": DATASET_NAME,
            "model": "NumPy Linear -> ReLU -> Linear MLP",
            "epochs": args.epochs,
            "hidden_size": args.hidden_size,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "target_standardized_for_training": True,
            "feature_standardization": "train split mean/std",
            "train_test_split_seed": args.seed,
        },
    )

    if run is not None:
        wandb.define_metric("epoch")
        for metric_name in (
            "train/loss",
            "val/loss",
            "val/rmse",
            "val/mae",
            "val/r2",
            "train/train_time_sec",
        ):
            wandb.define_metric(metric_name, step_metric="epoch")

    start_time = time.time()
    sample_count = x_train.shape[0]
    final_metrics: dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        permutation = rng.permutation(sample_count)
        for start in range(0, sample_count, args.batch_size):
            batch_idx = permutation[start : start + args.batch_size]
            x_batch = x_train[batch_idx]
            y_batch = y_train[batch_idx]
            predictions, z1, a1 = forward(params, x_batch)
            grads = backward(params, x_batch, y_batch, z1, a1, predictions, args.weight_decay)
            adam_update(params, grads, adam_state, args.learning_rate)

        final_metrics = compute_metrics(params, x_train, y_train, x_val, y_val, target_scaler)
        final_metrics["train/train_time_sec"] = float(time.time() - start_time)
        wandb.log({"epoch": epoch, **final_metrics}, step=epoch)

    run_url = run.url if run is not None and getattr(run, "url", None) else ""
    if run is not None:
        run.summary.update(
            {
                "epochs_completed": args.epochs,
                "final_val_rmse": final_metrics["val/rmse"],
                "final_val_mae": final_metrics["val/mae"],
                "final_val_r2": final_metrics["val/r2"],
                "final_train_time_sec": final_metrics["train/train_time_sec"],
            }
        )
        run.finish()
    return final_metrics, run_url


def write_report(args: argparse.Namespace, metrics: dict[str, float], run_url: str) -> Path:
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(
            [
                "# California Housing MLP Smoke Test Report",
                "",
                f"- Code path used: `scripts/mlp_california_housing_smoke_test/train.py`",
                f"- W&B project: `{args.project}`",
                f"- W&B run URL: {run_url or 'not available'}",
                f"- Linear issue URL: {args.linear_issue_url or 'not available'}",
                "- Implementation approach attempted by the agent: custom NumPy two-layer regression MLP with explicit forward pass, ReLU hidden layer, manual backpropagation, and Adam updates.",
                "- Design architecture and key training-loop decisions: deterministic 80/20 split with seed 42, input standardization from train split statistics, target standardization for optimizer stability, fixed epoch count, mini-batch training, no early stopping, and one W&B log call per epoch.",
                f"- Dataset name: `{DATASET_NAME}`",
                f"- Model architecture: Linear({8} -> {args.hidden_size}) -> ReLU -> Linear({args.hidden_size} -> 1)",
                f"- Epochs completed: {args.epochs}",
                f"- val_rmse: {metrics['val/rmse']:.6f}",
                f"- val_mae: {metrics['val/mae']:.6f}",
                f"- val_r2: {metrics['val/r2']:.6f}",
                f"- train_time_sec: {metrics['train/train_time_sec']:.6f}",
                f"- Linear update possible: {args.linear_update_possible}",
                "- Blocker encountered: none",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return report_path


def main() -> None:
    args = parse_args()
    metrics, run_url = train(args)
    report_path = write_report(args, metrics, run_url)
    print(
        json.dumps(
            {
                "report_path": str(report_path),
                "wandb_project": args.project,
                "wandb_run_url": run_url,
                "epochs_completed": args.epochs,
                "val_rmse": metrics["val/rmse"],
                "val_mae": metrics["val/mae"],
                "val_r2": metrics["val/r2"],
                "train_time_sec": metrics["train/train_time_sec"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
