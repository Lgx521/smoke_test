import argparse
import os
import time
from pathlib import Path

import wandb
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT", "auto-research-smoke-test"))
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY") or None)
    parser.add_argument("--kernel", default="rbf")
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()

    if not os.getenv("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY is not configured in the runtime environment.")

    start_time = time.time()
    data = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target,
    )

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        config={"kernel": args.kernel, "c": args.c, "dataset": "iris"},
    )

    model = SVC(kernel=args.kernel, C=args.c)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "train_time_sec": time.time() - start_time,
    }
    wandb.log(metrics)
    print(metrics)

    run_url = run.url if run is not None else ""
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    report_path = reports_dir / "svm_smoke_test_report.md"
    report_path.write_text(
        "# SVM Smoke Test Report\n\n"
        f"- Script: scripts/svm_smoke_test/train.py\n"
        f"- W&B project: {args.project}\n"
        f"- W&B run URL: {run_url}\n"
        f"- accuracy: {metrics['accuracy']}\n"
        f"- f1_macro: {metrics['f1_macro']}\n"
        f"- train_time_sec: {metrics['train_time_sec']}\n"
        "- Linear update possible: not verified by training script\n"
        "- Blocker: none\n",
        encoding="utf-8",
    )
    print(f"Report written: {report_path}")

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
