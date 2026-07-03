# Smoke Test Requirement

## Goal
Implement and run a custom two-layer MLP training smoke test on the California housing dataset, then confirm the dashboard provider setup is usable end to end.

## Required Task
Create the training code inside the active task workspace. Do not expect a pre-existing training script.

The implementation must:

- use the California housing dataset from `sklearn.datasets.fetch_california_housing`
- implement a custom NumPy two-layer MLP for regression, such as `Linear -> ReLU -> Linear`
- avoid `sklearn.neural_network.MLPRegressor`, PyTorch, TensorFlow, or other high-level neural-network trainers
- train for a fixed epoch count without early stopping; use 80 epochs unless there is a runtime blocker
- standardize input features and train/test split deterministically with seed 42
- log one W&B point per epoch
- create a concise markdown report after training

Use the W&B project:

auto-research-mlp-smoke-test

The W&B run must log these epoch-level metrics:

- train/loss
- val/loss
- val/rmse
- val/mae
- val/r2
- train/train_time_sec

## Expected Output
Create this report file:

reports/mlp_california_housing_smoke_test_report.md

The report must include:

- code path used
- W&B project
- W&B run URL if available
- dataset name
- model architecture
- epochs completed
- val_rmse
- val_mae
- val_r2
- train_time_sec
- whether Linear update was possible
- any blocker encountered

## Acceptance Criteria
The task is complete only when:

- the training code is implemented by the agent in the active task workspace
- the code finishes successfully
- a W&B run exists
- W&B shows one logged point per epoch for the required metrics
- reports/mlp_california_housing_smoke_test_report.md exists
- no token appears in stdout, reports, artifacts, or comments
