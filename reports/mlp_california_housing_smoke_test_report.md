# California Housing MLP Smoke Test Report

- Code path used: `scripts/mlp_california_housing_smoke_test/train.py`
- W&B project: `auto-research-mlp-smoke-test`
- W&B run URL: https://wandb.ai/shengzhegan04-southern-university-of-science-technology/auto-research-mlp-smoke-test/runs/nv7u8luh
- Linear issue URL: https://linear.app/shengzhe-gan/issue/SHE-7/california-housing-mlp-smoke-test-2
- Implementation approach attempted by the agent: custom NumPy two-layer regression MLP with explicit forward pass, ReLU hidden layer, manual backpropagation, and Adam updates.
- Design architecture and key training-loop decisions: deterministic 80/20 split with seed 42, input standardization from train split statistics, target standardization for optimizer stability, fixed epoch count, mini-batch training, no early stopping, and one W&B log call per epoch.
- Dataset name: `sklearn.datasets.fetch_california_housing`
- Model architecture: Linear(8 -> 64) -> ReLU -> Linear(64 -> 1)
- Epochs completed: 80
- val_rmse: 0.562384
- val_mae: 0.380734
- val_r2: 0.758643
- train_time_sec: 3.093865
- Linear update possible: yes; Linear issue SHE-7 was created and updated with final metrics, design notes, and the W&B run URL
- Blocker encountered: none. Runtime note: optional W&B entity value was rejected once; the successful run used the API key's default entity.
