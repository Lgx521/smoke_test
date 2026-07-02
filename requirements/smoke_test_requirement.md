# Smoke Test Requirement

## Goal
Run the SVM smoke test from this workspace and confirm the dashboard provider setup is usable end to end.

## Workspace
Work in the workspace selected by OpenHands. For this deployment, the expected host workspace is:

/home/shengzhe/dashboard/auto_research_dashboard/workspace

Start by reading:

- AGENTS.md
- requirements/smoke_test_requirement.md

## Required Task
Run the existing SVM training smoke test script:

scripts/svm_smoke_test/train.py

Use the W&B project:

auto-research-smoke-test

The run must log these metrics to W&B:

- accuracy
- f1_macro
- train_time_sec

## Credentials
Do not ask the user for tokens.
Do not print tokens.
Do not write tokens into files.

Use runtime-provided environment variables or OpenHands secrets:

- WANDB_API_KEY
- WANDB_ENTITY, if configured
- WANDB_PROJECT
- LINEAR_API_KEY, if Linear updates are available
- GITHUB_TOKEN, if GitHub access is needed

If a required secret is missing, stop and report only the missing secret name. Never reveal any token value.

## Expected Output
Create this report file:

reports/svm_smoke_test_report.md

The report must include:

- script path used
- W&B project
- W&B run URL if available
- accuracy
- f1_macro
- train_time_sec
- whether Linear update was possible
- any blocker encountered

## Acceptance Criteria
The task is complete only when:

- the script finishes successfully
- a W&B run exists
- the three required metrics are logged
- reports/svm_smoke_test_report.md exists
- no token appears in stdout, reports, artifacts, or comments
