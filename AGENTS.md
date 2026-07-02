# Auto Research Agent Contract

## Sources of truth

- Linear is the project and task state.
- GitHub is the code state.
- W&B is the experiment state.
- Grafana is the monitoring state.
- Dashboard is read-only overview and connection configuration.

## Required workflow

1. Read requirements from `requirements/`.
2. Create or update the corresponding Linear issue or project.
3. Create a Git branch before code changes.
4. Run a lightweight smoke test before expensive training.
5. Log experiment metrics to W&B from the training script.
6. Write reports to `reports/`.
7. Post concise summaries and links back to Linear.

## Approval rules

Ask the human before:

- high-budget training
- remote GPU usage
- deleting files
- force push
- merge
- exposing secrets

## Secret rules

- Never print tokens.
- Never write tokens to reports, prompts, comments, artifacts, or workspace files.
- Use runtime MCP configuration or host secret mechanisms for credentials.
- If a token is missing, ask the human to configure it through the dashboard.

