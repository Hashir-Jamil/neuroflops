# NeuroFL Ops

NeuroFLOps is a federated MLOps prototype for neuroimaging research workflows.
It currently uses a synthetic 3D neuroimaging dataset so the training,
federated learning, reporting, artifact tracking, and model promotion workflow
can be exercised without real patient data.

The project includes:

- Synthetic 3D neuro dataset generation.
- Non-IID research-site partitioning.
- Centralized baseline training.
- Local site-only training.
- Federated simulation with weighted FedAvg and client dropout.
- Training comparison reports.
- Federated model promotion policy checks.
- MLflow experiment logging.
- A read-only FastAPI artifact API.
- A React dashboard for reviewing experiment runs.

## Repository Layout

```text
apps/
  api/                 FastAPI read-only artifact API
  web/                 Vite React dashboard
configs/
  experiments/         Runnable experiment YAML configs
data/                  Generated manifests and local data placeholders
ml/
  data/                Synthetic dataset, manifests, site partitioning
  experiments/         Config loading, MLflow logging, run management
  federated/           Flower clients, server simulation, aggregation strategy
  models/              Simple 3D CNN model
  registry/            Model promotion policy and registry records
  reporting/           Training comparison report generation
  training/            Centralized and local-site training loops
scripts/               Command-line entrypoints
tests/                 Pytest coverage
```

The main runnable experiment config is:

```text
configs/experiments/synthetic_non_iid.yaml
```

## Prerequisites

- Python `>=3.11,<3.12`
- `uv` for Python dependency management
- Node.js and npm for the web dashboard
- CUDA-compatible PyTorch is configured in `pyproject.toml` as
  `torch==2.7.0+cu126`, `torchvision==0.22.0+cu126`, and
  `torchaudio==2.7.0+cu126`

## Install

From the repository root:

```powershell
uv sync --all-extras
```

Install the web dashboard dependencies:

```powershell
cd apps\web
npm install
```

## Run The Full Experiment Pipeline

From the repository root:

```powershell
uv run python scripts\run_experiment.py --config configs\experiments\synthetic_non_iid.yaml
```

This orchestrates the full synthetic pipeline:

1. Creates a run directory under `artifacts/runs/`.
2. Resets previous generated artifacts unless `--no-clean` is passed.
3. Runs centralized training.
4. Runs local site-only training.
5. Runs federated simulation.
6. Generates comparison reports.
7. Evaluates the federated model promotion policy.
8. Snapshots generated outputs into the run directory.
9. Logs the experiment to MLflow when enabled by config.
10. Writes an audit log and experiment summary.

To preserve existing generated artifacts before running:

```powershell
uv run python scripts\run_experiment.py --config configs\experiments\synthetic_non_iid.yaml --no-clean
```

## Individual Commands

Run centralized training:

```powershell
uv run python scripts\run_centralized_training.py
```

Run local site-only training:

```powershell
uv run python scripts\run_local_site_training.py
```

Run federated simulation:

```powershell
uv run python scripts\run_federated_simulation.py
```

Generate a training comparison report:

```powershell
uv run python scripts\generate_training_comparison_report.py
```

Evaluate and write the federated model promotion decision:

```powershell
uv run python scripts\promote_federated_model.py
```

Create a synthetic manifest example:

```powershell
uv run python scripts\create_synthetic_manifest.py
```

## Experiment Configuration

The default synthetic non-IID experiment defines:

- `experiment`: experiment name, description, and dataset namespace.
- `dataset`: sample count, 3D image shape, class ratio, synthetic signal, and seed.
- `model`: model name and number of classes.
- `training`: batch size, epochs, and learning rate.
- `federated`: number of rounds, local epochs, aggregation strategy, minimum
  clients, and client dropout settings.
- `sites`: simulated research sites with sample counts and dementia ratios.
- `promotion`: thresholds used to approve or reject the federated model.
- `tracking.mlflow`: MLflow tracking settings.

The current model is `Simple3DCNN`, a compact 3D convolutional classifier for
the synthetic binary task.

## Generated Artifacts

Full experiment runs are snapshotted into:

```text
artifacts/runs/<run_id>/
```

Important files and directories include:

```text
experiment_summary.json
run_metadata.json
audit_events.jsonl
config.yaml
models/
metrics/
reports/
registry/
manifests/
```

The comparison report is written as both JSON and Markdown:

```text
artifacts/runs/<run_id>/reports/training_comparison_report.json
artifacts/runs/<run_id>/reports/training_comparison_report.md
```

The promotion decision is written to:

```text
artifacts/runs/<run_id>/registry/federated_promotion_decision.json
```

## API

The FastAPI app exposes generated experiment artifacts as a read-only control
plane.

Start the API from the repository root:

```powershell
$env:NEUROFLOPS_PROJECT_ROOT=(Get-Location).Path
uv run uvicorn apps.api.main:app --reload
```

Available endpoints:

```text
GET /health
GET /experiments
GET /experiments/{run_id}
GET /experiments/{run_id}/comparison
GET /experiments/{run_id}/promotion-decision
GET /experiments/{run_id}/audit-events
GET /experiments/{run_id}/federated-rounds
```

By default, the API reads runs from:

```text
artifacts/runs/
```

Set `NEUROFLOPS_PROJECT_ROOT` when starting the API from outside the repository
root.

## Web Dashboard

The dashboard is a Vite React app under `apps/web`. It shows:

- Experiment runs.
- Centralized, local-only, and federated comparison metrics.
- Federated round status and client availability.
- Promotion decision details.
- Audit events.

The frontend uses `VITE_API_BASE_URL` and defaults to:

```text
http://127.0.0.1:8000
```

Create or update `apps/web/.env` if the API is running elsewhere:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the dashboard:

```powershell
cd apps\web
npm run dev
```

## Tests

Run the Python test suite from the repository root:

```powershell
uv run pytest
```

The tests cover config validation, dataset manifests, site partitioning,
federated aggregation, comparison reporting, model promotion, MLflow tracking,
run management, and API routes.

## Development Notes

- The synthetic dataset is not medical data and is intended for workflow and
  MLOps testing only.
- `configs/federated.yaml`, `configs/local.yaml`, and `configs/sites.yaml` are
  currently placeholder files.
- `artifacts/`, `mlruns/`, generated data, caches, and virtual environments are
  ignored by the root `.gitignore`.
- `apps/web/dist` and `apps/web/node_modules` are generated/vendor directories,
  not source documentation targets.
