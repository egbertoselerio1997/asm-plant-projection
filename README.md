# Activated sludge plant projection

This codebase accompanies the manuscript **Model-Agnostic Physical Projection of Machine Learning Surrogates for Activated Sludge Plants** by Egberto F. Selerio Jr., prepared for the ASCE *Journal of Environmental Engineering*. The study applies one physical projection to predictions from thirteen machine learning architectures.

The [supplemental material PDF](supplementary_material.pdf) contains the detailed methods and additional results for the manuscript.

## Run the study from scratch

Install Git, Python 3.12, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run the following commands from a terminal.

```sh
git clone https://github.com/egbertoselerio1997/asm-plant-projection.git
cd asm-plant-projection
uv sync --locked --no-dev
uv run --no-dev python main.py --config config/article.json
```

The benchmark generates the mechanistic reference states from the included ASM2d-TSN workbook, fits the models with the recorded hyperparameters and nested folds, and evaluates the raw and projected predictions. It prints the timestamped run path under `results/`. The full experiment includes 11,200 attempted simulations, repeated model fits, and timing runs. It can take days and requires disk space for predictions and fitted models.

Use the printed run path in place of `results/YOUR_FULL_RUN` to generate the manuscript-style tables and figures.

```sh
uv run --no-dev python analysis/projection_analysis.py --run "results/YOUR_FULL_RUN"
```

The analysis writes 21 numerical tables and 11 plots to `generated/analysis/`. Start with `accuracy_summary.csv` for accuracy across folds, `paired_effects_summary.csv` for changes after projection, and `physical_audit_totals.csv` for audit counts. Simulation acceptance and wall-clock timings can vary across platforms.

## Reproduce the reported results from the original archive

Use this route if you have a separate local copy of the original `archive/` and `expected/` directories. Replace the example paths with your local directories. The archive directory must contain `manifest.json` and the archived run folder.

```sh
uv run --no-project --with-requirements analysis/requirements.txt python analysis/projection_analysis.py --archive-dir "/path/to/archive"
uv run --no-project --with-requirements analysis/requirements.txt python analysis/verify_reproduction.py --archive-dir "/path/to/archive" --expected-dir "/path/to/expected"
```

The first command checks the archived inputs by SHA-256 and regenerates the tables and plots from the recorded predictions, audits, and timing data. It needs about 600 MiB of temporary space for the case-level audit table. The second compares the regenerated results with the original outputs. PNG rendering can vary across platforms.

To refit the models using the archived reference datasets, restore those datasets first.

```sh
uv sync --locked --no-dev
uv run --no-dev python analysis/archive.py --archive-dir "/path/to/archive"
uv run --no-dev python main.py --config config/article.json --reuse-run generated/reference
```

## Repository contents

| Path | Purpose |
| --- | --- |
| `main.py` and `src/extended_icsor/` | Simulation, model fitting, projection, physical audits, and benchmark reporting |
| `config/article.json` | Frozen study design used for the manuscript |
| `config/plant.json` and `config/reference_hyperparameters.json` | Physical model and learner settings |
| `data/asm2d-tsn/` | Workbook required to generate the mechanistic reference states |
| `analysis/` | Manuscript tables and plots, archive restoration, and output verification |
| `pyproject.toml` and `uv.lock` | Benchmark dependencies and locked versions |
