# Predicting extreme geomagnetic storms with EQRN

DASC4010 project. Predict tomorrow's peak storm strength, Y_t = -min(Dst) over day t+1, from NASA OMNI2 hourly
data (1995 onwards), using extreme quantile regression networks (EQRN, Pasche & Engelke 2024):
a threshold quantile model at tau_0, a neural network for the GPD tail parameters sigma(x) and xi(x), and an
LSTM version for time series.

## Layout
```
data/omni/        raw OMNI2 files (.dat not tracked, see "Data" below)
docs/             background notes (primer, EVT, EQRN, NN basics) and the presentation
src/geomag/       shared code, `import geomag`
  data.py           load_omni, make_daily (covariates x1..x7, target y_next), split_by_time
  evt.py            GPD formulas: nll, survival, exceedance probability, tail quantile (+ torch loss)
  plotting.py       colours and figure style
  numbers.py        write numbers for the report as LaTeX macros
scripts/          the pipeline, numbered in run order, plus make_figures.py
configs/          one .toml per experiment (hyperparameters)
results/          outputs of the pipeline (not tracked): datasets, checkpoints, predictions, metrics
report/           the LaTeX report: report.tex, sections/, figures/, tables/, numbers.tex, references.bib
notebooks/        exploration notebooks
tests/            pytest tests
```

## Run
```bash
uv sync                                        # .venv with numpy, pandas, torch (CPU), scikit-learn, ...
uv run pytest                                  # tests
uv run python scripts/01_build_dataset.py      # -> results/data/daily.parquet
uv run python scripts/make_figures.py          # -> report/figures, report/tables, report/numbers.tex
cd report && latexmk -pdf report.tex           # -> report/report.pdf (VS Code builds on save)
```
Run all commands from the repository root. Notebooks: open them in VS Code and pick the `.venv` kernel.

Planned next steps: `02_fit_threshold.py` (step 1, quantile model at tau_0), `03_train_eqrn.py` (step 2, GPD
network), `04_train_lstm.py`, `05_evaluate.py`, with the models in `src/geomag/` (`threshold.py`, `eqrn.py`,
`lstm.py`, `metrics.py`).

## Rules
- Training scripts never draw figures, and `make_figures.py` never trains. It only reads `results/`.
- Do not edit `report/figures/`, `report/tables/` or `report/numbers.tex` by hand: they are generated. Put numbers
  in the text with macros from `numbers.tex` (e.g. `\NumDays`) so they stay in sync with the data.
- Fix the seeds. Each training run copies its config into its `results/` folder, next to its metrics.
- Model and split choices are made on the validation years only. Look at the test years once, at the end.

## Data
`data/omni/omni2_YYYY.dat` holds one file per year, 1995-2026, plus the format description `omni2.text`.
The `.dat` files are not tracked by git (88 MB). To download them again:

```bash
for y in $(seq 1995 2026); do
  curl -sO --output-dir data/omni https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_$y.dat
done
```

<!-- worktree test: edited on branch report -->
