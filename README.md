# Geomagnetic storms: OMNI data exploration

A small notebook, `explore_omni.ipynb`, for looking at NASA OMNI2 hourly solar-wind and Dst data (1995 onwards).
This is the data check before a possible EQRN project. The planned target is tomorrow's peak storm strength,
-min(Dst) over the next day.

## Run
1. `uv sync` creates `.venv` with numpy, pandas, matplotlib, scipy and ipykernel.
2. Open `explore_omni.ipynb` in VS Code and pick the `.venv` kernel.

## Data
`data/omni/omni2_YYYY.dat` holds one file per year, 1995-2026, plus the format description `omni2.text`.
The `.dat` files are not tracked by git (88 MB). To download them again:

```bash
for y in $(seq 1995 2026); do
  curl -sO --output-dir data/omni https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_$y.dat
done
```
