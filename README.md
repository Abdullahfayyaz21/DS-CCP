# Cross-City Air Pollution Analysis and 24-hour PM2.5 Forecasting

Data Science CCP, NUTECH, SE-24. Compares air pollution in five Pakistani cities and forecasts hourly PM2.5
24 hours ahead, using only free, public, non-personal data from [Open-Meteo](https://open-meteo.com).

> Values are CAMS **model estimates** on a ~45 km grid, not station measurements, and not health advice.

## Run it

```
pip install -r requirements.txt
python run_pipeline.py            # raw CSV -> results and figures
python build_report.py            # results -> report/Final_CCP_Report.{docx,pdf}
python build_slides.py            # results -> report/Final_CCP_Presentation.pptx
streamlit run app.py              # interactive demo
```

| Option | Effect |
|---|---|
| `--source api` | Re-download the raw data first (about 2 minutes; no key needed) |
| `--stage design` | Feature selection, tuning, model choice. Never uses the test set |
| `--stage final` | Scores the frozen design in `results/final_decision.json` on the locked test set |

`python -m pytest tests` checks the target offset, future-leakage, split gaps, cleaning rules and metrics.
`python reproduce_a4.py` re-runs the Assignment 4 set-up on the current API data.

## Deploy (Streamlit Community Cloud)

1. Push the repo to GitHub. `data/processed/test_LOCKED.csv` is committed on purpose: the app reads it and
   it is small (about 0.5 MB). The rest of `data/processed/` stays ignored.
2. At share.streamlit.io, choose **New app**, pick the repo and branch, and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.14 (the version the pinned packages were tested on).
4. Deploy. The app needs no secrets. It downloads the latest data from Open-Meteo (free, no key), and falls
   back to the locked test period if that download fails.

Vercel is not suitable: Streamlit needs a long-running server, which Vercel serverless functions do not provide.

## Layout

```
run_pipeline.py    entry point
src/ingest.py      Open-Meteo air quality + archived day-ahead weather forecasts
src/prepare.py     quality treatments            src/features.py   lags, weather, calendar, target
src/split.py       time split, CV folds          src/models.py     baselines, Ridge, gradient boosting
src/design.py      ablation, tuning, selection   src/final_eval.py one-time locked-test scoring
src/evaluate.py    metrics, block bootstrap, DM  src/figures.py    all figures
src/live.py        latest data for the app (same features, frozen model; nothing is retrained)
data/raw/          raw CSVs (included)           results/          every table and figure in the report
```

## Reproducibility

All random seeds are 42 and results are regenerated from the raw CSV files in `data/raw`. The versions used
are written to `results/meta_*.json`. Gradient boosting can differ in the last decimals between machines.

## Data and licence

Open-Meteo Air Quality API (CAMS global) and Previous Runs API, CC BY 4.0, free for non-commercial use.
Weather data by Open-Meteo.com; air quality generated using Copernicus Atmosphere Monitoring Service information.
The dataset contains no personal data.
