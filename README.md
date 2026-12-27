# AI Exposure Modeling

Selected implementation excerpts from an applied modelling study on how
generative AI may reshape employment, wages and education planning.

This repository is not a complete reproduction of the full three-model
pipeline. It intentionally presents a small number of implementation scripts
that map to specific sections of the accompanying paper, together with the
public data inputs used by those scripts.

## What is included

| Paper module | Script | Status |
| --- | --- | --- |
| GM(1,1) grey forecasting and validation | `gm11_forecast_validation.py` | Included |
| Culinary education dual-module optimisation | `culinary_education_optimization.py` | Included |
| Music education dual-module optimisation | `music_education_optimization.py` | Included |
| TOPSIS Gen-AI impact index | — | Described in the paper |
| Software-engineering education case | — | Described in the paper; input data included under `data_reference/` |

## Scripts

### 1. GM(1,1) forecasting and validation

`gm11_forecast_validation.py` implements the baseline GM(1,1) grey model and
the validation checks described in the forecasting section of the paper:

- exponential-pattern ratio test
- smooth-ratio test
- residual and average-relative-error analysis
- posterior-error ratio and small-error probability
- diagnostic plots and a validation report

The script uses an embedded employment time series for demonstration, so no
external CSV is required.

### 2. Culinary education optimisation

`culinary_education_optimization.py` implements the dual-module model used for
the culinary arts case:

- forward-looking enrollment-scale adjustment
- AI-impact adjustment with stability term
- micro-variance robustness testing
- curriculum-weight adjustment with normalisation
- comparison charts and report generation

The script reads:

- `Chefs_2020-2030_Prediction_Results.csv`
- `cooks_em.xlsx`

Both files are included at the repository root with the exact names the script
expects.

### 3. Music education optimisation

`music_education_optimization.py` implements the same dual-module structure
for the music directors and composers case.

The script reads:

- `Music_Directors_Composers_2020-2030_Prediction_Results.csv`
- `music_em.xlsx`

## Data

Included input files:

```text
Chefs_2020-2030_Prediction_Results.csv
cooks_em.xlsx
Music_Directors_Composers_2020-2030_Prediction_Results.csv
music_em.xlsx
```

`data_reference/` contains supporting prediction and validation outputs for the
three occupations covered in the paper, including software developers. The
software-engineering implementation script is not included in this repository;
the data is retained for completeness.

## Running a script

Python 3.10 or newer is recommended.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```sh
python gm11_forecast_validation.py
python culinary_education_optimization.py
python music_education_optimization.py
```

The education optimisation scripts are interactive: they prompt for the AI
adjustment coefficient and chart-display mode. The default coefficient matches
the paper setting, `alpha = 5.0`.

## Data provenance

Historical employment and wage figures come from public U.S. Bureau of Labor
Statistics occupational projections. Enrollment figures are derived from
public institutional reporting. No personal data is included.

## Notes

- This repository contains selected implementation excerpts, not the complete
  submission codebase.
- The TOPSIS impact index is described in the paper but is not included here.
- The software-engineering optimisation script is not included here; its public
  input data is retained under `data_reference/`.
- Figures produced by the scripts are intentionally ignored by Git.
