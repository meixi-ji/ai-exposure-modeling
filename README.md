# AI Exposure Modeling

Implementation code and supporting data for a three-stage study of how
generative AI may reshape employment, wages and educational planning.

The project connects three questions in one modelling pipeline: how exposed an
occupation is to generative AI, how that exposure changes future labour demand,
and how education systems can adjust enrolment and curricula in response.

## Research Framework

### 1. Measuring occupational exposure with TOPSIS

The first stage builds a composite Gen-AI Impact Index for each occupation.
Five task-level dimensions are aggregated with TOPSIS: automation potential,
time-saving rate, quality improvement, task structure and pattern dependence.
The resulting index acts as an occupation-specific input to the forecasting and
education models.

### 2. Forecasting employment and wages under AI impact

Historical employment and wage series from the U.S. Bureau of Labor Statistics
are used to estimate a GM(1,1) grey forecasting model. Because the historical
window is short and the future may shift with Gen-AI adoption, the pipeline
combines baseline grey forecasts with an occupation-specific AI adjustment.

The forecasting stage includes exponential-pattern, smooth-ratio, residual and
posterior-error checks to assess model suitability and fit. The repository's
`gm11_forecast_validation.py` implements these estimation and validation
components, while the forecast tables for software developers, chefs and music
directors/composers are available in the data files.

### 3. Educational planning optimisation

The final stage translates labour-market projections into two linked education
decisions:

- **Enrolment scale:** a forward-looking adjustment that accounts for the lag
  between admission and graduation, AI exposure and institutional stability.
- **Curriculum structure:** a weighted reallocation of instructional resources
  based on AI-impact dimensions, followed by normalisation under a fixed
  resource constraint.

A small autoregressive micro-variance term is added to test whether enrolment
recommendations remain stable under realistic forecast noise.

`culinary_education_optimization.py` implements this dual-module model for the
culinary arts case. `music_education_optimization.py` implements the same
framework for music directors and composers. The paper also presents the
software-engineering case, whose prediction and validation tables are stored
under `data_reference/`.

## Repository Contents

### Python modules

| File | Focus |
| --- | --- |
| `gm11_forecast_validation.py` | GM(1,1) estimation, diagnostic tests and forecasting |
| `culinary_education_optimization.py` | Culinary arts enrolment and curriculum optimisation |
| `music_education_optimization.py` | Music education enrolment and curriculum optimisation |

### Input data

The two optimisation scripts read the following files from the repository
root:

```text
Chefs_2020-2030_Prediction_Results.csv
cooks_em.xlsx
Music_Directors_Composers_2020-2030_Prediction_Results.csv
music_em.xlsx
```

The prediction CSV files contain historical actuals, baseline and AI-adjusted
forecasts, and impact percentages. The Excel files contain programme-level
enrolment and placement statistics.

`data_reference/` contains additional prediction and statistical-test outputs
for the three occupations studied in the paper, including software developers.

## Running the Code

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

The education optimisation scripts are interactive: they ask for the AI
adjustment coefficient and chart-display choice. The default coefficient
matches the paper setting, `alpha = 5.0`.

## Data Sources

Historical employment and wage figures come from the U.S. Bureau of Labor
Statistics Employment Projection Database. Programme enrolment and placement
figures are derived from public institutional reporting and accreditation
data. No personal data is included.

## Methodological Notes

The education optimisation modules use weights `w1 = 0.6`, `w2 = 0.3` and
`w3 = 0.1` for employment growth, AI exposure and stability. The curriculum
adjustment uses `alpha = 5.0` to model a strong technological-shock scenario.
The micro-variance test uses `sigma = 0.001`, `phi = 0.2` and a maximum annual
shock of `±0.002`.

The scripts are written as research code and prioritise transparent formulas,
intermediate diagnostics and reproducible outputs over software packaging.
