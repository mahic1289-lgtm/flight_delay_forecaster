# Flight & Train Delay Risk Forecaster

Data Analytics Minor Project (Weintern, Track 4). An end-to-end workflow that cleans raw flight and weather records, explores why flights are delayed, trains a machine-learning model that estimates the probability of a departure delay of more than 30 minutes, and serves that estimate through a browser dashboard and a Streamlit app.

**Live deployed app:** https://ds-minor-weinternproject-8gzepspnccl3bptctanesj.streamlit.app/

> **Scope note.** The data covers **domestic flights only**; no train data was collected, despite the project title. The data is **synthetic** (simulated 2025 flights and weather forecasts supplied for coursework), so the findings describe the simulated scenario, not real airlines.

---

## Highlights

| Item | Result |
|---|---|
| Raw input | 17,636 flight rows and 17,639 weather rows |
| After cleaning and one-to-one merge | 17,520 scheduled flights (17,376 operated, 144 cancelled) |
| Coverage | 8 airports, 24 directional routes, 3 carriers, 3 aircraft types, 1 Jan to 31 Dec 2025 |
| Target | Departure delayed by more than 30 minutes (16.47% of operated flights) |
| Final model | Gradient Boosting inside a scikit-learn pipeline, tuned with 5-fold CV |
| Decision threshold | 0.185 (chosen on out-of-fold training predictions) |
| Test performance (n = 3,476) | ROC-AUC 0.661, PR-AUC 0.342, Brier 0.127, recall 46.2%, precision 29.1% |

**Main findings:** delays are driven mainly by weather (thunderstorm 60.1% delayed, rain 26.5%, clear 11.6%), the June to September monsoon (20.9% versus 14.2%), and evening departures (peak 23.3% at 17:00). Route, carrier and distance matter less. The model ranks flights well above chance but cannot explain most delays on clear days, so it is presented as a risk indicator, not a precise forecast.

---

## Repository structure

```
.
├── README.md
├── requirements.txt                     # full environment (notebooks + app)
├── 01_Data/
│   ├── airline_delay_raw.csv            # 17,636 rows x 17 columns
│   └── weather_raw.csv                  # 17,639 rows x 16 columns
├── 02_Python_notebook/
│   ├── Flight_Delay_Forecaster.ipynb    # cleaning + builds dashboard.html
│   ├── Weather_flight_EDA_analysis (2).ipynb   # ten business questions
│   ├── weather_cleaned.csv
│   ├── flight_weather_complete.csv      # cleaned, merged dataset (17,520 x 28)
│   └── dashboard.html                   # offline browser forecaster
├── 03_Prediction_Model/
│   ├── Flight_Delay_Prediction_Model.ipynb     # training, tuning, evaluation
│   ├── flight_delay_model.joblib        # saved pipeline (about 121 KB)
│   ├── model_metadata.json              # params, threshold, risk bands, app lookups
│   ├── app.py                           # Streamlit application
│   ├── requirements.txt                 # minimal requirements for the app
│   └── .streamlit/config.toml           # theme
└── output/
    ├── *.html                           # HTML exports of the three notebooks
    └── screenshots/                     # cell-output screenshots per notebook
```

---

## Team

| Member | Contribution |
|---|---|
| Rishi Kuber | Data collection and dashboard forecaster |
| Thorve Samiksha Hitendra | Data cleaning script |
| Mahi Choudhary | Exploratory data analysis (EDA) |
| Aadesh Dilip Bhamare | Prediction model folder and model flow |
| Muhammed Riyan | Project analyses and report; re-check of the data cleaning part |

---

## Pipeline

1. **Data collection** (`01_Data`): two deliberately messy raw CSV files, linked by `flight_id`.
2. **Cleaning and merging** (`Flight_Delay_Forecaster.ipynb`): removes 116 duplicate flight rows and 119 duplicate weather rows; standardises mixed date formats (ISO and dd/mm/yyyy) and time formats (`09:30`, `09:30 AM`, `0930`); strips and upper-cases airport codes; maps six encodings of the cancelled flag to 0/1; extracts numbers from text such as `7.9 mm` and `23.6 km/h`; merges one-to-one and validates with assertions (unique IDs, forecast issued before departure, actual time missing exactly for cancelled flights). Missing weather readings are kept and imputed later inside the model pipeline.
3. **Exploratory analysis** (`Weather_flight_EDA_analysis (2).ipynb`): answers ten business questions on routes, carriers, origin cities, departure hour, month, weekday, weather, precipitation/visibility/wind and distance.
4. **Modelling** (`Flight_Delay_Prediction_Model.ipynb`): 80/20 stratified split (seed 42), six candidate models, grid-searched Gradient Boosting, threshold tuning, bootstrap confidence intervals, a chronological check, feature importance and slice analysis.
5. **Deployment**: the saved pipeline powers the Streamlit app; a lighter Gradient Boosting model is exported as JSON into `dashboard.html` and runs entirely in the browser.

### Model details

- **Features (17):** 6 categorical (`route`, `origin`, `destination`, `carrier`, `aircraft_type`, `condition`) and 11 numeric (`flight_distance_km`, `precipitation_mm`, `visibility_km`, `wind_speed_kmh`, sine/cosine of hour, weekday and month, and an `is_monsoon` flag for June to September).
- **Leakage control:** post-departure fields (`actual`, `actual_departure`, `actual_departure_date`, `delay_min`, `cancelled`) are excluded; imputation, scaling and encoding live inside the pipeline and are fitted on training folds only.
- **Best hyperparameters:** `n_estimators=80`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8` (cross-validated ROC-AUC 0.6690).
- **Risk bands:** Low below 20%, Medium 20% to under 40%, High 40% or more. The 0.185 threshold drives the yes/no delay alert.
- **Saved file:** the joblib pipeline is refitted on all 17,376 operated flights; the reported test metrics come from the model trained on the 80% split.

### Test-set comparison (n = 3,476)

| Model | Thr. | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Naive baseline | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.165 | 0.165 |
| Logistic Regression (baseline) | 0.500 | 0.596 | 0.108 | 0.183 | 0.662 | 0.331 | 0.127 |
| Logistic Regression (balanced) | 0.500 | 0.261 | 0.587 | 0.361 | 0.662 | 0.330 | 0.223 |
| Random Forest (balanced) | 0.500 | 0.276 | 0.509 | 0.358 | 0.656 | 0.328 | 0.213 |
| Gradient Boosting (default) | 0.500 | 0.600 | 0.094 | 0.163 | 0.662 | 0.336 | 0.127 |
| Logistic Regression (tuned thr.) | 0.185 | 0.286 | 0.495 | 0.362 | 0.662 | 0.331 | 0.127 |
| Gradient Boosting (tuned, thr 0.50) | 0.500 | 0.582 | 0.093 | 0.160 | 0.661 | 0.342 | 0.127 |
| **Gradient Boosting (tuned, optimal thr)** | **0.185** | **0.291** | **0.462** | **0.357** | **0.661** | **0.342** | **0.127** |

The bold row is the deployed configuration. At 0.185 the model catches 264 of 572 delayed test flights at the cost of 644 false alarms (overall accuracy 72.6%).

---

## The applications

### Streamlit app (`03_Prediction_Model/app.py`)

- Linked dropdowns for route, carrier and aircraft (only combinations that exist in the data), plus date, hour, forecast condition and sliders for precipitation, visibility and wind.
- Four scenario presets (Morning Clear, Evening Peak, Monsoon Rain, Severe Storm) and a **live airport weather** button that queries the free [Open-Meteo](https://open-meteo.com) API (4-second timeout, falls back gracefully).
- Risk gauge with the 20% / 40% band boundaries and alert threshold, KPI cards, hourly and carrier charts, a decision optimiser that ranks every carrier and slot on the route, a month-by-weekday heatmap and a model benchmarks tab.
- If the installed scikit-learn version differs from the one that saved the model, the app retrains the same pipeline from the CSV at start-up.

### Browser dashboard (`02_Python_notebook/dashboard.html`)

A single offline HTML file. Predictions are computed in JavaScript from exported tree nodes, so no Python server or internet connection is needed.

---

## Getting started

```bash
# 1. Clone and enter the project
git clone <repository-url>
cd ds-minor-weinternproject-main

# 2. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the Streamlit app
cd 03_Prediction_Model
streamlit run app.py
```

- **Static dashboard:** open `02_Python_notebook/dashboard.html` in any browser, or run `Flight_Delay_Forecaster.ipynb` to regenerate it.
- **Retrain the model:** run `Flight_Delay_Prediction_Model.ipynb` from top to bottom; it rewrites `flight_delay_model.joblib` and `model_metadata.json`.
- **Re-run the EDA:** run `Weather_flight_EDA_analysis (2).ipynb`.

**Requirements:** Python 3 with pandas, numpy, scikit-learn, joblib, plotly and streamlit for the app (`03_Prediction_Model/requirements.txt`); the root `requirements.txt` adds matplotlib, seaborn and jupyter for the notebooks.

> **Path note:** the notebooks contain absolute Windows paths (for example `C:\Minor_team_project_weintern\...`). Change them to relative paths before running on another computer.

---

## Limitations

- **Synthetic data:** patterns reflect how the data was simulated and may not carry over to real operations.
- **Moderate discrimination:** ROC-AUC of about 0.66 means much of the delay risk is unexplained by the inputs.
- **Many false alarms:** about seven in ten alerts at the 0.185 threshold are false positives; the threshold can be moved to suit a different cost of missing a delay.
- **One year of data:** each month is seen once, so seasonality rests on a single monsoon season.
- **Forecast, not observation:** weather is a simulated hourly forecast for the origin airport only; destination weather and air-traffic congestion are not modelled.
- **Small samples:** fog (57 operated flights) and thunderstorm (484) estimates are based on few observations.

## Known issue

In the app's Decision Optimiser table (`app.py`, around line 840) the *Delay Risk* column holds a 0 to 1 probability but is formatted with `%.1f%%`, so 31.6% displays as `0.3%` (the KPI card and gauge are correct). Multiply the column by 100 and set the progress range to 0 to 100 to fix it.

## Future work

Real multi-year flight and weather data (with destination weather, aircraft rotation, congestion, holidays), train data for the intended Flight & Train forecaster, XGBoost/LightGBM and probability calibration, SHAP explanations, rolling-origin validation, cost-sensitive thresholds, relative paths and pinned dependencies, automated tests for the cleaning rules, and saved trips with alerts.

## Documentation

The full write-up, with all figures and notebook outputs, is in `Flight_Delay_Risk_Forecaster_Project_Report_v2.pdf`.
