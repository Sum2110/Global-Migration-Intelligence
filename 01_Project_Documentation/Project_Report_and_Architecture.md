# Project Technical Report & System Architecture
## Global Migration Pattern Intelligence and Predictive Analytics

**Course:** B.Tech Minor Project (V Semester)  
**Branch:** Computer Science and Business Systems (CSBS)  
**Institution:** School of Information Technology, UIT-RGPV, Bhopal  

---

## 1. Abstract

International migration is a structural driver of global demographic change, labor-market rebalancing, and cross-border financial flows. However, publicly available migration and macroeconomic datasets exist across fragmented agencies, differing temporal frequencies, and inconsistent country naming conventions. This project designs and implements an integrated analytical and predictive software system—**Global Migration Pattern Intelligence and Predictive Analytics**—combining **UN DESA International Migrant Stock (Revision 2024)** across 233 economies and 9,348 bilateral corridors with **World Bank World Development Indicators (1990-2024)** and **KNOMAD Remittance Flows (2000-2024)** across 17 major origin and destination economies.

The system is architected into two decoupled layers: a reproducible Python data science and machine learning pipeline (`src/`) and an interactive six-module Streamlit/Plotly web application (`08_Dashboard/app.py`). Empirical results demonstrate that global migrant stock nearly doubled from **153.92 million** (`2.89%` of world population) in 1990 to **304.02 million** (`3.72%`) in 2024, with **India** emerging as the largest global origin country (**18.53 million** diaspora) and largest remittance recipient (**$137.67 billion** in 2024). Using strict chronological holdout validation (`1995-2015` training, `2015-2020` validation, `2020-2024` testing), a **Random Forest Regressor** (`Validation RMSE = 5.55 pp/yr`, `Test RMSE = 3.79 pp/yr`) and **Random Forest Classifier** (`57.51%` unextrapolated validation accuracy, `79.40%` test accuracy) outperform linear and persistence baselines to generate 5-year (`2024-2029`) projections.

---

## 2. Problem Statement & Objectives

### 2.1 Problem Statement
Policymakers, economists, and researchers studying international migration face three practical challenges:
1. **Fragmented Data Granularity:** UN DESA provides global bilateral migrant stocks at 5-year/4-year intervals, whereas World Bank WDI and KNOMAD report macroeconomic and remittance indicators annually.
2. **Terminological & Interval Distortion:** Comparing raw 5-year stock changes (`2015-2020`) against 4-year stock changes (`2020-2024`) introduces mathematical distortion unless normalized into annualized rates.
3. **Evaluation Leakage in Predictive Modeling:** Applying random train-test splits to multi-year country panels leaks future observations into training sets and inflates apparent accuracy.

### 2.2 Project Objectives
1. Build an automated, auditable ETL pipeline that cleans and reconciles UN DESA, World Bank, and KNOMAD datasets using standard **UN M49** and **ISO-3166 alpha-3** identifiers.
2. Construct multi-resolution analytical tables supporting global, national, bilateral corridor, and socioeconomic driver analyses.
3. Quantify statistical associations between migration stocks, GDP per capita, unemployment, population growth, and remittance flows using parametric (Pearson) and non-parametric (Spearman) tests.
4. Develop and chronologically validate machine learning models for next-period migrant-stock growth estimation and regime classification.
5. Deliver an interactive, user-friendly Streamlit dashboard integrating all analytical modules and a real-time What-If scenario simulator.

---

## 3. System Architecture & Data Flow

- **Tier 1 — Raw Data Layer (`02_Data_Collection/Raw_Data/`):** Immutable source files from UN DESA (`.xlsx`), World Bank WDI (`.csv`), and KNOMAD (`.xlsx`).
- **Tier 2 — Data Science & ML Engine (`src/` + `run_all.py`):**
  - `src/clean_data.py`: Standardizes entity names, M49/ISO3 codes, and separates 233 countries from 52 regional aggregates (`04_Data_Cleaning/Processed_Data/*.csv`).
  - `src/integrate_features.py`: Builds Global-233 and Focus-17 panels and engineers continuous exponential annualized growth and 5-year rolling indicators (`05_Data_Integration/Integrated_Data/*.csv`).
  - `src/eda_analysis.py`: Computes Pearson and Spearman correlations and 2024 top-10 rankings (`06_Exploratory_Data_Analysis/Statistical_Analysis/*.csv`).
  - `src/train_models.py`: Runs chronological train/validation/test splits, trains Random Forest Regressor and Classifier pipelines, and exports `2024-2029` projections (`07_Machine_Learning/`).
- **Tier 3 — Interactive Streamlit Application (`08_Dashboard/app.py`):** Six-module analytical and predictive interface (`Global Overview`, `Country Deep-Dive`, `Bilateral Corridors`, `Economic Drivers & Remittances`, `2024-2029 ML Predictor`, and `Model Validation & Audit`).

---

## 4. Methodology

### 4.1 Continuous Exponential Growth Normalization
To compare 5-year intervals (`1990-1995` through `2015-2020`) fairly with the 4-year interval (`2020-2024`), annualized growth rates are computed using continuous exponential compounding:

$$r = \frac{\ln(S_{t_2} / S_{t_1})}{t_2 - t_1} \times 100$$

Future 5-year projections (`2024-2029`) apply the inverse transformation:

$$\hat{S}_{2029} = S_{2024} \times \exp\left(\frac{\hat{r}}{100} \times 5\right)$$

### 4.2 Chronological Validation Strategy
- **Training Set:** Transitions from `1995->2000`, `2000->2005`, `2005->2010`, and `2010->2015` (**932** country-period observations across 233 economies).
- **Validation Set:** Transition `2015->2020` (**233** economies - unextrapolated benchmark used for model selection).
- **Test Set:** Transition `2020->2024` (**233** economies - final out-of-sample evaluation).

---

## 5. Key Empirical & Machine Learning Results

### 5.1 Global & Regional Findings (1990-2024)
- **Global Expansion:** Total international migrant stock rose from **153.92 million** (`2.89%` of world population) in 1990 to **304.02 million** (`3.72%`) in 2024.
- **Wealth Concentration:** High-income economies host **199.08 million** migrants in 2024 (**65.5%** of the global total), averaging `15.74%` of their domestic populations.
- **Top Destinations (2024):** United States (**52.38M**), Germany (**16.75M**), Saudi Arabia (**13.68M**), United Kingdom (**11.85M**), France (**9.19M**). By population share, Gulf economies lead globally: Qatar (`76.66%`), United Arab Emirates (`73.97%`), and Kuwait (`67.35%`).
- **Top Origins (2024):** India (**18.53M**), China (**11.70M**), Mexico (**11.60M**), Ukraine (**9.77M**), Russian Federation (**9.13M**).
- **Largest Bilateral Corridors (2024):** Mexico -> USA (**11.28M**), Afghanistan -> Iran (**3.75M**), Syria -> Turkiye (**3.56M**), Russia -> Ukraine (**3.38M**), and **India -> UAE (3.25M)**.

### 5.2 Socioeconomic Associations (Focus-17 Panel)
- **Outward Remittances vs. Destination Stock:** $r = +0.8502$ ($p < 0.0001$), Spearman $\rho = +0.8023$ ($p < 0.0001$).
- **Inward Remittances vs. Origin Diaspora:** $r = +0.7806$ ($p < 0.0001$), Spearman $\rho = +0.7636$ ($p < 0.0001$).
- **Log GDP per Capita vs. Migrant % of Population:** $r = +0.5812$ ($p < 0.0001$), Spearman $\rho = +0.7647$ ($p < 0.0001$).
- **5-Year Avg Unemployment vs. Migrant Growth Rate:** $r = -0.0002$ ($p = 0.9980$).

### 5.3 Machine Learning Holdout Performance (Global-233)

| Model | Val MAE (`2015-20`) | Val RMSE (`2015-20`) | Val $R^2$ | Test MAE (`2020-24`) | Test RMSE (`2020-24`) | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Zero Growth | 3.0146 | 6.1998 | -0.1443 | 2.9715 | 4.8976 | -0.3420 |
| Baseline: Historical Train Mean | 2.8011 | 5.8112 | -0.0053 | 2.6128 | 4.2843 | -0.0270 |
| Baseline: Prior Period Persistence | 3.7649 | 8.1890 | -0.9964 | 1.6583 | 5.0461 | -0.4246 |
| Linear Regression | 3.0344 | 6.0005 | -0.0719 | 2.3880 | 3.9104 | +0.1445 |
| Ridge Regression ($\alpha = 100$) | 2.9746 | 5.9823 | -0.0654 | 2.3416 | 3.8976 | +0.1501 |
| Gradient Boosting Regressor | 2.8071 | 5.6145 | +0.0616 | 2.1399 | 3.9520 | +0.1262 |
| **Random Forest Regressor (Selected)** | **2.7388** | **5.5523** | **+0.0823** | **1.9594** | **3.7877** | **+0.1973** |

---

## 6. Limitations & Future Scope

1. **UN DESA 2024 Post-2020 Trend Extrapolation:** In UN DESA Revision 2024, `160 of 233` economies (`68.7%`) exhibit annualized `2020-2024` growth within `0.05` percentage points of their `2015-2020` rate due to UN demographic trend extrapolation where post-2020 census data were unavailable.
2. **Sample Size Constraints on Macroeconomic Forecasting:** Restricting ML training solely to the 17 focus countries yields `68` training rows (`17 x 4` periods), causing overfitting (`Validation R^2 = -0.45 to -0.90`).
3. **Exogenous Geopolitical Shocks:** Sudden conflicts and humanitarian displacements generate abrupt spikes that cannot be predicted purely from historical demographic trends.
