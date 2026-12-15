# Global Migration Pattern Intelligence and Predictive Analytics

**B.Tech Minor Project | Department of Computer Science & Business Systems (CSBS)**  
**School of Information Technology, Rajiv Gandhi Proudyogiki Vishwavidyalaya (RGPV), Bhopal**

---

## 1. Project Overview

**Global Migration Pattern Intelligence and Predictive Analytics** is an end-to-end data engineering, statistical analytics, machine learning, and interactive decision-support application designed to analyze international migrant-stock dynamics across **233 economies** and **9,348 bilateral country-to-country corridors** from **1990 to 2024**, alongside macroeconomic and remittance indicators for **17 major origin and destination economies**.

The system integrates three authoritative international data sources into a reproducible Python analytical pipeline (`src/`) and exposes its analytical and predictive capabilities through a six-module interactive Streamlit web application (`08_Dashboard/app.py`).

### Key Objectives
1. **Multi-Source Data Engineering:** Ingest, audit, standardize, and integrate heterogeneous datasets from UN DESA, the World Bank, and KNOMAD without data fabrication or loss of provenance.
2. **Bilateral & Country-Level Intelligence:** Quantify long-term shifts in destination migrant stocks, origin diaspora populations, gender composition, and country-to-country migration corridors.
3. **Socioeconomic & Remittance Association Analysis:** Evaluate statistical relationships between international migration and national wealth (GDP per capita), GDP growth, unemployment, and cross-border remittance flows.
4. **Time-Aware Predictive Analytics:** Train and validate leakage-free machine learning models to estimate next-period annualized migrant-stock growth rates (`2024-2029`) and classify countries into Low, Moderate, or High growth regimes.

---

## 2. Repository Structure

- `README.md`: Project overview, methodology summary & execution guide
- `requirements.txt`: Python package dependencies
- `.gitignore`: Version control exclusion rules
- `run_all.py`: Master pipeline script (Cleaning -> Integration -> EDA -> ML)
- `.streamlit/config.toml`: Application theme and server configuration
- `01_Project_Documentation/Project_Report_and_Architecture.md`: Formal SRS, system architecture, methodology & empirical findings
- `02_Data_Collection/Raw_Data/UN_DESA/`: Official UN DESA International Migrant Stock 2024 workbooks (`.xlsx`)
- `02_Data_Collection/Raw_Data/World_Bank/`: World Bank WDI panel & metadata files (`.csv`)
- `02_Data_Collection/Raw_Data/KNOMAD/`: World Bank / KNOMAD inward & outward remittance workbooks (`.xlsx`)
- `03_Data_Understanding/Dataset_Profiles_and_Audit.md`: Structural inspection, coverage validation & anomaly resolution log
- `04_Data_Cleaning/Cleaning_Logs/cleaning_log.json`: Reproducible transformation audit log
- `04_Data_Cleaning/Processed_Data/`: 7 standardized, analysis-ready CSV datasets
- `05_Data_Integration/Integrated_Data/`: 3 integrated analytical panels (Global-233, Focus-17 Benchmark & Annual)
- `06_Exploratory_Data_Analysis/Statistical_Analysis/`: Pearson/Spearman correlation results & 2024 global rankings
- `07_Machine_Learning/Evaluation/`: Chronological holdout metrics, confusion matrix & feature importances
- `07_Machine_Learning/Models/`: Serialized Random Forest pipelines (`.joblib`)
- `07_Machine_Learning/Predictions/`: 2024-2029 country-level growth rate & stock projections
- `08_Dashboard/app.py`: 6-module interactive Streamlit & Plotly web application
- `08_Dashboard/utils/data_loader.py`: Cached data/model loader & statistical interpretation helpers
- `08_Dashboard/utils/charts.py`: Interactive Plotly visualization builders
- `src/`: Modular cleaning, feature integration, statistical EDA & ML training scripts

---

## 3. Data Sources & Scope

| Source Organization | Dataset | Coverage | Granularity |
|---|---|---|---|
| **UN DESA Population Division (Rev. 2024)** | International Migrant Stock 2024 (Destination, Origin & Bilateral) | 233 economies, 9,348 country pairs (`1990-2024`) | Mid-year benchmark snapshots |
| **World Bank** | World Development Indicators (WDI) | 17 focus economies, 8 macro-demographic indicators (`1990-2024`) | Annual time series |
| **KNOMAD / World Bank** | Inward & Outward Remittance Flows | 214 economies (`2000-2024`), matched to 17 focus economies | Annual nominal US$ millions |

---

## 4. Installation & Execution

### Prerequisites
- Python 3.10 or higher
- Recommended IDE: Visual Studio Code

### Step 1: Install Dependencies
`python -m pip install -r requirements.txt`

### Step 2: Execute End-to-End Analytical & ML Pipeline
`python run_all.py`

### Step 3: Launch the Interactive Web Application
`python -m streamlit run 08_Dashboard/app.py`

The dashboard launches locally at `http://localhost:8501`.
