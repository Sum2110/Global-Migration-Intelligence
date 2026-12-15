from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "02_Data_Collection" / "Raw_Data"
RAW_UN_DIR = RAW_DIR / "UN_DESA"
RAW_WB_DIR = RAW_DIR / "World_Bank"
RAW_KNOMAD_DIR = RAW_DIR / "KNOMAD"

CLEAN_DIR = PROJECT_ROOT / "04_Data_Cleaning" / "Processed_Data"
CLEAN_LOG_DIR = PROJECT_ROOT / "04_Data_Cleaning" / "Cleaning_Logs"
INTEGRATED_DIR = PROJECT_ROOT / "05_Data_Integration" / "Integrated_Data"
EDA_STATS_DIR = PROJECT_ROOT / "06_Exploratory_Data_Analysis" / "Statistical_Analysis"
ML_EVAL_DIR = PROJECT_ROOT / "07_Machine_Learning" / "Evaluation"
ML_MODELS_DIR = PROJECT_ROOT / "07_Machine_Learning" / "Models"
ML_PRED_DIR = PROJECT_ROOT / "07_Machine_Learning" / "Predictions"

UN_YEARS = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024]

FOCUS_17 = [
    {"iso3": "IND", "m49": 356, "country_std": "India", "region": "South Asia"},
    {"iso3": "PAK", "m49": 586, "country_std": "Pakistan", "region": "South Asia"},
    {"iso3": "BGD", "m49": 50,  "country_std": "Bangladesh", "region": "South Asia"},
    {"iso3": "CHN", "m49": 156, "country_std": "China", "region": "East Asia"},
    {"iso3": "PHL", "m49": 608, "country_std": "Philippines", "region": "Southeast Asia"},
    {"iso3": "USA", "m49": 840, "country_std": "United States", "region": "North America"},
    {"iso3": "CAN", "m49": 124, "country_std": "Canada", "region": "North America"},
    {"iso3": "MEX", "m49": 484, "country_std": "Mexico", "region": "North America"},
    {"iso3": "GBR", "m49": 826, "country_std": "United Kingdom", "region": "Europe"},
    {"iso3": "DEU", "m49": 276, "country_std": "Germany", "region": "Europe"},
    {"iso3": "FRA", "m49": 250, "country_std": "France", "region": "Europe"},
    {"iso3": "ARE", "m49": 784, "country_std": "United Arab Emirates", "region": "Middle East"},
    {"iso3": "SAU", "m49": 682, "country_std": "Saudi Arabia", "region": "Middle East"},
    {"iso3": "NGA", "m49": 566, "country_std": "Nigeria", "region": "Africa"},
    {"iso3": "EGY", "m49": 818, "country_std": "Egypt", "region": "Africa"},
    {"iso3": "ZAF", "m49": 710, "country_std": "South Africa", "region": "Africa"},
    {"iso3": "AUS", "m49": 36,  "country_std": "Australia", "region": "Oceania"},
]

M49_TO_ISO = {r["m49"]: r["iso3"] for r in FOCUS_17}
ISO_TO_STD = {r["iso3"]: r["country_std"] for r in FOCUS_17}

GLOBAL_ML_FEATURES = [
    "dest_annualized_growth_pct",
    "orig_annualized_growth_pct",
    "pop_annualized_growth_pct",
    "log_dest_stock",
    "log_orig_stock",
    "log_un_pop",
    "migrant_pct_pop_total",
    "migrant_share_change_pp",
    "dest_female_pct",
    "orig_to_dest_ratio",
]

def classify_growth_regime(val: float) -> str:
    if val < 1.0:
        return "Low / Declining (<1%/yr)"
    elif val <= 3.0:
        return "Moderate (1-3%/yr)"
    return "High (>3%/yr)"
