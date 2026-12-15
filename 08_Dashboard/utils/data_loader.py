import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
CLEAN, INTEG = ROOT / "04_Data_Cleaning" / "Processed_Data", ROOT / "05_Data_Integration" / "Integrated_Data"
EDA, EVAL = ROOT / "06_Exploratory_Data_Analysis" / "Statistical_Analysis", ROOT / "07_Machine_Learning" / "Evaluation"
MODS, PRED = ROOT / "07_Machine_Learning" / "Models", ROOT / "07_Machine_Learning" / "Predictions"

ML_FEATURES = [
    "dest_annualized_growth_pct", "orig_annualized_growth_pct", "pop_annualized_growth_pct",
    "log_dest_stock", "log_orig_stock", "log_un_pop", "migrant_pct_pop_total",
    "migrant_share_change_pp", "dest_female_pct", "orig_to_dest_ratio",
]
FEAT_LABELS = {
    "dest_annualized_growth_pct": "Recent Immigrant Growth (%/yr)",
    "pop_annualized_growth_pct": "Host Population Growth (%/yr)",
    "orig_annualized_growth_pct": "Diaspora Growth (%/yr)",
    "migrant_share_change_pp": "Immigrant Share Shift (pp)",
    "migrant_pct_pop_total": "Immigrants (% of Population)",
    "dest_female_pct": "Female Share of Immigrants (%)",
    "orig_to_dest_ratio": "Emigrant-to-Immigrant Ratio",
    "log_un_pop": "Total Population (Log)",
    "log_orig_stock": "Diaspora Size (Log)",
    "log_dest_stock": "Immigrant Stock (Log)",
}
MODEL_NAMES = {
    "Baseline_Zero_Growth": "Baseline: Zero Growth (0%/yr)",
    "Baseline_Mean_Train": "Baseline: Historical Avg",
    "Baseline_Persistence_Lag1": "Baseline: Prior Period Rate",
    "LinearRegression": "Linear Regression",
    "Ridge_alpha100": "Ridge Regression",
    "RandomForestRegressor": "Random Forest Regressor (Selected)",
    "GradientBoostingRegressor": "Gradient Boosting Regressor",
    "Baseline_Majority": "Baseline: Most Common Class",
    "LogisticRegression": "Logistic Regression",
    "RandomForestClassifier": "Random Forest Classifier (Selected)",
    "GradientBoostingClassifier": "Gradient Boosting Classifier",
}
MAP_FIX = {
    "United States of America": "United States", "Russian Federation": "Russia",
    "Bolivia (Plurinational State of)": "Bolivia", "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Iran (Islamic Republic of)": "Iran", "Türkiye": "Turkey", "Republic of Korea": "South Korea",
    "Dem. People's Republic of Korea": "North Korea", "Viet Nam": "Vietnam",
    "Syrian Arab Republic": "Syria", "United Republic of Tanzania": "Tanzania",
    "Czechia": "Czech Republic", "Dem. Republic of the Congo": "Democratic Republic of the Congo",
    "Congo": "Republic of the Congo", "Côte d'Ivoire": "Ivory Coast",
    "Lao People's Democratic Republic": "Laos", "State of Palestine": "Palestine",
    "Republic of Moldova": "Moldova", "Brunei Darussalam": "Brunei", "Cabo Verde": "Cape Verde",
    "Eswatini": "Swaziland", "North Macedonia": "Macedonia", "Micronesia (Fed. States of)": "Micronesia",
    "China, Hong Kong SAR": "Hong Kong", "China, Macao SAR": "Macau",
    "China, Taiwan Province of China": "Taiwan",
}


def fmt(v) -> str:
    if pd.isna(v):
        return "Not Reported"
    a = abs(float(v))
    if a >= 1e9:
        return f"{v/1e9:,.2f}B"
    if a >= 1e6:
        return f"{v/1e6:,.2f}M"
    return f"{v:,.0f}" if a >= 1e3 else f"{v:,.1f}"


def explain_corr(r: float, p: float):
    if pd.isna(r) or pd.isna(p):
        return "Insufficient Data", "Not enough valid observations to test this relationship."
    if p >= 0.05:
        return "No Significant Pattern", f"p = {p:.4f} (above 0.05), so this pattern could happen by chance."
    a = abs(r)
    lvl = "Very Strong" if a >= 0.70 else ("Moderate-to-Strong" if a >= 0.45 else ("Weak-to-Moderate" if a >= 0.25 else "Very Weak"))
    d, mv = ("Positive", "rise together") if r >= 0 else ("Negative", "move in opposite directions")
    return f"{lvl} {d} Association", f"Significant (p = {p:.4f} < 0.05): these indicators {mv}. Association does not prove causation."


def classify_regime(v: float) -> str:
    return "Low / Declining (<1%/yr)" if v < 1.0 else ("Moderate (1-3%/yr)" if v <= 3.0 else "High (>3%/yr)")


def load_all_datasets() -> dict:
    g = pd.read_csv(INTEG / "global_233_migration_panel.csv")
    g["plotly_country"] = g["entity_name"].replace(MAP_FIX)
    rc = pd.read_csv(EVAL / "global_regression_comparison.csv")
    rc["Model"] = rc["Model"].replace(MODEL_NAMES)
    cc = pd.read_csv(EVAL / "global_classification_comparison.csv")
    cc["Model"] = cc["Model"].replace(MODEL_NAMES)
    fd = pd.read_csv(EVAL / "focus_17_small_sample_diagnostic.csv")
    fd["Model"] = fd["Model"].replace(MODEL_NAMES)
    ho = pd.read_csv(EVAL / "holdout_actual_vs_predicted.csv")
    ho["split_clean"] = ho["split"].replace({
        "Validation (2015->2020)": "Validation (2015–2020)",
        "Test (2020->2024)": "Test (2020–2024)",
    })
    fi = pd.read_csv(EVAL / "rf_feature_importances.csv")
    fi["Feature_Label"] = fi["Feature"].map(FEAT_LABELS).fillna(fi["Feature"])
    cm = pd.read_csv(EVAL / "val_confusion_matrix_rf.csv", index_col=0)
    if cm.shape == (3, 3):
        ls = ["Low (<1%)", "Moderate (1-3%)", "High (>3%)"]
        cm.index = [f"Actual: {x}" for x in ls]
        cm.columns = [f"Pred: {x}" for x in ls]
    return {
        "g233": g,
        "f17": pd.read_csv(INTEG / "focus_17_integrated_benchmark_panel.csv"),
        "f17_a": pd.read_csv(INTEG / "focus_17_annual_socioeconomic_panel.csv"),
        "bilat": pd.read_csv(CLEAN / "un_bilateral_corridors_clean.csv"),
        "agg": pd.read_csv(CLEAN / "un_destination_aggregates_clean.csv"),
        "corr": pd.read_csv(EDA / "focus_17_correlations.csv"),
        "reg_comp": rc, "clf_comp": cc, "f17_diag": fd, "holdout": ho, "feat_imp": fi, "val_cm": cm,
        "proj": pd.read_csv(PRED / "global_233_projections_2024_2029.csv"),
        "meta": json.loads((EVAL / "model_metadata.json").read_text(encoding="utf-8")),
        "g24_med": g[g["year"] == 2024][ML_FEATURES].median().to_dict(),
    }


def load_models(g233: pd.DataFrame):
    try:
        rm, cm = joblib.load(MODS / "rf_growth_regressor.joblib"), joblib.load(MODS / "rf_growth_classifier.joblib")
        s = g233[g233["year"] == 2024][ML_FEATURES].iloc[:1]
        rm.predict(s)
        cm.predict_proba(s)
        return rm, cm
    except Exception:
        g = g233[g233["year"].isin([1995, 2000, 2005, 2010, 2015, 2020])].dropna(subset=["target_next_annualized_growth_pct", "dest_annualized_growth_pct"])
        rm = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42))])
        cm = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=8, random_state=42))])
        rm.fit(g[ML_FEATURES], g["target_next_annualized_growth_pct"])
        cm.fit(g[ML_FEATURES], g["target_next_annualized_growth_pct"].apply(classify_regime))
        return rm, cm