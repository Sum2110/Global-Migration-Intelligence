import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, f1_score, confusion_matrix
)
from src.config import (
    INTEGRATED_DIR, ML_EVAL_DIR, ML_MODELS_DIR, ML_PRED_DIR,
    GLOBAL_ML_FEATURES, classify_growth_regime
)

def _reg_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }

def run_ml_pipeline() -> dict:
    ML_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ML_PRED_DIR.mkdir(parents=True, exist_ok=True)

    g233 = pd.read_csv(INTEGRATED_DIR / "global_233_migration_panel.csv")
    f17 = pd.read_csv(INTEGRATED_DIR / "focus_17_integrated_benchmark_panel.csv")

    g_ml = g233[g233["year"].isin([1995, 2000, 2005, 2010, 2015, 2020])].dropna(
        subset=["target_next_annualized_growth_pct", "dest_annualized_growth_pct"]
    ).copy()

    train_g = g_ml[g_ml["year"] <= 2010].copy()
    val_g = g_ml[g_ml["year"] == 2015].copy()
    test_g = g_ml[g_ml["year"] == 2020].copy()

    y_tr = train_g["target_next_annualized_growth_pct"]
    y_va = val_g["target_next_annualized_growth_pct"]
    y_te = test_g["target_next_annualized_growth_pct"]

    reg_candidates = {
        "Baseline_Zero_Growth": None,
        "Baseline_Mean_Train": None,
        "Baseline_Persistence_Lag1": None,
        "LinearRegression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge_alpha100": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=100.0))]),
        "RandomForestRegressor": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42))]),
        "GradientBoostingRegressor": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, min_samples_leaf=10, random_state=42))]),
    }

    reg_rows = []
    fitted_reg = {}
    for name, pipe in reg_candidates.items():
        if name == "Baseline_Zero_Growth":
            pv, pt = np.zeros(len(val_g)), np.zeros(len(test_g))
        elif name == "Baseline_Mean_Train":
            mu = float(y_tr.mean())
            pv, pt = np.full(len(val_g), mu), np.full(len(test_g), mu)
        elif name == "Baseline_Persistence_Lag1":
            pv = val_g["dest_annualized_growth_pct"].values
            pt = test_g["dest_annualized_growth_pct"].values
        else:
            p = clone(pipe)
            p.fit(train_g[GLOBAL_ML_FEATURES], y_tr)
            pv = p.predict(val_g[GLOBAL_ML_FEATURES])
            pt = p.predict(test_g[GLOBAL_ML_FEATURES])
            fitted_reg[name] = (p, pv, pt)
        mv, mt = _reg_metrics(y_va, pv), _reg_metrics(y_te, pt)
        reg_rows.append({"Model": name, "Val_MAE": mv["MAE"], "Val_RMSE": mv["RMSE"], "Val_R2": mv["R2"], "Test_MAE": mt["MAE"], "Test_RMSE": mt["RMSE"], "Test_R2": mt["R2"]})

    pd.DataFrame(reg_rows).to_csv(ML_EVAL_DIR / "global_regression_comparison.csv", index=False)
    best_reg_pipe, val_pred_rf, test_pred_rf = fitted_reg["RandomForestRegressor"]

    y_tr_c = y_tr.apply(classify_growth_regime)
    y_va_c = y_va.apply(classify_growth_regime)
    y_te_c = y_te.apply(classify_growth_regime)
    maj_class = y_tr_c.mode()[0]

    clf_candidates = {
        "Baseline_Majority": None,
        "Baseline_Persistence_Lag1": None,
        "LogisticRegression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000, random_state=42))]),
        "RandomForestClassifier": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=8, random_state=42))]),
        "GradientBoostingClassifier": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, min_samples_leaf=10, random_state=42))]),
    }

    clf_rows = []
    fitted_clf = {}
    for name, pipe in clf_candidates.items():
        if name == "Baseline_Majority":
            pv, pt = np.full(len(val_g), maj_class), np.full(len(test_g), maj_class)
        elif name == "Baseline_Persistence_Lag1":
            pv = val_g["dest_annualized_growth_pct"].apply(classify_growth_regime).values
            pt = test_g["dest_annualized_growth_pct"].apply(classify_growth_regime).values
        else:
            p = clone(pipe)
            p.fit(train_g[GLOBAL_ML_FEATURES], y_tr_c)
            pv = p.predict(val_g[GLOBAL_ML_FEATURES])
            pt = p.predict(test_g[GLOBAL_ML_FEATURES])
            fitted_clf[name] = (p, pv, pt)
        clf_rows.append({
            "Model": name,
            "Val_Accuracy": round(float(accuracy_score(y_va_c, pv)), 4),
            "Val_MacroF1": round(float(f1_score(y_va_c, pv, average="macro")), 4),
            "Test_Accuracy": round(float(accuracy_score(y_te_c, pt)), 4),
            "Test_MacroF1": round(float(f1_score(y_te_c, pt, average="macro")), 4),
        })
    pd.DataFrame(clf_rows).to_csv(ML_EVAL_DIR / "global_classification_comparison.csv", index=False)

    labels_ord = ["Low / Declining (<1%/yr)", "Moderate (1-3%/yr)", "High (>3%/yr)"]
    _, val_pred_clf, _ = fitted_clf["RandomForestClassifier"]
    pd.DataFrame(
        confusion_matrix(y_va_c, val_pred_clf, labels=labels_ord),
        index=[f"Actual: {l}" for l in labels_ord],
        columns=[f"Pred: {l}" for l in labels_ord]
    ).to_csv(ML_EVAL_DIR / "val_confusion_matrix_rf.csv")

    diag_val = val_g[["m49_code", "entity_name", "iso3", "year", "dest_migrant_stock_total", "dest_annualized_growth_pct", "target_next_annualized_growth_pct"]].copy()
    diag_val["split"] = "Validation (2015->2020)"
    diag_val["predicted_growth_pct"] = val_pred_rf
    diag_val["residual"] = diag_val["target_next_annualized_growth_pct"] - diag_val["predicted_growth_pct"]

    diag_test = test_g[["m49_code", "entity_name", "iso3", "year", "dest_migrant_stock_total", "dest_annualized_growth_pct", "target_next_annualized_growth_pct"]].copy()
    diag_test["split"] = "Test (2020->2024)"
    diag_test["predicted_growth_pct"] = test_pred_rf
    diag_test["residual"] = diag_test["target_next_annualized_growth_pct"] - diag_test["predicted_growth_pct"]
    pd.concat([diag_val, diag_test], ignore_index=True).to_csv(ML_EVAL_DIR / "holdout_actual_vs_predicted.csv", index=False)

    fi_df = pd.DataFrame({
        "Feature": GLOBAL_ML_FEATURES,
        "Importance": best_reg_pipe.named_steps["m"].feature_importances_
    }).sort_values("Importance", ascending=False)
    fi_df.to_csv(ML_EVAL_DIR / "rf_feature_importances.csv", index=False)

    final_reg = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42))])
    final_clf = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=8, random_state=42))])
    final_reg.fit(g_ml[GLOBAL_ML_FEATURES], g_ml["target_next_annualized_growth_pct"])
    final_clf.fit(g_ml[GLOBAL_ML_FEATURES], g_ml["target_next_annualized_growth_pct"].apply(classify_growth_regime))

    joblib.dump(final_reg, ML_MODELS_DIR / "rf_growth_regressor.joblib")
    joblib.dump(final_clf, ML_MODELS_DIR / "rf_growth_classifier.joblib")

    g24 = g233[g233["year"] == 2024].copy()
    g24["pred_annualized_growth_2024_2029_pct"] = final_reg.predict(g24[GLOBAL_ML_FEATURES])
    g24["pred_regime_2024_2029"] = final_clf.predict(g24[GLOBAL_ML_FEATURES])
    proba = final_clf.predict_proba(g24[GLOBAL_ML_FEATURES])
    for idx, cls_name in enumerate(final_clf.classes_):
        safe_col = "prob_" + cls_name.split()[0].lower()
        g24[safe_col] = np.round(proba[:, idx], 4)
    g24["projected_stock_2029"] = np.round(g24["dest_migrant_stock_total"] * np.exp((g24["pred_annualized_growth_2024_2029_pct"] / 100.0) * 5.0))
    pred_cols = [
        "m49_code", "entity_name", "iso3", "dest_migrant_stock_total", "dest_annualized_growth_pct",
        "migrant_pct_pop_total", "pred_annualized_growth_2024_2029_pct", "pred_regime_2024_2029",
        "projected_stock_2029", "prob_low", "prob_moderate", "prob_high"
    ]
    g24[pred_cols].to_csv(ML_PRED_DIR / "global_233_projections_2024_2029.csv", index=False)

    f_ml = f17[f17["year"].isin([1995, 2000, 2005, 2010, 2015, 2020])].dropna(subset=["target_next_annualized_growth_pct", "dest_annualized_growth_pct"])
    f_feats = ["dest_annualized_growth_pct", "migrant_pct_pop_total", "log_dest_stock", "log_gdp_per_capita", "gdp_growth_pct_5yr_avg", "population_growth_pct_5yr_avg", "unemployment_pct_5yr_avg", "dest_female_pct"]
    tr_f, va_f, te_f = f_ml[f_ml["year"] <= 2010], f_ml[f_ml["year"] == 2015], f_ml[f_ml["year"] == 2020]
    f_rows = []
    for name, pipe in reg_candidates.items():
        if name == "Baseline_Zero_Growth":
            pv, pt = np.zeros(len(va_f)), np.zeros(len(te_f))
        elif name == "Baseline_Mean_Train":
            mu = float(tr_f["target_next_annualized_growth_pct"].mean())
            pv, pt = np.full(len(va_f), mu), np.full(len(te_f), mu)
        elif name == "Baseline_Persistence_Lag1":
            pv, pt = va_f["dest_annualized_growth_pct"].values, te_f["dest_annualized_growth_pct"].values
        else:
            p_clone = clone(pipe)
            p_clone.fit(tr_f[f_feats], tr_f["target_next_annualized_growth_pct"])
            pv, pt = p_clone.predict(va_f[f_feats]), p_clone.predict(te_f[f_feats])
        mv, mt = _reg_metrics(va_f["target_next_annualized_growth_pct"], pv), _reg_metrics(te_f["target_next_annualized_growth_pct"], pt)
        f_rows.append({"Model": name, "Val_MAE": mv["MAE"], "Val_RMSE": mv["RMSE"], "Val_R2": mv["R2"], "Test_MAE": mt["MAE"], "Test_RMSE": mt["RMSE"], "Test_R2": mt["R2"]})
    pd.DataFrame(f_rows).to_csv(ML_EVAL_DIR / "focus_17_small_sample_diagnostic.csv", index=False)

    meta = {
        "selected_regressor": "RandomForestRegressor",
        "selected_classifier": "RandomForestClassifier",
        "train_rows": len(train_g),
        "val_rows": len(val_g),
        "test_rows": len(test_g),
        "production_refit_rows": len(g_ml),
        "features": GLOBAL_ML_FEATURES,
        "un_2024_extrapolation_note": "160/233 countries (68.7%) in UN DESA Rev. 2024 have |g(2020-24) - g(2015-20)| < 0.05 pp due to UN trend extrapolation where post-2020 census data were unavailable; therefore 2015->2020 is the cleanest unextrapolated benchmark.",
    }
    (ML_EVAL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
