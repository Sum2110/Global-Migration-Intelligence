import pandas as pd
from scipy import stats
from src.config import CLEAN_DIR, INTEGRATED_DIR, EDA_STATS_DIR

def run_eda() -> dict:
    EDA_STATS_DIR.mkdir(parents=True, exist_ok=True)
    g233 = pd.read_csv(INTEGRATED_DIR / "global_233_migration_panel.csv")
    f17 = pd.read_csv(INTEGRATED_DIR / "focus_17_integrated_benchmark_panel.csv")
    bilat = pd.read_csv(CLEAN_DIR / "un_bilateral_corridors_clean.csv")

    corr_pairs = [
        ("log_gdp_per_capita", "migrant_pct_pop_total", "Log GDP per Capita vs Migrant % of Pop"),
        ("log_gdp_per_capita", "dest_annualized_growth_pct", "Log GDP per Capita vs Migrant Annualized Growth %"),
        ("gdp_growth_pct_5yr_avg", "dest_annualized_growth_pct", "5-Yr Avg GDP Growth % vs Migrant Annualized Growth %"),
        ("unemployment_pct_5yr_avg", "dest_annualized_growth_pct", "5-Yr Avg Unemployment % vs Migrant Annualized Growth %"),
        ("population_growth_pct_5yr_avg", "dest_annualized_growth_pct", "5-Yr Avg Pop Growth % vs Migrant Annualized Growth %"),
        ("remit_inward_usd_m", "orig_migrant_stock_total", "Inward Remittances (US$M) vs Origin Diaspora Stock"),
        ("remit_outward_usd_m", "dest_migrant_stock_total", "Outward Remittances (US$M) vs Destination Migrant Stock"),
        ("remittances_pct_gdp", "emigration_pct_pop", "Remittances (% GDP) vs Emigration (% Pop)"),
    ]
    rows = []
    for x, y, label in corr_pairs:
        sub = f17[[x, y]].dropna()
        pr, pp = stats.pearsonr(sub[x], sub[y])
        sr, sp = stats.spearmanr(sub[x], sub[y])
        rows.append({
            "Relationship": label, "N": len(sub),
            "Pearson_r": round(float(pr), 4), "Pearson_p": round(float(pp), 5),
            "Spearman_rho": round(float(sr), 4), "Spearman_p": round(float(sp), 5),
        })
    corr_df = pd.DataFrame(rows)
    corr_df.to_csv(EDA_STATS_DIR / "focus_17_correlations.csv", index=False)

    g24 = g233[g233["year"] == 2024]
    g24.nlargest(10, "dest_migrant_stock_total")[["entity_name", "dest_migrant_stock_total", "migrant_pct_pop_total", "dest_female_pct"]].to_csv(EDA_STATS_DIR / "top10_destinations_2024.csv", index=False)
    g24.nlargest(10, "orig_migrant_stock_total")[["entity_name", "orig_migrant_stock_total", "emigration_pct_pop", "orig_female_pct"]].to_csv(EDA_STATS_DIR / "top10_origins_2024.csv", index=False)
    bilat[bilat["year"] == 2024].nlargest(10, "migrant_stock")[["orig_name", "dest_name", "migrant_stock"]].to_csv(EDA_STATS_DIR / "top10_corridors_2024.csv", index=False)
    return {"correlations_computed": len(corr_df)}
