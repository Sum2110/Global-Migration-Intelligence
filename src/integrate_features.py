import numpy as np
import pandas as pd
from src.config import CLEAN_DIR, INTEGRATED_DIR, FOCUS_17

def run_integration() -> dict:
    INTEGRATED_DIR.mkdir(parents=True, exist_ok=True)
    focus_df = pd.DataFrame(FOCUS_17)

    un_dest = pd.read_csv(CLEAN_DIR / "un_destination_countries_clean.csv")
    un_orig = pd.read_csv(CLEAN_DIR / "un_origin_countries_clean.csv")
    wb_wide = pd.read_csv(CLEAN_DIR / "world_bank_wdi_17_clean.csv")
    wbg_17 = pd.read_csv(CLEAN_DIR / "knomad_remittances_17_clean.csv")

    global_panel = (
        un_dest[[
            "m49_code", "entity_name", "iso3", "data_type", "year",
            "dest_migrant_stock_total", "dest_migrant_stock_male", "dest_migrant_stock_female",
            "un_pop_total", "migrant_pct_pop_total", "dest_female_pct"
        ]]
        .merge(
            un_orig[["m49_code", "year", "orig_migrant_stock_total", "orig_female_pct"]],
            on=["m49_code", "year"], how="left"
        )
        .sort_values(["m49_code", "year"])
        .reset_index(drop=True)
    )

    global_panel["log_dest_stock"] = np.log1p(global_panel["dest_migrant_stock_total"])
    global_panel["log_orig_stock"] = np.log1p(global_panel["orig_migrant_stock_total"])
    global_panel["log_un_pop"] = np.log1p(global_panel["un_pop_total"])
    global_panel["net_migrant_balance"] = global_panel["dest_migrant_stock_total"] - global_panel["orig_migrant_stock_total"]
    global_panel["orig_to_dest_ratio"] = global_panel["orig_migrant_stock_total"] / global_panel["dest_migrant_stock_total"].replace(0, np.nan)
    global_panel["emigration_pct_pop"] = (global_panel["orig_migrant_stock_total"] / global_panel["un_pop_total"]) * 100.0

    g = global_panel.groupby("m49_code")
    global_panel["prev_year"] = g["year"].shift(1)
    global_panel["interval_years"] = global_panel["year"] - global_panel["prev_year"]
    global_panel["prev_dest_stock"] = g["dest_migrant_stock_total"].shift(1)
    global_panel["prev_orig_stock"] = g["orig_migrant_stock_total"].shift(1)
    global_panel["prev_un_pop"] = g["un_pop_total"].shift(1)

    global_panel["dest_stock_abs_change"] = global_panel["dest_migrant_stock_total"] - global_panel["prev_dest_stock"]
    global_panel["dest_stock_pct_change"] = (global_panel["dest_stock_abs_change"] / global_panel["prev_dest_stock"]) * 100.0
    global_panel["dest_annualized_growth_pct"] = (
        np.log(global_panel["dest_migrant_stock_total"] / global_panel["prev_dest_stock"]) / global_panel["interval_years"]
    ) * 100.0
    global_panel["orig_annualized_growth_pct"] = (
        np.log(global_panel["orig_migrant_stock_total"] / global_panel["prev_orig_stock"]) / global_panel["interval_years"]
    ) * 100.0
    global_panel["pop_annualized_growth_pct"] = (
        np.log(global_panel["un_pop_total"] / global_panel["prev_un_pop"]) / global_panel["interval_years"]
    ) * 100.0
    global_panel["migrant_share_change_pp"] = global_panel["migrant_pct_pop_total"] - g["migrant_pct_pop_total"].shift(1)

    global_panel["next_year"] = g["year"].shift(-1)
    global_panel["next_interval_years"] = global_panel["next_year"] - global_panel["year"]
    global_panel["next_dest_stock"] = g["dest_migrant_stock_total"].shift(-1)
    global_panel["target_next_annualized_growth_pct"] = g["dest_annualized_growth_pct"].shift(-1)

    wb_sorted = wb_wide.sort_values(["iso3", "year"]).copy()
    for col in ["gdp_growth_pct", "population_growth_pct", "unemployment_pct"]:
        wb_sorted[f"{col}_5yr_avg"] = wb_sorted.groupby("iso3")[col].transform(lambda s: s.rolling(5, min_periods=1).mean())
    wb_sorted["log_gdp_per_capita"] = np.log1p(wb_sorted["gdp_per_capita_usd"])
    wb_sorted["log_gdp"] = np.log1p(wb_sorted["gdp_current_usd"])

    focus_17_panel = (
        global_panel[global_panel["iso3"].notna()]
        .merge(focus_df[["iso3", "country_std", "region"]], on="iso3", how="left")
        .merge(wb_sorted.drop(columns=["country_std", "wb_migrant_stock_redundant"]), on=["iso3", "year"], how="left")
        .merge(wbg_17[["iso3", "year", "remit_inward_usd_m", "remit_outward_usd_m", "net_remittances_usd_m"]], on=["iso3", "year"], how="left")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )

    focus_17_annual = (
        wb_sorted.drop(columns=["wb_migrant_stock_redundant"])
        .merge(focus_df[["iso3", "region"]], on="iso3", how="left")
        .merge(wbg_17[["iso3", "year", "remit_inward_usd_m", "remit_outward_usd_m", "net_remittances_usd_m"]], on=["iso3", "year"], how="left")
        .sort_values(["iso3", "year"])
        .reset_index(drop=True)
    )

    global_panel.to_csv(INTEGRATED_DIR / "global_233_migration_panel.csv", index=False)
    focus_17_panel.to_csv(INTEGRATED_DIR / "focus_17_integrated_benchmark_panel.csv", index=False)
    focus_17_annual.to_csv(INTEGRATED_DIR / "focus_17_annual_socioeconomic_panel.csv", index=False)

    return {
        "global_233_shape": global_panel.shape,
        "focus_17_benchmark_shape": focus_17_panel.shape,
        "focus_17_annual_shape": focus_17_annual.shape,
    }
