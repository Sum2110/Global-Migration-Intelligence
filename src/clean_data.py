import json
import numpy as np
import pandas as pd
from src.config import (
    RAW_UN_DIR, RAW_WB_DIR, RAW_KNOMAD_DIR,
    CLEAN_DIR, CLEAN_LOG_DIR, UN_YEARS, FOCUS_17, M49_TO_ISO, ISO_TO_STD
)

def clean_entity_name(val):
    if pd.isna(val):
        return val
    return str(val).strip().rstrip("*").strip()

def _melt_un_table(df: pd.DataFrame, value_prefix: str, has_sex_blocks: bool = True, m49_override=None) -> pd.DataFrame:
    name_col = [c for c in df.columns if "Region, development group" in str(c)][0]
    m49_series = m49_override if m49_override is not None else pd.to_numeric(df["Location code"], errors="coerce")
    male_cols = [f"{y}.1" for y in UN_YEARS]
    female_cols = [f"{y}.2" for y in UN_YEARS]
    records = []
    for idx, row in df.iterrows():
        m49 = int(m49_series.iloc[idx])
        ename = clean_entity_name(row[name_col])
        is_c = m49 < 900
        dtype = row["Data type"] if "Data type" in df.columns else np.nan
        for i, y in enumerate(UN_YEARS):
            rec = {"m49_code": m49, "entity_name": ename, "is_country": is_c, "year": y}
            if has_sex_blocks:
                rec["data_type"] = dtype
                rec[f"{value_prefix}_total"] = pd.to_numeric(row[UN_YEARS[i]], errors="coerce")
                rec[f"{value_prefix}_male"] = pd.to_numeric(row[male_cols[i]], errors="coerce")
                rec[f"{value_prefix}_female"] = pd.to_numeric(row[female_cols[i]], errors="coerce")
            else:
                rec[value_prefix] = pd.to_numeric(row[y], errors="coerce")
            records.append(rec)
    return pd.DataFrame(records)

def _clean_wbg_sheet(filepath, sheet_name: str, value_col: str) -> pd.DataFrame:
    df = pd.read_excel(filepath, sheet_name=sheet_name)
    first_col = df.columns[0]
    first_na = df[df[first_col].isna()].index[0]
    df = df.iloc[:first_na].copy()
    df["entity_clean"] = df[first_col].apply(clean_entity_name)
    yr_cols = [
        c for c in df.columns
        if str(c).strip().replace(".0", "").isdigit() and 2000 <= int(float(str(c))) <= 2024
    ]
    rename_yrs = {c: int(float(str(c))) for c in yr_cols}
    df = df[["entity_clean"] + yr_cols].rename(columns=rename_yrs)
    long_df = df.melt(id_vars=["entity_clean"], value_vars=list(rename_yrs.values()), var_name="year", value_name=value_col)
    long_df["year"] = long_df["year"].astype(int)
    long_df[value_col] = pd.to_numeric(long_df[value_col], errors="coerce")
    return long_df

def run_cleaning() -> dict:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = []

    un_dest_path = RAW_UN_DIR / "UN data total by destination.xlsx"
    t1 = pd.read_excel(un_dest_path, sheet_name="Table 1", skiprows=10)
    t2 = pd.read_excel(un_dest_path, sheet_name="Table 2", skiprows=10)
    t3 = pd.read_excel(un_dest_path, sheet_name="Table 3", skiprows=10)
    t4 = pd.read_excel(un_dest_path, sheet_name="Table 4", skiprows=10)

    assert (
        t1["Region, development group, country or area"].astype(str).str.strip()
        == t2["Region, development group, country or area"].astype(str).str.strip()
    ).all(), "UN DESA Table 1 and Table 2 entity order mismatch!"
    t1_m49 = pd.to_numeric(t1["Location code"], errors="coerce")

    dest_stock = _melt_un_table(t1, "dest_migrant_stock", True)
    dest_pop = _melt_un_table(t2, "un_pop_thousands", True, m49_override=t1_m49)
    dest_pct = _melt_un_table(t3, "migrant_pct_pop", True)
    dest_fem = _melt_un_table(t4, "dest_female_pct", False)

    un_dest_all = (
        dest_stock
        .merge(dest_pop[["m49_code", "year", "un_pop_thousands_total"]], on=["m49_code", "year"], how="left")
        .merge(dest_pct[["m49_code", "year", "migrant_pct_pop_total"]], on=["m49_code", "year"], how="left")
        .merge(dest_fem[["m49_code", "year", "dest_female_pct"]], on=["m49_code", "year"], how="left")
    )
    un_dest_all["un_pop_total"] = un_dest_all["un_pop_thousands_total"] * 1000.0
    un_dest_countries = un_dest_all[un_dest_all["is_country"] & un_dest_all["dest_migrant_stock_total"].notna()].copy()
    un_dest_aggregates = un_dest_all[~un_dest_all["is_country"]].copy()
    un_dest_countries["iso3"] = un_dest_countries["m49_code"].map(M49_TO_ISO)
    log.append(f"UN DESA Destination: {un_dest_countries['m49_code'].nunique()} countries ({len(un_dest_countries)} rows).")

    un_orig_path = RAW_UN_DIR / "UN data total by origin.xlsx"
    to1 = pd.read_excel(un_orig_path, sheet_name="Table 1", skiprows=10)
    to2 = pd.read_excel(un_orig_path, sheet_name="Table 2", skiprows=10)
    orig_stock = _melt_un_table(to1, "orig_migrant_stock", True)
    orig_fem = _melt_un_table(to2, "orig_female_pct", False)
    un_orig_all = orig_stock.merge(orig_fem[["m49_code", "year", "orig_female_pct"]], on=["m49_code", "year"], how="left")
    un_orig_countries = un_orig_all[un_orig_all["is_country"] & un_orig_all["orig_migrant_stock_total"].notna()].copy()
    un_orig_countries["iso3"] = un_orig_countries["m49_code"].map(M49_TO_ISO)
    log.append(f"UN DESA Origin: {un_orig_countries['m49_code'].nunique()} countries ({len(un_orig_countries)} rows).")

    un_bilat_path = RAW_UN_DIR / "UN data by destination and origin.xlsx"
    bilat_raw = pd.read_excel(un_bilat_path, sheet_name="Table 1", skiprows=10)
    bilat_raw["dest_m49"] = pd.to_numeric(bilat_raw["Location code of destination"], errors="coerce").astype(int)
    bilat_raw["orig_m49"] = pd.to_numeric(bilat_raw["Location code of origin"], errors="coerce").astype(int)
    bilat_c2c = bilat_raw[(bilat_raw["dest_m49"] < 900) & (bilat_raw["orig_m49"] < 900)].copy()
    bilat_c2c["dest_name"] = bilat_c2c["Region, development group, country or area of destination"].apply(clean_entity_name)
    bilat_c2c["orig_name"] = bilat_c2c["Region, development group, country or area of origin"].apply(clean_entity_name)
    bilat_c2c["dest_iso3"] = bilat_c2c["dest_m49"].map(M49_TO_ISO)
    bilat_c2c["orig_iso3"] = bilat_c2c["orig_m49"].map(M49_TO_ISO)
    bilat_long = bilat_c2c.melt(
        id_vars=["dest_m49", "dest_name", "dest_iso3", "orig_m49", "orig_name", "orig_iso3"],
        value_vars=UN_YEARS, var_name="year", value_name="migrant_stock"
    )
    bilat_long["year"] = bilat_long["year"].astype(int)
    bilat_long["migrant_stock"] = pd.to_numeric(bilat_long["migrant_stock"], errors="coerce")
    log.append(f"UN DESA Bilateral: {len(bilat_c2c)} country-to-country corridors ({len(bilat_long)} rows).")

    wb_raw = pd.read_csv(RAW_WB_DIR / "API_Download_DS2_EN_csv_v2_381749.csv", skiprows=4, encoding="utf-8-sig")
    wb_meta_c = pd.read_csv(RAW_WB_DIR / "Metadata_Country_API_Download_DS2_EN_csv_v2_381749.csv", encoding="utf-8-sig")
    wb_years = [str(y) for y in range(1990, 2025)]
    wb_long = wb_raw.melt(
        id_vars=["Country Name", "Country Code", "Indicator Name", "Indicator Code"],
        value_vars=wb_years, var_name="year", value_name="value"
    )
    wb_long["year"] = wb_long["year"].astype(int)
    wb_long["value"] = pd.to_numeric(wb_long["value"], errors="coerce")
    ind_rename = {
        "NY.GDP.MKTP.CD": "gdp_current_usd",
        "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
        "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",
        "SP.POP.TOTL": "wb_population_total",
        "SP.POP.GROW": "population_growth_pct",
        "SL.UEM.TOTL.ZS": "unemployment_pct",
        "BX.TRF.PWKR.DT.GD.ZS": "remittances_pct_gdp",
        "SM.POP.TOTL": "wb_migrant_stock_redundant",
    }
    wb_wide = wb_long.pivot_table(index=["Country Code", "year"], columns="Indicator Code", values="value").reset_index()
    wb_wide = wb_wide.rename(columns={"Country Code": "iso3", **ind_rename})
    wb_wide = wb_wide.merge(
        wb_meta_c[["Country Code", "IncomeGroup", "Region"]].rename(columns={"Country Code": "iso3", "IncomeGroup": "income_group", "Region": "wb_region"}),
        on="iso3", how="left"
    )
    wb_wide["country_std"] = wb_wide["iso3"].map(ISO_TO_STD)
    log.append(f"World Bank WDI: {len(wb_wide)} country-year rows.")

    wbg_in = _clean_wbg_sheet(RAW_KNOMAD_DIR / "WBG inward data.xlsx", "Inward remittance flows", "remit_inward_usd_m")
    wbg_out = _clean_wbg_sheet(RAW_KNOMAD_DIR / "WBG outward data.xlsx", "Outward remittance flows", "remit_outward_usd_m")
    wbg_name_to_iso = {r["country_std"]: r["iso3"] for r in FOCUS_17}
    wbg_name_to_iso["Egypt, Arab Rep."] = "EGY"
    wbg_in["iso3"] = wbg_in["entity_clean"].map(wbg_name_to_iso)
    wbg_out["iso3"] = wbg_out["entity_clean"].map(wbg_name_to_iso)
    wbg_merged = wbg_in.merge(wbg_out[["entity_clean", "year", "remit_outward_usd_m"]], on=["entity_clean", "year"], how="outer")
    wbg_17 = wbg_merged[wbg_merged["iso3"].notna()].copy()
    wbg_17["net_remittances_usd_m"] = wbg_17["remit_inward_usd_m"] - wbg_17["remit_outward_usd_m"]
    log.append(f"KNOMAD/WBG Remittances: {len(wbg_17)} focus rows.")

    un_dest_countries.to_csv(CLEAN_DIR / "un_destination_countries_clean.csv", index=False)
    un_dest_aggregates.to_csv(CLEAN_DIR / "un_destination_aggregates_clean.csv", index=False)
    un_orig_countries.to_csv(CLEAN_DIR / "un_origin_countries_clean.csv", index=False)
    bilat_long.to_csv(CLEAN_DIR / "un_bilateral_corridors_clean.csv", index=False)
    wb_wide.to_csv(CLEAN_DIR / "world_bank_wdi_17_clean.csv", index=False)
    wbg_merged.to_csv(CLEAN_DIR / "knomad_remittances_global_clean.csv", index=False)
    wbg_17.to_csv(CLEAN_DIR / "knomad_remittances_17_clean.csv", index=False)

    summary = {"status": "SUCCESS", "steps": log}
    (CLEAN_LOG_DIR / "cleaning_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
