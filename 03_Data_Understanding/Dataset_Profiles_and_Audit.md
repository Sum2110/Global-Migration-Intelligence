# Dataset Profiles, Data Dictionary & Quality Audit Report
## Bucket 03 - Data Understanding & Verification

---

## 1. Raw Data Inventory

| Source | File Path | Format | Dimensions | Coverage |
|---|---|---|---|---|
| UN DESA (2024) | `02_Data_Collection/Raw_Data/UN_DESA/UN data total by destination.xlsx` | Excel (`.xlsx`, 8 sheets) | `Table 1`: 287 rows x 29 cols | 233 valid economies + 52 regional/income aggregates (`1990-2024`) |
| UN DESA (2024) | `02_Data_Collection/Raw_Data/UN_DESA/UN data total by origin.xlsx` | Excel (`.xlsx`, 4 sheets) | `Table 1`: 288 rows x 29 cols | 233 valid economies + `OTHER` (`2003`) + 52 aggregates (`1990-2024`) |
| UN DESA (2024) | `02_Data_Collection/Raw_Data/UN_DESA/UN data by destination and origin.xlsx` | Excel (`.xlsx`, 11 sheets) | `Table 1`: 28,030 rows x 31 cols | 9,348 active country-to-country pairs (`1990-2024`) |
| World Bank WDI | `02_Data_Collection/Raw_Data/World_Bank/API_Download_DS2_EN_csv_v2_381749.csv` | CSV (UTF-8-SIG) | 136 data rows x 40 cols | 17 focus economies x 8 indicators (`1990-2024`) |
| World Bank WDI | `02_Data_Collection/Raw_Data/World_Bank/Metadata_Country_API_Download_DS2_EN_csv_v2_381749.csv` | CSV (UTF-8-SIG) | 17 rows x 6 cols | Region & Income Group metadata for Focus-17 |
| World Bank WDI | `02_Data_Collection/Raw_Data/World_Bank/Metadata_Indicator_API_Download_DS2_EN_csv_v2_381749.csv` | CSV (UTF-8-SIG) | 8 rows x 5 cols | Official WDI indicator source notes |
| KNOMAD / WBG | `02_Data_Collection/Raw_Data/KNOMAD/WBG inward data.xlsx` | Excel (`.xlsx`, 2 sheets) | 214 economy rows x 26 cols | Inward remittances in US$ millions (`2000-2024`) |
| KNOMAD / WBG | `02_Data_Collection/Raw_Data/KNOMAD/WBG outward data.xlsx` | Excel (`.xlsx`, 1 sheet) | 214 economy rows x 48 cols | Outward remittances in US$ millions (`2000-2024`) |

---

## 2. Data Quality & Cross-Source Reconciliation Audit

1. **Aggregate vs. Country Separation (`m49_code < 900`):** UN DESA tables include 52 macro-regional and income-group summary rows (`Location code >= 900`). These were separated into `un_destination_aggregates_clean.csv` so regional totals are never double-counted alongside individual countries. Two territories (`Saint Barthelemy*`, M49 `652`, and `Saint Martin (French part)*`, M49 `663`) contain `NaN` across all years and were excluded, leaving **233 valid economies** with zero missing values.
2. **UN DESA `Table 2` Column Label Anomaly:** In `UN data total by destination.xlsx`, `Table 2` (Total Population) mislabels the `Data type` column (`B R`, `C`) as `Location code`. Row-for-row verification confirmed exact entity order alignment with `Table 1` across all 287 rows (`100%` match after whitespace trimming), enabling verified M49 code mapping.
3. **Cross-Source Redundancy Removal:** World Bank indicator `SM.POP.TOTL` matched UN DESA Destination `Table 1` across all `136/136` overlapping country-year observations with `0.0` difference and was excluded from ML predictors to prevent exact collinearity.
4. **String & Schema Standardization:** Stripped footnote asterisks (`*`) from 47 UN DESA country names and `China*` / `United Arab Emirates*` in KNOMAD, trimmed trailing whitespace (`'Bangladesh '`), standardized `'Egypt, Arab Rep.'` to `'Egypt'`, and removed footer note rows and empty trailing columns.
5. **Transparent Missing-Value Preservation:** Genuine missing values—such as `United Arab Emirates -> Hungary (1990)` in bilateral corridors (`1` cell out of `74,784`), `1990` ILO modeled unemployment across Focus-17, and `UAE` inward remittances in KNOMAD—were preserved as `NaN` rather than fabricated as zero.

---

## 3. Integrated Analytical Schema (`global_233_migration_panel.csv`)

| Column | Type | Units | Description |
|---|---|---|---|
| `m49_code` | `int` | UN M49 ID | Standard United Nations numeric country/area identifier (`< 900`) |
| `entity_name` | `str` | Text | Standardized economy name |
| `iso3` | `str` | ISO-3166 | 3-letter ISO code populated for the 17 focus economies |
| `year` | `int` | Year | Mid-year benchmark (`1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024`) |
| `dest_migrant_stock_total` | `float` | Persons | International migrant stock residing in the country at mid-year |
| `dest_migrant_stock_male` | `float` | Persons | Male international migrant stock residing in the country |
| `dest_migrant_stock_female` | `float` | Persons | Female international migrant stock residing in the country |
| `un_pop_total` | `float` | Persons | Total mid-year resident population (`Table 2` thousands x 1,000) |
| `migrant_pct_pop_total` | `float` | `%` | Destination migrant stock as a percentage of total population |
| `dest_female_pct` | `float` | `%` | Female share of destination migrant stock |
| `orig_migrant_stock_total` | `float` | Persons | Total native-born/citizen diaspora living abroad |
| `net_migrant_balance` | `float` | Persons | `dest_migrant_stock_total - orig_migrant_stock_total` |
| `dest_annualized_growth_pct` | `float` | `%/yr` | Continuous exponential annualized growth rate vs. prior benchmark |
| `target_next_annualized_growth_pct` | `float` | `%/yr` | Next-period (`t -> t+1`) annualized destination growth rate (ML target) |
