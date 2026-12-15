import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

D_DIR = Path(__file__).resolve().parent
if str(D_DIR) not in sys.path:
    sys.path.insert(0, str(D_DIR))

from utils.data_loader import FEAT_LABELS, ML_FEATURES, explain_corr, fmt, fmt_short, load_all_datasets, load_models
from utils.charts import (
    P, PLOTLY_CONFIG, fig_avp, fig_cm, fig_corr, fig_forecast, fig_global_dual, fig_hbar,
    fig_line, fig_map, fig_multi, fig_regions, fig_resid, fig_sankey, fig_scatter, fig_two, fig_wealth,
)

st.set_page_config(
    page_title="Global Migration Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .hero {
        background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        padding: 1.45rem 1.85rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10);
    }
    .hero h1 {
        margin: 0;
        font-size: 1.72rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .hero p {
        margin: 0.45rem 0 0 0;
        font-size: 0.94rem;
        color: #DBEAFE;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.84rem;
        font-weight: 600;
        color: #475569;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.42rem;
        font-weight: 700;
        color: #0F172A;
    }
    .guide {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 0.9rem 1.15rem;
        margin: 0.3rem 0 1rem 0;
        color: #334155;
        font-size: 0.93rem;
        line-height: 1.55;
    }
    .find {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #059669;
        border-radius: 8px;
        padding: 0.9rem 1.15rem;
        margin: 0.75rem 0 0.3rem 0;
        color: #1E293B;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 8px;
        padding: 0.85rem 1.15rem;
        margin: 0.35rem 0 1rem 0;
        color: #1E293B;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    .ct {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
        line-height: 1.3;
    }
    .cs {
        font-size: 0.91rem;
        color: #475569;
        margin-bottom: 0.85rem;
        line-height: 1.5;
    }
    .js-plotly-plot, .plotly {
        touch-action: pan-y !important;
    }
    div[data-testid="stTabs"] button {
        font-size: 0.92rem;
        font-weight: 600;
        padding: 0.5rem 0.9rem;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.85rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        .hero {
            padding: 1.1rem 1.15rem;
            border-radius: 10px;
        }
        .hero h1 {
            font-size: 1.32rem;
        }
        .hero p {
            font-size: 0.85rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.22rem;
        }
        .ct {
            font-size: 1.02rem;
        }
        .cs, .guide, .find, .warn {
            font-size: 0.88rem;
            padding: 0.75rem 0.9rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def head(t, p):
    st.markdown(f'<div class="ct">{t}</div><div class="cs">{p}</div>', unsafe_allow_html=True)


def show_chart(fig):
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def plot_card(title, desc, fig, note=""):
    with st.container(border=True):
        head(title, desc)
        show_chart(fig)
        if note:
            st.markdown(f'<div class="find">{note}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_d():
    return load_all_datasets()


@st.cache_resource(show_spinner=False)
def get_m(df):
    return load_models(df)


D = get_d()
g233, f17, f17_a, bilat, agg = D["g233"], D["f17"], D["f17_a"], D["bilat"], D["agg"]
reg_m, clf_m = get_m(g233)
if "sv" not in st.session_state:
    st.session_state.sv = 0

with st.sidebar:
    st.markdown("## 🌍 Migration Intelligence")
    st.caption("Public Demographic, Economic & AI Forecasting Atlas")
    st.divider()
    page = st.radio(
        "Explore Sections",
        [
            "1. Global Migration Overview",
            "2. Country Deep-Dive",
            "3. Bilateral Corridors",
            "4. Economic Drivers & Remittances",
            "5. 2024–2029 AI Growth Predictor",
            "6. AI Model Reliability & Methodology",
        ],
    )
    st.divider()
    with st.expander("🔑 Key Concepts", expanded=True):
        st.markdown("\n".join([
            "- **Immigrant Stock:** Total foreign-born people living *inside* a country at a given date.",
            "- **Citizens Abroad (Diaspora):** Total native-born citizens living *outside* their home country.",
            "- **Stock vs. Flow:** These figures count total resident populations (a snapshot), not yearly border crossings.",
            "- **Annualized Growth (% per year):** Average yearly expansion pace, adjusted so 5-year and 4-year periods compare fairly.",
        ]))
    st.divider()
    st.caption("Official Data Sources: UN DESA (1990–2024) • World Bank WDI (1990–2024) • KNOMAD Remittances (2000–2024)")

st.markdown(
    """
    <div class="hero">
        <h1>Global Migration Pattern Intelligence & Predictive Analytics</h1>
        <p>Open Analytical Atlas Covering 233 Economies, 9,348 Country-to-Country Corridors, Economic Drivers & 2024–2029 AI Forecasts</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SECTION 1: GLOBAL MIGRATION OVERVIEW
# ==============================================================================
if page == "1. Global Migration Overview":
    st.header("1. Global Migration Overview")
    st.markdown(
        '<div class="guide"><b>Overview:</b> International migration shapes populations and economies worldwide. '
        'Select any benchmark year between 1990 and 2024 below to see how many people live outside their country of birth, '
        'which nations host the largest migrant populations, and how migration concentrates across regions and income levels.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        yr = st.select_slider("Select Benchmark Year", options=sorted(g233["year"].unique()), value=2024)

    w = agg[(agg["m49_code"] == 900) & (agg["year"] == yr)].iloc[0]
    w90 = agg[(agg["m49_code"] == 900) & (agg["year"] == 1990)].iloc[0]
    dy = g233[g233["year"] == yr]
    td = dy.nlargest(1, "dest_migrant_stock_total").iloc[0]
    to = dy.nlargest(1, "orig_migrant_stock_total").iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Global Migrants ({yr})",
        fmt_short(w["dest_migrant_stock_total"]),
        f"+{(w['dest_migrant_stock_total']-w90['dest_migrant_stock_total'])/1e6:,.1f}M since 1990" if yr > 1990 else "1990 Baseline",
    )
    k2.metric(
        "Share of World Population",
        f"{w['migrant_pct_pop_total']:.2f}%",
        f"{w['migrant_pct_pop_total']-w90['migrant_pct_pop_total']:+.2f} percentage points" if yr > 1990 else "2.89% in 1990",
    )
    k3.metric(
        f"Largest Host Country ({yr})",
        td["entity_name"][:20],
        f"{fmt_short(td['dest_migrant_stock_total'])} immigrants",
    )
    k4.metric(
        f"Largest Diaspora ({yr})",
        to["entity_name"][:20],
        f"{fmt_short(to['orig_migrant_stock_total'])} abroad",
    )

    t1, t2, t3, t4 = st.tabs(["🗺️ World Map", "📈 34-Year Trends", "🏆 Country Rankings", "💰 Wealth Concentration"])

    with t1:
        with st.container(border=True):
            head(
                f"Interactive World Map ({yr})",
                "Shades every country according to the indicator selected below. Tap or hover over any country to inspect exact resident and diaspora counts.",
            )
            ly = {
                "Immigrants Residing in Country (Total)": ("dest_migrant_stock_total", "Immigrants Residing Here", "Blues"),
                "Citizens Living Abroad / Diaspora (Total)": ("orig_migrant_stock_total", "Citizens Living Abroad", "Oranges"),
                "Immigrants as % of Host Population": ("migrant_pct_pop_total", "Immigrants (% of Population)", "Teal"),
                "Net Migration Balance (Immigrants minus Emigrants)": ("net_migrant_balance", "Net Migration Balance", "RdBu"),
                "Female Share of Immigrants (%)": ("dest_female_pct", "Female Share (%)", "Purples"),
            }
            c, l, sc = ly[st.selectbox("Choose Map Indicator", list(ly))]
            show_chart(fig_map(dy, c, l, sc))
            t3_df = dy.dropna(subset=[c]).nlargest(3, c)
            top_txt = " • ".join(
                [
                    f"<b>{r['entity_name']}</b> ({fmt(r[c]) if 'total' in c or 'balance' in c else f'{r[c]:.1f}%'})"
                    for _, r in t3_df.iterrows()
                ]
            )
            st.markdown(f'<div class="find"><b>Leading Economies ({yr}):</b> {top_txt}</div>', unsafe_allow_html=True)

    with t2:
        plot_card(
            "Global International Migrant Stock & World Population Share (1990–2024)",
            "Tracks the total number of international migrants worldwide (blue bars, left axis) alongside their share of the total human population (red line, right axis).",
            fig_global_dual(agg),
            "<b>Key Finding:</b> Between 1990 and 2024, the global migrant population nearly doubled from <b>153.92 Million</b> to <b>304.02 Million</b> (+97.5%), rising from 2.89% to 3.72% of the world population.",
        )
        plot_card(
            "Regional Distribution Across UN World Regions (1990–2024)",
            "Illustrates how total international migrant stocks are distributed across major world regions over 34 years.",
            fig_regions(agg),
        )

    with t3:
        with st.container(border=True):
            head(
                f"Global Country Rankings ({yr})",
                "Compare countries by total immigrants hosted, total citizens living abroad, immigrants as a share of local population, or recent growth pace.",
            )
            rm = st.radio(
                "Select Ranking View",
                [
                    "Top 15 Host Countries (Total Immigrants)",
                    "Top 15 Origin Countries (Citizens Abroad)",
                    "Top 15 by Immigrant Share of Population (Pop ≥ 500K)",
                    "Fastest-Growing vs. Declining Host Countries",
                ],
            )
            if rm.startswith("Top 15 Host"):
                show_chart(fig_hbar(dy.nlargest(15, "dest_migrant_stock_total"), "dest_migrant_stock_total", "entity_name", "Immigrant Stock (Millions)", P["teal"], h=500))
            elif rm.startswith("Top 15 Origin"):
                show_chart(fig_hbar(dy.nlargest(15, "orig_migrant_stock_total"), "orig_migrant_stock_total", "entity_name", "Citizens Living Abroad (Millions)", P["amber"], h=500))
            elif rm.startswith("Top 15 by"):
                show_chart(fig_hbar(dy[dy["un_pop_total"] >= 500_000].nlargest(15, "migrant_pct_pop_total"), "migrant_pct_pop_total", "entity_name", "Immigrants (% of Host Population)", P["blue"], sc=1.0, sfx="%", dec=1, h=500))
                st.markdown(
                    '<div class="find"><b>Headcount vs. Population Share:</b> The United States hosts the largest total number of migrants (52.38M), '
                    'while Gulf nations rely most heavily on foreign workers as a share of their population—led by Qatar (76.7%), UAE (74.0%), and Kuwait (67.3%).</div>',
                    unsafe_allow_html=True,
                )
            elif yr == 1990:
                st.info("Select 1995 or later on the year slider above to inspect period growth rates.")
            else:
                vg = dy[dy["dest_migrant_stock_total"] >= 100_000].dropna(subset=["dest_annualized_growth_pct"])
                mx = pd.concat([vg.nlargest(8, "dest_annualized_growth_pct"), vg.nsmallest(7, "dest_annualized_growth_pct")]).sort_values("dest_annualized_growth_pct", ascending=False)
                show_chart(fig_hbar(mx, "dest_annualized_growth_pct", "entity_name", "Annualized Growth Rate (% per year)", P["emerald"], sc=1.0, sfx="%/yr", h=500, signed=True))

    with t4:
        hi = float(agg[(agg["year"] == yr) & (agg["m49_code"] == 1503)]["dest_migrant_stock_total"].iloc[0])
        plot_card(
            f"Where Do Migrants Live by Country Income Tier? ({yr})",
            "Groups all 233 economies into official World Bank / UN income tiers to reveal how international migration concentrates in higher-income economies.",
            fig_wealth(agg, yr),
            f"<b>Economic Concentration:</b> High-Income Countries alone host <b>{hi/1e6:,.1f} Million migrants ({hi/float(w['dest_migrant_stock_total'])*100:.1f}% of the global total)</b> in {yr}.",
        )

# ==============================================================================
# SECTION 2: COUNTRY DEEP-DIVE
# ==============================================================================
elif page == "2. Country Deep-Dive":
    st.header("2. Country Profile & Historical Explorer")
    st.markdown(
        '<div class="guide"><b>Overview:</b> Select any of the 233 economies to examine its global ranking, immigration versus diaspora balance over 34 years, '
        'top partner countries, gender composition, and national economic indicators.</div>',
        unsafe_allow_html=True,
    )

    cs = sorted(g233["entity_name"].unique())
    with st.container(border=True):
        sc = st.selectbox("Select Country", cs, index=cs.index("India"))

    dc = g233[g233["entity_name"] == sc].sort_values("year")
    c90, c24 = dc[dc["year"] == 1990].iloc[0], dc[dc["year"] == 2024].iloc[0]
    g24 = g233[g233["year"] == 2024].copy()
    g24["dr"] = g24["dest_migrant_stock_total"].rank(ascending=False, method="min").astype(int)
    g24["or"] = g24["orig_migrant_stock_total"].rank(ascending=False, method="min").astype(int)
    rr = g24[g24["entity_name"] == sc].iloc[0]
    role = "Net Host Economy" if c24["net_migrant_balance"] > 0 else "Net Origin Economy"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Immigrants Residing Here (2024)", fmt_short(c24["dest_migrant_stock_total"]), f"Global Rank #{rr['dr']} of 233")
    k2.metric("Citizens Living Abroad (2024)", fmt_short(c24["orig_migrant_stock_total"]), f"Global Rank #{rr['or']} of 233")
    k3.metric("Net Migration Balance (2024)", f"{c24['net_migrant_balance']/1e6:+.2f}M", role)
    k4.metric("Immigrants (% of Population)", f"{c24['migrant_pct_pop_total']:.2f}%", f"Female share: {c24['dest_female_pct']:.1f}%")

    dm = c24["dest_migrant_stock_total"] / c90["dest_migrant_stock_total"] if c90["dest_migrant_stock_total"] > 0 else 0
    om = c24["orig_migrant_stock_total"] / c90["orig_migrant_stock_total"] if c90["orig_migrant_stock_total"] > 0 else 0
    st.markdown(
        f'<div class="find"><b>Country Summary ({sc}):</b> In 2024, {sc} operates as a <b>{role}</b>—hosting <b>{c24["dest_migrant_stock_total"]:,.0f}</b> '
        f'foreign-born residents ({dm:.2f}× its 1990 level) while <b>{c24["orig_migrant_stock_total"]:,.0f}</b> citizens live abroad ({om:.2f}× its 1990 level).</div>',
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4 = st.tabs(["📊 Stock & Gender", "🧭 Top Partner Countries", "💼 Economy & Remittances", "⚖️ Compare Countries"])

    with t1:
        plot_card(
            f"{sc}: Immigrants Residing Here vs. Citizens Living Abroad (1990–2024)",
            "Compares inbound foreign-born residents living inside the country (teal) against native citizens living abroad (amber).",
            fig_two(dc, "year", "dest_migrant_stock_total", "Immigrants Residing Here", P["teal"], "orig_migrant_stock_total", "Citizens Living Abroad", P["amber"], "Migrants (Millions)"),
        )
        plot_card(
            f"{sc}: Gender Composition of Immigrant Population (1990–2024)",
            "Shows the male and female breakdown of foreign-born residents—highlighting whether migration is predominantly male labor migration or gender-balanced family settlement.",
            fig_two(dc, "year", "dest_migrant_stock_male", "Male Immigrants", "#3B82F6", "dest_migrant_stock_female", "Female Immigrants", "#EC4899", "Immigrants (Millions)", bar=True),
        )
        with st.container(border=True):
            head(f"{sc}: Complete Historical Data Record (1990–2024)", "Official mid-year resident counts and annualized growth pace across all eight UN DESA benchmarks.")
            st.dataframe(
                pd.DataFrame({
                    "Benchmark Year": dc["year"],
                    "Immigrants Residing Here": dc["dest_migrant_stock_total"].map(lambda x: f"{x:,.0f}"),
                    "Citizens Living Abroad": dc["orig_migrant_stock_total"].map(lambda x: f"{x:,.0f}"),
                    "Immigrants (% of Pop)": dc["migrant_pct_pop_total"].map(lambda x: f"{x:.2f}%"),
                    "Female Share": dc["dest_female_pct"].map(lambda x: f"{x:.1f}%"),
                    "Annualized Host Growth": dc["dest_annualized_growth_pct"].map(lambda x: f"{x:+.2f}% / yr" if pd.notna(x) else "Baseline"),
                }),
                use_container_width=True,
                hide_index=True,
            )

    with t2:
        b24 = bilat[bilat["year"] == 2024]
        op = b24[b24["orig_name"] == sc].dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")
        ip = b24[b24["dest_name"] == sc].dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")
        if len(op):
            plot_card(
                f"Where Do Citizens of {sc} Live? (Top 10 Host Destinations, 2024)",
                f"Ranks the top destination countries where people born in {sc} reside.",
                fig_hbar(op, "migrant_stock", "dest_name", "Migrant Stock (Millions)", P["amber"], h=420),
            )
        else:
            st.info(f"No bilateral destination records are reported for {sc} in 2024.")
        if len(ip):
            plot_card(
                f"Where Do Immigrants in {sc} Come From? (Top 10 Origin Countries, 2024)",
                f"Ranks the top birthplaces of foreign-born residents living inside {sc}.",
                fig_hbar(ip, "migrant_stock", "orig_name", "Migrant Stock (Millions)", P["teal"], h=420),
            )
        else:
            st.info(f"No bilateral origin records are reported for {sc} in 2024.")

    with t3:
        if pd.notna(c24["iso3"]):
            da = f17_a[f17_a["iso3"] == c24["iso3"]].sort_values("year")
            a24 = da[da["year"] == 2024].iloc[0]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("GDP per Capita (2024)", f"${a24['gdp_per_capita_usd']:,.0f}")
            e2.metric("Unemployment Rate (2024)", f"{a24['unemployment_pct']:.2f}%")
            e3.metric("Inward Remittances (2024)", f"${a24['remit_inward_usd_m']/1e3:,.2f}B" if pd.notna(a24["remit_inward_usd_m"]) else "Not Reported")
            e4.metric("Outward Remittances (2024)", f"${a24['remit_outward_usd_m']/1e3:,.2f}B" if pd.notna(a24["remit_outward_usd_m"]) else "Not Reported")

            with st.container(border=True):
                head(
                    f"{sc}: Annual Macroeconomic Trajectory (1990–2024)",
                    "Select any annual World Bank indicator below to inspect long-term economic conditions alongside migration trends.",
                )
                mo = {
                    "GDP per Capita (Current US$)": ("gdp_per_capita_usd", "GDP per Capita (US$)", P["blue"]),
                    "Annual GDP Growth Rate (%)": ("gdp_growth_pct", "Annual GDP Growth (%)", P["teal"]),
                    "Unemployment Rate (% of Labor Force)": ("unemployment_pct", "Unemployment Rate (%)", P["coral"]),
                    "Personal Remittances Received (% of GDP)": ("remittances_pct_gdp", "Remittances (% of GDP)", P["emerald"]),
                }
                col, lbl, clr = mo[st.selectbox("Select Economic Indicator", list(mo))]
                if da[col].notna().any():
                    show_chart(fig_line(da, "year", col, lbl, clr))
                else:
                    st.warning("This indicator is not reported by the World Bank for the selected country.")

            plot_card(
                f"{sc}: Inward vs. Outward Remittance Flows (2000–2024)",
                "Compares personal money transfers sent home by citizens working abroad (green) against transfers sent abroad by foreign workers residing in the country (amber).",
                fig_two(da[da["year"] >= 2000], "year", "remit_inward_usd_m", "Inward Remittances Received ($B)", P["emerald"], "remit_outward_usd_m", "Outward Remittances Sent ($B)", P["amber"], "US$ Billions", div=1e3),
            )
        else:
            st.info(
                "Detailed annual World Bank macroeconomic indicators and KNOMAD remittance series are integrated for 17 major focus economies: "
                "Australia, Bangladesh, Canada, China, Egypt, France, Germany, India, Mexico, Nigeria, Pakistan, Philippines, Saudi Arabia, South Africa, UAE, United Kingdom, and United States."
            )

    with t4:
        with st.container(border=True):
            head(
                "Multi-Country Comparison (1990–2024)",
                "Select up to six countries to compare their migration scale, population share, or annualized growth pace side by side.",
            )
            pk = st.multiselect(
                "Select Countries (Up to 6)",
                cs,
                default=[x for x in ["India", "United States of America", "United Arab Emirates", "Germany"] if x in cs],
                max_selections=6,
            )
            cm = {
                "Immigrants Residing Here": "dest_migrant_stock_total",
                "Citizens Living Abroad": "orig_migrant_stock_total",
                "Immigrants (% of Population)": "migrant_pct_pop_total",
                "Annualized Growth Rate (% per year)": "dest_annualized_growth_pct",
            }
            cl = st.selectbox("Comparison Indicator", list(cm))
            if pk:
                show_chart(fig_multi(g233[g233["entity_name"].isin(pk)], cm[cl], cl))

# ==============================================================================
# SECTION 3: BILATERAL CORRIDORS
# ==============================================================================
elif page == "3. Bilateral Corridors":
    st.header("3. Bilateral Migration Corridor Explorer")
    st.markdown(
        '<div class="guide"><b>Overview:</b> Migration happens along specific country-to-country pathways shaped by geography, language, historical ties, and labor demand. '
        'Select any Origin (birthplace) and Destination (host country) across <b>9,348 active corridors</b> to inspect 34-year growth and reverse-direction flows.</div>',
        unsafe_allow_html=True,
    )

    os_l, ds_l = sorted(bilat["orig_name"].unique()), sorted(bilat["dest_name"].unique())
    with st.container(border=True):
        c1, c2 = st.columns(2)
        so = c1.selectbox("Origin Country (Birthplace)", os_l, index=os_l.index("India"))
        sd = c2.selectbox("Destination Country (Host)", ds_l, index=ds_l.index("United Arab Emirates"))

    pr = bilat[(bilat["orig_name"] == so) & (bilat["dest_name"] == sd)].sort_values("year")
    rv = bilat[(bilat["orig_name"] == sd) & (bilat["dest_name"] == so) & (bilat["year"] == 2024)]
    rv24 = float(rv["migrant_stock"].iloc[0]) if len(rv) and pd.notna(rv["migrant_stock"].iloc[0]) else 0.0
    o24 = g233[(g233["entity_name"] == so) & (g233["year"] == 2024)]["orig_migrant_stock_total"]
    d24 = g233[(g233["entity_name"] == sd) & (g233["year"] == 2024)]["dest_migrant_stock_total"]

    if len(pr) and pr["migrant_stock"].notna().any():
        s90, s24 = pr[pr["year"] == 1990]["migrant_stock"].iloc[0], pr[pr["year"] == 2024]["migrant_stock"].iloc[0]
        ar = (np.log(s24 / s90) / 34.0) * 100 if (pd.notna(s90) and s90 > 0 and s24 > 0) else np.nan
        pd_s = (s24 / float(d24.iloc[0]) * 100) if len(d24) and float(d24.iloc[0]) > 0 else np.nan
        po_s = (s24 / float(o24.iloc[0]) * 100) if len(o24) and float(o24.iloc[0]) > 0 else np.nan
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("1990 Corridor Stock", fmt_short(s90))
        m2.metric("2024 Corridor Stock", fmt_short(s24), f"{ar:+.2f}% / yr (34-yr pace)" if pd.notna(ar) else "")
        m3.metric(f"Share of {sd[:14]} Hosts", f"{pd_s:.1f}%" if pd.notna(pd_s) else "N/A", f"{po_s:.1f}% of {so[:12]} diaspora" if pd.notna(po_s) else "")
        m4.metric("Reverse Corridor (2024)", fmt_short(rv24), f"{sd[:10]} → {so[:10]}")
    else:
        st.warning(f"No recorded bilateral migrant stock exists in UN DESA for {so} → {sd}.")

    bt1, bt2, bt3 = st.tabs(["📈 Corridor History", "🕸️ Corridor Network (Sankey)", "🚀 Fastest Major Corridors"])

    with bt1:
        if len(pr) and pr["migrant_stock"].notna().any():
            plot_card(
                f"Corridor Trajectory: {so} → {sd} (1990–2024)",
                f"Tracks the total resident population born in {so} living in {sd} across all eight UN DESA mid-year benchmarks.",
                fig_line(pr, "year", "migrant_stock", f"People from {so} in {sd}", P["royal"], labels=True),
            )

    with bt2:
        with st.container(border=True):
            head(
                "Bilateral Migration Network Diagram (Top 10 Corridors, 2024)",
                "Amber blocks on the left represent Origin countries; teal blocks on the right represent Host countries; band thickness shows migrant stock size.",
            )
            ns = st.radio(
                "Select Network Scope",
                ["Top 10 Global Corridors", f"Top 10 Destinations for {so}", f"Top 10 Origins in {sd}"],
                horizontal=True,
            )
            b24 = bilat[bilat["year"] == 2024]
            sb = b24 if ns.startswith("Top 10 Global") else (b24[b24["orig_name"] == so] if "Destinations" in ns else b24[b24["dest_name"] == sd])
            show_chart(fig_sankey(sb, 10))
            tb = sb.dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")[["orig_name", "dest_name", "migrant_stock"]].copy()
            tb["migrant_stock"] = tb["migrant_stock"].map(lambda x: f"{x:,.0f}")
            tb.columns = ["Origin Country", "Destination Country", "2024 Resident Migrant Stock"]
            st.dataframe(tb, use_container_width=True, hide_index=True)

    with bt3:
        b90 = bilat[bilat["year"] == 1990][["orig_m49", "dest_m49", "migrant_stock"]].rename(columns={"migrant_stock": "s90"})
        bm = bilat[bilat["year"] == 2024].merge(b90, on=["orig_m49", "dest_m49"])
        mj = bm[(bm["migrant_stock"] >= 500_000) & (bm["s90"] >= 25_000)].copy()
        mj["g"] = (np.log(mj["migrant_stock"] / mj["s90"]) / 34.0) * 100
        mj["pair"] = mj["orig_name"] + " → " + mj["dest_name"]
        plot_card(
            "Fastest-Growing Major Global Corridors (1990 → 2024)",
            "Ranks major corridors (at least 500,000 migrants in 2024 and 25,000 in 1990) by 34-year annualized expansion pace.",
            fig_hbar(mj.nlargest(12, "g"), "g", "pair", "34-Year Annualized Growth Rate (% per year)", P["royal"], sc=1.0, sfx="%/yr", h=480),
        )

# ==============================================================================
# SECTION 4: ECONOMIC DRIVERS & REMITTANCES
# ==============================================================================
elif page == "4. Economic Drivers & Remittances":
    st.header("4. Economic Drivers & Remittance Analysis")
    st.markdown(
        '<div class="guide"><b>Overview:</b> Evaluates how national income (GDP per capita), economic growth, unemployment, and cross-border remittances '
        'relate to migration across 17 major focus economies.</div>'
        '<div class="warn"><b>Interpreting Correlations:</b> Statistical correlation measures whether two indicators move together across countries—'
        'it demonstrates <b>association, not direct cause-and-effect</b>.</div>',
        unsafe_allow_html=True,
    )

    dt1, dt2, dt3 = st.tabs(["🔍 Relationship Explorer", "🧮 Correlation Matrix & Audit", "💸 Remittance Rankings (2024)"])

    with dt1:
        with st.container(border=True):
            head(
                "Interactive Economic vs. Migration Relationship Explorer",
                "Select any pair of indicators below to inspect the scatter plot, statistical trendline, and interpretation summary.",
            )
            rels = {
                "National Wealth (GDP per Capita) vs. Immigrant Share of Population": ("gdp_per_capita_usd", "migrant_pct_pop_total", "GDP per Capita (US$, Log Scale)", "Immigrants (% of Population)", True),
                "Citizens Living Abroad vs. Inward Remittances Received ($M)": ("orig_migrant_stock_total", "remit_inward_usd_m", "Citizens Living Abroad (Persons)", "Inward Remittances (US$ Millions)", False),
                "Immigrants Hosted vs. Outward Remittances Sent ($M)": ("dest_migrant_stock_total", "remit_outward_usd_m", "Immigrants Hosted (Persons)", "Outward Remittances (US$ Millions)", False),
                "Emigration Rate (% of Pop) vs. Remittances (% of GDP)": ("emigration_pct_pop", "remittances_pct_gdp", "Citizens Abroad (% of Population)", "Personal Remittances (% of GDP)", False),
                "5-Year Avg Unemployment (%) vs. Immigrant Growth (% per year)": ("unemployment_pct_5yr_avg", "dest_annualized_growth_pct", "5-Year Average Unemployment (%)", "Annualized Immigrant Growth (% per year)", False),
                "5-Year Avg GDP Growth (%) vs. Immigrant Growth (% per year)": ("gdp_growth_pct_5yr_avg", "dest_annualized_growth_pct", "5-Year Average GDP Growth (%)", "Annualized Immigrant Growth (% per year)", False),
            }
            c1, c2 = st.columns([1.4, 1.0])
            sr = c1.selectbox("Select Indicator Pair", list(rels))
            so = c2.radio("Observation Scope", ["All 8 Benchmark Years (1990–2024)", "2024 Only (17 Countries)"], horizontal=True)
            xc, yc, xl, yl, lg = rels[sr]
            fs, st_r = fig_scatter(f17 if so.startswith("All") else f17[f17["year"] == 2024], xc, yc, xl, yl, log_x=lg)
            show_chart(fs)

            a, b, c = st.columns(3)
            a.metric("Observations (N)", st_r["n"])
            b.metric("Linear Correlation (Pearson r)", f"{st_r['r']:+.3f}", f"p = {st_r['rp']:.4f}")
            c.metric("Rank Correlation (Spearman ρ)", f"{st_r['rho']:+.3f}", f"p = {st_r['rhop']:.4f}")

            vt, vx = explain_corr(st_r["rho"], st_r["rhop"])
            st.markdown(f'<div class="find"><b>Statistical Interpretation — {vt}:</b> {vx}</div>', unsafe_allow_html=True)

    with dt2:
        plot_card(
            "9×9 Spearman Rank Correlation Matrix (17 Focus Economies)",
            "Dark blue (+1.0) shows indicators that rise strongly together; dark red (-1.0) shows indicators that move in opposite directions; white (0) indicates no statistical link.",
            fig_corr(f17),
        )
        with st.container(border=True):
            head("Complete Statistical Hypothesis Audit (1990–2024)", "Formal significance test results across all eight socioeconomic hypotheses.")
            ad = D["corr"].copy()
            ad["Conclusion"] = [explain_corr(r["Spearman_rho"], r["Spearman_p"])[0] for _, r in ad.iterrows()]
            ad.columns = ["Tested Relationship", "Sample Size (N)", "Pearson r", "Pearson p-value", "Spearman ρ", "Spearman p-value", "Conclusion"]
            st.dataframe(ad, use_container_width=True, hide_index=True)

    with dt3:
        f24 = f17[f17["year"] == 2024]
        plot_card(
            "Inward Personal Remittances Received (2024, US$ Billions)",
            "Total personal money transfers sent home by citizens working abroad (KNOMAD / World Bank).",
            fig_hbar(f24.dropna(subset=["remit_inward_usd_m"]).sort_values("remit_inward_usd_m", ascending=False), "remit_inward_usd_m", "country_std", "US$ Billions", P["emerald"], sc=1e3, sfx="B", h=470),
        )
        plot_card(
            "Outward Personal Remittances Sent Abroad (2024, US$ Billions)",
            "Total personal money transfers sent abroad by foreign workers residing in major host economies.",
            fig_hbar(f24.dropna(subset=["remit_outward_usd_m"]).sort_values("remit_outward_usd_m", ascending=False), "remit_outward_usd_m", "country_std", "US$ Billions", P["amber"], sc=1e3, sfx="B", h=470),
        )

# ==============================================================================
# SECTION 5: 2024-2029 AI GROWTH PREDICTOR
# ==============================================================================
elif page == "5. 2024–2029 AI Growth Predictor":
    st.header("5. 2024–2029 AI Migration Growth Predictor")
    st.markdown(
        '<div class="guide"><b>How This Prediction Model Works:</b> Our Random Forest machine learning models learned historical migration patterns '
        'from <b>1,398 country-period transitions</b> across 233 economies between 1995 and 2024. '
        'For any selected country, the AI estimates two outputs for 2024–2029: '
        '(1) the expected <b>annualized immigrant growth rate (% per year)</b> and (2) its <b>growth regime category</b> '
        '(Low/Declining &lt;1%/yr, Moderate 1–3%/yr, or High &gt;3%/yr).</div>',
        unsafe_allow_html=True,
    )

    proj = D["proj"]
    pl = sorted(proj["entity_name"].unique())
    with st.container(border=True):
        sp = st.selectbox("Step 1: Select Country to Forecast (233 Economies)", pl, index=pl.index("India"))

    rp = proj[proj["entity_name"] == sp].iloc[0]
    hc = g233[g233["entity_name"] == sp].sort_values("year")
    g24r = g233[(g233["entity_name"] == sp) & (g233["year"] == 2024)].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2024 Observed Stock", fmt_short(rp["dest_migrant_stock_total"]))
    k2.metric("2024–29 AI Forecast Pace", f"{rp['pred_annualized_growth_2024_2029_pct']:+.2f}% / yr", f"2020–24 pace: {rp['dest_annualized_growth_pct']:+.2f}%/yr")
    k3.metric("Predicted Growth Category", rp["pred_regime_2024_2029"].split(" (")[0])
    k4.metric("Projected 2029 Stock", fmt_short(rp["projected_stock_2029"]), f"{rp['projected_stock_2029']-rp['dest_migrant_stock_total']:+,.0f} over 5 yrs")

    pt1, pt2, pt3 = st.tabs(["🎯 Forecast & AI Reasoning", "🎛️ What-If Scenario Simulator", "🌐 Global 2029 Outlook"])

    with pt1:
        plot_card(
            f"{sp}: Historical Trend (1990–2024) & 2029 AI Projection",
            "Combines official UN DESA historical counts (solid blue) with the Random Forest 5-year projection (dashed green) computed via continuous exponential compounding.",
            fig_forecast(hc, float(rp["projected_stock_2029"])),
        )
        pr_df = pd.DataFrame({
            "Regime": ["Low / Declining (<1%/yr)", "Moderate (1–3%/yr)", "High (>3%/yr)"],
            "Pct": [float(rp["prob_low"]) * 100, float(rp["prob_moderate"]) * 100, float(rp["prob_high"]) * 100],
        })
        plot_card(
            f"{sp}: AI Classifier Confidence Across Growth Regimes",
            "Shows how the 200 decision trees in the Random Forest Classifier distribute probability across Low, Moderate, and High growth.",
            fig_hbar(pr_df, "Pct", "Regime", "Classifier Confidence (%)", P["blue"], sc=1.0, sfx="%", dec=1, h=250),
        )
        with st.container(border=True):
            head(
                f"Why Did the AI Predict {rp['pred_annualized_growth_2024_2029_pct']:+.2f}%/yr for {sp}?",
                "Compares this country's 2024 input signals against the global median across all 233 economies to make the AI reasoning transparent.",
            )
            ex = [
                {
                    "Input Factor": FEAT_LABELS[f],
                    f"{sp} (2024)": f"{g24r[f]:,.2f}" if pd.notna(g24r[f]) else "N/A",
                    "Global Median (233 Countries)": f"{D['g24_med'][f]:,.2f}",
                    "Relative Position": "Above Global Median" if pd.notna(g24r[f]) and g24r[f] > D["g24_med"][f] else "Below / Near Median",
                }
                for f in ML_FEATURES[:7]
            ]
            st.dataframe(pd.DataFrame(ex), use_container_width=True, hide_index=True)

    with pt2:
        with st.container(border=True):
            head(
                f"Step 2: Test Custom Demographic Scenarios for {sp}",
                "Adjust any slider below to simulate changes in recent migration momentum, population growth, or gender share. The AI updates its 2029 projection live below.",
            )
            if st.button("🔄 Reset Sliders to 2024 Actual Values"):
                st.session_state.sv += 1
            rk = f"{sp}_{st.session_state.sv}"
            sl, sr = st.columns(2, gap="large")
            with sl:
                sdg = st.slider("Recent Immigrant Growth (% per year)", -10.0, 20.0, float(np.clip(g24r["dest_annualized_growth_pct"], -10, 20)), 0.1, key=f"a{rk}")
                spg = st.slider("Host Population Growth (% per year)", -3.0, 8.0, float(np.clip(g24r["pop_annualized_growth_pct"], -3, 8)), 0.1, key=f"b{rk}")
                sog = st.slider("Citizens Abroad Growth (% per year)", -10.0, 20.0, float(np.clip(g24r["orig_annualized_growth_pct"], -10, 20)), 0.1, key=f"c{rk}")
            with sr:
                smp = st.slider("Immigrants (% of Host Population)", 0.1, 80.0, float(np.clip(g24r["migrant_pct_pop_total"], 0.1, 80)), 0.2, key=f"d{rk}")
                ssc = st.slider("Recent Immigrant Share Shift (pp)", -5.0, 10.0, float(np.clip(g24r["migrant_share_change_pp"], -5, 10)), 0.1, key=f"e{rk}")
                sfp = st.slider("Female Share of Immigrants (%)", 15.0, 65.0, float(np.clip(g24r["dest_female_pct"], 15, 65)), 0.5, key=f"f{rk}")

        si = pd.DataFrame([{
            "dest_annualized_growth_pct": sdg,
            "orig_annualized_growth_pct": sog,
            "pop_annualized_growth_pct": spg,
            "log_dest_stock": float(g24r["log_dest_stock"]),
            "log_orig_stock": float(g24r["log_orig_stock"]),
            "log_un_pop": float(g24r["log_un_pop"]),
            "migrant_pct_pop_total": smp,
            "migrant_share_change_pp": ssc,
            "dest_female_pct": sfp,
            "orig_to_dest_ratio": float(g24r["orig_to_dest_ratio"]),
        }])
        sv_r = float(reg_m.predict(si)[0])
        sv_c = str(clf_m.predict(si)[0])
        sv_29 = float(g24r["dest_migrant_stock_total"]) * np.exp((sv_r / 100.0) * 5.0)

        with st.container(border=True):
            head(
                "Live Simulation Output vs. Baseline AI Forecast",
                "The orange dotted trajectory displays your simulated scenario alongside the green baseline AI projection.",
            )
            o1, o2, o3 = st.columns(3)
            o1.metric("Simulated Growth Pace", f"{sv_r:+.2f}% / yr", f"{sv_r-float(rp['pred_annualized_growth_2024_2029_pct']):+.2f} pp vs baseline")
            o2.metric("Simulated Category", sv_c.split(" (")[0], f"Baseline: {rp['pred_regime_2024_2029'].split(' (')[0]}")
            o3.metric("Simulated 2029 Stock", fmt_short(sv_29), f"{sv_29-float(rp['projected_stock_2029']):+,.0f} vs baseline")
            show_chart(fig_forecast(hc, float(rp["projected_stock_2029"]), s29=sv_29))

    with pt3:
        with st.container(border=True):
            head("2024–2029 Global Forecast Table", "Compare projected 5-year trajectories across the 17 focus economies or all 233 economies.")
            fo = st.radio("Filter Table", ["17 Focus Economies", "All 233 Economies"], horizontal=True)
            sd_p = (proj[proj["iso3"].notna()] if fo.startswith("17") else proj).sort_values("dest_migrant_stock_total", ascending=False)
            st.dataframe(
                pd.DataFrame({
                    "Country": sd_p["entity_name"],
                    "2024 Stock": sd_p["dest_migrant_stock_total"].map(lambda x: f"{x:,.0f}"),
                    "2020–24 Pace": sd_p["dest_annualized_growth_pct"].map(lambda x: f"{x:+.2f}% / yr"),
                    "2024–29 AI Forecast": sd_p["pred_annualized_growth_2024_2029_pct"].map(lambda x: f"{x:+.2f}% / yr"),
                    "Predicted Category": sd_p["pred_regime_2024_2029"],
                    "Projected 2029 Stock": sd_p["projected_stock_2029"].map(lambda x: f"{x:,.0f}"),
                }),
                use_container_width=True,
                hide_index=True,
            )

# ==============================================================================
# SECTION 6: AI MODEL RELIABILITY & METHODOLOGY
# ==============================================================================
elif page == "6. AI Model Reliability & Methodology":
    st.header("6. AI Model Reliability & Methodology Audit")
    st.markdown(
        '<div class="guide"><b>Why Chronological Testing Matters:</b> Forecasting models must be tested strictly on future time windows they have never seen. '
        'All models were trained exclusively on past transitions (<b>1995–2015, 932 observations</b>), validated on <b>2015–2020 (233 economies)</b>, '
        'and evaluated out-of-sample on <b>2020–2024 (233 economies)</b> with zero future data leakage.</div>',
        unsafe_allow_html=True,
    )

    with st.expander("📘 Understanding the Evaluation Metrics", expanded=True):
        st.markdown("\n".join([
            "- **MAE (Mean Absolute Error):** Average difference between predicted and actual yearly growth rates, in percentage points per year (*lower is better*).",
            "- **RMSE (Root Mean Squared Error):** Similar to MAE, but penalizes large forecast misses more heavily (*lower is better*).",
            "- **R² (Explained Variance Score):** Measures how much better the model performs than simply guessing the historical global average (*positive values beat the average*).",
            "- **Accuracy & Macro-F1:** Accuracy is the percentage of countries placed in the right growth category; Macro-F1 ensures balanced performance across all three categories.",
        ]))

    mt1, mt2, mt3, mt4, mt5 = st.tabs(["📉 Regression Benchmark", "🎯 Classification & Matrix", "🔎 Error & Outliers", "🧠 Key Model Drivers", "⚠️ Scope & Limitations"])

    with mt1:
        with st.container(border=True):
            head(
                "Forecast Error Comparison Across 7 Models (Validation RMSE)",
                "Compares the selected Random Forest Regressor against three statistical benchmarks and three competing machine learning algorithms. Shorter bars indicate lower error.",
            )
            show_chart(fig_hbar(D["reg_comp"].sort_values("Val_RMSE"), "Val_RMSE", "Model", "Validation Error RMSE (percentage points/yr, Lower Is Better)", P["royal"], sc=1.0, sfx=" pp/yr", h=390))
            reg_tbl = D["reg_comp"].rename(columns={
                "Val_MAE": "Val MAE (2015–20)",
                "Val_RMSE": "Val RMSE (2015–20)",
                "Val_R2": "Val R²",
                "Test_MAE": "Test MAE (2020–24)",
                "Test_RMSE": "Test RMSE (2020–24)",
                "Test_R2": "Test R²",
            })
            st.dataframe(reg_tbl, use_container_width=True, hide_index=True)

    with mt2:
        with st.container(border=True):
            head("3-Category Growth Regime Classification Benchmark", "Evaluates how accurately each model separates Low (<1%/yr), Moderate (1–3%/yr), and High (>3%/yr) growth.")
            clf_tbl = D["clf_comp"].rename(columns={
                "Val_Accuracy": "Val Accuracy (2015–20)",
                "Val_MacroF1": "Val Macro-F1",
                "Test_Accuracy": "Test Accuracy (2020–24)",
                "Test_MacroF1": "Test Macro-F1",
            })
            st.dataframe(clf_tbl, use_container_width=True, hide_index=True)
        plot_card(
            "Validation Confusion Matrix (2015–2020 Holdout, 233 Economies)",
            "Rows show what actually occurred; columns show what the Random Forest Classifier predicted. Numbers along the dark diagonal represent exact matches.",
            fig_cm(D["val_cm"]),
        )

    with mt3:
        so_m = st.radio("Select Evaluation Window", ["All Holdout Periods Combined", "Validation Window (2015–2020)", "Final Test Window (2020–2024)"], horizontal=True)
        plot_card(
            "Actual vs. Predicted Growth Rates (Out-of-Sample Holdout)",
            "Each point represents one country. Points near the red dashed diagonal line are accurate predictions; distant points reflect sudden geopolitical crises.",
            fig_avp(D["holdout"], so_m),
        )
        plot_card(
            "Prediction Difference (Residual) Distribution",
            "Centered tightly near 0.0 percentage points per year confirms that the model has no systematic upward or downward bias.",
            fig_resid(D["holdout"], so_m),
        )
        with st.container(border=True):
            head("Top 10 Geopolitical Crisis Outliers", "Economies where sudden wars or humanitarian emergencies caused migration spikes far outside historical demographic patterns.")
            se = D["holdout"] if so_m.startswith("All") else D["holdout"][D["holdout"]["split_clean"] == so_m]
            te = se.reindex(se["residual"].abs().sort_values(ascending=False).index).head(10)
            st.dataframe(
                pd.DataFrame({
                    "Country": te["entity_name"],
                    "Evaluation Window": te["split_clean"],
                    "Actual Growth": te["target_next_annualized_growth_pct"].map(lambda x: f"{x:+.2f}% / yr"),
                    "Predicted Growth": te["predicted_growth_pct"].map(lambda x: f"{x:+.2f}% / yr"),
                    "Difference": te["residual"].map(lambda x: f"{x:+.2f} pp"),
                }),
                use_container_width=True,
                hide_index=True,
            )

    with mt4:
        fi = D["feat_imp"].copy()
        fi["Pct"] = fi["Importance"] * 100
        plot_card(
            "Random Forest Feature Importance Weights",
            "Shows the relative weight each input factor contributes to predictions across all 200 decision trees.",
            fig_hbar(fi, "Pct", "Feature_Label", "Model Decision Weight (%)", P["indigo"], sc=1.0, sfx="%", dec=1, h=430),
            "<b>Key Takeaway:</b> Prior immigrant growth momentum (<b>51.7%</b>) is the primary predictor, followed by host population growth (<b>9.5%</b>) and citizen emigration momentum (<b>8.6%</b>).",
        )

    with mt5:
        with st.container(border=True):
            head("Scientific Scope, Data Notes & Small-Sample Audit", "Documents important methodological boundaries for researchers and policy readers.")
            st.markdown("\n".join([
                f"1. **UN DESA 2024 Post-2020 Extrapolation:** {D['meta']['un_2024_extrapolation_note']}",
                "2. **Why Macroeconomic Series Are Used for Analysis Rather Than Forecasting:** Training regression models solely on the 17 focus countries yields only 68 training rows, causing severe overfitting (negative Validation R² below). Training on all 233 economies (932 rows) produces stable out-of-sample generalization.",
                "3. **Unpredictable Exogenous Crises:** Sudden conflicts and refugee emergencies cannot be anticipated purely from prior demographic trends.",
                "4. **Resident Stock vs. Annual Flow:** UN DESA reports mid-year resident migrant stocks rather than yearly border crossings.",
            ]))
            st.dataframe(D["f17_diag"], use_container_width=True, hide_index=True)