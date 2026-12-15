import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

D_DIR = Path(__file__).resolve().parent
if str(D_DIR) not in sys.path:
    sys.path.insert(0, str(D_DIR))

from utils.data_loader import FEAT_LABELS, ML_FEATURES, explain_corr, fmt, load_all_datasets, load_models
from utils.charts import (
    P, fig_avp, fig_cm, fig_corr, fig_forecast, fig_global_dual, fig_hbar, fig_line,
    fig_map, fig_multi, fig_regions, fig_resid, fig_sankey, fig_scatter, fig_two, fig_wealth,
)

st.set_page_config(page_title="Global Migration Intelligence", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    "<style>.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1220px;}"
    ".hero{background:linear-gradient(125deg,#0F172A,#1E3A8A 60%,#2563EB);padding:1.4rem 2rem;border-radius:14px;color:#FFF;margin-bottom:1.2rem;}"
    ".hero h1{margin:0;font-size:1.75rem;color:#FFF;}.hero p{margin:0.35rem 0 0;font-size:0.95rem;color:#DBEAFE;}"
    "div[data-testid='stMetric']{background:#FFF;border:1px solid #E2E8F0;border-radius:12px;padding:0.9rem 1.05rem;}"
    ".guide{background:#F8FAFC;border:1px solid #E2E8F0;border-left:4px solid #2563EB;border-radius:8px;padding:0.85rem 1.1rem;margin:0.3rem 0 1rem;color:#334155;font-size:0.93rem;line-height:1.5;}"
    ".find{background:#F0FDF4;border:1px solid #BBF7D0;border-left:4px solid #059669;border-radius:8px;padding:0.85rem 1.1rem;margin:0.7rem 0 0.3rem;color:#1E293B;font-size:0.92rem;line-height:1.5;}"
    ".warn{background:#FFFBEB;border:1px solid #FDE68A;border-left:4px solid #D97706;border-radius:8px;padding:0.85rem 1.1rem;margin:0.3rem 0 1rem;color:#1E293B;font-size:0.92rem;}"
    ".ct{font-size:1.12rem;font-weight:700;color:#0F172A;margin-bottom:0.2rem;}"
    ".cs{font-size:0.9rem;color:#475569;margin-bottom:0.8rem;line-height:1.45;}</style>",
    unsafe_allow_html=True,
)


def head(t, p):
    st.markdown(f'<div class="ct">{t}</div><div class="cs"><b>What this analysis does:</b> {p}</div>', unsafe_allow_html=True)


def plot_card(title, desc, fig, note=""):
    with st.container(border=True):
        head(title, desc)
        st.plotly_chart(fig, use_container_width=True)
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
    st.caption("Demographic, Economic & ML Platform")
    st.divider()
    page = st.radio("Analytical Workspace", [
        "1. Global Overview", "2. Country Deep-Dive", "3. Bilateral Corridors",
        "4. Economic Drivers & Remittances", "5. 2024–2029 ML Predictor", "6. Model Validation & Audit",
    ])
    st.divider()
    with st.expander(" Keywords", expanded=True):
        st.markdown("\n".join([
            "- **Immigrant Stock:** Foreign-born people living *in* a country.",
            "- **Diaspora Stock:** Native citizens living *abroad*.",
            "- **Stock vs. Flow:** Resident snapshot, not annual border crossings.",
            "- **Annualized Growth:** Fair per-year growth pace.",
        ]))
    st.divider()
    st.caption("Sources: UN DESA (1990–2024) • World Bank WDI • KNOMAD")

st.markdown('<div class="hero"><h1>Global Migration Pattern Intelligence & Predictive Analytics</h1><p>233 Economies • 9,348 Bilateral Corridors • Socioeconomic Drivers • Validated 2024–2029 Forecasts</p></div>', unsafe_allow_html=True)

if page == "1. Global Overview":
    st.header("1. Global Migration Overview")
    st.markdown('<div class="guide"><b>Purpose:</b> Inspect global migration across 233 economies (1990–2024). Move the year slider to update KPIs, maps, rankings, and wealth tiers.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        yr = st.select_slider("Select Reference Year", options=sorted(g233["year"].unique()), value=2024)
    w, w90 = agg[(agg["m49_code"] == 900) & (agg["year"] == yr)].iloc[0], agg[(agg["m49_code"] == 900) & (agg["year"] == 1990)].iloc[0]
    dy = g233[g233["year"] == yr]
    td, to = dy.nlargest(1, "dest_migrant_stock_total").iloc[0], dy.nlargest(1, "orig_migrant_stock_total").iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Global Migrants ({yr})", f"{w['dest_migrant_stock_total']/1e6:,.2f}M", f"+{(w['dest_migrant_stock_total']-w90['dest_migrant_stock_total'])/1e6:,.1f}M vs 1990" if yr > 1990 else "Baseline")
    k2.metric("World Pop Share", f"{w['migrant_pct_pop_total']:.2f}%", f"{w['migrant_pct_pop_total']-w90['migrant_pct_pop_total']:+.2f} pp" if yr > 1990 else "Baseline")
    k3.metric("Top Host Country", td["entity_name"][:18], f"{td['dest_migrant_stock_total']/1e6:,.2f}M hosted")
    k4.metric("Largest Diaspora", to["entity_name"][:18], f"{to['orig_migrant_stock_total']/1e6:,.2f}M abroad")

    t1, t2, t3, t4 = st.tabs(["🗺️ World Map", "📈 34-Year Trends", "🏆 Rankings & Movers", "💰 Wealth Tiers"])
    with t1:
        with st.container(border=True):
            head(f"Interactive World Map ({yr})", "Colors every country by the indicator you pick below. Hover over any country for exact resident and diaspora counts.")
            ly = {"Immigrants Living Here (Total)": ("dest_migrant_stock_total", "Immigrants Here", "Blues"),
                  "Diaspora Living Abroad (Total)": ("orig_migrant_stock_total", "Diaspora Abroad", "Oranges"),
                  "Immigrants as % of Population": ("migrant_pct_pop_total", "Immigrants (% Pop)", "Teal"),
                  "Net Balance (Host minus Origin)": ("net_migrant_balance", "Net Balance", "RdBu"),
                  "Female Share of Immigrants (%)": ("dest_female_pct", "Female Share (%)", "Purples")}
            c, l, sc = ly[st.selectbox("Choose Map Indicator", list(ly))]
            st.plotly_chart(fig_map(dy, c, l, sc), use_container_width=True)
            t3_df = dy.dropna(subset=[c]).nlargest(3, c)
            st.markdown('<div class="find"><b>Top 3 Countries:</b> ' + " • ".join([f"<b>{r['entity_name']}</b> ({fmt(r[c]) if 'total' in c or 'balance' in c else f'{r[c]:.1f}%'})" for _, r in t3_df.iterrows()]) + '</div>', unsafe_allow_html=True)
    with t2:
        plot_card("Global Migrant Stock & World Population Share (1990–2024)", "Tracks total migrants (blue bars) alongside share of world population (red line).", fig_global_dual(agg),
                  "<b>Finding:</b> World migrant stock rose <b>+97.5%</b> from 153.92M (1990) to 304.02M (2024), lifting global share from 2.89% to 3.72%.")
        plot_card("UN SDG Regional Trends (1990–2024)", "Shows how international migrant stock is distributed across major world regions over 34 years.", fig_regions(agg))
    with t3:
        with st.container(border=True):
            head(f"Global Country Rankings ({yr})", "Compare largest hosts, largest diasporas, highest immigrant population shares, or fastest growers.")
            rm = st.radio("Ranking View", ["Top 15 Host Countries", "Top 15 Origin Countries", "Top 15 by Immigrant % of Pop (Pop ≥ 500K)", "Fastest-Growing vs. Declining Hosts"])
            if rm == "Top 15 Host Countries":
                st.plotly_chart(fig_hbar(dy.nlargest(15, "dest_migrant_stock_total"), "dest_migrant_stock_total", "entity_name", "Immigrant Stock (Millions)", P["teal"], h=510), use_container_width=True)
            elif rm == "Top 15 Origin Countries":
                st.plotly_chart(fig_hbar(dy.nlargest(15, "orig_migrant_stock_total"), "orig_migrant_stock_total", "entity_name", "Diaspora Abroad (Millions)", P["amber"], h=510), use_container_width=True)
            elif rm.startswith("Top 15 by"):
                st.plotly_chart(fig_hbar(dy[dy["un_pop_total"] >= 500_000].nlargest(15, "migrant_pct_pop_total"), "migrant_pct_pop_total", "entity_name", "Immigrants (% of Population)", P["blue"], sc=1.0, sfx="%", dec=1, h=510), use_container_width=True)
                st.markdown('<div class="find"><b>Volume vs. Share:</b> USA leads in total volume (52.38M), but Gulf states lead in share—Qatar (76.7%), UAE (74.0%), Kuwait (67.3%).</div>', unsafe_allow_html=True)
            elif yr == 1990:
                st.info("Select 1995 or later above to view period growth rates.")
            else:
                vg = dy[dy["dest_migrant_stock_total"] >= 100_000].dropna(subset=["dest_annualized_growth_pct"])
                mx = pd.concat([vg.nlargest(8, "dest_annualized_growth_pct"), vg.nsmallest(7, "dest_annualized_growth_pct")]).sort_values("dest_annualized_growth_pct", ascending=False)
                st.plotly_chart(fig_hbar(mx, "dest_annualized_growth_pct", "entity_name", "Annualized Growth (%/yr)", P["emerald"], sc=1.0, sfx="%/yr", h=510, signed=True), use_container_width=True)
    with t4:
        hi = float(agg[(agg["year"] == yr) & (agg["m49_code"] == 1503)]["dest_migrant_stock_total"].iloc[0])
        plot_card(f"Migrant Concentration by Country Income Level ({yr})", "Groups all 233 economies into official income tiers to reveal wealth concentration.",
                  fig_wealth(agg, yr), f"<b>Wealth Concentration:</b> High-Income Countries alone host <b>{hi/1e6:,.1f}M migrants ({hi/float(w['dest_migrant_stock_total'])*100:.1f}% of the world)</b> in {yr}.")

elif page == "2. Country Deep-Dive":
    st.header("2. Country Deep-Dive Explorer")
    st.markdown('<div class="guide"><b>Purpose:</b> Pick any of the 233 economies for an automated dossier—global ranks, immigration vs. diaspora history, top bilateral partners, and economy.</div>', unsafe_allow_html=True)
    cs = sorted(g233["entity_name"].unique())
    with st.container(border=True):
        sc = st.selectbox("Select Country", cs, index=cs.index("India"))
    dc = g233[g233["entity_name"] == sc].sort_values("year")
    c90, c24 = dc[dc["year"] == 1990].iloc[0], dc[dc["year"] == 2024].iloc[0]
    g24 = g233[g233["year"] == 2024].copy()
    g24["dr"], g24["or"] = g24["dest_migrant_stock_total"].rank(ascending=False, method="min").astype(int), g24["orig_migrant_stock_total"].rank(ascending=False, method="min").astype(int)
    rr = g24[g24["entity_name"] == sc].iloc[0]
    role = "Net Host" if c24["net_migrant_balance"] > 0 else "Net Origin"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Immigrants Here (2024)", fmt(c24["dest_migrant_stock_total"]), f"Rank #{rr['dr']} of 233")
    k2.metric("Diaspora Abroad (2024)", fmt(c24["orig_migrant_stock_total"]), f"Rank #{rr['or']} of 233")
    k3.metric("Net Balance (2024)", f"{c24['net_migrant_balance']/1e6:+.2f}M", role)
    k4.metric("Immigrants (% Pop)", f"{c24['migrant_pct_pop_total']:.2f}%", f"Female: {c24['dest_female_pct']:.1f}%")
    dm = c24["dest_migrant_stock_total"] / c90["dest_migrant_stock_total"] if c90["dest_migrant_stock_total"] > 0 else 0
    om = c24["orig_migrant_stock_total"] / c90["orig_migrant_stock_total"] if c90["orig_migrant_stock_total"] > 0 else 0
    st.markdown(f'<div class="find"><b>Executive Dossier ({sc}):</b> <b>{role} Economy</b> in 2024—hosting <b>{c24["dest_migrant_stock_total"]:,.0f}</b> immigrants ({dm:.2f}× 1990) while <b>{c24["orig_migrant_stock_total"]:,.0f}</b> citizens live abroad ({om:.2f}× 1990).</div>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["📊 Stock & Gender", "🧭 Top Bilateral Partners", "💼 Economy & Remittances", "⚖️ Compare Countries"])
    with t1:
        plot_card(f"{sc}: Immigrants Here vs. Diaspora Abroad (1990–2024)", "Compares foreign-born residents inside the country (teal) against citizens abroad (amber).",
                  fig_two(dc, "year", "dest_migrant_stock_total", "Immigrants Here", P["teal"], "orig_migrant_stock_total", "Diaspora Abroad", P["amber"], "Migrants (Millions)"))
        plot_card(f"{sc}: Gender Breakdown of Immigrants (1990–2024)", "Reveals male-heavy labor immigration vs. gender-balanced family migration.",
                  fig_two(dc, "year", "dest_migrant_stock_male", "Male Immigrants", "#3B82F6", "dest_migrant_stock_female", "Female Immigrants", "#EC4899", "Immigrants (Millions)", bar=True))
    with t2:
        b24 = bilat[bilat["year"] == 2024]
        op = b24[b24["orig_name"] == sc].dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")
        ip = b24[b24["dest_name"] == sc].dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")
        if len(op):
            plot_card(f"Where Do Citizens of {sc} Live? (Top 10 Hosts, 2024)", f"Ranks top host nations for migrants born in {sc}.", fig_hbar(op, "migrant_stock", "dest_name", "Migrant Stock (Millions)", P["amber"], h=420))
        if len(ip):
            plot_card(f"Where Do Immigrants in {sc} Come From? (Top 10 Origins, 2024)", f"Ranks top birthplaces of foreign-born residents in {sc}.", fig_hbar(ip, "migrant_stock", "orig_name", "Migrant Stock (Millions)", P["teal"], h=420))
    with t3:
        if pd.notna(c24["iso3"]):
            da = f17_a[f17_a["iso3"] == c24["iso3"]].sort_values("year")
            a24 = da[da["year"] == 2024].iloc[0]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("GDP/Capita (2024)", f"${a24['gdp_per_capita_usd']:,.0f}")
            e2.metric("Unemployment (2024)", f"{a24['unemployment_pct']:.2f}%")
            e3.metric("Inward Remit (2024)", f"${a24['remit_inward_usd_m']/1e3:,.2f}B" if pd.notna(a24["remit_inward_usd_m"]) else "Unreported")
            e4.metric("Outward Remit (2024)", f"${a24['remit_outward_usd_m']/1e3:,.2f}B" if pd.notna(a24["remit_outward_usd_m"]) else "Unreported")
            with st.container(border=True):
                head(f"{sc}: Annual Economic Indicators (1990–2024)", "Inspect annual World Bank WDI macroeconomic trends alongside migration.")
                mo = {"GDP per Capita (US$)": ("gdp_per_capita_usd", "US$", P["blue"]), "GDP Growth (%)": ("gdp_growth_pct", "%", P["teal"]), "Unemployment (%)": ("unemployment_pct", "%", P["coral"]), "Remittances (% GDP)": ("remittances_pct_gdp", "% GDP", P["emerald"])}
                col, lbl, clr = mo[st.selectbox("Select Macro Indicator", list(mo))]
                if da[col].notna().any():
                    st.plotly_chart(fig_line(da, "year", col, lbl, clr), use_container_width=True)
                else:
                    st.warning("Indicator not reported by World Bank for this country.")
            plot_card(f"{sc}: Inward vs. Outward Remittances (2000–2024)", "Compares remittances sent home by diaspora (green) vs. sent abroad by foreign workers (amber).",
                      fig_two(da[da["year"] >= 2000], "year", "remit_inward_usd_m", "Inward Received ($B)", P["emerald"], "remit_outward_usd_m", "Outward Sent ($B)", P["amber"], "US$ Billions", div=1e3))
        else:
            st.info("Annual World Bank & KNOMAD series are integrated for our 17 Focus Economies (India, USA, UAE, Saudi Arabia, UK, Germany, France, Canada, Australia, China, Philippines, Pakistan, Bangladesh, Mexico, Nigeria, Egypt, South Africa).")
    with t4:
        with st.container(border=True):
            head("Multi-Country Comparison (1990–2024)", "Overlay up to 6 countries on one chart to compare migration scale or growth.")
            pk = st.multiselect("Select Countries (Max 6)", cs, default=[x for x in ["India", "United States of America", "United Arab Emirates", "Germany"] if x in cs], max_selections=6)
            cm = {"Immigrants Here": "dest_migrant_stock_total", "Diaspora Abroad": "orig_migrant_stock_total", "Immigrants (% Pop)": "migrant_pct_pop_total", "Annualized Growth (%/yr)": "dest_annualized_growth_pct"}
            cl = st.selectbox("Comparison Indicator", list(cm))
            if pk:
                st.plotly_chart(fig_multi(g233[g233["entity_name"].isin(pk)], cm[cl], cl), use_container_width=True)

elif page == "3. Bilateral Corridors":
    st.header("3. Bilateral Migration Corridor Explorer")
    st.markdown('<div class="guide"><b>Purpose:</b> Inspect direct country-to-country corridors across <b>9,348 active pairs</b>—view 34-year growth, check reverse-direction asymmetry, and explore networks.</div>', unsafe_allow_html=True)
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
        ar = (np.log(s24/s90)/34.0)*100 if (pd.notna(s90) and s90 > 0 and s24 > 0) else np.nan
        pd_s = (s24/float(d24.iloc[0])*100) if len(d24) and float(d24.iloc[0]) > 0 else np.nan
        po_s = (s24/float(o24.iloc[0])*100) if len(o24) and float(o24.iloc[0]) > 0 else np.nan
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("1990 Stock", fmt(s90))
        m2.metric("2024 Stock", fmt(s24), f"{ar:+.2f}%/yr (34-yr pace)" if pd.notna(ar) else "")
        m3.metric(f"Share of {sd[:13]} Hosts", f"{pd_s:.1f}%" if pd.notna(pd_s) else "N/A", f"{po_s:.1f}% of {so[:11]} diaspora" if pd.notna(po_s) else "")
        m4.metric("Reverse Corridor (2024)", fmt(rv24), f"{sd[:10]} → {so[:10]}")
    else:
        st.warning(f"No recorded UN DESA bilateral stock for **{so} → {sd}**.")

    bt1, bt2, bt3 = st.tabs(["📈 Corridor History", "🕸️ Network Diagram (Sankey)", "🚀 Fastest Major Corridors"])
    with bt1:
        if len(pr) and pr["migrant_stock"].notna().any():
            plot_card(f"Corridor Trajectory: {so} → {sd} (1990–2024)", f"Tracks people born in {so} living in {sd} at each mid-year benchmark.", fig_line(pr, "year", "migrant_stock", f"People from {so} in {sd}", P["royal"], labels=True))
    with bt2:
        with st.container(border=True):
            head("Bilateral Network Diagram (Top 10 Corridors, 2024)", "Amber left nodes = Origin countries; teal right nodes = Host countries; band width = migrant stock.")
            ns = st.radio("Network Scope", ["Top 10 Global Corridors", f"Top 10 Destinations for {so}", f"Top 10 Origins in {sd}"], horizontal=True)
            b24 = bilat[bilat["year"] == 2024]
            sb = b24 if ns.startswith("Top 10 Global") else (b24[b24["orig_name"] == so] if "Destinations" in ns else b24[b24["dest_name"] == sd])
            st.plotly_chart(fig_sankey(sb, 10), use_container_width=True)
            tb = sb.dropna(subset=["migrant_stock"]).nlargest(10, "migrant_stock")[["orig_name", "dest_name", "migrant_stock"]].copy()
            tb["migrant_stock"] = tb["migrant_stock"].map(lambda x: f"{x:,.0f}")
            tb.columns = ["Origin", "Destination", "2024 Stock"]
            st.dataframe(tb, use_container_width=True, hide_index=True)
    with bt3:
        b90 = bilat[bilat["year"] == 1990][["orig_m49", "dest_m49", "migrant_stock"]].rename(columns={"migrant_stock": "s90"})
        bm = bilat[bilat["year"] == 2024].merge(b90, on=["orig_m49", "dest_m49"])
        mj = bm[(bm["migrant_stock"] >= 500_000) & (bm["s90"] >= 25_000)].copy()
        mj["g"], mj["pair"] = (np.log(mj["migrant_stock"]/mj["s90"])/34.0)*100, mj["orig_name"] + " → " + mj["dest_name"]
        plot_card("Fastest-Growing Major Global Corridors (1990 → 2024)", "Ranks major corridors (≥500K migrants in 2024 and ≥25K in 1990) by 34-year annualized growth.",
                  fig_hbar(mj.nlargest(12, "g"), "g", "pair", "34-Yr Annualized Growth (%/yr)", P["royal"], sc=1.0, sfx="%/yr", h=480))

elif page == "4. Economic Drivers & Remittances":
    st.header("4. Economic Drivers & Remittance Analysis")
    st.markdown('<div class="guide"><b>Purpose:</b> Test how national income, unemployment, GDP growth, and remittances correlate with migration across our 17 Focus Economies.</div><div class="warn"><b>Rule:</b> Correlation shows whether variables move together—<b>association, not direct causation</b>.</div>', unsafe_allow_html=True)
    dt1, dt2, dt3 = st.tabs(["🔍 Relationship Explorer", "🧮 Correlation Matrix & Audit", "💸 Remittance Rankings (2024)"])
    with dt1:
        with st.container(border=True):
            head("Test Any Economic vs. Migration Relationship", "Pick two indicators to inspect the scatter plot, trendline, and automatic plain-English statistical verdict.")
            rels = {"Wealth (GDP/Capita) vs. Immigrant % of Pop": ("gdp_per_capita_usd", "migrant_pct_pop_total", "GDP/Capita (US$, Log)", "Immigrants (% Pop)", True),
                    "Diaspora Abroad vs. Inward Remittances ($M)": ("orig_migrant_stock_total", "remit_inward_usd_m", "Diaspora Abroad", "Inward Remittances ($M)", False),
                    "Immigrants Hosted vs. Outward Remittances ($M)": ("dest_migrant_stock_total", "remit_outward_usd_m", "Immigrants Hosted", "Outward Remittances ($M)", False),
                    "Emigration Rate (% Pop) vs. Remittances (% GDP)": ("emigration_pct_pop", "remittances_pct_gdp", "Emigrant Diaspora (% Pop)", "Remittances (% GDP)", False),
                    "5-Yr Avg Unemployment (%) vs. Immigrant Growth": ("unemployment_pct_5yr_avg", "dest_annualized_growth_pct", "5-Yr Avg Unemployment (%)", "Immigrant Growth (%/yr)", False),
                    "5-Yr Avg GDP Growth (%) vs. Immigrant Growth": ("gdp_growth_pct_5yr_avg", "dest_annualized_growth_pct", "5-Yr Avg GDP Growth (%)", "Immigrant Growth (%/yr)", False)}
            c1, c2 = st.columns([1.4, 1.0])
            sr = c1.selectbox("Select Indicator Pair", list(rels))
            so = c2.radio("Scope", ["All 8 Years (1990–2024)", "2024 Only (17 Countries)"], horizontal=True)
            xc, yc, xl, yl, lg = rels[sr]
            fs, st_r = fig_scatter(f17 if so.startswith("All") else f17[f17["year"] == 2024], xc, yc, xl, yl, log_x=lg)
            st.plotly_chart(fs, use_container_width=True)
            a, b, c = st.columns(3)
            a.metric("Observations (N)", st_r["n"]); b.metric("Pearson r", f"{st_r['r']:+.3f}", f"p = {st_r['rp']:.4f}"); c.metric("Spearman ρ", f"{st_r['rho']:+.3f}", f"p = {st_r['rhop']:.4f}")
            vt, vx = explain_corr(st_r["rho"], st_r["rhop"])
            st.markdown(f'<div class="find"><b>Plain-English Verdict — {vt}:</b> {vx}</div>', unsafe_allow_html=True)
    with dt2:
        plot_card("9×9 Spearman Rank Correlation Matrix (Focus-17)", "Dark blue (+1.0) = rise strongly together; dark red (-1.0) = opposite directions; white (0) = no link.", fig_corr(f17))
        with st.container(border=True):
            head("8-Hypothesis Statistical Audit Table", "Pearson and Spearman test outcomes across all core migration-economy hypotheses.")
            ad = D["corr"].copy()
            ad["Verdict"] = [explain_corr(r["Spearman_rho"], r["Spearman_p"])[0] for _, r in ad.iterrows()]
            st.dataframe(ad, use_container_width=True, hide_index=True)
    with dt3:
        f24 = f17[f17["year"] == 2024]
        plot_card("Inward Remittances Received (2024, US$ Billions)", "Total personal remittances received by each Focus-17 economy from its diaspora.",
                  fig_hbar(f24.dropna(subset=["remit_inward_usd_m"]).sort_values("remit_inward_usd_m", ascending=False), "remit_inward_usd_m", "country_std", "US$ Billions", P["emerald"], sc=1e3, sfx="B", h=480))
        plot_card("Outward Remittances Sent Abroad (2024, US$ Billions)", "Total personal remittances sent abroad by migrant workers living in major host countries.",
                  fig_hbar(f24.dropna(subset=["remit_outward_usd_m"]).sort_values("remit_outward_usd_m", ascending=False), "remit_outward_usd_m", "country_std", "US$ Billions", P["amber"], sc=1e3, sfx="B", h=480))

elif page == "5. 2024–2029 ML Predictor":
    st.header("5. 2024–2029 Machine Learning Growth Predictor")
    st.markdown('<div class="guide"><b>Purpose:</b> View 5-year immigrant-stock projections from our validated Random Forest models (1,398 global transitions) and test What-If scenarios cleanly.</div>', unsafe_allow_html=True)
    proj = D["proj"]
    pl = sorted(proj["entity_name"].unique())
    with st.container(border=True):
        sp = st.selectbox("Step 1: Select Country to Forecast (233 Economies)", pl, index=pl.index("India"))
    rp = proj[proj["entity_name"] == sp].iloc[0]
    hc = g233[g233["entity_name"] == sp].sort_values("year")
    g24r = g233[(g233["entity_name"] == sp) & (g233["year"] == 2024)].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2024 Stock", fmt(rp["dest_migrant_stock_total"]))
    k2.metric("2024–29 Forecast", f"{rp['pred_annualized_growth_2024_2029_pct']:+.2f}%/yr", f"Prior: {rp['dest_annualized_growth_pct']:+.2f}%/yr")
    k3.metric("Predicted Regime", rp["pred_regime_2024_2029"].split(" (")[0])
    k4.metric("Projected 2029 Stock", fmt(rp["projected_stock_2029"]), f"{rp['projected_stock_2029']-rp['dest_migrant_stock_total']:+,.0f}")

    pt1, pt2, pt3 = st.tabs(["🎯 Forecast & Driver Explanation", "🎛️ What-If Dimension Simulator", "🌐 Global 2029 Leaderboard"])
    with pt1:
        plot_card(f"{sp}: Observed History (1990–2024) & 2029 ML Forecast", "Solid blue = UN DESA history; dashed green = Random Forest 5-year projection.", fig_forecast(hc, float(rp["projected_stock_2029"])))
        pr_df = pd.DataFrame({"Regime": ["Low (<1%/yr)", "Moderate (1–3%/yr)", "High (>3%/yr)"], "Pct": [float(rp["prob_low"])*100, float(rp["prob_moderate"])*100, float(rp["prob_high"])*100]})
        plot_card(f"{sp}: Classifier Confidence Across Growth Regimes", "Confidence probabilities across Low (<1%/yr), Moderate (1–3%/yr), and High (>3%/yr) growth.", fig_hbar(pr_df, "Pct", "Regime", "Confidence (%)", P["blue"], sc=1.0, sfx="%", dec=1, h=250))
        with st.container(border=True):
            head(f"Why Did the Model Predict {rp['pred_annualized_growth_2024_2029_pct']:+.2f}%/yr for {sp}?", "Compares this country's 2024 inputs against global medians across all 233 economies.")
            ex = [{"Model Signal": FEAT_LABELS[f], f"{sp} (2024)": f"{g24r[f]:,.2f}" if pd.notna(g24r[f]) else "N/A", "Global Median": f"{D['g24_med'][f]:,.2f}",
                   "Position": "Above Median" if pd.notna(g24r[f]) and g24r[f] > D["g24_med"][f] else "Below / Near Median"} for f in ML_FEATURES[:7]]
            st.dataframe(pd.DataFrame(ex), use_container_width=True, hide_index=True)
    with pt2:
        with st.container(border=True):
            head(f"Step 2: Adjust Scenario Dimensions for {sp}", "Move any slider below to simulate demographic changes; results update live in the card beneath.")
            if st.button("🔄 Reset Sliders to 2024 Actuals"):
                st.session_state.sv += 1
            rk = f"{sp}_{st.session_state.sv}"
            sl, sr = st.columns(2, gap="large")
            with sl:
                sdg = st.slider("Recent Immigrant Growth (%/yr)", -10.0, 20.0, float(np.clip(g24r["dest_annualized_growth_pct"], -10, 20)), 0.1, key=f"a{rk}")
                spg = st.slider("Host Population Growth (%/yr)", -3.0, 8.0, float(np.clip(g24r["pop_annualized_growth_pct"], -3, 8)), 0.1, key=f"b{rk}")
                sog = st.slider("Diaspora Growth Rate (%/yr)", -10.0, 20.0, float(np.clip(g24r["orig_annualized_growth_pct"], -10, 20)), 0.1, key=f"c{rk}")
            with sr:
                smp = st.slider("Immigrants (% of Population)", 0.1, 80.0, float(np.clip(g24r["migrant_pct_pop_total"], 0.1, 80)), 0.2, key=f"d{rk}")
                ssc = st.slider("Recent Immigrant Share Shift (pp)", -5.0, 10.0, float(np.clip(g24r["migrant_share_change_pp"], -5, 10)), 0.1, key=f"e{rk}")
                sfp = st.slider("Female Share of Immigrants (%)", 15.0, 65.0, float(np.clip(g24r["dest_female_pct"], 15, 65)), 0.5, key=f"f{rk}")
        si = pd.DataFrame([{"dest_annualized_growth_pct": sdg, "orig_annualized_growth_pct": sog, "pop_annualized_growth_pct": spg,
                            "log_dest_stock": float(g24r["log_dest_stock"]), "log_orig_stock": float(g24r["log_orig_stock"]), "log_un_pop": float(g24r["log_un_pop"]),
                            "migrant_pct_pop_total": smp, "migrant_share_change_pp": ssc, "dest_female_pct": sfp, "orig_to_dest_ratio": float(g24r["orig_to_dest_ratio"])}])
        sv_r, sv_c = float(reg_m.predict(si)[0]), str(clf_m.predict(si)[0])
        sv_29 = float(g24r["dest_migrant_stock_total"]) * np.exp((sv_r/100.0)*5.0)
        with st.container(border=True):
            head("Live Simulation Result vs. Baseline Forecast", "Orange dotted line = your custom What-If scenario compared against the green baseline forecast.")
            o1, o2, o3 = st.columns(3)
            o1.metric("Simulated Pace", f"{sv_r:+.2f}%/yr", f"{sv_r-float(rp['pred_annualized_growth_2024_2029_pct']):+.2f} pp vs base")
            o2.metric("Simulated Regime", sv_c.split(" (")[0], f"Base: {rp['pred_regime_2024_2029'].split(' (')[0]}")
            o3.metric("Simulated 2029 Stock", fmt(sv_29), f"{sv_29-float(rp['projected_stock_2029']):+,.0f}")
            st.plotly_chart(fig_forecast(hc, float(rp["projected_stock_2029"]), s29=sv_29), use_container_width=True)
    with pt3:
        with st.container(border=True):
            head("2024–2029 Global Forecast Leaderboard", "Compare projected 5-year trajectories across Focus-17 or all 233 economies.")
            fo = st.radio("Show Economies", ["Focus-17 Economies", "All 233 Countries"], horizontal=True)
            sd_p = (proj[proj["iso3"].notna()] if fo.startswith("Focus") else proj).sort_values("dest_migrant_stock_total", ascending=False)
            st.dataframe(pd.DataFrame({
                "Country": sd_p["entity_name"], "2024 Stock": sd_p["dest_migrant_stock_total"].map(lambda x: f"{x:,.0f}"),
                "2020–24 Pace": sd_p["dest_annualized_growth_pct"].map(lambda x: f"{x:+.2f}%/yr"),
                "2024–29 Forecast": sd_p["pred_annualized_growth_2024_2029_pct"].map(lambda x: f"{x:+.2f}%/yr"),
                "Regime": sd_p["pred_regime_2024_2029"], "Projected 2029": sd_p["projected_stock_2029"].map(lambda x: f"{x:,.0f}"),
            }), use_container_width=True, hide_index=True)

elif page == "6. Model Validation & Audit":
    st.header("6. Model Validation & Methodology Audit")
    st.markdown('<div class="guide"><b>Purpose:</b> Strict chronological validation with zero future leakage: Train 1995–2015 (932 rows) → Validation 2015–2020 (233 rows) → Test 2020–2024 (233 rows).</div>', unsafe_allow_html=True)
    with st.expander("📘 Plain-English Guide to ML Metrics", expanded=False):
        st.markdown("\n".join([
            "- **MAE / RMSE:** Average prediction miss in pp/yr (*lower is better*).",
            "- **R²:** Improvement over guessing the average (*above 0 beats the average*).",
            "- **Accuracy & Macro-F1:** % placed in the right growth category and balanced score across all 3 categories.",
        ]))
    mt1, mt2, mt3, mt4, mt5 = st.tabs(["📉 Regression Benchmark", "🎯 Classification & Matrix", "🔎 Error & Outliers", "🧠 Feature Drivers", "⚠️ Limitations"])
    with mt1:
        with st.container(border=True):
            head("Validation Error Comparison Across 7 Models (Lower RMSE Is Better)", "Compares our selected Random Forest Regressor against 3 baselines and 3 competing ML models.")
            st.plotly_chart(fig_hbar(D["reg_comp"].sort_values("Val_RMSE"), "Val_RMSE", "Model", "Validation RMSE (pp/yr, Lower Is Better)", P["royal"], sc=1.0, sfx=" pp/yr", h=390), use_container_width=True)
            st.dataframe(D["reg_comp"], use_container_width=True, hide_index=True)
    with mt2:
        with st.container(border=True):
            head("3-Class Growth Regime Classification Results", "Measures accuracy across Low (<1%/yr), Moderate (1–3%/yr), and High (>3%/yr) categories.")
            st.dataframe(D["clf_comp"], use_container_width=True, hide_index=True)
        plot_card("Validation Confusion Matrix (2015–2020 Holdout, N = 233)", "Rows = actual outcome; Columns = Random Forest prediction. Dark diagonal = exact matches.", fig_cm(D["val_cm"]))
    with mt3:
        so_m = st.radio("Holdout Window", ["All Holdout Periods Combined", "Validation (2015–2020)", "Test (2020–2024)"], horizontal=True)
        plot_card("Actual vs. Predicted Growth Rates", "Dots near the dashed red diagonal line are accurate predictions; distant points are crisis shocks.", fig_avp(D["holdout"], so_m))
        plot_card("Prediction Error (Residual) Distribution", "Centered near 0.0 pp/yr confirms unbiased predictions.", fig_resid(D["holdout"], so_m))
        with st.container(border=True):
            head("Top 10 Geopolitical Shock Outliers", "Countries where sudden conflicts drove migration far beyond historical demographic patterns.")
            se = D["holdout"] if so_m.startswith("All") else D["holdout"][D["holdout"]["split_clean"] == so_m]
            te = se.reindex(se["residual"].abs().sort_values(ascending=False).index).head(10)
            st.dataframe(pd.DataFrame({
                "Country": te["entity_name"], "Period": te["split_clean"],
                "Actual": te["target_next_annualized_growth_pct"].map(lambda x: f"{x:+.2f}%/yr"),
                "Predicted": te["predicted_growth_pct"].map(lambda x: f"{x:+.2f}%/yr"),
                "Error": te["residual"].map(lambda x: f"{x:+.2f} pp"),
            }), use_container_width=True, hide_index=True)
    with mt4:
        fi = D["feat_imp"].copy()
        fi["Pct"] = fi["Importance"] * 100
        plot_card("Random Forest Feature Importances", "Relative contribution of each input variable across all 200 decision trees.",
                  fig_hbar(fi, "Pct", "Feature_Label", "Decision Weight (%)", P["indigo"], sc=1.0, sfx="%", dec=1, h=430),
                  "<b>Interpretation:</b> Prior immigrant momentum (<b>51.7%</b>) is the top driver, followed by host population growth (<b>9.5%</b>) and diaspora growth (<b>8.6%</b>).")
    with mt5:
        with st.container(border=True):
            head("Scientific Limitations & Focus-17 Overfitting Proof", "Documents dataset boundaries and why Focus-17 (68 training rows) powers EDA while Global-233 powers ML.")
            st.markdown("\n".join([
                f"1. **UN DESA 2024 Extrapolation:** {D['meta']['un_2024_extrapolation_note']}",
                "2. **Focus-17 Small-Sample Overfitting:** Training ML on only 17 countries (68 rows) yields negative Validation R² (table below).",
                "3. **Unpredictable Crises:** Wars and humanitarian shocks cannot be predicted from past demographic trends alone.",
                "4. **Stock vs. Flow:** UN DESA measures mid-year resident stocks, not annual border crossings.",
            ]))
            st.dataframe(D["f17_diag"], use_container_width=True, hide_index=True)