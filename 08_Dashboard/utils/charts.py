import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

P = {
    "royal": "#1D4ED8",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "indigo": "#4F46E5",
    "emerald": "#059669",
    "slate": "#64748B",
}

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "scrollZoom": True,
    "doubleClick": "reset",
    "responsive": True,
}


def _base(fig, h=440, leg=True, l=16, r=16, t=16, b=95):
    fig.update_layout(
        template="plotly_white",
        height=h,
        autosize=True,
        dragmode="zoom",
        margin=dict(l=l, r=r, t=t, b=b),
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=12, color="#1E293B"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=leg,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5),
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#FFFFFF"),
    )
    fig.update_xaxes(automargin=True, showgrid=False, linecolor="#CBD5E1", fixedrange=False)
    fig.update_yaxes(automargin=True, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1", fixedrange=False)
    return fig


def fig_map(df, col, lbl, scale="Blues"):
    clean_df = df.copy()
    clean_df["entity_name"] = clean_df["entity_name"].fillna("Unknown").astype(str)
    clean_df["plotly_country"] = clean_df["plotly_country"].fillna("Unknown").astype(str)
    fig = px.choropleth(
        clean_df,
        locations="plotly_country",
        locationmode="country names",
        color=col,
        hover_name="entity_name",
        hover_data={
            "plotly_country": False,
            "dest_migrant_stock_total": ":,.0f",
            "orig_migrant_stock_total": ":,.0f",
            "migrant_pct_pop_total": ":.2f",
        },
        color_continuous_scale=scale,
        labels={
            "dest_migrant_stock_total": "Immigrants Residing Here",
            "orig_migrant_stock_total": "Citizens Living Abroad",
            "migrant_pct_pop_total": "Immigrants (% of Population)",
            col: lbl,
        },
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="#CBD5E1",
        showland=True,
        landcolor="#F8FAFC",
        showocean=True,
        oceancolor="#EFF6FF",
        showframe=False,
        projection_type="natural earth",
    )
    fig.update_coloraxes(
        colorbar=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            len=0.78,
            thickness=12,
            title=dict(text=lbl, side="bottom", font=dict(size=11.5)),
        )
    )
    return _base(fig, h=460, leg=False, l=6, r=6, t=10, b=55)


def fig_global_dual(agg):
    w = agg[agg["m49_code"] == 900].sort_values("year")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=w["year"].astype(str),
            y=w["dest_migrant_stock_total"] / 1e6,
            name="Total International Migrants (Millions, Left Axis)",
            marker_color=P["blue"],
            text=[f"{v/1e6:.1f}M" for v in w["dest_migrant_stock_total"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Year: %{x}<br>Global Migrants: %{y:.2f} Million<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=w["year"].astype(str),
            y=w["migrant_pct_pop_total"],
            name="Share of World Population (%, Right Axis)",
            mode="lines+markers",
            line=dict(color=P["coral"], width=3.2),
            marker=dict(size=9),
            hovertemplate="Year: %{x}<br>World Population Share: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig = _base(fig, h=440, leg=True, l=16, r=16, t=24, b=110)
    fig.update_xaxes(title_text="Reference Year", fixedrange=False)
    fig.update_yaxes(title_text="Migrants (Millions)", secondary_y=False, range=[0, 365], gridcolor="#F1F5F9", fixedrange=False)
    fig.update_yaxes(title_text="Share of World Pop (%)", secondary_y=True, range=[2.4, 4.15], showgrid=False, fixedrange=False)
    return fig


def fig_regions(agg):
    nm = {
        1829: "Europe & North America",
        1833: "Middle East & North Africa",
        1831: "Central & South Asia",
        1832: "East & Southeast Asia",
        1834: "Sub-Saharan Africa",
        1830: "Latin America & Caribbean",
        1836: "Australia & New Zealand",
        1835: "Pacific Islands",
    }
    r = agg[agg["m49_code"].isin(nm)].copy()
    r["Region"] = r["m49_code"].map(nm)
    r["M"] = r["dest_migrant_stock_total"] / 1e6
    r["Year"] = r["year"].astype(str)
    fig = px.area(
        r.sort_values(["year", "dest_migrant_stock_total"], ascending=[True, False]),
        x="Year",
        y="M",
        color="Region",
        labels={"M": "Migrant Stock (Millions)", "Year": "Reference Year"},
    )
    return _base(fig, h=480, leg=True, b=150)


def fig_wealth(agg, yr):
    tr = {
        1503: "High-Income Countries",
        1502: "Upper-Middle-Income",
        1501: "Lower-Middle-Income",
        1500: "Low-Income Countries",
    }
    s = agg[(agg["year"] == yr) & (agg["m49_code"].isin(tr))].copy()
    tot = float(agg[(agg["year"] == yr) & (agg["m49_code"] == 900)]["dest_migrant_stock_total"].iloc[0])
    s["G"] = s["m49_code"].map(tr)
    s["M"] = s["dest_migrant_stock_total"] / 1e6
    s = s.sort_values("M")
    fig = go.Figure(
        go.Bar(
            x=s["M"],
            y=s["G"],
            orientation="h",
            marker_color=["#94A3B8", "#38BDF8", "#2563EB", "#0F172A"],
            text=[f" {m:,.1f}M ({(m*1e6/tot)*100:.1f}%)" for m in s["M"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:,.2f} Million Migrants<extra></extra>",
        )
    )
    fig = _base(fig, h=330, leg=False, l=16, r=95, t=14, b=48)
    fig.update_xaxes(range=[0, float(s["M"].max()) * 1.42], title_text="Migrant Stock (Millions)", showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_hbar(df, xc, yc, xl, clr, sc=1e6, sfx="M", dec=2, h=460, signed=False):
    s = df.copy().iloc[::-1]
    v = s[xc] / sc
    fs = f"{{:+,.{dec}f}}{sfx}" if signed else f"{{:,.{dec}f}}{sfx}"
    cols = [P["emerald"] if x >= 0 else P["coral"] for x in v] if signed else [clr] * len(s)
    fig = go.Figure(
        go.Bar(
            x=v,
            y=s[yc],
            orientation="h",
            marker_color=cols,
            text=[f" {fs.format(x)}" for x in v],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:,.2f}" + sfx + "<extra></extra>",
        )
    )
    fig = _base(fig, h=h, leg=False, l=16, r=85, t=14, b=48)
    mx, mn = float(v.max()), float(v.min())
    if signed:
        pad = max(abs(mx), abs(mn)) * 0.34
        fig.update_xaxes(range=[min(0, mn) - pad, max(0, mx) + pad], title_text=xl, showgrid=True, gridcolor="#F1F5F9")
        fig.add_vline(x=0, line_color="#475569")
    else:
        fig.update_xaxes(range=[0, mx * 1.30], title_text=xl, showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_two(df, xc, y1, n1, c1, y2, n2, c2, yl, div=1e6, bar=False):
    d = df.sort_values(xc)
    x = d[xc].astype(str) if len(d) <= 10 else d[xc]
    fig = go.Figure()
    if bar:
        fig.add_trace(go.Bar(x=x, y=d[y1] / div, name=n1, marker_color=c1))
        fig.add_trace(go.Bar(x=x, y=d[y2] / div, name=n2, marker_color=c2))
        fig.update_layout(barmode="stack")
    else:
        fig.add_trace(go.Scatter(x=x, y=d[y1] / div, name=n1, mode="lines+markers", line=dict(color=c1, width=3.2), marker=dict(size=8)))
        fig.add_trace(go.Scatter(x=x, y=d[y2] / div, name=n2, mode="lines+markers", line=dict(color=c2, width=3.2), marker=dict(size=8)))
    fig = _base(fig, h=420, leg=True, b=110)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text=yl)
    return fig


def fig_line(df, xc, yc, yl, clr, labels=False):
    d = df.dropna(subset=[yc]).sort_values(xc)
    x = d[xc].astype(str) if len(d) <= 10 else d[xc]
    v = d[yc]
    kw = (
        dict(
            mode="lines+markers+text",
            text=[f"{z/1e6:.2f}M" if z >= 1e6 else f"{z/1e3:.0f}K" for z in v],
            textposition="top center",
        )
        if labels
        else dict(mode="lines+markers")
    )
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=v,
            line=dict(color=clr, width=3.2),
            marker=dict(size=8),
            fill="tozeroy",
            fillcolor="rgba(37,99,235,0.09)",
            **kw,
        )
    )
    fig = _base(fig, h=410, leg=False, l=16, r=20, t=28, b=48)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text=yl)
    if labels and len(v):
        fig.update_yaxes(range=[0, float(v.max()) * 1.26])
    return fig


def fig_multi(df, col, lbl):
    d = df.sort_values("year").copy()
    d["Year"] = d["year"].astype(str)
    fig = px.line(d, x="Year", y=col, color="entity_name", markers=True, labels={col: lbl, "entity_name": "Country"})
    fig.update_traces(line=dict(width=3.0), marker=dict(size=8))
    return _base(fig, h=460, leg=True, b=130)


def fig_sankey(df, n=10):
    t = df.dropna(subset=["migrant_stock"]).nlargest(n, "migrant_stock").copy()
    t["orig_name"] = t["orig_name"].astype(str)
    t["dest_name"] = t["dest_name"].astype(str)
    o = [f"O:{x}" for x in t["orig_name"].unique()]
    d = [f"D:{x}" for x in t["dest_name"].unique()]
    nd = o + d
    ix = {k: i for i, k in enumerate(nd)}
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=26,
                thickness=18,
                label=[x[2:] for x in nd],
                color=["#D97706"] * len(o) + ["#0D9488"] * len(d),
                hovertemplate="%{label}<br>Connected Total: %{value:,.0f}<extra></extra>",
            ),
            link=dict(
                source=[ix[f"O:{x}"] for x in t["orig_name"]],
                target=[ix[f"D:{x}"] for x in t["dest_name"]],
                value=t["migrant_stock"].tolist(),
                color="rgba(37,99,235,0.24)",
                hovertemplate="%{source.label} → %{target.label}<br>Migrant Stock: %{value:,.0f}<extra></extra>",
            ),
        )
    )
    return _base(fig, h=500, leg=False, l=10, r=10, t=14, b=14)


def fig_scatter(df, xc, yc, xl, yl, log_x=False):
    s = df[["country_std", "iso3", "region", "year", xc, yc]].dropna().copy()
    if log_x:
        s = s[s[xc] > 0]
    xs = np.log10(s[xc]) if log_x else s[xc]
    pr, pp = stats.pearsonr(xs, s[yc]) if len(s) >= 3 else (np.nan, np.nan)
    sr, sp = stats.spearmanr(s[xc], s[yc]) if len(s) >= 3 else (np.nan, np.nan)
    fig = px.scatter(
        s,
        x=xc,
        y=yc,
        color="region",
        text="iso3" if s["year"].nunique() == 1 else None,
        hover_name="country_std",
        log_x=log_x,
        labels={xc: xl, yc: yl, "region": "World Region"},
    )
    fig.update_traces(marker=dict(size=10, opacity=0.88, line=dict(width=1, color="white")), textposition="top center")
    if len(s) >= 3:
        m, b = np.polyfit(xs, s[yc], 1)
        gx = np.linspace(float(xs.min()), float(xs.max()), 50)
        fig.add_trace(
            go.Scatter(
                x=(10**gx if log_x else gx),
                y=m * gx + b,
                mode="lines",
                name="Trendline (Statistical Association Only)",
                line=dict(color="#0F172A", dash="dash", width=2),
            )
        )
    return _base(fig, h=480, leg=True, b=140), {"n": len(s), "r": pr, "rp": pp, "rho": sr, "rhop": sp}


def fig_corr(df):
    cm = {
        "migrant_pct_pop_total": "Immigrants (% Pop)",
        "dest_annualized_growth_pct": "Immigrant Growth",
        "orig_migrant_stock_total": "Citizens Abroad",
        "log_gdp_per_capita": "GDP per Capita",
        "gdp_growth_pct_5yr_avg": "5-Yr GDP Growth",
        "unemployment_pct_5yr_avg": "5-Yr Unemployment",
        "remit_inward_usd_m": "Inward Remittances",
        "remit_outward_usd_m": "Outward Remittances",
        "remittances_pct_gdp": "Remittances (% GDP)",
    }
    fig = px.imshow(
        df[list(cm)].rename(columns=cm).corr(method="spearman").round(2),
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    fig.update_traces(textfont=dict(size=11))
    fig = _base(fig, h=540, leg=False, l=16, r=16, t=14, b=120)
    fig.update_xaxes(tickangle=-35)
    return fig


def fig_forecast(df_h, b29, s29=None):
    d = df_h.sort_values("year")
    yh = d["year"].astype(str).tolist()
    vh = (d["dest_migrant_stock_total"] / 1e6).tolist()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yh,
            y=vh,
            mode="lines+markers",
            name="Observed History (1990–2024)",
            line=dict(color=P["blue"], width=3.4),
            marker=dict(size=8.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=["2024", "2029 (Forecast)"],
            y=[vh[-1], b29 / 1e6],
            mode="lines+markers+text",
            name="Baseline AI Projection (2024–2029)",
            line=dict(color=P["emerald"], width=3.2, dash="dash"),
            marker=dict(size=11, symbol="diamond"),
            text=["", f"  {b29/1e6:.2f}M"],
            textposition="middle right",
            cliponaxis=False,
        )
    )
    if s29 is not None:
        fig.add_trace(
            go.Scatter(
                x=["2024", "2029 (Forecast)"],
                y=[vh[-1], s29 / 1e6],
                mode="lines+markers+text",
                name="Your Custom Scenario (2024–2029)",
                line=dict(color=P["amber"], width=3.2, dash="dot"),
                marker=dict(size=12, symbol="star"),
                text=["", f"  {s29/1e6:.2f}M (Sim)"],
                textposition="top right",
                cliponaxis=False,
            )
        )
    fig = _base(fig, h=430, leg=True, l=16, r=95, t=22, b=110)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Immigrant Stock (Millions)")
    return fig


def fig_avp(df, opt):
    s = df if opt.startswith("All") else df[df["split_clean"] == opt]
    fig = px.scatter(
        s,
        x="target_next_annualized_growth_pct",
        y="predicted_growth_pct",
        color="split_clean",
        hover_name="entity_name",
        labels={
            "target_next_annualized_growth_pct": "Actual Observed Growth (% per year)",
            "predicted_growth_pct": "Model Predicted Growth (% per year)",
            "split_clean": "Evaluation Period",
        },
    )
    fig.add_trace(
        go.Scatter(
            x=[-15, 25],
            y=[-15, 25],
            mode="lines",
            name="Exact Match Line (Actual = Predicted)",
            line=dict(color=P["coral"], dash="dash", width=2),
        )
    )
    fig = _base(fig, h=450, leg=True, b=115)
    fig.update_xaxes(range=[-15, 25])
    fig.update_yaxes(range=[-8, 18])
    return fig


def fig_resid(df, opt):
    s = df if opt.startswith("All") else df[df["split_clean"] == opt]
    fig = px.histogram(
        s,
        x="residual",
        color="split_clean",
        nbins=45,
        barmode="overlay",
        opacity=0.68,
        labels={
            "residual": "Prediction Difference (Actual minus Predicted, percentage points/yr)",
            "split_clean": "Evaluation Period",
        },
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#0F172A", line_width=2)
    fig = _base(fig, h=430, leg=True, b=115)
    fig.update_xaxes(range=[-18, 22])
    fig.update_yaxes(title_text="Number of Countries")
    return fig


def fig_cm(df_cm):
    fig = px.imshow(
        df_cm.values,
        x=df_cm.columns.tolist(),
        y=df_cm.index.tolist(),
        text_auto=True,
        color_continuous_scale="Blues",
    )
    fig.update_traces(textfont=dict(size=14))
    return _base(fig, h=410, leg=False, l=16, r=16, t=14, b=75)