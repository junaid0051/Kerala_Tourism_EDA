"""
Kerala Tourism Exploratory Data Analysis — Interactive Streamlit Dashboard.

NOTE: The bundled dataset (`kerala_tourism_cleaned.csv`) is SAMPLE DATA
for educational and portfolio analysis — it does not represent official
Kerala Tourism Department statistics.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import (
    DEFAULT_DATA_PATH,
    DISTRICT_COORDS,
    KERALA_PALETTE,
    REQUIRED_COLUMNS,
    add_derived_metrics,
    clean_and_enrich_data,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_linear_regression,
    compute_regional_summary,
    compute_summary_kpis,
    create_matplotlib_district_comparison,
    create_matplotlib_pie_chart,
    create_seaborn_correlation_heatmap,
    create_seaborn_distribution_and_regression,
    create_seaborn_top_districts_chart,
    detect_outliers_iqr,
    fig_to_png_bytes,
    format_compact,
    generate_key_insights,
    load_kerala_geojson,
    load_raw_data,
)

# ---------------------------------------------------------------------------
# Page Configuration & Kerala-Inspired Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kerala Tourism EDA Dashboard",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    /* Global Ivory-Mist Background */
    .stApp {{
        background: linear-gradient(180deg, #F4F7F2 0%, #EEF3EC 100%);
        color: {KERALA_PALETTE['slate_text']};
    }}

    /* Tighter, cleaner main container spacing */
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }}

    /* Sidebar emerald wash */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #083B2E 0%, #0E5645 100%);
        color: #F4F7F2;
    }}
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: #F4F7F2 !important;
    }}
    section[data-testid="stSidebar"] hr {{
        border-color: rgba(212, 160, 23, 0.35);
    }}
    section[data-testid="stSidebar"] [data-baseweb="tag"] {{
        background-color: #167963 !important;
        color: #FFFFFF !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
        background-color: rgba(255, 255, 255, 0.08);
        border: 1px dashed rgba(212, 160, 23, 0.7);
    }}

    /* Hero Banner */
    .kerala-hero {{
        background: linear-gradient(135deg, #06382B 0%, #0D6452 55%, #1D8B6E 100%);
        border-bottom: 4px solid {KERALA_PALETTE['kasavu_gold']};
        border-radius: 16px;
        padding: 1.65rem 2.0rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 26px rgba(6, 56, 43, 0.16);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }}
    .kerala-hero h1 {{
        color: #FFFFFF !important;
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }}
    .kerala-hero p {{
        color: #DCF0E7 !important;
        font-size: 0.98rem;
        margin: 0;
    }}
    .sample-pill {{
        display: inline-block;
        background: rgba(212, 160, 23, 0.22);
        border: 1px solid #F2C94C;
        color: #FFF4CC;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
    }}

    /* Sample Data Disclaimer Strip */
    .sample-notice {{
        background: #FFF9E6;
        border-left: 4px solid {KERALA_PALETTE['kasavu_gold']};
        border-radius: 8px;
        padding: 0.65rem 1rem;
        margin-bottom: 1.15rem;
        color: #5C4600;
        font-size: 0.88rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    }}

    /* KPI Cards */
    .kpi-card {{
        background: #FFFFFF;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        border-top: 4px solid {KERALA_PALETTE['backwater_teal']};
        box-shadow: 0 4px 14px rgba(11, 79, 60, 0.07);
        height: 100%;
        transition: transform 0.15s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
    }}
    .kpi-card.gold {{
        border-top-color: {KERALA_PALETTE['kasavu_gold']};
    }}
    .kpi-card.emerald {{
        border-top-color: {KERALA_PALETTE['deep_emerald']};
    }}
    .kpi-card.palm {{
        border-top-color: {KERALA_PALETTE['palm_green']};
    }}
    .kpi-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {KERALA_PALETTE['muted_text']};
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.68rem;
        font-weight: 800;
        color: {KERALA_PALETTE['deep_emerald']};
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }}
    .kpi-sub {{
        font-size: 0.81rem;
        color: {KERALA_PALETTE['muted_text']};
    }}

    /* Top-5 Podium Mini Cards */
    .top5-card {{
        background: #FFFFFF;
        border: 1px solid #DDE7DF;
        border-left: 5px solid {KERALA_PALETTE['palm_green']};
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 3px 10px rgba(11, 79, 60, 0.05);
        height: 100%;
    }}
    .top5-card.rank-1 {{
        border-left-color: {KERALA_PALETTE['kasavu_gold']};
        background: linear-gradient(135deg, #FFFFFF 0%, #FFFDF4 100%);
    }}
    .top5-rank {{
        font-size: 0.75rem;
        font-weight: 700;
        color: {KERALA_PALETTE['backwater_teal']};
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .top5-name {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {KERALA_PALETTE['deep_emerald']};
        margin: 0.15rem 0;
    }}
    .top5-val {{
        font-size: 1.18rem;
        font-weight: 800;
        color: {KERALA_PALETTE['slate_text']};
    }}
    .top5-meta {{
        font-size: 0.78rem;
        color: {KERALA_PALETTE['muted_text']};
        margin-top: 0.2rem;
    }}

    /* Insight Panel */
    .insight-box {{
        background: #FFFFFF;
        border: 1px solid #DCE6DF;
        border-left: 4px solid {KERALA_PALETTE['backwater_teal']};
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
        color: {KERALA_PALETTE['slate_text']};
        box-shadow: 0 2px 6px rgba(11, 79, 60, 0.04);
    }}

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        background: #E8EFE9;
        padding: 0.35rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 9px;
        padding: 0.48rem 1.05rem;
        font-weight: 600;
        color: {KERALA_PALETTE['deep_emerald']};
    }}
    .stTabs [aria-selected="true"] {{
        background: {KERALA_PALETTE['deep_emerald']} !important;
        color: #FFFFFF !important;
    }}

    /* Sidebar compact info box */
    .sidebar-brand {{
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(212, 160, 23, 0.45);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.9rem;
    }}
    .sidebar-brand h3 {{
        margin: 0;
        font-size: 1.05rem;
        font-weight: 800;
        color: #FFF4CC !important;
    }}
    .sidebar-brand p {{
        margin: 0.25rem 0 0 0;
        font-size: 0.78rem;
        color: #D7EAE2 !important;
    }}

    /* Map District Spotlight Card */
    .map-spotlight {{
        background: #FFFFFF;
        border: 1px solid #D8E4DC;
        border-top: 4px solid {KERALA_PALETTE['kasavu_gold']};
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 6px 18px rgba(11, 79, 60, 0.08);
        margin-bottom: 0.75rem;
    }}
    .map-spot-badge {{
        display: inline-block;
        background: #E8F3ED;
        color: {KERALA_PALETTE['deep_emerald']};
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.35rem;
    }}
    .map-spot-title {{
        font-size: 1.4rem;
        font-weight: 800;
        color: {KERALA_PALETTE['deep_emerald']};
        margin: 0.1rem 0 0.55rem 0;
        line-height: 1.15;
    }}
    .map-spot-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.5rem;
        margin-top: 0.4rem;
    }}
    .map-spot-stat {{
        background: #F5F8F4;
        border-radius: 9px;
        padding: 0.5rem 0.6rem;
        text-align: center;
    }}
    .map-spot-stat .lbl {{
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        color: {KERALA_PALETTE['muted_text']};
    }}
    .map-spot-stat .num {{
        font-size: 0.98rem;
        font-weight: 800;
        color: {KERALA_PALETTE['deep_emerald']};
        margin-top: 0.12rem;
    }}
    .map-spot-stat.gold .num {{
        color: #9A6E04;
    }}

    /* Footer */
    .kerala-footer {{
        text-align: center;
        color: {KERALA_PALETTE['muted_text']};
        font-size: 0.8rem;
        padding-top: 1.2rem;
        margin-top: 1.6rem;
        border-top: 1px solid #D5E0D8;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Consistent Region colors for Plotly
REGION_COLOR_MAP = {
    "South Kerala": "#127A6A",
    "Central Kerala": "#0B4F3C",
    "North Kerala": "#D4A017",
    "Other / Unmapped": "#6D7C77",
}

PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(255,255,255,0.96)",
    plot_bgcolor="#F7F8F3",
    font=dict(family="Inter, Segoe UI, sans-serif", color=KERALA_PALETTE["slate_text"]),
    margin=dict(l=24, r=24, t=54, b=24),
    hoverlabel=dict(bgcolor="#0B4F3C", font_color="#FFFFFF", font_size=12),
)


# ---------------------------------------------------------------------------
# Cached Data Loader
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_default_dataset() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_df = load_raw_data(DEFAULT_DATA_PATH)
    clean_df, report = clean_and_enrich_data(raw_df)
    return raw_df, clean_df, report


def load_uploaded_dataset(uploaded_file) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_df = load_raw_data(uploaded_file)
    clean_df, report = clean_and_enrich_data(raw_df)
    return raw_df, clean_df, report


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtitle}</div>'
        f"</div>"
    )


@st.cache_data(show_spinner=False, ttl=3600)
def get_kerala_geojson_cached() -> tuple[dict | None, dict]:
    return load_kerala_geojson()


def build_kerala_district_map(
    active_df: pd.DataFrame,
    all_df: pd.DataFrame,
    geojson: dict | None,
    metric_col: str,
    metric_label: str,
    view_mode: str = "Full Kerala Context",
    show_labels: bool = True,
    highlighted_district: str | None = None,
    height: int = 640,
) -> go.Figure:
    """Build an interactive Kerala choropleth map (or offline Scattergeo fallback)."""
    colorscale_map = {
        "Total_Tourists": [
            [0.0, "#E4F3EA"],
            [0.25, "#A3DBC0"],
            [0.5, "#3FA179"],
            [0.75, "#127A6A"],
            [1.0, "#063B2C"],
        ],
        "Domestic_Tourists": [
            [0.0, "#E3F2F0"],
            [0.25, "#93CEC7"],
            [0.5, "#32968D"],
            [0.75, "#0F6B60"],
            [1.0, "#063832"],
        ],
        "Foreign_Tourists": [
            [0.0, "#FFF7DF"],
            [0.25, "#F5D985"],
            [0.5, "#DFB030"],
            [0.75, "#B87A0B"],
            [1.0, "#754A04"],
        ],
        "Foreign_Share_Pct": [
            [0.0, "#FFF7DF"],
            [0.25, "#F5D985"],
            [0.5, "#DFB030"],
            [0.75, "#B87A0B"],
            [1.0, "#754A04"],
        ],
    }
    cscale = colorscale_map.get(metric_col, colorscale_map["Total_Tourists"])

    customdata_cols = [
        "District",
        "Region",
        "Competition_Rank",
        "Domestic_Tourists",
        "Foreign_Tourists",
        "Total_Tourists",
        "Foreign_Share_Pct",
        "Share_of_Total_Pct",
    ]
    hover_tpl = (
        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
        "Rank: #%{customdata[2]}<br>"
        "──────────────────<br>"
        "Domestic Tourists: <b>%{customdata[3]:,}</b><br>"
        "Foreign Tourists: <b>%{customdata[4]:,}</b><br>"
        "Total Tourists: <b>%{customdata[5]:,}</b><br>"
        "Foreign Share: %{customdata[6]:.2f}%<br>"
        "Share of Selection: %{customdata[7]:.2f}%"
        "<extra></extra>"
    )

    values = active_df[metric_col].astype(float)
    z_min = float(values.min()) if not values.empty else 0.0
    z_max = float(values.max()) if not values.empty else 1.0
    if z_min == z_max:
        z_min = max(0.0, z_min * 0.85)
        z_max = z_max * 1.15 if z_max > 0 else 1.0

    cbar_title = (
        "Foreign Share (%)" if metric_col == "Foreign_Share_Pct" else metric_label
    )
    tick_suffix = "%" if metric_col == "Foreign_Share_Pct" else ""

    fig = go.Figure()

    if geojson is not None:
        show_context = view_mode == "Full Kerala Context"
        active_set = set(active_df["District"].tolist())
        inactive_df = all_df.loc[~all_df["District"].isin(active_set)].copy()

        # Subtle grey silhouette for filtered-out districts in Full Kerala view
        if show_context and not inactive_df.empty:
            fig.add_trace(
                go.Choropleth(
                    geojson=geojson,
                    locations=inactive_df["District"],
                    featureidkey="properties.canonical_district",
                    z=[0] * len(inactive_df),
                    colorscale=[[0.0, "#E9EEEA"], [1.0, "#E9EEEA"]],
                    showscale=False,
                    marker_line_color="#CBD5CE",
                    marker_line_width=1.0,
                    hovertemplate=(
                        "<b>%{location}</b><br>"
                        "<i>Filtered out by current sidebar selection</i>"
                        "<extra></extra>"
                    ),
                    name="Filtered Out",
                )
            )

        # Primary shaded district polygons
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=active_df["District"],
                featureidkey="properties.canonical_district",
                z=values,
                zmin=z_min,
                zmax=z_max,
                colorscale=cscale,
                marker_line_color="#FFFFFF",
                marker_line_width=1.8,
                customdata=active_df[customdata_cols].to_numpy(),
                hovertemplate=hover_tpl,
                colorbar=dict(
                    title=dict(text=cbar_title, font=dict(size=12, color=KERALA_PALETTE["deep_emerald"])),
                    thickness=16,
                    len=0.72,
                    ticksuffix=tick_suffix,
                    bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#D5E0D8",
                    borderwidth=1,
                    x=0.96,
                ),
                name="Active Districts",
            )
        )

        # Kasavu-gold highlight border around the clicked/inspected district
        if highlighted_district and highlighted_district in active_set:
            fig.add_trace(
                go.Choropleth(
                    geojson=geojson,
                    locations=[highlighted_district],
                    featureidkey="properties.canonical_district",
                    z=[1],
                    colorscale=[[0.0, "rgba(0,0,0,0)"], [1.0, "rgba(0,0,0,0)"]],
                    showscale=False,
                    marker_line_color=KERALA_PALETTE["kasavu_gold"],
                    marker_line_width=3.6,
                    hoverinfo="skip",
                    name="Selected Border",
                )
            )

        # Optional readable centroid labels
        if show_labels:
            label_lats: list[float] = []
            label_lons: list[float] = []
            label_texts: list[str] = []
            label_colors: list[str] = []
            span = max(z_max - z_min, 1e-6)
            for _, row in active_df.iterrows():
                coords = DISTRICT_COORDS.get(row["District"])
                if not coords:
                    continue
                norm = (float(row[metric_col]) - z_min) / span
                label_lats.append(coords[0])
                label_lons.append(coords[1])
                short_name = (
                    "TVM" if row["District"] == "Thiruvananthapuram" else row["District"]
                )
                label_texts.append(short_name)
                label_colors.append("#FFFFFF" if norm >= 0.48 else "#0D2C22")

            if label_lats:
                fig.add_trace(
                    go.Scattergeo(
                        lat=label_lats,
                        lon=label_lons,
                        mode="text",
                        text=label_texts,
                        textfont=dict(
                            size=8.6,
                            family="Inter, Segoe UI, sans-serif",
                            color=label_colors,
                        ),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

        fit_mode = "geojson" if show_context else "locations"
        fig.update_geos(
            fitbounds=fit_mode,
            visible=False,
            bgcolor="#EFF5F2",
        )
    else:
        # Offline graceful fallback: shaded & proportionally sized Scattergeo map
        active_set = set(active_df["District"].tolist())
        inactive_df = all_df.loc[~all_df["District"].isin(active_set)].copy()

        if view_mode == "Full Kerala Context" and not inactive_df.empty:
            in_lats = [DISTRICT_COORDS[d][0] for d in inactive_df["District"] if d in DISTRICT_COORDS]
            in_lons = [DISTRICT_COORDS[d][1] for d in inactive_df["District"] if d in DISTRICT_COORDS]
            in_names = [d for d in inactive_df["District"] if d in DISTRICT_COORDS]
            fig.add_trace(
                go.Scattergeo(
                    lat=in_lats,
                    lon=in_lons,
                    mode="markers",
                    marker=dict(size=10, color="#CFD8D1", line=dict(color="#FFFFFF", width=1)),
                    text=in_names,
                    hovertemplate="<b>%{text}</b><br><i>Filtered out</i><extra></extra>",
                    showlegend=False,
                )
            )

        plot_rows = active_df[active_df["District"].isin(DISTRICT_COORDS)].copy()
        lats = [DISTRICT_COORDS[d][0] for d in plot_rows["District"]]
        lons = [DISTRICT_COORDS[d][1] for d in plot_rows["District"]]
        p_vals = plot_rows[metric_col].astype(float)
        norm_sizes = (
            16.0 + 26.0 * (p_vals - z_min) / max(z_max - z_min, 1e-6)
        ).tolist()
        line_colors = [
            KERALA_PALETTE["kasavu_gold"] if d == highlighted_district else "#FFFFFF"
            for d in plot_rows["District"]
        ]
        line_widths = [3.2 if d == highlighted_district else 1.5 for d in plot_rows["District"]]

        fig.add_trace(
            go.Scattergeo(
                lat=lats,
                lon=lons,
                mode="markers+text" if show_labels else "markers",
                text=plot_rows["District"],
                textposition="middle right",
                textfont=dict(size=9, color=KERALA_PALETTE["slate_text"]),
                customdata=plot_rows[customdata_cols].to_numpy(),
                hovertemplate=hover_tpl,
                marker=dict(
                    size=norm_sizes,
                    color=p_vals,
                    cmin=z_min,
                    cmax=z_max,
                    colorscale=cscale,
                    line=dict(color=line_colors, width=line_widths),
                    colorbar=dict(
                        title=dict(text=cbar_title, font=dict(size=12, color=KERALA_PALETTE["deep_emerald"])),
                        thickness=16,
                        len=0.72,
                        ticksuffix=tick_suffix,
                    ),
                ),
                showlegend=False,
            )
        )

        if view_mode == "Zoom to Active Region" and lats and lons:
            lat_pad = max(0.35, (max(lats) - min(lats)) * 0.28)
            lon_pad = max(0.45, (max(lons) - min(lons)) * 0.35)
            lat_range = [min(lats) - lat_pad, max(lats) + lat_pad]
            lon_range = [min(lons) - lon_pad, max(lons) + lon_pad]
        else:
            lat_range = [8.05, 12.95]
            lon_range = [74.35, 77.95]

        fig.update_geos(
            resolution=50,
            showland=True,
            landcolor="#F2F0E8",
            showocean=True,
            oceancolor="#DCECF0",
            showcoastlines=True,
            coastlinecolor="#8BA8A0",
            showcountries=True,
            countrycolor="#B5C4BE",
            lataxis_range=lat_range,
            lonaxis_range=lon_range,
            bgcolor="#EFF5F2",
        )

    fig.update_layout(
        paper_bgcolor="rgba(255,255,255,0.96)",
        plot_bgcolor="#EFF5F2",
        font=dict(family="Inter, Segoe UI, sans-serif", color=KERALA_PALETTE["slate_text"]),
        height=height,
        margin=dict(l=8, r=8, t=58, b=36),
        title=dict(
            text=f"Kerala District Tourist Map — {metric_label} (Sample Data)",
            font=dict(size=16, color=KERALA_PALETTE["deep_emerald"]),
            x=0.02,
            y=0.97,
        ),
        hoverlabel=dict(bgcolor="#0B4F3C", font_color="#FFFFFF", font_size=12),
        annotations=[
            dict(
                text="Sample data — not official Kerala Tourism Department statistics",
                xref="paper",
                yref="paper",
                x=0.02,
                y=-0.03,
                showarrow=False,
                font=dict(size=10.5, color=KERALA_PALETTE["muted_text"]),
            )
        ],
    )
    return fig


def style_plotly_figure(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT_BASE, height=height)
    fig.update_xaxes(gridcolor="#E1E8E2", zeroline=False)
    fig.update_yaxes(gridcolor="#E1E8E2", zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Load Data (Default or User-Uploaded CSV)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <h3>🌴 Kerala Tourism EDA</h3>
        <p>God's Own Country • Interactive Analytics Studio</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.sidebar.file_uploader(
    "Optional: Upload Custom CSV",
    type=["csv"],
    help=(
        "Defaults to kerala_tourism_cleaned.csv. Custom CSV must contain: "
        + ", ".join(REQUIRED_COLUMNS)
    ),
)

data_source_label = "kerala_tourism_cleaned.csv (Bundled Sample Data)"
try:
    if uploaded_file is not None:
        raw_df, base_df, cleaning_report = load_uploaded_dataset(uploaded_file)
        data_source_label = f"{uploaded_file.name} (Uploaded CSV)"
    else:
        raw_df, base_df, cleaning_report = load_default_dataset()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------------------------
st.sidebar.markdown("### 🎛️ Dashboard Controls")

available_regions = sorted(base_df["Region"].unique().tolist())
selected_regions = st.sidebar.multiselect(
    "Filter by Geographic Region",
    options=available_regions,
    default=available_regions,
    help="Geographic grouping of Kerala's 14 districts (South, Central, North).",
)

region_filtered = base_df[base_df["Region"].isin(selected_regions)].copy()
available_districts = region_filtered["District"].tolist()

selected_districts = st.sidebar.multiselect(
    "Filter by District",
    options=available_districts,
    default=available_districts,
    help="Select specific Kerala districts to focus the analysis.",
)

metric_focus_label = st.sidebar.radio(
    "Primary Ranking Metric",
    options=["Total Tourists", "Domestic Tourists", "Foreign Tourists"],
    index=0,
)
metric_col_map = {
    "Total Tourists": "Total_Tourists",
    "Domestic Tourists": "Domestic_Tourists",
    "Foreign Tourists": "Foreign_Tourists",
}
active_metric_col = metric_col_map[metric_focus_label]

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Source:** `{data_source_label}`  \n"
    f"**Districts Loaded:** {len(base_df)}  \n"
    f"**Quality Status:** {cleaning_report['data_quality_status']}"
)
st.sidebar.info(
    "**Disclaimer:** This project uses **sample data** for exploratory "
    "analysis and demonstration. It is not official Kerala Tourism data."
)

# Apply district filter & recompute derived metrics for the active slice
filtered_df = base_df[
    base_df["Region"].isin(selected_regions) & base_df["District"].isin(selected_districts)
].copy()

if filtered_df.empty:
    st.warning("No districts match your current filters. Select at least one region and district.")
    st.stop()

active_df = add_derived_metrics(filtered_df)
kpis = compute_summary_kpis(active_df)

# ---------------------------------------------------------------------------
# Hero Header & Sample Data Notice
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="kerala-hero">
        <div>
            <h1>Kerala Tourism EDA Dashboard</h1>
            <p>District-wise exploration of domestic &amp; foreign tourist visits across all 14 districts of Kerala</p>
        </div>
        <div class="sample-pill">⚠ Sample Data • Non-Official</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="sample-notice">
        <strong>Dataset Disclosure:</strong> All metrics, charts, and statistics below are computed
        from <strong><code>{data_source_label}</code></strong>, which is <strong>sample data</strong>
        created for educational EDA and dashboard demonstration — <em>not official Kerala Tourism Department statistics</em>.
        Currently displaying <strong>{kpis['district_count']} of {len(base_df)}</strong> districts.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_map, tab_compare, tab_stats, tab_static, tab_clean = st.tabs(
    [
        "🌴 Overview",
        "🗺️ District Map",
        "📊 District Comparison",
        "📈 Statistical Analysis",
        "🖼️ Matplotlib & Seaborn",
        "🧹 Data Cleaning & Audit",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW
# ===========================================================================
with tab_overview:
    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Tourist Visits",
                format_compact(kpis["total_tourists"]),
                f"{kpis['total_tourists']:,} visits ({kpis['district_count']} districts)",
                "emerald",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Domestic Visits",
                format_compact(kpis["total_domestic"]),
                f"{kpis['domestic_pct']:.2f}% of total • {kpis['total_domestic']:,}",
                "",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Foreign Visits",
                format_compact(kpis["total_foreign"]),
                f"{kpis['foreign_pct']:.2f}% of total • {kpis['total_foreign']:,}",
                "gold",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Avg Visits / District",
                format_compact(kpis["avg_total"]),
                f"Median: {format_compact(kpis['median_total'])}",
                "palm",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            render_kpi_card(
                "Top District (Total)",
                kpis["top_district"],
                f"{kpis['top_district_visits']:,} visits • {active_df.iloc[0]['Share_of_Total_Pct']:.1f}% share",
                "gold",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.0rem'></div>", unsafe_allow_html=True)

    # Top 5 Districts Showcase
    st.markdown(f"#### 🏆 Top {min(5, len(active_df))} Tourist Districts (by Total Visits)")
    top5_df = active_df.head(min(5, len(active_df)))
    podium_cols = st.columns(len(top5_df))
    for col_obj, (_, row) in zip(podium_cols, top5_df.iterrows()):
        rank_badge = f"Rank #{int(row['Competition_Rank'])}"
        if (active_df["Total_Tourists"] == row["Total_Tourists"]).sum() > 1:
            rank_badge += " (Tie)"
        card_class = "top5-card rank-1" if int(row["Rank_Position"]) == 1 else "top5-card"
        with col_obj:
            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="top5-rank">{rank_badge} • {row['Region']}</div>
                    <div class="top5-name">{row['District']}</div>
                    <div class="top5-val">{format_compact(row['Total_Tourists'])}</div>
                    <div class="top5-meta">
                        Dom: {format_compact(row['Domestic_Tourists'])} |
                        For: {format_compact(row['Foreign_Tourists'])} ({row['Foreign_Share_Pct']:.1f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if kpis["tied_totals"]:
        tie_notes = [
            f"{' & '.join(names)} ({total:,} visits)"
            for total, names in sorted(kpis["tied_totals"].items(), reverse=True)
        ]
        st.caption(
            f"Note on ties: Exact tie in total visits for **{'; '.join(tie_notes)}**. "
            "Positions break ties by higher foreign tourist count, then alphabetically."
        )

    st.markdown("<div style='height: 0.7rem'></div>", unsafe_allow_html=True)

    # Main Overview Charts: Interactive Kerala Map + Donut Chart
    st.markdown("#### 🗺️ Kerala District Tourist Map & Visitor Mix")
    ov_geojson, ov_geo_info = get_kerala_geojson_cached()
    ov_left, ov_right = st.columns([1.15, 1.05])

    with ov_left:
        ov_fig_map = build_kerala_district_map(
            active_df=active_df,
            all_df=base_df,
            geojson=ov_geojson,
            metric_col=active_metric_col,
            metric_label=metric_focus_label,
            view_mode="Full Kerala Context",
            show_labels=True,
            highlighted_district=None,
            height=450,
        )
        st.plotly_chart(ov_fig_map, use_container_width=True, key="overview_kerala_map")
        ov_source_note = (
            f"Boundaries: **{ov_geo_info['source']}** ({ov_geo_info['matched_count']}/14 districts)."
            if ov_geojson is not None
            else "Using built-in Kerala coordinate fallback map (offline mode)."
        )
        st.caption(
            f"{ov_source_note} Open the **🗺️ District Map** tab for full zoom, metric selector, "
            "and click-to-inspect details. *Sample data — not official statistics.*"
        )

    with ov_right:
        pie_df = pd.DataFrame(
            {
                "Visitor Type": ["Domestic Tourists", "Foreign Tourists"],
                "Visits": [kpis["total_domestic"], kpis["total_foreign"]],
            }
        )
        fig_pie = px.pie(
            pie_df,
            names="Visitor Type",
            values="Visits",
            hole=0.56,
            color="Visitor Type",
            color_discrete_map={
                "Domestic Tourists": KERALA_PALETTE["backwater_teal"],
                "Foreign Tourists": KERALA_PALETTE["kasavu_gold"],
            },
            title="Domestic vs. Foreign Tourist Share (Sample Data)",
        )
        fig_pie.update_traces(
            textposition="outside",
            texttemplate="%{label}<br>%{percent:.2%}",
            hovertemplate="<b>%{label}</b><br>Visits: %{value:,}<br>Share: %{percent:.2%}<extra></extra>",
            marker=dict(line=dict(color="#FFFFFF", width=3)),
        )
        fig_pie.add_annotation(
            text=(
                f"<b style='font-size:20px;color:{KERALA_PALETTE['deep_emerald']};'>"
                f"{format_compact(kpis['total_tourists'])}</b><br>"
                f"<span style='font-size:11px;color:{KERALA_PALETTE['muted_text']};'>"
                "Total Visits</span>"
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig_pie = style_plotly_figure(fig_pie, height=450)
        fig_pie.update_layout(showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True, key="overview_pie_chart")

    # Full-width District Ranking Bar Chart
    rank_df = active_df.sort_values(active_metric_col, ascending=True)
    fig_rank = px.bar(
        rank_df,
        x=active_metric_col,
        y="District",
        orientation="h",
        color="Region",
        color_discrete_map=REGION_COLOR_MAP,
        text=rank_df[active_metric_col].apply(format_compact),
        title=f"District Ranking by {metric_focus_label} (Sample Data)",
        custom_data=[
            "Domestic_Tourists",
            "Foreign_Tourists",
            "Total_Tourists",
            "Foreign_Share_Pct",
        ],
    )
    fig_rank.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Total: %{customdata[2]:,}<br>"
            "Domestic: %{customdata[0]:,}<br>"
            "Foreign: %{customdata[1]:,} (%{customdata[3]:.2f}%)<extra></extra>"
        ),
    )
    fig_rank = style_plotly_figure(fig_rank, height=430)
    fig_rank.update_layout(
        xaxis_title=f"{metric_focus_label} (Count)",
        yaxis_title="",
        legend_title="Region",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    max_metric = float(rank_df[active_metric_col].max()) if len(rank_df) else 1.0
    fig_rank.update_xaxes(range=[0, max_metric * 1.18])
    st.plotly_chart(fig_rank, use_container_width=True, key="overview_ranking_bar")

    # Key Insights Section
    st.markdown("#### 💡 Key Findings (Dynamically Computed)")
    insights = generate_key_insights(active_df)
    i_col1, i_col2 = st.columns(2)
    for idx, text in enumerate(insights):
        target = i_col1 if idx % 2 == 0 else i_col2
        with target:
            st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)

# ===========================================================================
# TAB 2: INTERACTIVE KERALA DISTRICT MAP
# ===========================================================================
with tab_map:
    st.markdown("#### 🗺️ Interactive Kerala District Tourism Map")
    region_badge_text = (
        "All Regions (South, Central, North)"
        if len(selected_regions) == len(available_regions)
        else ", ".join(selected_regions)
    )
    st.caption(
        f"Active filter: **{region_badge_text}** — showing **{kpis['district_count']} of "
        f"{len(base_df)} districts**. Hover or click any district to inspect domestic, "
        f"foreign, and total tourist counts. *Data shown is sample data, not official statistics.*"
    )

    geojson_data, geo_info = get_kerala_geojson_cached()

    mc1, mc2, mc3 = st.columns([1.35, 1.35, 0.9])
    with mc1:
        map_metric_label = st.selectbox(
            "Shade Districts By",
            options=[
                "Total Tourists",
                "Domestic Tourists",
                "Foreign Tourists",
                "Foreign Share (%)",
            ],
            index=0,
            key="map_metric_select",
        )
    with mc2:
        map_view_mode = st.radio(
            "Map Framing",
            options=["Full Kerala Context", "Zoom to Active Region"],
            index=0,
            horizontal=True,
            key="map_view_mode",
        )
    with mc3:
        st.markdown("<div style='height: 1.55rem'></div>", unsafe_allow_html=True)
        show_map_labels = st.checkbox(
            "Show district labels", value=True, key="map_show_labels"
        )

    map_metric_col_map = {
        "Total Tourists": "Total_Tourists",
        "Domestic Tourists": "Domestic_Tourists",
        "Foreign Tourists": "Foreign_Tourists",
        "Foreign Share (%)": "Foreign_Share_Pct",
    }
    map_metric_col = map_metric_col_map[map_metric_label]

    if geojson_data is None:
        st.info(
            "District boundary GeoJSON could not be loaded (offline or blocked network). "
            "Displaying a shaded geographic fallback map using real Kerala district coordinates. "
            "To enable full district polygon boundaries offline, save a Kerala GeoJSON file as "
            "`kerala_districts.geojson` inside this project folder."
        )

    # Track clicked district via Streamlit session state (with last-click guard)
    active_district_list = active_df["District"].tolist()
    default_inspect = active_district_list[0]
    if st.session_state.get("map_inspected_district") not in active_district_list:
        st.session_state["map_inspected_district"] = default_inspect
        st.session_state["map_last_click"] = None

    map_col, info_col = st.columns([1.5, 1.0])

    with map_col:
        # Render interactive map and capture click selections
        fig_map = build_kerala_district_map(
            active_df=active_df,
            all_df=base_df,
            geojson=geojson_data,
            metric_col=map_metric_col,
            metric_label=map_metric_label,
            view_mode=map_view_mode,
            show_labels=show_map_labels,
            highlighted_district=st.session_state["map_inspected_district"],
        )
        try:
            map_event = st.plotly_chart(
                fig_map,
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key="kerala_district_map",
            )
            selected_points = (
                map_event.get("selection", {}).get("points", [])
                if hasattr(map_event, "get")
                else []
            )
            if selected_points:
                pt = selected_points[0]
                clicked_name = pt.get("location")
                if not clicked_name and isinstance(pt.get("customdata"), (list, tuple)) and pt["customdata"]:
                    clicked_name = pt["customdata"][0]
                if clicked_name in active_district_list and clicked_name != st.session_state.get("map_last_click"):
                    st.session_state["map_last_click"] = clicked_name
                    st.session_state["map_inspected_district"] = clicked_name
                    st.rerun()
            else:
                st.session_state["map_last_click"] = None
        except TypeError:
            # Backwards compatibility if an older Streamlit version lacks on_select
            st.plotly_chart(fig_map, use_container_width=True)

        source_note = (
            f"Boundary source: **{geo_info['source']}** ({geo_info['matched_count']}/14 districts matched)."
            if geojson_data is not None
            else "Using built-in Kerala district coordinates (geographic fallback)."
        )
        st.caption(
            f"{source_note} Click or hover any district polygon to inspect counts. "
            "**Note:** Tourist counts come from `kerala_tourism_cleaned.csv` (**sample data**, non-official)."
        )

    with info_col:
        st.markdown("##### 📍 District Spotlight Inspector")
        current_idx = active_district_list.index(st.session_state["map_inspected_district"])
        picked_district = st.selectbox(
            "Selected District (click on map or choose here)",
            options=active_district_list,
            index=current_idx,
            key="map_district_dropdown",
        )
        if picked_district != st.session_state["map_inspected_district"]:
            st.session_state["map_inspected_district"] = picked_district
            st.rerun()

        spot_row = active_df.loc[active_df["District"] == st.session_state["map_inspected_district"]].iloc[0]
        is_tied = (active_df["Total_Tourists"] == spot_row["Total_Tourists"]).sum() > 1
        tie_suffix = " (Tie)" if is_tied else ""
        dom_for_ratio = (
            f"{spot_row['Domestic_to_Foreign_Ratio']:.1f} : 1"
            if pd.notna(spot_row["Domestic_to_Foreign_Ratio"])
            else "N/A"
        )

        st.markdown(
            f"""
            <div class="map-spotlight">
                <div class="map-spot-badge">
                    Rank #{int(spot_row['Competition_Rank'])}{tie_suffix} • {spot_row['Region']}
                </div>
                <div class="map-spot-title">{spot_row['District']}</div>
                <div class="map-spot-grid">
                    <div class="map-spot-stat">
                        <div class="lbl">Domestic</div>
                        <div class="num">{int(spot_row['Domestic_Tourists']):,}</div>
                    </div>
                    <div class="map-spot-stat gold">
                        <div class="lbl">Foreign</div>
                        <div class="num">{int(spot_row['Foreign_Tourists']):,}</div>
                    </div>
                    <div class="map-spot-stat">
                        <div class="lbl">Total</div>
                        <div class="num">{int(spot_row['Total_Tourists']):,}</div>
                    </div>
                </div>
                <div class="top5-meta" style="margin-top:0.65rem;">
                    <strong>Foreign Share:</strong> {spot_row['Foreign_Share_Pct']:.2f}% &nbsp;|&nbsp;
                    <strong>Selection Share:</strong> {spot_row['Share_of_Total_Pct']:.2f}% &nbsp;|&nbsp;
                    <strong>Dom : For:</strong> {dom_for_ratio}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Mini Domestic vs Foreign bar chart for the selected district
        mini_fig = go.Figure(
            data=[
                go.Bar(
                    x=["Domestic", "Foreign"],
                    y=[int(spot_row["Domestic_Tourists"]), int(spot_row["Foreign_Tourists"])],
                    marker_color=[KERALA_PALETTE["backwater_teal"], KERALA_PALETTE["kasavu_gold"]],
                    text=[
                        f"{format_compact(spot_row['Domestic_Tourists'])} ({spot_row['Domestic_Share_Pct']:.1f}%)",
                        f"{format_compact(spot_row['Foreign_Tourists'])} ({spot_row['Foreign_Share_Pct']:.1f}%)",
                    ],
                    textposition="outside",
                    hovertemplate="<b>%{x} Tourists</b><br>Visits: %{y:,}<extra></extra>",
                )
            ]
        )
        mini_fig = style_plotly_figure(mini_fig, height=205)
        mini_fig.update_layout(
            title=dict(text=f"{spot_row['District']}: Visitor Breakdown", font=dict(size=12.5)),
            margin=dict(l=18, r=18, t=38, b=18),
            yaxis_title="Visits",
            showlegend=False,
        )
        max_spot = max(int(spot_row["Domestic_Tourists"]), int(spot_row["Foreign_Tourists"]), 1)
        mini_fig.update_yaxes(range=[0, max_spot * 1.32])
        st.plotly_chart(mini_fig, use_container_width=True)

        # Compact table of active districts on the map
        st.markdown("**Active Districts on Map**")
        map_table_cols = [
            "Competition_Rank",
            "District",
            "Domestic_Tourists",
            "Foreign_Tourists",
            "Total_Tourists",
        ]
        st.dataframe(
            active_df[map_table_cols],
            use_container_width=True,
            hide_index=True,
            height=275,
            column_config={
                "Competition_Rank": st.column_config.NumberColumn("#", format="%d", width="small"),
                "District": st.column_config.TextColumn("District"),
                "Domestic_Tourists": st.column_config.NumberColumn("Domestic", format="%d"),
                "Foreign_Tourists": st.column_config.NumberColumn("Foreign", format="%d"),
                "Total_Tourists": st.column_config.NumberColumn("Total", format="%d"),
            },
        )

# ===========================================================================
# TAB 3: DISTRICT COMPARISON
# ===========================================================================
with tab_compare:
    st.markdown("#### District-Wise Domestic vs. Foreign Comparison")
    ctrl_col, _ = st.columns([1.2, 2.8])
    with ctrl_col:
        bar_mode = st.radio(
            "Comparison Chart Mode",
            options=["Grouped", "Stacked"],
            horizontal=True,
        )

    comp_df = active_df.sort_values("Total_Tourists", ascending=False)
    fig_comp = go.Figure()
    fig_comp.add_trace(
        go.Bar(
            name="Domestic Tourists",
            x=comp_df["District"],
            y=comp_df["Domestic_Tourists"],
            marker_color=KERALA_PALETTE["deep_emerald"],
            hovertemplate="<b>%{x}</b><br>Domestic: %{y:,}<extra></extra>",
        )
    )
    fig_comp.add_trace(
        go.Bar(
            name="Foreign Tourists",
            x=comp_df["District"],
            y=comp_df["Foreign_Tourists"],
            marker_color=KERALA_PALETTE["kasavu_gold"],
            hovertemplate="<b>%{x}</b><br>Foreign: %{y:,}<extra></extra>",
        )
    )
    fig_comp = style_plotly_figure(fig_comp, height=430)
    fig_comp.update_layout(
        barmode="group" if bar_mode == "Grouped" else "stack",
        title=f"Domestic vs. Foreign Visits by District — {bar_mode} (Sample Data)",
        xaxis_title="District",
        yaxis_title="Number of Tourist Visits",
        xaxis_tickangle=-30,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Second row: 100% Normalized Share + Treemap
    row2_left, row2_right = st.columns([1.2, 1.0])

    with row2_left:
        share_sorted = active_df.sort_values("Foreign_Share_Pct", ascending=True)
        fig_share = go.Figure()
        fig_share.add_trace(
            go.Bar(
                name="Foreign Share (%)",
                y=share_sorted["District"],
                x=share_sorted["Foreign_Share_Pct"],
                orientation="h",
                marker_color=KERALA_PALETTE["kasavu_gold"],
                text=share_sorted["Foreign_Share_Pct"].apply(lambda v: f"{v:.1f}%"),
                textposition="auto",
                hovertemplate="<b>%{y}</b><br>Foreign Share: %{x:.2f}%<extra></extra>",
            )
        )
        fig_share.add_trace(
            go.Bar(
                name="Domestic Share (%)",
                y=share_sorted["District"],
                x=share_sorted["Domestic_Share_Pct"],
                orientation="h",
                marker_color=KERALA_PALETTE["backwater_teal"],
                hovertemplate="<b>%{y}</b><br>Domestic Share: %{x:.2f}%<extra></extra>",
            )
        )
        fig_share = style_plotly_figure(fig_share, height=440)
        fig_share.update_layout(
            barmode="stack",
            title="Visitor Mix per District (Sorted by Foreign Share %)",
            xaxis_title="Share of District Total (%)",
            xaxis_range=[0, 100],
            yaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_share, use_container_width=True)

    with row2_right:
        fig_tree = px.treemap(
            active_df,
            path=[px.Constant("Kerala (Sample Data)"), "Region", "District"],
            values="Total_Tourists",
            color="Foreign_Share_Pct",
            color_continuous_scale=[
                "#C8E6D7",
                "#2E9E6E",
                "#0B4F3C",
                "#D4A017",
            ],
            title="Regional & District Share Treemap (Color: Foreign %)",
        )
        fig_tree.update_traces(
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Total Visits: %{value:,}<br>"
                "Share of Parent: %{percentParent:.2%}<extra></extra>"
            ),
            textinfo="label+percent entry",
        )
        fig_tree = style_plotly_figure(fig_tree, height=440)
        fig_tree.update_layout(coloraxis_colorbar_title="Foreign %")
        st.plotly_chart(fig_tree, use_container_width=True)

    # Regional Summary
    st.markdown("#### 🗺️ Regional Summary (Geographic Grouping)")
    regional_df = compute_regional_summary(active_df)
    reg_col1, reg_col2 = st.columns([1.25, 1.0])
    with reg_col1:
        st.dataframe(
            regional_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Region": st.column_config.TextColumn("Region"),
                "Districts": st.column_config.NumberColumn("Districts", format="%d"),
                "Domestic_Tourists": st.column_config.NumberColumn("Domestic", format="%d"),
                "Foreign_Tourists": st.column_config.NumberColumn("Foreign", format="%d"),
                "Total_Tourists": st.column_config.NumberColumn("Total Visits", format="%d"),
                "Share_of_Total_Pct": st.column_config.ProgressColumn(
                    "Share of Total (%)", format="%.2f%%", min_value=0, max_value=100
                ),
                "Foreign_Share_Pct": st.column_config.NumberColumn("Foreign %", format="%.2f%%"),
            },
        )
    with reg_col2:
        fig_reg = px.bar(
            regional_df,
            x="Region",
            y="Total_Tourists",
            color="Region",
            color_discrete_map=REGION_COLOR_MAP,
            text=regional_df["Total_Tourists"].apply(format_compact),
            title="Total Visits by Geographic Region",
        )
        fig_reg.update_traces(textposition="outside")
        fig_reg = style_plotly_figure(fig_reg, height=265)
        fig_reg.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Visits")
        max_reg = float(regional_df["Total_Tourists"].max()) if len(regional_df) else 1.0
        fig_reg.update_yaxes(range=[0, max_reg * 1.24])
        st.plotly_chart(fig_reg, use_container_width=True)

    # Head-to-Head Comparator
    if len(active_df) >= 2:
        st.markdown("#### ⚔️ Head-to-Head District Comparator")
        district_names = active_df["District"].tolist()
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            dist_a = st.selectbox("District A", options=district_names, index=0, key="dist_a")
        with h_col2:
            dist_b = st.selectbox("District B", options=district_names, index=1, key="dist_b")

        row_a = active_df.loc[active_df["District"] == dist_a].iloc[0]
        row_b = active_df.loc[active_df["District"] == dist_b].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Total Visits (A vs B)",
            format_compact(row_a["Total_Tourists"]),
            f"{int(row_a['Total_Tourists'] - row_b['Total_Tourists']):+,} vs {dist_b}",
        )
        m2.metric(
            "Domestic Visits",
            format_compact(row_a["Domestic_Tourists"]),
            f"{int(row_a['Domestic_Tourists'] - row_b['Domestic_Tourists']):+,} vs {dist_b}",
        )
        m3.metric(
            "Foreign Visits",
            format_compact(row_a["Foreign_Tourists"]),
            f"{int(row_a['Foreign_Tourists'] - row_b['Foreign_Tourists']):+,} vs {dist_b}",
        )
        m4.metric(
            "Foreign Share (%)",
            f"{row_a['Foreign_Share_Pct']:.2f}%",
            f"{row_a['Foreign_Share_Pct'] - row_b['Foreign_Share_Pct']:+.2f} pp vs {dist_b}",
        )

    # Full District Data Table & CSV Export
    st.markdown("#### 📋 Complete District Metrics Table")
    display_cols = [
        "Competition_Rank",
        "District",
        "Region",
        "Domestic_Tourists",
        "Foreign_Tourists",
        "Total_Tourists",
        "Share_of_Total_Pct",
        "Foreign_Share_Pct",
        "Domestic_to_Foreign_Ratio",
        "Total_Z_Score",
        "Visitor_Tier",
    ]
    st.dataframe(
        active_df[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Competition_Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Domestic_Tourists": st.column_config.NumberColumn("Domestic Visits", format="%d"),
            "Foreign_Tourists": st.column_config.NumberColumn("Foreign Visits", format="%d"),
            "Total_Tourists": st.column_config.NumberColumn("Total Visits", format="%d"),
            "Share_of_Total_Pct": st.column_config.ProgressColumn(
                "Share of Total", format="%.2f%%", min_value=0, max_value=100
            ),
            "Foreign_Share_Pct": st.column_config.NumberColumn("Foreign %", format="%.2f%%"),
            "Domestic_to_Foreign_Ratio": st.column_config.NumberColumn(
                "Dom : For Ratio", format="%.1f:1"
            ),
            "Total_Z_Score": st.column_config.NumberColumn("Z-Score", format="%.2f"),
            "Visitor_Tier": st.column_config.TextColumn("Volume Tier"),
        },
    )

    csv_bytes = active_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered & Enriched CSV",
        data=csv_bytes,
        file_name="kerala_tourism_filtered_eda.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 3: STATISTICAL ANALYSIS
# ===========================================================================
with tab_stats:
    st.markdown("#### 📐 Descriptive Statistics (Pandas & NumPy)")
    desc_df = compute_descriptive_stats(active_df)
    st.dataframe(
        desc_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Total": st.column_config.NumberColumn("Total", format="%.0f"),
            "Mean": st.column_config.NumberColumn("Mean", format="%.2f"),
            "Median": st.column_config.NumberColumn("Median", format="%.2f"),
            "Std_Dev": st.column_config.NumberColumn("Std Dev", format="%.2f"),
            "Variance": st.column_config.NumberColumn("Variance", format="%.0f"),
            "Min": st.column_config.NumberColumn("Min", format="%.0f"),
            "Q1 (25%)": st.column_config.NumberColumn("Q1 (25%)", format="%.0f"),
            "Q3 (75%)": st.column_config.NumberColumn("Q3 (75%)", format="%.0f"),
            "IQR": st.column_config.NumberColumn("IQR", format="%.0f"),
            "Max": st.column_config.NumberColumn("Max", format="%.0f"),
            "Range": st.column_config.NumberColumn("Range", format="%.0f"),
            "CV (%)": st.column_config.NumberColumn("CV (%)", format="%.2f%%"),
            "Skewness": st.column_config.NumberColumn("Skewness", format="%.3f"),
            "Kurtosis": st.column_config.NumberColumn("Kurtosis", format="%.3f"),
        },
    )

    if len(active_df) >= 2:
        stat_left, stat_right = st.columns([1.25, 1.0])

        with stat_left:
            x_vals = active_df["Domestic_Tourists"].to_numpy(dtype=float)
            y_vals = active_df["Foreign_Tourists"].to_numpy(dtype=float)
            reg = compute_linear_regression(x_vals, y_vals)

            fig_scatter = px.scatter(
                active_df,
                x="Domestic_Tourists",
                y="Foreign_Tourists",
                size="Total_Tourists",
                color="Region",
                color_discrete_map=REGION_COLOR_MAP,
                hover_name="District",
                text="District",
                title=(
                    f"Domestic vs. Foreign Arrivals (r = {reg['r']:.3f}, "
                    f"R² = {reg['r_squared']:.3f})"
                ),
                custom_data=["Total_Tourists", "Foreign_Share_Pct"],
            )
            fig_scatter.update_traces(
                textposition="top center",
                textfont=dict(size=9),
                hovertemplate=(
                    "<b>%{hovertext}</b><br>"
                    "Domestic: %{x:,}<br>"
                    "Foreign: %{y:,}<br>"
                    "Total: %{customdata[0]:,}<br>"
                    "Foreign Share: %{customdata[1]:.2f}%<extra></extra>"
                ),
            )
            if np.std(x_vals) > 0:
                x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                y_line = reg["slope"] * x_line + reg["intercept"]
                fig_scatter.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name=f"OLS Fit (R² = {reg['r_squared']:.3f})",
                        line=dict(color=KERALA_PALETTE["kasavu_gold"], width=2.5, dash="dash"),
                    )
                )
            fig_scatter = style_plotly_figure(fig_scatter, height=420)
            fig_scatter.update_layout(
                xaxis_title="Domestic Tourists",
                yaxis_title="Foreign Tourists",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with stat_right:
            corr_df = compute_correlation_matrix(active_df)
            fig_corr = px.imshow(
                corr_df,
                text_auto=".3f",
                aspect="auto",
                color_continuous_scale=[
                    "#EAF4EE",
                    "#62B592",
                    "#127A6A",
                    "#0B4F3C",
                ],
                zmin=0.0 if float(corr_df.min().min()) >= 0 else -1.0,
                zmax=1.0,
                title="Pearson Correlation Matrix",
            )
            fig_corr = style_plotly_figure(fig_corr, height=420)
            fig_corr.update_layout(coloraxis_colorbar_title="r")
            st.plotly_chart(fig_corr, use_container_width=True)

    # Pareto Concentration + Boxplot
    dist_left, dist_right = st.columns([1.2, 1.0])

    with dist_left:
        pareto_df = active_df.sort_values("Total_Tourists", ascending=False).copy()
        fig_pareto = go.Figure()
        fig_pareto.add_trace(
            go.Bar(
                x=pareto_df["District"],
                y=pareto_df["Total_Tourists"],
                name="Total Visits",
                marker_color=KERALA_PALETTE["backwater_teal"],
                hovertemplate="<b>%{x}</b><br>Total: %{y:,}<extra></extra>",
            )
        )
        fig_pareto.add_trace(
            go.Scatter(
                x=pareto_df["District"],
                y=pareto_df["Cumulative_Share_Pct"],
                name="Cumulative Share (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=KERALA_PALETTE["kasavu_gold"], width=2.5),
                marker=dict(size=7, color=KERALA_PALETTE["sunset_amber"]),
                hovertemplate="<b>%{x}</b><br>Cumulative Share: %{y:.2f}%<extra></extra>",
            )
        )
        fig_pareto = style_plotly_figure(fig_pareto, height=410)
        fig_pareto.update_layout(
            title="Pareto Concentration Curve (Cumulative Visit Share)",
            xaxis_tickangle=-35,
            yaxis=dict(title="Total Tourist Visits"),
            yaxis2=dict(
                title="Cumulative Share (%)",
                overlaying="y",
                side="right",
                range=[0, 105],
                showgrid=False,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

    with dist_right:
        use_log = st.checkbox("Use log scale on distribution box plot", value=True)
        box_melt = pd.melt(
            active_df[["District", "Domestic_Tourists", "Foreign_Tourists", "Total_Tourists"]],
            id_vars="District",
            var_name="Category",
            value_name="Visits",
        )
        box_melt["Category"] = box_melt["Category"].str.replace("_", " ", regex=False)
        fig_box = px.box(
            box_melt,
            x="Category",
            y="Visits",
            color="Category",
            points="all",
            hover_data=["District"],
            color_discrete_sequence=[
                KERALA_PALETTE["backwater_teal"],
                KERALA_PALETTE["kasavu_gold"],
                KERALA_PALETTE["deep_emerald"],
            ],
            title="Spread & Outlier Check (Box Plot)",
        )
        if use_log and (box_melt["Visits"] > 0).all():
            fig_box.update_yaxes(type="log")
        fig_box = style_plotly_figure(fig_box, height=370)
        fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="Tourist Visits")
        st.plotly_chart(fig_box, use_container_width=True)

    # IQR Outlier Table
    st.markdown("#### 🔍 Outlier Detection (1.5 × IQR Fence Method)")
    if len(active_df) >= 4:
        outliers_df = detect_outliers_iqr(active_df)
        st.dataframe(
            outliers_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Q1": st.column_config.NumberColumn("Q1", format="%.0f"),
                "Q3": st.column_config.NumberColumn("Q3", format="%.0f"),
                "IQR": st.column_config.NumberColumn("IQR", format="%.0f"),
                "Lower_Fence": st.column_config.NumberColumn("Lower Fence", format="%.0f"),
                "Upper_Fence": st.column_config.NumberColumn("Upper Fence", format="%.0f"),
                "Outlier_Count": st.column_config.NumberColumn("# Outliers", format="%d"),
            },
        )
    else:
        st.info("Select at least 4 districts to compute IQR outlier fences.")

# ===========================================================================
# TAB 4: MATPLOTLIB & SEABORN STATIC GALLERY
# ===========================================================================
with tab_static:
    st.markdown("#### 🖼️ Publication-Quality Matplotlib & Seaborn Charts")
    st.caption(
        "These figures are generated by `analysis.py` using Matplotlib and Seaborn "
        "with the same Kerala-inspired palette and active sidebar filters. "
        "Click any download button to export a high-DPI PNG."
    )

    g_col1, g_col2 = st.columns([1.35, 1.0])
    with g_col1:
        fig_mpl_comp = create_matplotlib_district_comparison(active_df)
        st.pyplot(fig_mpl_comp, use_container_width=True)
        st.download_button(
            "⬇️ Download District Comparison (PNG)",
            data=fig_to_png_bytes(fig_mpl_comp),
            file_name="kerala_district_comparison_matplotlib.png",
            mime="image/png",
            key="dl_mpl_comp",
        )
        plt.close(fig_mpl_comp)

    with g_col2:
        fig_mpl_pie = create_matplotlib_pie_chart(active_df)
        st.pyplot(fig_mpl_pie, use_container_width=True)
        st.download_button(
            "⬇️ Download Domestic vs Foreign Pie (PNG)",
            data=fig_to_png_bytes(fig_mpl_pie),
            file_name="kerala_domestic_vs_foreign_pie.png",
            mime="image/png",
            key="dl_mpl_pie",
        )
        plt.close(fig_mpl_pie)

    g_col3, g_col4 = st.columns([1.2, 1.0])
    with g_col3:
        fig_sns_top5 = create_seaborn_top_districts_chart(active_df, top_n=5)
        st.pyplot(fig_sns_top5, use_container_width=True)
        st.download_button(
            "⬇️ Download Top 5 Districts Chart (PNG)",
            data=fig_to_png_bytes(fig_sns_top5),
            file_name="kerala_top5_districts_seaborn.png",
            mime="image/png",
            key="dl_sns_top5",
        )
        plt.close(fig_sns_top5)

    with g_col4:
        fig_sns_corr = create_seaborn_correlation_heatmap(active_df)
        st.pyplot(fig_sns_corr, use_container_width=True)
        st.download_button(
            "⬇️ Download Correlation Heatmap (PNG)",
            data=fig_to_png_bytes(fig_sns_corr),
            file_name="kerala_correlation_heatmap_seaborn.png",
            mime="image/png",
            key="dl_sns_corr",
        )
        plt.close(fig_sns_corr)

    fig_sns_dist = create_seaborn_distribution_and_regression(active_df)
    st.pyplot(fig_sns_dist, use_container_width=True)
    st.download_button(
        "⬇️ Download Distribution & Regression Panel (PNG)",
        data=fig_to_png_bytes(fig_sns_dist),
        file_name="kerala_distribution_regression_seaborn.png",
        mime="image/png",
        key="dl_sns_dist",
    )
    plt.close(fig_sns_dist)

# ===========================================================================
# TAB 5: DATA CLEANING & AUDIT
# ===========================================================================
with tab_clean:
    st.markdown("#### 🧹 Data Cleaning & Integrity Audit")
    if cleaning_report["total_missing_before"] == 0 and cleaning_report["exact_duplicates_removed"] == 0 and cleaning_report["total_mismatches_reconciled"] == 0:
        st.success(f"**Status:** {cleaning_report['data_quality_status']}")
    else:
        st.warning(f"**Status:** {cleaning_report['data_quality_status']}")

    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Rows (Before → After)", f"{cleaning_report['initial_rows']} → {cleaning_report['final_rows']}")
    a2.metric("Unique Districts", f"{cleaning_report['unique_districts']} / 14")
    a3.metric("Missing (Before → After)", f"{cleaning_report['total_missing_before']} → {cleaning_report['total_missing_after']}")
    a4.metric("Duplicates Removed", str(cleaning_report["exact_duplicates_removed"]))
    a5.metric("Total = Dom + For", "PASS ✓" if cleaning_report["total_sum_matches"] else "FIXED")

    audit_left, audit_right = st.columns(2)
    with audit_left:
        st.markdown("**Column-Level Missing Value Audit**")
        missing_table = pd.DataFrame(
            [
                {
                    "Column": col,
                    "Missing Before": cleaning_report["missing_before"][col],
                    "Missing After": cleaning_report["missing_after"][col],
                    "Data Type (Cleaned)": str(base_df[col].dtype),
                }
                for col in REQUIRED_COLUMNS
            ]
        )
        st.dataframe(missing_table, use_container_width=True, hide_index=True)

    with audit_right:
        st.markdown("**Automated Cleaning Pipeline Steps**")
        pipeline_checks = [
            f"1. **Header & Schema Validation:** Verified required columns `{', '.join(REQUIRED_COLUMNS)}`.",
            f"2. **Text Normalization:** Trimmed whitespace on `{cleaning_report['whitespace_trimmed_count']}` district label(s); removed `{cleaning_report['empty_districts_removed']}` blank row(s).",
            f"3. **Deduplication:** Removed `{cleaning_report['exact_duplicates_removed']}` exact duplicate row(s); merged `{cleaning_report['duplicate_districts_merged']}` repeated district name(s).",
            f"4. **Numeric Coercion & Bounds:** Coerced `{cleaning_report['numeric_coerced_to_nan']}` non-numeric value(s); clipped `{cleaning_report['negative_values_clipped']}` negative value(s).",
            f"5. **Arithmetic Reconciliation:** Recomputed `{cleaning_report['total_mismatches_reconciled']}` mismatched and `{cleaning_report['total_missing_reconciled']}` missing total(s) to guarantee `Total = Domestic + Foreign`.",
            "6. **Feature Engineering:** Added geographic `Region`, visitor share percentages, `Domestic_to_Foreign_Ratio`, deterministic & competition ranks, Z-scores, and quartile volume tiers.",
        ]
        for step in pipeline_checks:
            st.markdown(step)

    st.markdown("**Raw vs. Cleaned/Enriched Dataset Preview**")
    prev_raw, prev_clean = st.columns(2)
    with prev_raw:
        st.caption("Raw Input CSV (`kerala_tourism_cleaned.csv` or upload)")
        st.dataframe(raw_df, use_container_width=True, hide_index=True, height=340)
    with prev_clean:
        st.caption("Cleaned & Enriched Output (All Districts)")
        st.dataframe(base_df, use_container_width=True, hide_index=True, height=340)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="kerala-footer">
        Built with <strong>Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly &amp; Streamlit</strong> •
        Inspired by Kerala — <em>God's Own Country</em> 🌴<br>
        All figures come from <code>kerala_tourism_cleaned.csv</code> (<strong>sample data</strong>, non-official).
    </div>
    """,
    unsafe_allow_html=True,
)
