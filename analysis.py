"""
Kerala Tourism Exploratory Data Analysis (EDA) Engine.

NOTE: The bundled dataset (`kerala_tourism_cleaned.csv`) is SAMPLE DATA
for educational and portfolio EDA purposes — it does not represent
official Kerala Tourism Department statistics.

Run directly from the terminal to print the full EDA report and export
publication-quality Matplotlib / Seaborn charts to `outputs/charts/`:

    python analysis.py
"""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths & Kerala-Inspired Design Palette
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "kerala_tourism_cleaned.csv"
CHARTS_OUTPUT_DIR = BASE_DIR / "outputs" / "charts"

REQUIRED_COLUMNS = [
    "District",
    "Domestic_Tourists",
    "Foreign_Tourists",
    "Total_Tourists",
]

# Geographic classification of Kerala's 14 districts (analytical grouping only)
DISTRICT_REGION_MAP: dict[str, str] = {
    "Thiruvananthapuram": "South Kerala",
    "Kollam": "South Kerala",
    "Pathanamthitta": "South Kerala",
    "Alappuzha": "South Kerala",
    "Kottayam": "Central Kerala",
    "Idukki": "Central Kerala",
    "Ernakulam": "Central Kerala",
    "Thrissur": "Central Kerala",
    "Palakkad": "Central Kerala",
    "Malappuram": "North Kerala",
    "Kozhikode": "North Kerala",
    "Wayanad": "North Kerala",
    "Kannur": "North Kerala",
    "Kasaragod": "North Kerala",
}

# Colors inspired by Kerala backwaters, lush tea hills, and kasavu gold
KERALA_PALETTE = {
    "deep_emerald": "#0B4F3C",
    "backwater_teal": "#127A6A",
    "palm_green": "#2E9E6E",
    "mint_mist": "#A8D5C2",
    "kasavu_gold": "#D4A017",
    "sunset_amber": "#E07A2F",
    "ivory_bg": "#F7F8F3",
    "card_bg": "#FFFFFF",
    "slate_text": "#1E2D28",
    "muted_text": "#5C6E67",
    "grid_line": "#DDE5DF",
}

NUMERIC_COLS = ["Domestic_Tourists", "Foreign_Tourists", "Total_Tourists"]

# Local GeoJSON candidates checked before fetching online boundary data
KERALA_GEOJSON_LOCAL_CANDIDATES: list[Path] = [
    BASE_DIR / "kerala_districts.geojson",
    BASE_DIR / "district.geojson",
    BASE_DIR / "Kerala_districts.geojson",
]

# Verified public open-source GeoJSON URLs for Kerala's 14 districts
KERALA_GEOJSON_URLS: list[tuple[str, str]] = [
    (
        "geohacker/kerala (DataMeet)",
        "https://raw.githubusercontent.com/geohacker/kerala/master/geojsons/district.geojson",
    ),
    (
        "opendatakerala/kl_district (OSM)",
        "https://raw.githubusercontent.com/opendatakerala/kl_district/main/geojson/Kerala_districts.geojson",
    ),
]

# Real geographic coordinates (lat, lon) of Kerala's 14 districts
# Used for map label placement and offline fallback scatter map only (no tourist stats)
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "Kasaragod": (12.50, 75.05),
    "Kannur": (12.00, 75.55),
    "Wayanad": (11.68, 76.16),
    "Kozhikode": (11.36, 75.84),
    "Malappuram": (11.07, 76.12),
    "Palakkad": (10.77, 76.60),
    "Thrissur": (10.52, 76.24),
    "Ernakulam": (10.08, 76.42),
    "Idukki": (9.85, 77.04),
    "Kottayam": (9.62, 76.60),
    "Alappuzha": (9.38, 76.35),
    "Pathanamthitta": (9.26, 76.86),
    "Kollam": (8.94, 76.72),
    "Thiruvananthapuram": (8.55, 76.98),
}

# Common historical and spelling variants mapped to canonical CSV district names
DISTRICT_ALIASES: dict[str, str] = {
    "thiruvananthapuram": "Thiruvananthapuram",
    "trivandrum": "Thiruvananthapuram",
    "thiruvanathapuram": "Thiruvananthapuram",
    "kollam": "Kollam",
    "quilon": "Kollam",
    "pathanamthitta": "Pathanamthitta",
    "alappuzha": "Alappuzha",
    "alleppey": "Alappuzha",
    "kottayam": "Kottayam",
    "idukki": "Idukki",
    "ernakulam": "Ernakulam",
    "kochi": "Ernakulam",
    "cochin": "Ernakulam",
    "thrissur": "Thrissur",
    "trichur": "Thrissur",
    "palakkad": "Palakkad",
    "palghat": "Palakkad",
    "malappuram": "Malappuram",
    "kozhikode": "Kozhikode",
    "calicut": "Kozhikode",
    "wayanad": "Wayanad",
    "wynad": "Wayanad",
    "kannur": "Kannur",
    "cannanore": "Kannur",
    "kasaragod": "Kasaragod",
    "kasargod": "Kasaragod",
    "kasargode": "Kasaragod",
}

_GEOJSON_PREFERRED_KEYS = (
    "canonical_district",
    "DISTRICT",
    "district",
    "District",
    "DTName",
    "dtname",
    "DISTRICT_NAME",
    "district_name",
    "NAME_2",
    "NAME",
    "name",
    "Name",
)


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def format_compact(value: float) -> str:
    """Format large tourist counts cleanly (e.g., 14.79M, 838.0K)."""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,.0f}"


def configure_plot_theme() -> None:
    """Apply a consistent Kerala-inspired Matplotlib & Seaborn visual style."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": KERALA_PALETTE["card_bg"],
            "axes.facecolor": KERALA_PALETTE["ivory_bg"],
            "axes.edgecolor": KERALA_PALETTE["grid_line"],
            "axes.labelcolor": KERALA_PALETTE["slate_text"],
            "axes.titlecolor": KERALA_PALETTE["deep_emerald"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "grid.color": KERALA_PALETTE["grid_line"],
            "grid.linewidth": 0.8,
            "xtick.color": KERALA_PALETTE["muted_text"],
            "ytick.color": KERALA_PALETTE["slate_text"],
            "font.family": "DejaVu Sans",
            "legend.frameon": True,
            "legend.facecolor": KERALA_PALETTE["card_bg"],
            "legend.edgecolor": KERALA_PALETTE["grid_line"],
        }
    )


def fig_to_png_bytes(fig: plt.Figure, dpi: int = 180) -> bytes:
    """Convert a Matplotlib figure into PNG bytes for downloads."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Kerala District GeoJSON Loader & Geometry Helpers (No extra dependencies)
# ---------------------------------------------------------------------------
def _ring_signed_area(ring: list[list[float]]) -> float:
    """Return twice the signed planar area (positive = CCW, negative = CW)."""
    n = len(ring)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n - 1):
        x1, y1 = float(ring[i][0]), float(ring[i][1])
        x2, y2 = float(ring[i + 1][0]), float(ring[i + 1][1])
        total += (x1 * y2) - (x2 * y1)
    if ring[0][0] != ring[-1][0] or ring[0][1] != ring[-1][1]:
        x1, y1 = float(ring[-1][0]), float(ring[-1][1])
        x2, y2 = float(ring[0][0]), float(ring[0][1])
        total += (x1 * y2) - (x2 * y1)
    return total


def _rewind_polygon_rings(rings: list[list[list[float]]]) -> list[list[list[float]]]:
    """Enforce d3-geo winding: CW exterior ring (area < 0), CCW holes (area > 0)."""
    rewound: list[list[list[float]]] = []
    for idx, ring in enumerate(rings):
        area = _ring_signed_area(ring)
        if idx == 0 and area > 0:
            rewound.append(list(reversed(ring)))
        elif idx > 0 and area < 0:
            rewound.append(list(reversed(ring)))
        else:
            rewound.append(ring)
    return rewound


def _rewind_geometry_for_plotly(geometry: dict[str, Any]) -> dict[str, Any]:
    """Normalize Polygon/MultiPolygon winding so Plotly go.Choropleth never inverts."""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return geometry

    if geom_type == "Polygon":
        return {**geometry, "coordinates": _rewind_polygon_rings(coords)}
    if geom_type == "MultiPolygon":
        return {
            **geometry,
            "coordinates": [_rewind_polygon_rings(poly) for poly in coords],
        }
    return geometry


def _normalize_district_token(value: Any) -> str:
    """Normalize a GeoJSON property string for district alias matching."""
    text = str(value).strip().lower()
    if text.endswith(" district"):
        text = text[: -len(" district")].strip()
    return text


def _extract_canonical_district(properties: dict[str, Any]) -> str | None:
    """Find and normalize the Kerala district name from a GeoJSON feature."""
    for key in _GEOJSON_PREFERRED_KEYS:
        if key in properties and properties[key] is not None:
            matched = DISTRICT_ALIASES.get(_normalize_district_token(properties[key]))
            if matched:
                return matched
    for value in properties.values():
        if isinstance(value, str):
            matched = DISTRICT_ALIASES.get(_normalize_district_token(value))
            if matched:
                return matched
    return None


def _prepare_kerala_geojson(raw_geojson: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Tag each feature with `canonical_district` and fix polygon winding."""
    features = raw_geojson.get("features")
    if not isinstance(features, list) or not features:
        return None, []

    cleaned_features: list[dict[str, Any]] = []
    matched_districts: set[str] = set()
    for feature in features:
        props = dict(feature.get("properties") or {})
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict):
            continue
        canonical = _extract_canonical_district(props)
        if not canonical:
            continue
        props["canonical_district"] = canonical
        cleaned_features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": _rewind_geometry_for_plotly(geometry),
            }
        )
        matched_districts.add(canonical)

    if not cleaned_features:
        return None, []

    return (
        {"type": "FeatureCollection", "features": cleaned_features},
        sorted(matched_districts),
    )


def load_kerala_geojson(timeout_seconds: int = 8) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Load Kerala's 14-district boundary GeoJSON for choropleth mapping.

    Checks local candidate files in the project folder first, then tries
    verified open-source raw GitHub GeoJSON URLs. Returns `(None, info)`
    gracefully if offline so the dashboard can fall back cleanly.
    """
    errors: list[str] = []

    for candidate in KERALA_GEOJSON_LOCAL_CANDIDATES:
        if candidate.exists():
            try:
                raw_obj = json.loads(candidate.read_text(encoding="utf-8"))
                prepared, matched = _prepare_kerala_geojson(raw_obj)
                if prepared and len(matched) == 14:
                    return prepared, {
                        "mode": "local",
                        "source": candidate.name,
                        "matched_count": len(matched),
                        "errors": errors,
                    }
                errors.append(
                    f"Local file '{candidate.name}' matched {len(matched)}/14 districts."
                )
            except Exception as exc:
                errors.append(f"Local file '{candidate.name}' failed: {exc}")

    for label, url in KERALA_GEOJSON_URLS:
        try:
            req = Request(url, headers={"User-Agent": "KeralaTourismEDA/1.0"})
            with urlopen(req, timeout=timeout_seconds) as response:
                raw_obj = json.loads(response.read().decode("utf-8"))
            prepared, matched = _prepare_kerala_geojson(raw_obj)
            if prepared and len(matched) == 14:
                return prepared, {
                    "mode": "remote",
                    "source": label,
                    "url": url,
                    "matched_count": len(matched),
                    "errors": errors,
                }
            errors.append(f"Source '{label}' matched {len(matched)}/14 districts.")
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            errors.append(f"Source '{label}' unavailable: {exc}")

    return None, {
        "mode": "unavailable",
        "source": "Geographic Coordinate Fallback",
        "matched_count": 0,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Data Loading, Cleaning & Feature Engineering
# ---------------------------------------------------------------------------
def load_raw_data(source: str | Path | Any = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the CSV dataset from a file path or file-like buffer."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. Place kerala_tourism_cleaned.csv "
                f"in '{BASE_DIR}' and try again."
            )
        return pd.read_csv(path)
    return pd.read_csv(source)


def clean_and_enrich_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Validate, clean, and enrich the Kerala tourism dataset.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned/enriched DataFrame and a structured cleaning audit dictionary.
    """
    df = raw_df.copy()
    initial_rows = int(len(df))
    initial_cols = list(df.columns)

    # Normalize column headers by stripping whitespace
    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    # Keep known required columns in canonical order plus any extra columns
    extra_cols = [col for col in df.columns if col not in REQUIRED_COLUMNS]
    df = df[REQUIRED_COLUMNS + extra_cols].copy()

    # Audit missing values before cleaning
    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    total_missing_before = sum(missing_before.values())

    # Standardize district names
    whitespace_fixed = int(
        (df["District"].astype(str) != df["District"].astype(str).str.strip()).sum()
    )
    df["District"] = df["District"].astype(str).str.strip()
    empty_district_mask = df["District"].eq("") | df["District"].str.lower().eq("nan")
    empty_districts_removed = int(empty_district_mask.sum())
    df = df.loc[~empty_district_mask].copy()

    # Remove exact duplicate rows
    exact_duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Coerce numeric columns cleanly and track invalid entries
    coerced_to_nan = 0
    negative_values_clipped = 0
    for col in NUMERIC_COLS:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        coerced_to_nan += max(0, after_na - before_na)

        neg_count = int((df[col] < 0).sum())
        negative_values_clipped += neg_count
        if neg_count > 0:
            df[col] = df[col].clip(lower=0)

    # Impute missing Domestic/Foreign with median before reconciling Total
    for col in ("Domestic_Tourists", "Foreign_Tourists"):
        if df[col].isna().any():
            median_val = float(df[col].median()) if df[col].notna().any() else 0.0
            df[col] = df[col].fillna(median_val)

    # Reconcile Total_Tourists against Domestic + Foreign
    computed_total = df["Domestic_Tourists"] + df["Foreign_Tourists"]
    total_missing_mask = df["Total_Tourists"].isna()
    total_mismatch_mask = (~total_missing_mask) & (
        (df["Total_Tourists"] - computed_total).abs() > 1e-6
    )
    total_mismatches_reconciled = int(total_mismatch_mask.sum())
    total_missing_reconciled = int(total_missing_mask.sum())
    if total_missing_reconciled > 0 or total_mismatches_reconciled > 0:
        df["Total_Tourists"] = computed_total

    # Cast visitor counts to integer when values are whole numbers
    for col in NUMERIC_COLS:
        if np.all(np.isclose(df[col].to_numpy(dtype=float), np.round(df[col].to_numpy(dtype=float)))):
            df[col] = df[col].round().astype(np.int64)

    # Handle duplicate district names (if any exist in user-uploaded data)
    duplicate_districts_merged = int(df["District"].duplicated().sum())
    if duplicate_districts_merged > 0:
        df = (
            df.groupby("District", as_index=False)[NUMERIC_COLS]
            .sum()
            .reset_index(drop=True)
        )

    # Map Kerala districts to geographic regions (analytical grouping only)
    df["Region"] = df["District"].map(DISTRICT_REGION_MAP).fillna("Other / Unmapped")

    # Deterministic sort: Total desc, Foreign desc, District asc
    df = df.sort_values(
        by=["Total_Tourists", "Foreign_Tourists", "District"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    # Enrich with analytical features
    df = add_derived_metrics(df)

    # Build audit report
    missing_after = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    unique_districts = int(df["District"].nunique())
    unmapped_districts = sorted(
        df.loc[df["Region"] == "Other / Unmapped", "District"].tolist()
    )

    cleaning_report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": int(len(df)),
        "initial_columns": initial_cols,
        "unique_districts": unique_districts,
        "all_14_districts_present": (
            unique_districts == 14 and len(unmapped_districts) == 0
        ),
        "missing_before": missing_before,
        "total_missing_before": total_missing_before,
        "missing_after": missing_after,
        "total_missing_after": sum(missing_after.values()),
        "whitespace_trimmed_count": whitespace_fixed,
        "empty_districts_removed": empty_districts_removed,
        "exact_duplicates_removed": exact_duplicates_removed,
        "duplicate_districts_merged": duplicate_districts_merged,
        "numeric_coerced_to_nan": coerced_to_nan,
        "negative_values_clipped": negative_values_clipped,
        "total_missing_reconciled": total_missing_reconciled,
        "total_mismatches_reconciled": total_mismatches_reconciled,
        "unmapped_districts": unmapped_districts,
        "total_sum_matches": bool(
            (df["Domestic_Tourists"] + df["Foreign_Tourists"] == df["Total_Tourists"]).all()
        ),
        "data_quality_status": (
            "Clean — Passed all validation checks"
            if (
                total_missing_before == 0
                and exact_duplicates_removed == 0
                and duplicate_districts_merged == 0
                and coerced_to_nan == 0
                and negative_values_clipped == 0
                and total_mismatches_reconciled == 0
                and empty_districts_removed == 0
            )
            else "Cleaned — Issues detected and resolved"
        ),
    }

    return df, cleaning_report


def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute shares, ratios, ranks, z-scores, and tiers for a DataFrame."""
    out = df.copy()
    if out.empty:
        return out

    out = out.sort_values(
        by=["Total_Tourists", "Foreign_Tourists", "District"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    total_safe = np.where(out["Total_Tourists"] > 0, out["Total_Tourists"], np.nan)
    foreign_safe = np.where(out["Foreign_Tourists"] > 0, out["Foreign_Tourists"], np.nan)
    state_total = float(out["Total_Tourists"].sum())

    out["Domestic_Share_Pct"] = np.round((out["Domestic_Tourists"] / total_safe) * 100.0, 2)
    out["Foreign_Share_Pct"] = np.round((out["Foreign_Tourists"] / total_safe) * 100.0, 2)
    out["Share_of_Total_Pct"] = (
        np.round((out["Total_Tourists"] / state_total) * 100.0, 2)
        if state_total > 0
        else 0.0
    )
    out["Cumulative_Share_Pct"] = np.round(out["Share_of_Total_Pct"].cumsum(), 2)
    out["Domestic_to_Foreign_Ratio"] = np.round(
        out["Domestic_Tourists"] / foreign_safe, 2
    )

    out["Rank_Position"] = np.arange(1, len(out) + 1)
    out["Competition_Rank"] = (
        out["Total_Tourists"].rank(method="min", ascending=False).astype(int)
    )

    std_total = float(out["Total_Tourists"].std(ddof=1)) if len(out) > 1 else 0.0
    mean_total = float(out["Total_Tourists"].mean())
    if std_total > 0 and not np.isnan(std_total):
        out["Total_Z_Score"] = np.round((out["Total_Tourists"] - mean_total) / std_total, 2)
    else:
        out["Total_Z_Score"] = 0.0

    # Dynamic quartile-based visitor volume tiers
    if len(out) >= 4:
        q25, q50, q75 = np.percentile(out["Total_Tourists"], [25, 50, 75])
        conditions = [
            out["Total_Tourists"] >= q75,
            out["Total_Tourists"] >= q50,
            out["Total_Tourists"] >= q25,
        ]
        choices = ["Top Tier", "Upper-Mid", "Lower-Mid"]
        out["Visitor_Tier"] = np.select(conditions, choices, default="Emerging")
    else:
        out["Visitor_Tier"] = "Selected"

    return out


# ---------------------------------------------------------------------------
# Statistical Analysis Functions
# ---------------------------------------------------------------------------
def compute_summary_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level KPI metrics from the active DataFrame."""
    if df.empty:
        return {
            "district_count": 0,
            "total_tourists": 0,
            "total_domestic": 0,
            "total_foreign": 0,
            "domestic_pct": 0.0,
            "foreign_pct": 0.0,
            "avg_total": 0.0,
            "median_total": 0.0,
            "top_district": "N/A",
            "top_district_visits": 0,
            "lowest_district": "N/A",
            "lowest_district_visits": 0,
            "highest_foreign_share_district": "N/A",
            "highest_foreign_share_pct": 0.0,
            "top5_total": 0,
            "top5_share_pct": 0.0,
            "tied_totals": {},
        }

    ordered = df.sort_values(
        by=["Total_Tourists", "Foreign_Tourists", "District"],
        ascending=[False, False, True],
    )
    total_dom = int(ordered["Domestic_Tourists"].sum())
    total_for = int(ordered["Foreign_Tourists"].sum())
    grand_total = int(ordered["Total_Tourists"].sum())

    top_row = ordered.iloc[0]
    bottom_row = ordered.iloc[-1]

    share_series = np.where(
        ordered["Total_Tourists"] > 0,
        (ordered["Foreign_Tourists"] / ordered["Total_Tourists"]) * 100.0,
        0.0,
    )
    max_for_share_idx = int(np.argmax(share_series))
    max_for_share_row = ordered.iloc[max_for_share_idx]

    top5 = ordered.head(min(5, len(ordered)))
    top5_total = int(top5["Total_Tourists"].sum())

    # Identify any ties in Total_Tourists
    counts = ordered["Total_Tourists"].value_counts()
    tied_totals = {
        int(val): sorted(
            ordered.loc[ordered["Total_Tourists"] == val, "District"].tolist()
        )
        for val, cnt in counts.items()
        if cnt > 1
    }

    return {
        "district_count": int(len(ordered)),
        "total_tourists": grand_total,
        "total_domestic": total_dom,
        "total_foreign": total_for,
        "domestic_pct": round((total_dom / grand_total) * 100.0, 2) if grand_total else 0.0,
        "foreign_pct": round((total_for / grand_total) * 100.0, 2) if grand_total else 0.0,
        "avg_total": float(ordered["Total_Tourists"].mean()),
        "median_total": float(ordered["Total_Tourists"].median()),
        "top_district": str(top_row["District"]),
        "top_district_visits": int(top_row["Total_Tourists"]),
        "lowest_district": str(bottom_row["District"]),
        "lowest_district_visits": int(bottom_row["Total_Tourists"]),
        "highest_foreign_share_district": str(max_for_share_row["District"]),
        "highest_foreign_share_pct": round(float(share_series[max_for_share_idx]), 2),
        "top5_total": top5_total,
        "top5_share_pct": (
            round((top5_total / grand_total) * 100.0, 2) if grand_total else 0.0
        ),
        "tied_totals": tied_totals,
    }


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean descriptive statistics table using Pandas & NumPy."""
    rows: list[dict[str, Any]] = []
    for col in NUMERIC_COLS:
        series = df[col].dropna().astype(float)
        if series.empty:
            continue
        q1 = float(np.percentile(series, 25))
        q3 = float(np.percentile(series, 75))
        iqr = q3 - q1
        mean_val = float(series.mean())
        std_val = float(series.std(ddof=1)) if len(series) > 1 else np.nan
        cv_pct = (std_val / mean_val * 100.0) if (mean_val and not np.isnan(std_val)) else np.nan
        rows.append(
            {
                "Metric": col.replace("_", " "),
                "Count": int(series.count()),
                "Total": float(series.sum()),
                "Mean": round(mean_val, 2),
                "Median": round(float(series.median()), 2),
                "Std_Dev": round(std_val, 2) if not np.isnan(std_val) else np.nan,
                "Variance": round(float(series.var(ddof=1)), 2) if len(series) > 1 else np.nan,
                "Min": float(series.min()),
                "Q1 (25%)": round(q1, 2),
                "Q3 (75%)": round(q3, 2),
                "IQR": round(iqr, 2),
                "Max": float(series.max()),
                "Range": float(series.max() - series.min()),
                "CV (%)": round(cv_pct, 2) if not np.isnan(cv_pct) else np.nan,
                "Skewness": round(float(series.skew()), 3) if len(series) > 2 else np.nan,
                "Kurtosis": round(float(series.kurt()), 3) if len(series) > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Detect statistical outliers across visitor metrics using the 1.5×IQR rule."""
    records: list[dict[str, Any]] = []
    if len(df) < 4:
        return pd.DataFrame(
            columns=["Metric", "Q1", "Q3", "IQR", "Lower_Fence", "Upper_Fence", "Outliers"]
        )

    for col in NUMERIC_COLS:
        values = df[col].astype(float)
        q1 = float(np.percentile(values, 25))
        q3 = float(np.percentile(values, 75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_df = df.loc[(values < lower_fence) | (values > upper_fence)]
        outlier_names = [
            f"{row['District']} ({int(row[col]):,})"
            for _, row in outlier_df.iterrows()
        ]
        records.append(
            {
                "Metric": col.replace("_", " "),
                "Q1": round(q1, 0),
                "Q3": round(q3, 0),
                "IQR": round(iqr, 0),
                "Lower_Fence": round(max(0.0, lower_fence), 0),
                "Upper_Fence": round(upper_fence, 0),
                "Outlier_Count": len(outlier_names),
                "Outliers": ", ".join(outlier_names) if outlier_names else "None",
            }
        )
    return pd.DataFrame(records)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix between numeric tourist metrics."""
    if len(df) < 2:
        return pd.DataFrame()
    corr = df[NUMERIC_COLS].corr(method="pearson")
    pretty_names = [c.replace("_", " ") for c in NUMERIC_COLS]
    corr.index = pretty_names
    corr.columns = pretty_names
    return corr


def compute_linear_regression(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute simple OLS linear fit using NumPy (no statsmodels dependency)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 2 or np.std(x_arr) == 0:
        return {"slope": 0.0, "intercept": float(np.mean(y_arr)) if len(y_arr) else 0.0, "r": 0.0, "r_squared": 0.0}

    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    r_matrix = np.corrcoef(x_arr, y_arr)
    r_val = float(r_matrix[0, 1]) if not np.isnan(r_matrix[0, 1]) else 0.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r": r_val,
        "r_squared": float(r_val**2),
    }


def compute_regional_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate visitor counts by geographic Kerala region."""
    if df.empty or "Region" not in df.columns:
        return pd.DataFrame()
    grouped = (
        df.groupby("Region", as_index=False)
        .agg(
            Districts=("District", "count"),
            Domestic_Tourists=("Domestic_Tourists", "sum"),
            Foreign_Tourists=("Foreign_Tourists", "sum"),
            Total_Tourists=("Total_Tourists", "sum"),
        )
        .sort_values("Total_Tourists", ascending=False)
        .reset_index(drop=True)
    )
    grand_total = float(grouped["Total_Tourists"].sum())
    grouped["Share_of_Total_Pct"] = (
        np.round((grouped["Total_Tourists"] / grand_total) * 100.0, 2)
        if grand_total > 0
        else 0.0
    )
    grouped["Foreign_Share_Pct"] = np.where(
        grouped["Total_Tourists"] > 0,
        np.round((grouped["Foreign_Tourists"] / grouped["Total_Tourists"]) * 100.0, 2),
        0.0,
    )
    return grouped


def generate_key_insights(df: pd.DataFrame) -> list[str]:
    """Generate accurate, data-driven textual insights directly from the DataFrame."""
    if df.empty:
        return ["No districts selected. Adjust sidebar filters to inspect insights."]

    kpis = compute_summary_kpis(df)
    insights: list[str] = [
        (
            f"**Visitor Volume & Mix:** Across the **{kpis['district_count']} selected "
            f"district(s)**, sample data records **{kpis['total_tourists']:,}** total "
            f"visits — **{kpis['total_domestic']:,}** domestic (**{kpis['domestic_pct']:.2f}%**) "
            f"and **{kpis['total_foreign']:,}** foreign (**{kpis['foreign_pct']:.2f}%**)."
        ),
        (
            f"**Top Destination:** **{kpis['top_district']}** leads with "
            f"**{kpis['top_district_visits']:,}** visits, while "
            f"**{kpis['lowest_district']}** records the fewest at "
            f"**{kpis['lowest_district_visits']:,}** visits"
            + (
                f" (a **{kpis['top_district_visits'] / kpis['lowest_district_visits']:.2f}×** gap)."
                if kpis["lowest_district_visits"] > 0 and kpis["district_count"] > 1
                else "."
            )
        ),
    ]

    if kpis["district_count"] >= 5:
        insights.append(
            f"**Top-5 Concentration:** The top 5 districts account for "
            f"**{kpis['top5_total']:,}** visits (**{kpis['top5_share_pct']:.2f}%** of the "
            f"total sample visits), showing moderate concentration in major hubs."
        )

    insights.append(
        f"**International Appeal:** **{kpis['highest_foreign_share_district']}** has "
        f"the highest share of foreign tourists (**{kpis['highest_foreign_share_pct']:.2f}%** "
        f"of its own total visits)."
    )

    if kpis["tied_totals"]:
        tie_parts = [
            f"{', '.join(names)} ({total:,})"
            for total, names in sorted(kpis["tied_totals"].items(), reverse=True)
        ]
        insights.append(
            f"**Tie Noted:** Exact tie(s) in total visits: **{' ; '.join(tie_parts)}**. "
            f"Rankings break ties by higher foreign tourist count, then alphabetically."
        )

    if len(df) >= 2:
        reg = compute_linear_regression(
            df["Domestic_Tourists"].to_numpy(), df["Foreign_Tourists"].to_numpy()
        )
        insights.append(
            f"**Domestic–Foreign Relationship:** Pearson correlation `r = {reg['r']:.3f}` "
            f"(`R² = {reg['r_squared']:.3f}`), indicating how closely foreign arrivals "
            f"track domestic volume across the selected districts."
        )

    if len(df) >= 4:
        outliers_df = detect_outliers_iqr(df)
        total_out_row = outliers_df.loc[outliers_df["Metric"] == "Total Tourists"]
        if not total_out_row.empty:
            out_text = str(total_out_row.iloc[0]["Outliers"])
            if out_text != "None":
                insights.append(
                    f"**Statistical Outlier (1.5×IQR):** For total tourists, **{out_text}** "
                    f"lies above the upper fence of "
                    f"**{int(total_out_row.iloc[0]['Upper_Fence']):,}**."
                )

    return insights


# ---------------------------------------------------------------------------
# Matplotlib & Seaborn Static Chart Builders (used by CLI & Streamlit)
# ---------------------------------------------------------------------------
def create_matplotlib_district_comparison(df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib grouped horizontal bar chart of Domestic vs Foreign visits."""
    configure_plot_theme()
    plot_df = df.sort_values("Total_Tourists", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.42 * len(plot_df) + 1.5)))
    y = np.arange(len(plot_df))
    bar_h = 0.38

    bars_dom = ax.barh(
        y + bar_h / 2,
        plot_df["Domestic_Tourists"] / 1_000_000,
        height=bar_h,
        color=KERALA_PALETTE["deep_emerald"],
        label="Domestic Tourists",
    )
    bars_for = ax.barh(
        y - bar_h / 2,
        plot_df["Foreign_Tourists"] / 1_000_000,
        height=bar_h,
        color=KERALA_PALETTE["kasavu_gold"],
        label="Foreign Tourists",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["District"], fontsize=9.5, fontweight="medium")
    ax.set_xlabel("Tourist Visits (Millions)")
    ax.set_title(
        "Kerala Districts: Domestic vs. Foreign Tourist Visits (Sample Data)",
        pad=14,
    )
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1fM"))
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True)

    # Annotate exact totals lightly on Domestic bars
    for bar in bars_dom:
        width = bar.get_width()
        ax.text(
            width + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.2f}M",
            va="center",
            fontsize=8,
            color=KERALA_PALETTE["deep_emerald"],
        )
    for bar in bars_for:
        width = bar.get_width()
        if width >= 0.03:
            ax.text(
                width + 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"{width * 1000:.0f}K",
                va="center",
                fontsize=7.5,
                color="#8A6508",
            )

    max_x = float((plot_df["Domestic_Tourists"].max() / 1_000_000) * 1.18) if len(plot_df) else 1.0
    ax.set_xlim(0, max(max_x, 0.5))
    sns.despine(ax=ax, left=False, bottom=False)
    fig.tight_layout()
    return fig


def create_matplotlib_pie_chart(df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib donut chart comparing overall Domestic vs Foreign share."""
    configure_plot_theme()
    total_dom = float(df["Domestic_Tourists"].sum())
    total_for = float(df["Foreign_Tourists"].sum())
    grand_total = total_dom + total_for

    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    values = [total_dom, total_for]
    labels = ["Domestic Tourists", "Foreign Tourists"]
    colors = [KERALA_PALETTE["backwater_teal"], KERALA_PALETTE["kasavu_gold"]]

    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct=lambda pct: f"{pct:.2f}%",
        startangle=140,
        pctdistance=0.78,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2.5},
        textprops={"fontsize": 10.5, "color": KERALA_PALETTE["slate_text"]},
    )
    for autotext in autotexts:
        autotext.set_fontweight("bold")
        autotext.set_color("white")
        autotext.set_fontsize(9.5)

    ax.text(
        0,
        0.04,
        format_compact(grand_total),
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=KERALA_PALETTE["deep_emerald"],
    )
    ax.text(
        0,
        -0.14,
        "Total Visits\n(Sample Data)",
        ha="center",
        va="center",
        fontsize=9,
        color=KERALA_PALETTE["muted_text"],
    )
    ax.set_title("Domestic vs. Foreign Tourist Share (Sample Data)", pad=14)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def create_seaborn_top_districts_chart(df: pd.DataFrame, top_n: int = 5) -> plt.Figure:
    """Create a Seaborn barplot highlighting the top N tourist districts."""
    configure_plot_theme()
    top_df = df.sort_values(
        by=["Total_Tourists", "Foreign_Tourists", "District"],
        ascending=[False, False, True],
    ).head(min(top_n, len(df))).copy()
    top_df["Total_M"] = top_df["Total_Tourists"] / 1_000_000

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    palette = sns.blend_palette(
        [KERALA_PALETTE["deep_emerald"], KERALA_PALETTE["palm_green"], KERALA_PALETTE["mint_mist"]],
        n_colors=max(len(top_df), 2),
    )[: len(top_df)]

    sns.barplot(
        data=top_df,
        x="District",
        y="Total_M",
        hue="District",
        palette=palette,
        legend=False,
        ax=ax,
    )

    for idx, (_, row) in enumerate(top_df.iterrows()):
        ax.text(
            idx,
            row["Total_M"] + max(top_df["Total_M"].max() * 0.025, 0.04),
            f"{row['Total_M']:.2f}M\n({row['Share_of_Total_Pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=KERALA_PALETTE["deep_emerald"],
        )

    ax.set_title(
        f"Top {len(top_df)} Tourist Districts in Kerala (Total Visits, Sample Data)",
        pad=14,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Total Tourist Visits (Millions)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1fM"))
    ax.set_ylim(0, float(top_df["Total_M"].max()) * 1.24 if len(top_df) else 1.0)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def create_seaborn_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Create a Seaborn correlation heatmap of numeric tourist columns."""
    configure_plot_theme()
    corr = compute_correlation_matrix(df)

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    if corr.empty:
        ax.text(0.5, 0.5, "Need at least 2 districts for correlation.", ha="center", va="center")
        ax.axis("off")
        return fig

    cmap = sns.light_palette(KERALA_PALETTE["deep_emerald"], as_cmap=True)
    vmin_val = 0.0 if float(corr.min().min()) >= 0 else -1.0
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap=cmap,
        vmin=vmin_val,
        vmax=1.0,
        linewidths=2,
        linecolor="white",
        square=True,
        cbar_kws={"shrink": 0.8},
        annot_kws={"fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Tourist Metrics (Sample Data)", pad=14)
    ax.tick_params(axis="x", rotation=20)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def create_seaborn_distribution_and_regression(df: pd.DataFrame) -> plt.Figure:
    """Create a 2-panel Seaborn figure: boxplot distribution + Domestic vs Foreign fit."""
    configure_plot_theme()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Left panel: standardized boxplots of Domestic & Foreign (in thousands)
    melted = pd.melt(
        df[["District", "Domestic_Tourists", "Foreign_Tourists"]],
        id_vars="District",
        var_name="Category",
        value_name="Visits",
    )
    melted["Category"] = melted["Category"].replace(
        {
            "Domestic_Tourists": "Domestic (K)",
            "Foreign_Tourists": "Foreign (K)",
        }
    )
    melted["Visits_K"] = melted["Visits"] / 1_000.0

    sns.boxplot(
        data=melted,
        x="Category",
        y="Visits_K",
        hue="Category",
        palette=[KERALA_PALETTE["backwater_teal"], KERALA_PALETTE["kasavu_gold"]],
        legend=False,
        width=0.45,
        ax=axes[0],
    )
    sns.stripplot(
        data=melted,
        x="Category",
        y="Visits_K",
        color=KERALA_PALETTE["deep_emerald"],
        alpha=0.75,
        size=5.5,
        jitter=0.14,
        ax=axes[0],
    )
    if len(melted) > 0 and (melted["Visits_K"] > 0).all():
        axes[0].set_yscale("log")
        axes[0].set_title("Distribution of Visits (Log Scale)")
        axes[0].set_ylabel("Visits in Thousands (Log Scale)")
    else:
        axes[0].set_title("Distribution of Visits (Linear Scale)")
        axes[0].set_ylabel("Visits in Thousands")
    axes[0].set_xlabel("")
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)

    # Right panel: Domestic vs Foreign scatter + OLS line via NumPy
    x_vals = df["Domestic_Tourists"].to_numpy(dtype=float) / 1_000_000
    y_vals = df["Foreign_Tourists"].to_numpy(dtype=float) / 1_000
    reg = compute_linear_regression(x_vals, y_vals)

    sns.scatterplot(
        x=x_vals,
        y=y_vals,
        color=KERALA_PALETTE["backwater_teal"],
        s=95,
        edgecolor="white",
        linewidth=1.1,
        ax=axes[1],
    )
    if len(x_vals) >= 2 and np.std(x_vals) > 0:
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_line = reg["slope"] * x_line + reg["intercept"]
        axes[1].plot(
            x_line,
            y_line,
            color=KERALA_PALETTE["kasavu_gold"],
            linewidth=2.2,
            linestyle="--",
            label=f"OLS Fit (R² = {reg['r_squared']:.3f})",
        )
        axes[1].legend(loc="upper left")

    # Label top 4 districts by total visits to avoid clutter
    for _, row in df.nlargest(min(4, len(df)), "Total_Tourists").iterrows():
        axes[1].annotate(
            row["District"],
            (row["Domestic_Tourists"] / 1_000_000, row["Foreign_Tourists"] / 1_000),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.2,
            color=KERALA_PALETTE["slate_text"],
        )

    axes[1].set_title("Domestic vs. Foreign Arrivals")
    axes[1].set_xlabel("Domestic Tourists (Millions)")
    axes[1].set_ylabel("Foreign Tourists (Thousands)")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    for ax in axes:
        sns.despine(ax=ax)

    fig.suptitle(
        "Statistical Distribution & Relationship Analysis (Sample Data)",
        fontsize=14,
        fontweight="bold",
        color=KERALA_PALETTE["deep_emerald"],
        y=1.02,
    )
    fig.tight_layout()
    return fig


def export_all_static_charts(
    df: pd.DataFrame, output_dir: Path = CHARTS_OUTPUT_DIR
) -> list[Path]:
    """Generate and save all Matplotlib & Seaborn charts to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_builders = {
        "district_comparison_matplotlib.png": create_matplotlib_district_comparison,
        "domestic_vs_foreign_pie_matplotlib.png": create_matplotlib_pie_chart,
        "top5_districts_seaborn.png": create_seaborn_top_districts_chart,
        "correlation_heatmap_seaborn.png": create_seaborn_correlation_heatmap,
        "distribution_regression_seaborn.png": create_seaborn_distribution_and_regression,
    }
    saved_paths: list[Path] = []
    for filename, builder in chart_builders.items():
        fig = builder(df)
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
    return saved_paths


# ---------------------------------------------------------------------------
# Standalone CLI Execution
# ---------------------------------------------------------------------------
def run_cli_report(data_path: Path = DEFAULT_DATA_PATH) -> None:
    """Run the complete EDA report in the terminal and export static charts."""
    print("=" * 72)
    print("  KERALA TOURISM EXPLORATORY DATA ANALYSIS (SAMPLE DATA)")
    print("=" * 72)
    print("  NOTE: Figures below come from kerala_tourism_cleaned.csv (sample data),")
    print("        NOT official Kerala Tourism Department statistics.")
    print("-" * 72)

    raw_df = load_raw_data(data_path)
    df, report = clean_and_enrich_data(raw_df)
    kpis = compute_summary_kpis(df)
    desc_stats = compute_descriptive_stats(df)
    outliers_df = detect_outliers_iqr(df)
    corr = compute_correlation_matrix(df)
    regional = compute_regional_summary(df)

    print("\n[1] DATA CLEANING & VALIDATION AUDIT")
    print(f"    Status                   : {report['data_quality_status']}")
    print(f"    Rows (Before -> After)   : {report['initial_rows']} -> {report['final_rows']}")
    print(f"    Unique Districts         : {report['unique_districts']}")
    print(f"    All 14 Districts Present : {report['all_14_districts_present']}")
    print(f"    Missing Values (Before)  : {report['total_missing_before']}")
    print(f"    Duplicates Removed       : {report['exact_duplicates_removed']}")
    print(f"    Total == Dom + For       : {report['total_sum_matches']}")

    print("\n[2] OVERALL TOURISM SUMMARY")
    print(f"    Total Tourist Visits     : {kpis['total_tourists']:,}")
    print(f"    Domestic Tourist Visits  : {kpis['total_domestic']:,} ({kpis['domestic_pct']:.2f}%)")
    print(f"    Foreign Tourist Visits   : {kpis['total_foreign']:,} ({kpis['foreign_pct']:.2f}%)")
    print(f"    Average per District     : {kpis['avg_total']:,.2f}")
    print(f"    Median per District      : {kpis['median_total']:,.2f}")

    print("\n[3] TOP 5 TOURIST DISTRICTS")
    top5_cols = [
        "Rank_Position",
        "Competition_Rank",
        "District",
        "Domestic_Tourists",
        "Foreign_Tourists",
        "Total_Tourists",
        "Foreign_Share_Pct",
    ]
    print(df[top5_cols].head(5).to_string(index=False))

    print("\n[4] REGIONAL SUMMARY (Geographic Grouping)")
    print(regional.to_string(index=False))

    print("\n[5] DESCRIPTIVE STATISTICS")
    print(desc_stats.to_string(index=False))

    print("\n[6] PEARSON CORRELATION MATRIX")
    print(corr.round(4).to_string())

    print("\n[7] IQR OUTLIER DETECTION (1.5 × IQR)")
    print(outliers_df.to_string(index=False))

    print("\n[8] KEY INSIGHTS")
    for idx, line in enumerate(generate_key_insights(df), start=1):
        clean_line = line.replace("**", "").replace("`", "")
        print(f"    {idx}. {clean_line}")

    saved = export_all_static_charts(df)
    print(f"\n[9] SAVED {len(saved)} MATPLOTLIB / SEABORN CHARTS")
    for path in saved:
        print(f"    - {path}")

    print("\nDone! Launch the interactive dashboard with: streamlit run app.py")
    print("=" * 72)


if __name__ == "__main__":
    run_cli_report()
