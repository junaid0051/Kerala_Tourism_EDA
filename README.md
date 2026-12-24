# Kerala Tourism Exploratory Data Analysis (EDA) Dashboard

An interactive Python EDA project and Streamlit dashboard analysing tourist arrivals across **all 14 districts of Kerala**, styled with a modern Kerala-inspired palette (deep backwater emerald, lagoon teal, kasavu gold, and warm ivory).

> **Important Sample Data Notice:**  
> This project uses your existing file `kerala_tourism_cleaned.csv`, which is **sample data** intended strictly for educational, exploratory, and portfolio demonstration purposes. It does **not** represent official Kerala Tourism Department statistics.

---

## Project Structure

```text
Kerala_Tourism_EDA/
├── app.py                        # Interactive Streamlit dashboard (Plotly + Matplotlib/Seaborn)
├── analysis.py                   # Reusable EDA, cleaning, statistics & static chart module (CLI runnable)
├── kerala_tourism_cleaned.csv    # Existing 14-district sample dataset
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation
└── outputs/charts/               # Auto-created when running `python analysis.py`
```

---

## Dataset Summary (`kerala_tourism_cleaned.csv` — Sample Data)

- **Rows:** 14 districts of Kerala (all 14 unique, 0 missing values, 0 duplicates)
- **Columns:** `District`, `Domestic_Tourists`, `Foreign_Tourists`, `Total_Tourists`
- **Arithmetic check:** `Domestic_Tourists + Foreign_Tourists == Total_Tourists` holds for every row.

| Metric | Value (Sample Data) |
| :--- | ---: |
| Total Tourist Visits | **14,788,000** |
| Domestic Tourist Visits | **13,950,000** (94.33%) |
| Foreign Tourist Visits | **838,000** (5.67%) |
| Average per District | **1,056,285.71** |
| Median per District | **927,500.00** |
| Highest Foreign Share (%) | **Thiruvananthapuram** (11.11%) |
| Top 5 Districts Combined | **8,300,000** (56.13% of total) |

### Top 5 Tourist Districts (Sample Data)

1. **Ernakulam** — 2,800,000 (Domestic: 2,500,000 | Foreign: 300,000)
2. **Idukki** — 1,620,000 (Domestic: 1,500,000 | Foreign: 120,000)
3. **Thiruvananthapuram** — 1,350,000 *(tied for #3; higher foreign count)* (Domestic: 1,200,000 | Foreign: 150,000)
4. **Thrissur** — 1,350,000 *(tied for #3)* (Domestic: 1,300,000 | Foreign: 50,000)
5. **Alappuzha** — 1,180,000 (Domestic: 1,100,000 | Foreign: 80,000)

*Note: Regional classification (`South Kerala`, `Central Kerala`, `North Kerala`) is an analytical geographic grouping applied in `analysis.py` — not a column in the raw CSV.*

---

## Features

### 1. Interactive Streamlit Dashboard (`app.py`)
- **Kerala-Inspired Design:** Emerald-to-teal hero banner with kasavu gold accents, responsive KPI cards, and clear sample-data notices.
- **Sidebar Controls:** Filter by geographic region, individual districts, or primary ranking metric (`Total`, `Domestic`, `Foreign`), plus optional custom CSV upload.
- **6 Dedicated Tabs:**
  1. **Overview:** KPI cards, Top 5 Districts podium cards (with tie notes), **interactive Kerala District Map preview**, Domestic vs. Foreign Donut chart, full-width District Ranking bar chart, and dynamically generated insights.
  2. **District Map:** Interactive choropleth map of all 14 Kerala districts shaded by tourist count (Total, Domestic, Foreign, or Foreign Share %). Responds to South/Central/North Kerala and district sidebar filters, with hover tooltips and click-to-inspect spotlight details showing district name, domestic, foreign, and total visits. Loads local `kerala_districts.geojson` if present, otherwise fetches verified open-source GeoJSON boundaries (`geohacker/kerala` or `opendatakerala/kl_district`) with an automatic offline coordinate-map fallback. *All tourist counts remain sample data, not official statistics.*
  3. **District Comparison:** Toggleable Grouped/Stacked bar chart, 100% Normalized Visitor Mix chart (sorted by foreign share %), Regional Summary & Treemap, Head-to-Head District Comparator, searchable metrics table, and CSV export.
  4. **Statistical Analysis:** Descriptive statistics table (Mean, Median, Std Dev, Variance, Q1/Q3/IQR, CV %, Skewness, Kurtosis), Domestic vs. Foreign scatter plot with NumPy OLS trendline & R², Pearson correlation heatmap, Pareto concentration curve, box plot (linear/log toggle), and 1.5×IQR outlier detection table.
  5. **Matplotlib & Seaborn:** Live static gallery rendered from `analysis.py` with high-DPI PNG download buttons for every chart.
  6. **Data Cleaning & Audit:** Before/after data quality checks, missing-value table, schema validation, deduplication & reconciliation summary, and raw vs. enriched table previews.

### 2. Standalone EDA Script (`analysis.py`)
- Prints a complete terminal EDA report covering cleaning audit, summary totals, top 5 districts, regional totals, descriptive stats, correlation matrix, IQR outliers, and key insights.
- Exports 5 publication-quality Matplotlib & Seaborn PNG charts to `outputs/charts/`:
  - `district_comparison_matplotlib.png`
  - `domestic_vs_foreign_pie_matplotlib.png`
  - `top5_districts_seaborn.png`
  - `correlation_heatmap_seaborn.png`
  - `distribution_regression_seaborn.png`

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Standalone EDA Report & Export Charts
```bash
python analysis.py
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

Your browser will open automatically (typically at `http://localhost:8501`).

---

## Tech Stack

- **Data Manipulation & Math:** Python, Pandas, NumPy
- **Static Visualization:** Matplotlib, Seaborn
- **Interactive Visualization & App:** Plotly, Streamlit
