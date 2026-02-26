import os
from dash import Dash, html, dcc
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import pandas as pd
import numpy as np
import plotly.express as px

# ===================== 1. Read Data&Preprocess =====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "House_Rent_Dataset.csv")

df = pd.read_csv(DATA_PATH)

# Date column
df["Posted On"] = pd.to_datetime(df["Posted On"], dayfirst=True, errors="coerce")

# Extract month
df["Month"] = df["Posted On"].dt.month
df["MonthName"] = df["Posted On"].dt.month_name().str.slice(0, 3)  # Apr, May, ...

# numerical column
for col in ["BHK", "Rent", "Size"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Rental per sqft
df["Rent_per_sqft"] = df["Rent"] / df["Size"].replace(0, np.nan)

# --------- Digitalization of Floor ---------
def parse_floor(x):
    """
    Parses floor strings like:
    - '3 out of 13' -> 3
    - '30 out of 58' -> 30
    - 'Upper Basement out of 16' / 'Lower Basement out of 10' -> -1
    - 'Ground out of 3' -> 0
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s.startswith("ground"):
        return 0
    if "basement" in s:
        return -1
    first = s.split()[0]
    try:
        return int(first)
    except Exception:
        return np.nan

df["Floor_num"] = df["Floor"].apply(parse_floor)

if df["Floor_num"].dropna().empty:
    FLOOR_MIN, FLOOR_MAX = 0, 10
else:
    FLOOR_MIN = int(np.nanmin(df["Floor_num"]))
    FLOOR_MAX = int(np.nanmax(df["Floor_num"]))

def build_floor_marks(floor_min, floor_max):
    """
    Building Sparse Scales for RangeSlider:
    - Minimum and maximum floors
    - -1, 0, 1, 2, 3 (if within range)
    - Afterwards, there will be a scale every 5 floors
    """
    marks = {}
    for v in range(floor_min, floor_max + 1):
        if (
            v in (floor_min, floor_max)
            or v in (-1, 0, 1, 2, 3)
            or v % 5 == 0
        ):
            label = "B" if v == -1 else str(v)
            marks[v] = label
    return marks

FLOOR_MARKS = build_floor_marks(FLOOR_MIN, FLOOR_MAX)

# Drop down options
city_options = [{"label": c, "value": c} for c in sorted(df["City"].dropna().unique())]
area_options = [{"label": a, "value": a} for a in sorted(df["Area Type"].dropna().unique())]
furnish_options = [{"label": f, "value": f} for f in sorted(df["Furnishing Status"].dropna().unique())]
tenant_options = [{"label": t, "value": t} for t in sorted(df["Tenant Preferred"].dropna().unique())]
bhk_options = [{"label": str(int(b)), "value": int(b)} for b in sorted(df["BHK"].dropna().unique())]

# BHK Multiple Choice (for trend charts)
bhk_trend_options = [
    {"label": "1 BHK", "value": 1},
    {"label": "2 BHK", "value": 2},
    {"label": "3 BHK", "value": 3},
    {"label": "4+ BHK", "value": 4},
]

# Map city coordinates
city_coords = {
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Delhi": (28.7041, 77.1025),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata": (22.5726, 88.3639),
    "Mumbai": (19.0760, 72.8777),
}

# Unified blue subtitle copywriting
SHORT_SUBTITLE = 'Want to adjust this view? Scroll up or click "Change selection" below.'

# --------- Utility function ---------
def _to_list_or_none(v):
    if v is None or v == []:
        return None
    if isinstance(v, (list, tuple, set)):
        return list(v)
    return [v]

def summarize_selection(label, v, all_text):
    if v is None or v == []:
        return f"{label}: {all_text}"
    if isinstance(v, (list, tuple, set)):
        vals = list(v)
        if len(vals) == 1:
            return f"{label}: {vals[0]}"
        elif len(vals) <= 3:
            return f"{label}: " + ", ".join(vals)
        else:
            return f"{label}: {len(vals)} selected"
    return f"{label}: {v}"

def build_selection_text(city, area_type, furnishing, tenant):
    city_label = summarize_selection("City", city, "All cities")
    area_label = summarize_selection("Area type", area_type, "All area types")
    furnishing_label = summarize_selection("Furnishing", furnishing, "All furnishing levels")
    tenant_label = summarize_selection("Tenant type", tenant, "All tenant types")
    return f"{city_label} | {area_label} | {furnishing_label} | {tenant_label}"

def apply_global_filters(city, area_type, furnishing, tenant):
    dff = df.copy()

    city_list = _to_list_or_none(city)
    area_list = _to_list_or_none(area_type)
    furnish_list = _to_list_or_none(furnishing)
    tenant_list = _to_list_or_none(tenant)

    if city_list:
        dff = dff[dff["City"].isin(city_list)]
    if area_list:
        dff = dff[dff["Area Type"].isin(area_list)]
    if furnish_list:
        dff = dff[dff["Furnishing Status"].isin(furnish_list)]
    if tenant_list:
        dff = dff[dff["Tenant Preferred"].isin(tenant_list)]

    return dff

def apply_floor_filter(dff, floor_range):
    """Only use floor filtering in detailed diagrams; City level maps do not call this function"""
    if dff.empty or floor_range is None or len(floor_range) != 2:
        return dff
    low, high = floor_range
    return dff[
        (dff["Floor_num"].notna())
        & (dff["Floor_num"] >= low)
        & (dff["Floor_num"] <= high)
    ]

# ===================== 2. Dash App & Layout =====================

app = Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
server = app.server  # IMPORTANT for gunicorn deploy

app.layout = html.Div(
    style={"backgroundColor": "#0b1630", "minHeight": "100vh", "padding": "20px"},
    children=[
        # Store globally filtered data (excluding floors)
        dcc.Store(id="filtered-data"),

        # ---------- title----------
        html.Div([
            html.H1(
                [
                    html.Span("🏠", style={"marginRight": "8px"}),
                    html.Span("India House Rent Explorer"),
                ],
                style={
                    "textAlign": "center",
                    "color": "white",
                    "fontWeight": "bold",
                    "fontSize": "36px",
                    "marginBottom": "5px"
                }
            ),
            html.P(
                "Explore how rent changes across cities, BHK sizes, floors and furnishing levels.",
                style={
                    "textAlign": "center",
                    "color": "#cfd8dc",
                    "fontSize": "16px",
                    "marginBottom": "6px"
                }
            ),
            html.P(
                "💱 Currency note: all prices are shown in Indian Rupees (₹). "
                "As a rough guide, ₹89.93 ≈ 1 USD, but please always check a live rate app for accurate numbers. "
                "BHK = Bedroom, Hall, Kitchen. 1 BHK = 1 bedroom + living room + kitchen, 2 BHK = 2 bedrooms + living room + kitchen, etc.",
                style={
                    "textAlign": "center",
                    "color": "#90caf9",
                    "fontSize": "11px",
                    "marginBottom": "20px"
                }
            ),
        ]),

        # ---------- Global control ----------
        html.Div([
            html.H4("Choose the type of homes you’re interested in",
                    style={"color": "white", "marginBottom": "10px"}),

            dbc.Row([
                dbc.Col([
                    html.Label("City", style={"color": "white", "fontSize": "13px"}),
                    dcc.Dropdown(
                        id="city-dropdown",
                        options=city_options,
                        placeholder="All cities",
                        multi=True,
                    ),
                ], width=3),

                dbc.Col([
                    html.Label("Area type", style={"color": "white", "fontSize": "13px"}),
                    dcc.Dropdown(
                        id="area-dropdown",
                        options=area_options,
                        placeholder="All area types",
                        multi=True,
                    ),
                ], width=3),

                dbc.Col([
                    html.Label("Furnishing level", style={"color": "white", "fontSize": "13px"}),
                    dcc.Dropdown(
                        id="furnish-dropdown",
                        options=furnish_options,
                        placeholder="All furnishing levels",
                        multi=True,
                    ),
                ], width=3),

                dbc.Col([
                    html.Label("Preferred tenant type", style={"color": "white", "fontSize": "13px"}),
                    dcc.Dropdown(
                        id="tenant-dropdown",
                        options=tenant_options,
                        placeholder="All tenant types",
                        multi=True,
                    ),
                ], width=3),
            ]),

            html.P(
                "Your choices here will update every number and chart below.",
                style={"color": "#b0bec5", "fontSize": "12px", "marginTop": "6px", "marginBottom": "4px"}
            ),

            # ---------- Floor slider ----------
            html.Div([
                html.Label(
                    "Floor range (applies to KPIs and detailed charts, not the city overview maps)",
                    style={"color": "white", "fontSize": "12px"}
                ),
                dcc.RangeSlider(
                    id="floor-slider",
                    min=FLOOR_MIN,
                    max=FLOOR_MAX,
                    step=1,
                    value=[FLOOR_MIN, FLOOR_MAX],
                    marks=FLOOR_MARKS,
                    allowCross=False,
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
                html.P(
                    "Floor numbering: Ground = 0 (1st floor), 1 = 2nd floor, 2 = 3rd floor, etc. "
                    "Slide to focus on certain floors, e.g., only lower floors (1–5) or high floors (10+).",
                    style={"color": "#90caf9", "fontSize": "11px", "marginTop": "4px"}
                ),
            ], style={"marginTop": "8px"}),
        ],
        id="global-filters",   # Used for anchor jump
        style={
            "backgroundColor": "#111a3c",
            "padding": "15px",
            "borderRadius": "12px",
            "marginBottom": "20px",
        }),

        # ---------- KPI Card----------
        dbc.Row([
            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.P("Average rent", style={"fontSize": "13px", "color": "#eceff1", "marginBottom": "4px"}),
                        html.Div("—", id="kpi-avg-rent",
                                 style={"color": "#ffffff", "fontWeight": "bold", "fontSize": "26px"}),
                        html.Small(id="kpi-avg-rent-note",
                                   style={"color": "#90caf9", "fontSize": "11px"})
                    ]),
                    style={
                        "backgroundColor": "#18263a",
                        "borderRadius": "10px",
                        "border": "1px solid #546e7a",
                        "minHeight": "95px"
                    }
                ),
                width=3
            ),

            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.P("Median rent", style={"fontSize": "13px", "color": "#eceff1", "marginBottom": "4px"}),
                        html.Div("—", id="kpi-median-rent",
                                 style={"color": "#ffffff", "fontWeight": "bold", "fontSize": "26px"}),
                        html.Small(id="kpi-median-rent-note",
                                   style={"color": "#90caf9", "fontSize": "11px"})
                    ]),
                    style={
                        "backgroundColor": "#18263a",
                        "borderRadius": "10px",
                        "border": "1px solid #546e7a",
                        "minHeight": "95px"
                    }
                ),
                width=3
            ),

            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.P("Number of listings", style={"fontSize": "13px", "color": "#eceff1", "marginBottom": "4px"}),
                        html.Div("—", id="kpi-total-listings",
                                 style={"color": "#ffffff", "fontWeight": "bold", "fontSize": "26px"}),
                        html.Small("How many homes match your current choices.",
                                   style={"color": "#90caf9", "fontSize": "11px"})
                    ]),
                    style={
                        "backgroundColor": "#18263a",
                        "borderRadius": "10px",
                        "border": "1px solid #546e7a",
                        "minHeight": "95px"
                    }
                ),
                width=3
            ),

            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.P("Average rent per sqft", style={"fontSize": "13px", "color": "#eceff1", "marginBottom": "4px"}),
                        html.Div("—", id="kpi-avg-rpsqft",
                                 style={"color": "#ffffff", "fontWeight": "bold", "fontSize": "26px"}),
                        html.Small(id="kpi-city-top",
                                   style={"color": "#90caf9", "fontSize": "11px"})
                    ]),
                    style={
                        "backgroundColor": "#18263a",
                        "borderRadius": "10px",
                        "border": "1px solid #546e7a",
                        "minHeight": "95px"
                    }
                ),
                width=3
            ),
        ], style={"marginBottom": "10px"}),

        html.P(
            id="global-selection-text",
            style={"color": "#b0bec5", "fontSize": "12px", "marginBottom": "18px"}
        ),

        # ---------- First：Map + City Comparison ----------
        dbc.Row([
            dbc.Col(
                html.Div([
                    html.H5("City overview: where are the rentals and how pricey are they?",
                            style={"color": "white", "marginBottom": "4px"}),

                    dcc.Graph(id="map-chart", figure={}, style={"height": "380px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=7
            ),

            dbc.Col(
                html.Div([
                    html.H5("Compare smaller vs larger homes by city",
                            style={"color": "white", "marginBottom": "4px"}),

                    dcc.Graph(id="city-gap-chart", figure={}, style={"height": "340px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=5
            ),
        ], style={"marginBottom": "20px"}),

        # ---------- Second line: BHK trend+heatmap ----------
        dbc.Row([
            dbc.Col(
                html.Div([
                    html.H5("See how rent changes over time for each BHK size",
                            style={"color": "white", "marginBottom": "4px"}),

                    html.Div([
                        html.Label("BHK types to show", style={
                            "color": "white",
                            "fontSize": "12px"
                        }),
                        dcc.Checklist(
                            id="bhk-trend-checklist",
                            options=bhk_trend_options,
                            value=[1, 2, 3, 4],
                            inline=True,
                            style={"color": "white", "fontSize": "12px", "marginTop": "4px"}
                        ),
                    ], style={"marginBottom": "6px"}),

                    dcc.Graph(id="bhk-trend-chart", figure={}, style={"height": "260px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=6
            ),

            dbc.Col(
                html.Div([
                    html.H5("Check which furnishing level and BHK combo is most expensive",
                            style={"color": "white", "marginBottom": "4px"}),

                    dcc.Graph(id="heatmap-chart", figure={}, style={"height": "260px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=6
            ),
        ], style={"marginBottom": "20px"}),

        # ---------- Third line: Locality ranking+box plot ----------
        dbc.Row([
            dbc.Col(
                html.Div([
                    html.H5("Find the localities with the highest typical rent",
                            style={"color": "white", "marginBottom": "4px"}),

                    dcc.Graph(id="locality-bar-chart", figure={}, style={"height": "320px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=6
            ),

            dbc.Col(
                html.Div([
                    html.H5("Look at the full range of rents within those hot spots",
                            style={"color": "white", "marginBottom": "4px"}),

                    dcc.Graph(id="locality-box-chart", figure={}, style={"height": "320px"}),

                    html.Div(
                        html.A("Change selection", href="#global-filters",
                               style={"color": "#90caf9", "fontSize": "11px"}),
                        style={"textAlign": "right", "marginTop": "2px"}
                    ),
                ],
                style={
                    "backgroundColor": "#111a3c",
                    "padding": "10px",
                    "borderRadius": "12px",
                    "height": "100%"
                }),
                width=6
            ),
        ]),
    ]
)

# ===================== 3. Callbacks =====================

# ---- 3.1 Store the global filtering results in the Store ----
@app.callback(
    Output("filtered-data", "data"),
    Input("city-dropdown", "value"),
    Input("area-dropdown", "value"),
    Input("furnish-dropdown", "value"),
    Input("tenant-dropdown", "value"),
)
def update_filtered_data(city, area_type, furnishing, tenant):
    dff = apply_global_filters(city, area_type, furnishing, tenant)
    return dff.to_json(date_format="iso", orient="records")

def load_filtered(json_data):
    if json_data is None:
        return df.copy()
    # convert_dates helps keep datetime columns consistent
    dff = pd.read_json(json_data, convert_dates=True)
    return dff

# ---- 3.2 KPI ----
@app.callback(
    Output("kpi-avg-rent", "children"),
    Output("kpi-avg-rent-note", "children"),
    Output("kpi-avg-rent-note", "style"),
    Output("kpi-median-rent", "children"),
    Output("kpi-median-rent-note", "children"),
    Output("kpi-median-rent-note", "style"),
    Output("kpi-total-listings", "children"),
    Output("kpi-avg-rpsqft", "children"),
    Output("kpi-city-top", "children"),
    Output("global-selection-text", "children"),
    Input("filtered-data", "data"),
    Input("city-dropdown", "value"),
    Input("area-dropdown", "value"),
    Input("furnish-dropdown", "value"),
    Input("tenant-dropdown", "value"),
    Input("floor-slider", "value"),
)
def update_kpis(json_data, city, area_type, furnishing, tenant, floor_range):
    base_note_style = {"fontSize": "11px"}

    dff = load_filtered(json_data)
    dff = apply_floor_filter(dff, floor_range)

    if dff.empty:
        base_text = "Right now, no homes match this combination. Try relaxing one of the choices above."
        return (
            "—", "", {**base_note_style, "color": "#90caf9"},
            "—", "", {**base_note_style, "color": "#90caf9"},
            "0",
            "—",
            "",
            base_text,
        )

    rent = dff["Rent"].dropna()
    rps = dff["Rent_per_sqft"].dropna()

    avg_rent = rent.mean()
    median_rent = rent.median()
    total = len(dff)
    avg_rps = rps.mean() if not rps.empty else np.nan

    overall_avg = df["Rent"].dropna().mean()
    overall_med = df["Rent"].dropna().median()

    def diff_text(v, base):
        if pd.isna(v) or pd.isna(base):
            return "", {**base_note_style, "color": "#90caf9"}

        diff_pct = (v - base) / base * 100

        if diff_pct > 0:
            text = f"↑ {diff_pct:.1f}% vs dataset average"
            style = {**base_note_style, "color": "#ef5350"}  # red
        elif diff_pct < 0:
            text = f"↓ {abs(diff_pct):.1f}% vs dataset average"
            style = {**base_note_style, "color": "#66bb6a"}  # green
        else:
            text = "≈ same as dataset average"
            style = {**base_note_style, "color": "#90caf9"}  # blue

        return text, style

    def money(x):
        return f"₹{x:,.0f}" if pd.notnull(x) else "—"

    def rpsqft(x):
        return f"₹{x:,.1f}/sqft" if pd.notnull(x) else "—"

    city_group = (
        dff.groupby("City")["Rent"]
           .mean()
           .sort_values(ascending=False)
    )
    if not city_group.empty:
        top_city = city_group.index[0]
        top_city_val = city_group.iloc[0]
        city_note = f"Highest average rent right now: {top_city} (≈ ₹{top_city_val:,.0f})."
    else:
        city_note = ""

    selection_text = build_selection_text(city, area_type, furnishing, tenant)

    if floor_range and len(floor_range) == 2:
        low, high = floor_range
        if low <= FLOOR_MIN and high >= FLOOR_MAX:
            floor_text = "Floor: all floors included in detailed charts."
        else:
            floor_text = f"Floor focus: {low}–{high} (for detailed charts)."
    else:
        floor_text = "Floor: all floors included in detailed charts."

    base_text = f"Current view – {selection_text} | {floor_text}"

    avg_note_text, avg_note_style = diff_text(avg_rent, overall_avg)
    med_note_text, med_note_style = diff_text(median_rent, overall_med)

    return (
        money(avg_rent),
        avg_note_text,
        avg_note_style,
        money(median_rent),
        med_note_text,
        med_note_style,
        f"{total:,}",
        rpsqft(avg_rps),
        city_note,
        base_text,
    )

# ---- 3.3 Map ----（Not affected by floor）
@app.callback(
    Output("map-chart", "figure"),
    Input("filtered-data", "data"),
)
def update_map(json_data):
    dff = load_filtered(json_data)

    city_group = dff.groupby("City").agg(
        AvgRent=("Rent", "mean"),
        Listings=("Rent", "count")
    ).reset_index()

    city_group["lat"] = city_group["City"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[0])
    city_group["lon"] = city_group["City"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[1])
    city_group = city_group.dropna(subset=["lat", "lon"])

    if city_group.empty:
        fig = px.scatter_mapbox()
        fig.update_layout(
            mapbox_style="open-street-map",
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white",
            title={
                "text": "Average rent & number of listings by city<br>"
                        f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
                "x": 0.0,
                "xanchor": "left",
            },
        )
        return fig

    fig = px.scatter_mapbox(
        city_group,
        lat="lat",
        lon="lon",
        size="Listings",
        color="AvgRent",
        hover_name="City",
        hover_data={"AvgRent": ":.0f", "Listings": True, "lat": False, "lon": False},
        color_continuous_scale="Viridis",
        size_max=30,
        zoom=4,
    )

    fig.update_layout(
        mapbox_style="open-street-map",
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        title={
            "text": "Average rent & number of listings by city<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        },
        title_font_size=16,
        margin=dict(l=0, r=0, t=60, b=0)
    )
    return fig

# ---- 3.4 City 1–2 vs 3+ BHK comparison ----（Not affected by floor）
@app.callback(
    Output("city-gap-chart", "figure"),
    Input("filtered-data", "data"),
)
def update_city_gap(json_data):
    dff = load_filtered(json_data)

    if dff.empty:
        fig = px.bar(title={
            "text": "1–2 BHK vs 3+ BHK by city<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff = dff.copy()
    dff["BHK"] = pd.to_numeric(dff["BHK"], errors="coerce")

    def bhk_size_group(b):
        if pd.isna(b):
            return np.nan
        b = int(b)
        if b <= 2:
            return "1–2 BHK"
        else:
            return "3+ BHK"

    dff["BHK_Size_Group"] = dff["BHK"].map(bhk_size_group)

    gap = (
        dff.dropna(subset=["BHK_Size_Group"])
           .groupby(["City", "BHK_Size_Group"])["Rent"]
           .mean()
           .reset_index()
    )

    if gap.empty:
        fig = px.bar(title={
            "text": "1–2 BHK vs 3+ BHK by city<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    fig = px.bar(
        gap,
        x="Rent",
        y="City",
        color="BHK_Size_Group",
        barmode="group",
        orientation="h",
        color_discrete_sequence=px.colors.sequential.PuBu[2:6]
    )

    fig.update_layout(
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        xaxis_title="Average rent",
        yaxis_title="City",
        title={
            "text": "1–2 BHK vs 3+ BHK by city<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        },
        title_font_size=16,
        margin=dict(l=10, r=10, t=60, b=10),
        legend_title_text="BHK group",
    )
    fig.update_xaxes(tickformat=",")
    return fig

# ---- 3.5 BHK Trend ---- (Affected by Floor)
@app.callback(
    Output("bhk-trend-chart", "figure"),
    Input("filtered-data", "data"),
    Input("bhk-trend-checklist", "value"),
    Input("floor-slider", "value"),
)
def update_bhk_trend(json_data, bhk_list, floor_range):
    dff = load_filtered(json_data)
    dff = apply_floor_filter(dff, floor_range)

    if not bhk_list:
        fig = px.line(title={
            "text": "BHK rent trend (Apr–Jul 2022)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    if dff.empty:
        fig = px.line(title={
            "text": "BHK rent trend (Apr–Jul 2022)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff = dff.copy()
    dff["BHK"] = pd.to_numeric(dff["BHK"], errors="coerce")

    def bhk_group(b):
        if pd.isna(b):
            return np.nan
        b = int(b)
        if b >= 4:
            return 4
        return b

    dff["BHK_group"] = dff["BHK"].map(bhk_group)
    dff = dff[dff["BHK_group"].isin(bhk_list)]

    if dff.empty:
        fig = px.line(title={
            "text": "BHK rent trend (Apr–Jul 2022)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    bhk_label_map = {1: "1 BHK", 2: "2 BHK", 3: "3 BHK", 4: "4+ BHK"}
    dff["BHK_Label"] = dff["BHK_group"].map(bhk_label_map)

    trend = (
        dff.groupby(["MonthName", "BHK_Label"])["Rent"]
           .mean()
           .reset_index()
    )

    month_order = ["Apr", "May", "Jun", "Jul"]
    trend["MonthName"] = pd.Categorical(trend["MonthName"], categories=month_order, ordered=True)
    trend = trend.sort_values(["MonthName", "BHK_Label"])

    fig = px.line(
        trend,
        x="MonthName",
        y="Rent",
        color="BHK_Label",
        markers=True,
    )

    fig.update_layout(
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        xaxis_title="Month",
        yaxis_title="Average rent",
        title={
            "text": "BHK rent trend (Apr–Jul 2022)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        },
        title_font_size=16,
        legend_title_text="BHK type",
        margin=dict(l=10, r=10, t=80, b=10, pad=0),
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            font=dict(size=11)
        )
    )
    fig.update_yaxes(tickformat=",")
    return fig

# ---- 3.6 Heatmap：Furnishing × BHK ----（Affected by floor）
@app.callback(
    Output("heatmap-chart", "figure"),
    Input("filtered-data", "data"),
    Input("floor-slider", "value"),
)
def update_heatmap(json_data, floor_range):
    dff = load_filtered(json_data)
    dff = apply_floor_filter(dff, floor_range)

    if dff.empty:
        fig = px.imshow([[0]])
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white",
            title={
                "text": "Average rent by furnishing × BHK<br>"
                        f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
                "x": 0.0,
                "xanchor": "left",
            },
        )
        return fig

    dff = dff.copy()
    dff["BHK"] = pd.to_numeric(dff["BHK"], errors="coerce")

    def bhk_group(b):
        if pd.isna(b):
            return np.nan
        b = int(b)
        if b >= 4:
            return "4+"
        return str(b)

    dff["BHK_group_str"] = dff["BHK"].map(bhk_group)

    heat = (
        dff.dropna(subset=["BHK_group_str", "Furnishing Status"])
           .groupby(["Furnishing Status", "BHK_group_str"])
           .agg(
               AvgRent=("Rent", "mean"),
               Listings=("Rent", "count")
           )
           .reset_index()
    )

    if heat.empty:
        fig = px.imshow([[0]])
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white",
            title={
                "text": "Average rent by furnishing × BHK<br>"
                        f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
                "x": 0.0,
                "xanchor": "left",
            },
        )
        return fig

    fig = px.density_heatmap(
        heat,
        x="BHK_group_str",
        y="Furnishing Status",
        z="AvgRent",
        color_continuous_scale="Blues",
        hover_data={"AvgRent": ":.0f", "Listings": True},
    )

    fig.update_layout(
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        xaxis_title="BHK",
        yaxis_title="Furnishing level",
        title={
            "text": "Average rent by furnishing × BHK<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        },
        title_font_size=16,
        margin=dict(l=10, r=10, t=70, b=10),
        coloraxis_colorbar=dict(title="Average rent"),
    )
    fig.update_coloraxes(colorbar_tickformat=",")
    return fig

# ---- 3.7 Locality Rank ----（Affected by floor）
@app.callback(
    Output("locality-bar-chart", "figure"),
    Input("filtered-data", "data"),
    Input("floor-slider", "value"),
)
def update_locality_bar(json_data, floor_range):
    dff = load_filtered(json_data)
    dff = apply_floor_filter(dff, floor_range)

    locality_col = "Area Locality"
    if dff.empty or locality_col not in dff.columns:
        fig = px.bar(title={
            "text": "Median rent by locality (top 15)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff = dff.dropna(subset=[locality_col, "Rent"])

    counts = dff.groupby(locality_col).size()
    valid_localities = counts[counts >= 5].index.tolist()

    if not valid_localities:
        fig = px.bar(title={
            "text": "Median rent by locality (top 15)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE} | Only localities with ≥5 listings</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff_valid = dff[dff[locality_col].isin(valid_localities)].copy()

    grouped = (
        dff_valid.groupby(locality_col)
                .agg(
                    MedianRent=("Rent", "median"),
                    MedianRpsqft=("Rent_per_sqft", "median"),
                    Listings=("Rent", "count")
                )
                .reset_index()
    )

    grouped = grouped.sort_values("MedianRent", ascending=False).head(15)

    fig = px.bar(
        grouped,
        x="MedianRent",
        y=locality_col,
        color="MedianRpsqft",
        orientation="h",
        color_continuous_scale="Plasma",
        hover_data={"MedianRent": ":.0f", "MedianRpsqft": ":.1f", "Listings": True}
    )

    fig.update_layout(
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        xaxis_title="Median rent",
        yaxis_title="Area locality",
        title={
            "text": "Median rent by locality (top 15)<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE} | Click any bar to see its distribution on the right</span>",
            "x": 0.0,
            "xanchor": "left",
        },
        title_font_size=16,
        margin=dict(l=10, r=10, t=70, b=10),
        coloraxis_colorbar=dict(title="Median ₹/sqft"),
    )
    fig.update_xaxes(tickformat=",")
    return fig

# ---- 3.8 Locality box diagram (linked with bar, affected by floor)----
@app.callback(
    Output("locality-box-chart", "figure"),
    Input("filtered-data", "data"),
    Input("locality-bar-chart", "clickData"),
    Input("floor-slider", "value"),
)
def update_locality_box(json_data, clickData, floor_range):
    dff = load_filtered(json_data)
    dff = apply_floor_filter(dff, floor_range)

    locality_col = "Area Locality"
    if dff.empty or locality_col not in dff.columns:
        fig = px.box(title={
            "text": "Rent distribution by locality<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE}</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff = dff.dropna(subset=[locality_col, "Rent"])

    counts = dff.groupby(locality_col).size()
    valid_localities = counts[counts >= 5].index.tolist()

    if not valid_localities:
        fig = px.box(title={
            "text": "Rent distribution by locality<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{SHORT_SUBTITLE} | No localities with ≥5 listings</span>",
            "x": 0.0,
            "xanchor": "left",
        })
        fig.update_layout(
            paper_bgcolor="#111a3c",
            plot_bgcolor="#111a3c",
            font_color="white"
        )
        return fig

    dff_valid = dff[dff[locality_col].isin(valid_localities)].copy()

    grouped = (
        dff_valid.groupby(locality_col)["Rent"]
                 .median()
                 .sort_values(ascending=False)
                 .head(15)
    )
    top_localities = grouped.index.tolist()

    focused_text = "showing all top localities"

    if clickData and "points" in clickData:
        try:
            clicked_loc = clickData["points"][0]["y"]
            if clicked_loc in top_localities:
                top_localities = [clicked_loc]
                focused_text = f"focused on: {clicked_loc}"
        except Exception:
            pass

    dff_top = dff_valid[dff_valid[locality_col].isin(top_localities)].copy()

    dff_top[locality_col] = pd.Categorical(
        dff_top[locality_col],
        categories=top_localities,
        ordered=True
    )

    fig = px.box(
        dff_top,
        x="Rent",
        y=locality_col,
        orientation="h",
        color_discrete_sequence=["#90caf9"],
        points="outliers"
    )

    fig.update_layout(
        paper_bgcolor="#111a3c",
        plot_bgcolor="#111a3c",
        font_color="white",
        xaxis_title="Rent",
        yaxis_title="Area locality",
        showlegend=False,
        title_font_size=16,
        margin=dict(l=10, r=10, t=80, b=10),
    )

    fig.update_xaxes(
        tickformat=",",
        showgrid=True,
        zeroline=False
    )

    stats = (
        dff_top.groupby(locality_col)["Rent"]
               .max()
               .sort_values(ascending=False)
    )
    if not stats.empty:
        top_lux_loc = stats.index[0]
        top_lux_rent = stats.iloc[0]
        fig.add_annotation(
            x=top_lux_rent,
            y=top_lux_loc,
            text=f"Highest: ₹{top_lux_rent:,.0f}",
            showarrow=True,
            arrowhead=2,
            ax=40,
            ay=-40,
            font=dict(color="#ffeb3b", size=11),
            bgcolor="rgba(0,0,0,0.6)",
            bordercolor="#ffeb3b",
            borderwidth=1
        )

    subtitle = f"{SHORT_SUBTITLE} | {focused_text}"

    fig.update_layout(
        title={
            "text": "Rent distribution by locality<br>"
                    f"<span style='font-size:11px;color:#90caf9'>{subtitle}</span>",
            "x": 0.0,
            "xanchor": "left",
        }
    )

    return fig

# ===================== 4. Run =====================

if __name__ == "__main__":
    app.run_server(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8050)),
        debug=False
    )