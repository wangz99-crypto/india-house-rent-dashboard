# 🏠 India House Rent Explorer (Dash App)

An interactive rental market dashboard built with Dash and Plotly.

This application enables users to explore rental price patterns across major Indian cities using dynamic filters, KPI comparisons, and drill-down visualizations.

🔗 **Live Demo:** [[Link Here](https://india-house-rent-dashboard.onrender.com)]

---

## 🚀 Key Features

- Global filters (City, Area Type, Furnishing, Tenant Type, Floor Range)
- Dynamic KPI cards:
  - Average Rent
  - Median Rent
  - Total Listings
  - Rent per Square Foot
- City-level interactive map
- BHK comparison charts (1–2 vs 3+)
- Monthly rent trend visualization
- Furnishing × BHK heatmap
- Locality ranking with drill-down boxplot
- Annotated highest rent per locality

All filters dynamically update charts and KPI cards.

---

## 📊 Data Processing Highlights

- Date parsing and monthly aggregation
- Floor text normalization (Ground, Basement, numeric parsing)
- Derived metrics:
  - Rent per square foot
- Clean handling of missing values
- Filter logic separation for city-level vs floor-dependent visuals

---

## 🧠 Design Approach

The dashboard was designed with:

- Multi-level filtering logic
- Cross-component interaction
- Drill-down exploration workflow
- Visual comparison against dataset average
- Dark theme for analytical focus

---

## ⚙️ Tech Stack

- Python
- Dash
- Plotly Express
- Pandas
- Bootstrap (Cyborg theme)

---

## 📌 Limitations

- Dataset limited to provided cities
- Floor filter does not affect city-level aggregation map
- Historical trend limited to available months

---

## 🔮 Future Improvements

- Add price prediction module
- Add time-series smoothing options
- Deploy on cloud with autoscaling
- Add export-to-CSV functionality

---

## 📂 Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Then open:

http://127.0.0.1:8050

This project demonstrates interactive data visualization, multi-dimensional filtering, and dashboard architecture design.