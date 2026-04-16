# EnergyVision 3D (Demo Playback Mode)

**Production-quality interactive 3D web application** for visualising building energy demand forecasts, rooftop solar generation estimates, and Bayesian uncertainty intervals for 5 BDG2 sites on a CesiumJS globe.

⚠️ **DEMO MODE**: This version is running a **Dataset Playback Engine** rather than live Machine Learning inference.

---

## Dataset Playback Architecture

To ensure perfect reliability and realistic data for the demo, the Live ML pipeline (`ANN / XGBoost`) has been replaced with a high-performance Pandas memory-mapped dataset lookup. 

The API still emulates predictive behavior perfectly for the frontend.

**Year Remapping Strategy:**
Available historical dataset years are strictly **2016** and **2017**. 
However, the user interface remains unrestricted, allowing users to enter any year. If a timestamp outside the 2016-2017 boundary is requested, the system gracefully remaps the date according to the following fallback hierarchy:
1. Attempt exact match of month/day/hour but swap the year to `2017`.
2. Attempt exact match of month/day/hour but swap the year to `2016` (Leap year safe).
3. If an exact calendar slot is missing, use Pandas `get_indexer(method='nearest')` to perform an absolute continuous-time proximity search for that building.

**Energy Source:**
Uses true `electricity_consumption` from the matched dataset row. A deterministic ±5% uncertainty conformal band is applied exclusively for visual emulation.

**Solar Source:**
If the row contains `solar_generation`, it is used. Otherwise, a synthetic engine (`solar_demo.py`) deterministically computes yield based on `solar_ghi`, the building's geometry (`sqm`), and its specific `suitability` factor based on space usage.

---

## Folder Structure

```text
energyvision/
├── backend/
│   ├── main.py                ← FastAPI app + Playback Router
│   ├── data_loader.py         ← Loads 14.5M rows to memory (Top 5 Sites)
│   ├── playback_engine.py     ← Core Timestamp Remapping & Lookup Engine
│   ├── solar_demo.py          ← Synthetic Solar Demo logic
│   ├── gis_utils.py           ← Python GIS: GeoDataFrame, scatter, footprints
│   └── requirements.txt
├── frontend/
│   └── index.html             ← CesiumJS 1.114, single-file, zero npm
├── data/
│   ├── train_full.parquet
│   ├── val_full.parquet
│   └── test_full.parquet
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.11, FastAPI, Uvicorn |
| **Playback Engine** | Pandas Multi-Index, PyArrow |
| **Python GIS** | GeoPandas, Shapely, PyProj |
| **Frontend** | CesiumJS 1.114 (CDN), Vanilla JavaScript, CartoDB Dark |
| **Fonts** | Google Fonts: Space Grotesk + JetBrains Mono |

---

## Selected Sites (Top 5 by Building Count)

| Site | Buildings | Centroid |
|---|---|---|
| Rat | 282 | 37.87°N, 122.26°W |
| Hog | 152 | (site centroid) |
| Lamb | 145 | (site centroid) |
| Fox | 135 | (site centroid) |
| Bull | 123 | (site centroid) |

**Total: 837 buildings**

---

## Python GIS Layer

`gis_utils.py` handles backend geospatial preprocessing natively in Python. It:

1. **Creates a GeoDataFrame** — `geometry = Point(lng, lat)`, CRS = EPSG:4326  
2. **Spatial validation** — drops rows with missing/invalid coordinates  
3. **Scatter positions** — deterministic displacement around site centroid (BDG2 buildings share one lat/lng per site; scatter gives each building a unique globe position)  
4. **Footprint generation** — projects to local UTM (PyProj), creates a rotated Shapely rectangle, reprojects back to WGS84 for CesiumJS  
5. **Solar footprint** — shrinks full footprint by √(suitability) for the PV overlay  
6. **Site centroids** — computed via `GeoPandas GeoSeries.unary_union.centroid`

---

## Running the Demo

### Start the backend

```bash
cd backend
pip install -r requirements.txt
python main.py
```

### Start the frontend

Open a new terminal:
```bash
python -m http.server 8765
```

Navigate to `http://localhost:8765/frontend/index.html` in Chrome or Edge.
