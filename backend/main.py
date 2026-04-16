"""
main.py — FastAPI application for EnergyVision 3D (Demo Playback Mode).

Startup sequence
----------------
1. Load + filter parquet historical dataset via data_loader.
2. Run Python GIS layer (gis_utils) for synthetic building geometry.
3. Merge GIS data into registries.
4. Serve dataset-backed APIs.
"""

from __future__ import annotations

import logging
import traceback
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import data_loader
import gis_utils
import playback_engine
import solar_demo

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("energyvision")


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load historical dataset and run GIS preprocessing on startup."""
    logger.info("━" * 60)
    logger.info("   EnergyVision 3D — Backend starting up (DEMO MODE)")
    logger.info("━" * 60)

    # 1. Load parquet data ─────────────────────────────────────────────────────
    try:
        br, sr = data_loader.load_all_data()
        logger.info(
            "Historical Data loaded: %d sites, %d buildings",
            len(sr), len(br),
        )
    except Exception as exc:
        logger.error("Data loading failed: %s", exc)
        logger.error(traceback.format_exc())
        yield
        return

    # 2. Python GIS layer ──────────────────────────────────────────────────────
    try:
        if data_loader._raw_df is not None:
            gis_br, gis_sr = gis_utils.build_gis_registries(
                data_loader._raw_df,
                solar_demo.SUITABILITY_MAP,
                solar_demo.DEFAULT_SUITABILITY,
            )

            # 3. Merge GIS results into data_loader registries ──────────────────
            merged = 0
            for bid, gdata in gis_br.items():
                if bid in data_loader.building_registry:
                    data_loader.building_registry[bid].update({
                        "lat":              gdata["lat"],
                        "lng":              gdata["lng"],
                        "site_lat":         gdata["site_lat"],
                        "site_lng":         gdata["site_lng"],
                        "footprint_coords": gdata["footprint_coords"],
                        "solar_footprint":  gdata["solar_footprint"],
                        "suitability":      gdata["suitability"],
                    })
                    merged += 1

            for sid, gsdata in gis_sr.items():
                if sid in data_loader.site_registry:
                    data_loader.site_registry[sid]["lat"] = gsdata["lat"]
                    data_loader.site_registry[sid]["lng"] = gsdata["lng"]
                    
            logger.info("GIS merge complete: %d buildings received footprints", merged)
    except Exception as exc:
        logger.warning("GIS preprocessing failed (non-fatal): %s", exc)

    logger.info("━" * 60)
    logger.info("   Listening on http://localhost:8000")
    logger.info("━" * 60)

    yield  # ← app runs here

    logger.info("EnergyVision 3D — shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="EnergyVision 3D API (Dataset Playback)",
    description=("Demo playback engine mapping predictions to 2016-2017 historical data."),
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class WeatherInput(BaseModel):
    airTemperature:  float = 15.0
    cloudCoverage:   float = 3.0
    dewTemperature:  float = 10.0
    precipDepth1HR:  float = 0.0
    seaLvlPressure:  float = 1013.0
    windDirection:   float = 180.0
    windSpeed:       float = 3.0


class SolarWeatherInput(BaseModel):
    solar_ghi:          float = 400.0
    solar_dni:          float = 300.0
    solar_dhi:          float = 100.0
    nsrdb_temperature:  float = 15.0
    nsrdb_wind_speed:   float = 3.0
    is_daytime:         int   = 1


class DemandPredictBody(BaseModel):
    building_id: str
    timestamp:   str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    weather:     WeatherInput = Field(default_factory=WeatherInput)


class SolarPredictBody(BaseModel):
    building_id:   str
    timestamp:     str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    weather:       WeatherInput       = Field(default_factory=WeatherInput)
    solar_weather: SolarWeatherInput  = Field(default_factory=SolarWeatherInput)


class BatchPredictBody(BaseModel):
    site_id:       str
    timestamp:     str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    weather:       WeatherInput       = Field(default_factory=WeatherInput)
    solar_weather: SolarWeatherInput  = Field(default_factory=SolarWeatherInput)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", summary="Health check")
async def health() -> Dict[str, Any]:
    return {
        "status":            "ok",
        "mode":              "dataset_playback",
        "years_available":   playback_engine.VALID_YEARS,
        "buildings_loaded":  len(data_loader.building_registry),
        "sites_loaded":      len(data_loader.site_registry),
    }

@app.get("/api/sites", summary="List all sites with centroid coordinates")
async def get_sites() -> List[Dict[str, Any]]:
    result = []
    for sid, sdata in data_loader.site_registry.items():
        result.append({
            "site_id":        sid,
            "lat":            round(sdata["lat"], 6),
            "lng":            round(sdata["lng"], 6),
            "building_count": sdata["building_count"],
        })
    return sorted(result, key=lambda x: x["building_count"], reverse=True)


@app.get("/api/buildings", summary="All buildings with metadata + GIS footprints")
async def get_buildings() -> Dict[str, Any]:
    sites = [
        {
            "site_id": sid, 
            "lat": round(sd["lat"], 6), 
            "lng": round(sd["lng"], 6), 
            "building_count": sd["building_count"]
        } for sid, sd in data_loader.site_registry.items()
    ]
    sites.sort(key=lambda x: x["building_count"], reverse=True)

    buildings = []
    for bid, bdata in data_loader.building_registry.items():
        buildings.append({
            "building_id":       bid,
            "site_id":           bdata["site_id"],
            "lat":               round(bdata.get("lat", 0.0), 6),
            "lng":               round(bdata.get("lng", 0.0), 6),
            "site_lat":          round(bdata.get("site_lat", bdata.get("lat", 0.0)), 6),
            "site_lng":          round(bdata.get("site_lng", bdata.get("lng", 0.0)), 6),
            "sqm":               round(bdata.get("sqm", 0.0), 2),
            "numberoffloors":    bdata.get("numberoffloors", 1.0),
            "yearbuilt":         bdata.get("yearbuilt", 1990.0),
            "primaryspaceusage": bdata.get("primaryspaceusage", "Other"),
            "timezone":          bdata.get("timezone", "UTC"),
            "building_age":      round(bdata.get("building_age", 30.0), 1),
            "log_sqm":           round(bdata.get("log_sqm", 0.0), 4),
            "mean_consumption":  round(bdata.get("mean_consumption", 100.0), 2),
            "footprint_coords":  bdata.get("footprint_coords", []),
            "solar_footprint":   bdata.get("solar_footprint", []),
            "suitability":       bdata.get("suitability", 0.5),
        })
    return {"sites": sites, "buildings": buildings}


@app.post("/api/predict/demand", summary="Demand forecast for one building")
async def predict_demand_endpoint(body: DemandPredictBody) -> Dict[str, Any]:
    return playback_engine.predict_demand(
        building_id=body.building_id,
        timestamp_str=body.timestamp,
        weather=body.weather.model_dump(),
    )


@app.post("/api/predict/solar", summary="Solar generation for one building")
async def predict_solar_endpoint(body: SolarPredictBody) -> Dict[str, Any]:
    return playback_engine.predict_solar(
        building_id=body.building_id,
        timestamp_str=body.timestamp,
        weather=body.weather.model_dump(),
        solar_weather=body.solar_weather.model_dump(),
    )


@app.post("/api/predict/batch", summary="Batch demand+solar for all buildings in a site")
async def predict_batch_endpoint(body: BatchPredictBody) -> List[Dict[str, Any]]:
    return playback_engine.predict_batch(
        site_id=body.site_id,
        timestamp_str=body.timestamp,
        weather=body.weather.model_dump(),
        solar_weather=body.solar_weather.model_dump(),
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
