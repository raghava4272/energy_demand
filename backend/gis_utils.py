"""
gis_utils.py — Python GIS Layer for EnergyVision 3D.

Responsibilities
----------------
1. Load building records into a GeoPandas GeoDataFrame (Point geometry, EPSG:4326)
2. Spatial validation: drop invalid/missing coordinates, deduplicate
3. Generate DETERMINISTIC scatter positions around site centroid
   (BDG2 buildings all share the same site-level lat/lng — scatter is required
   for any visual spatial distinction on the globe)
4. Generate synthetic building footprints using:
   - PyProj: project to local UTM zone (metres) for accurate sizing
   - Shapely: create rotated rectangular polygons
   - PyProj: reproject back to EPSG:4326 for Cesium
5. Compute site centroids via GeoPandas unary_union.centroid
6. Build building_registry and site_registry dicts for FastAPI
7. Export geometry as JSON-serialisable structures

The GIS Python layer feeds the FastAPI backend which feeds the CesiumJS frontend.
CesiumJS handles all actual 3D rendering — Python GIS only does the backend
geospatial preprocessing and data engineering.
"""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import MultiPoint, Point, Polygon

logger = logging.getLogger(__name__)

# ── Target sites ──────────────────────────────────────────────────────────────
TOP5_SITES: list[str] = ["Rat", "Hog", "Lamb", "Fox", "Bull"]

# ── Reference year for building_age (matches BDG2 dataset period) ─────────────
_REFERENCE_YEAR: int = 2016


# ---------------------------------------------------------------------------
# Deterministic RNG from building_id hash
# ---------------------------------------------------------------------------

def _rng_from_id(building_id: str, suffix: str) -> np.random.Generator:
    """Seed a numpy Generator deterministically from building_id."""
    key = (building_id + suffix).encode()
    seed = int(hashlib.sha256(key).hexdigest()[:8], 16) % (2**31)
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# 1. Spatial validation
# ---------------------------------------------------------------------------

def validate_spatial(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with missing or geometrically invalid lat/lng.
    Returns cleaned DataFrame and logs statistics.
    """
    before = len(df)
    df = df.dropna(subset=["lat", "lng"])
    # Valid WGS84 ranges
    df = df[df["lat"].between(-90.0, 90.0) & df["lng"].between(-180.0, 180.0)]
    after = len(df)
    logger.info(
        "Spatial validation: %d → %d rows  (%d dropped with invalid coords)",
        before, after, before - after,
    )
    return df


# ---------------------------------------------------------------------------
# 2. GeoDataFrame creation
# ---------------------------------------------------------------------------

def to_geodataframe(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    Convert a buildings DataFrame into a GeoDataFrame.
    geometry = Point(lng, lat), CRS = EPSG:4326 (WGS84 geographic).
    """
    df = validate_spatial(df)
    geometry = gpd.points_from_xy(df["lng"], df["lat"])
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    logger.info(
        "GeoDataFrame created: %d rows, CRS=%s", len(gdf), gdf.crs
    )
    return gdf


# ---------------------------------------------------------------------------
# 3. Scatter positions (synthetic spatial spread)
# ---------------------------------------------------------------------------

def scatter_building_point(
    site_lat: float,
    site_lng: float,
    building_id: str,
    radius_km: float = 1.5,
) -> tuple[float, float]:
    """
    Generate a deterministic scatter position for a building around the
    site centroid.

    BDG2 buildings share a single site-level lat/lng coordinate.
    Scattering gives each building a unique position on the globe for
    visual clarity while preserving spatial relationships.

    Uses polar coordinates converted via the great-circle approximation.
    """
    rng = _rng_from_id(building_id, "_scatter")
    r     = 0.3 + rng.random() * radius_km     # km  (0.3 – radius_km)
    theta = rng.random() * 2.0 * math.pi

    # Approximate degree offsets (1° lat ≈ 111 km)
    cos_lat = math.cos(math.radians(site_lat))
    d_lat   = (r * math.cos(theta)) / 111.0
    d_lng   = (r * math.sin(theta)) / (111.0 * (cos_lat or 1e-9))

    return site_lat + d_lat, site_lng + d_lng


# ---------------------------------------------------------------------------
# 4. UTM helper
# ---------------------------------------------------------------------------

def _get_utm_transformers(lat: float, lng: float) -> tuple[Transformer, Transformer]:
    """
    Return (to_utm, to_wgs84) pyproj Transformers for the local UTM zone.
    always_xy=True keeps lon/lat → X/Y consistent.
    """
    zone = int((lng + 180.0) / 6.0) + 1
    hemi = "north" if lat >= 0 else "south"
    utm_crs = f"+proj=utm +zone={zone} +{hemi} +datum=WGS84 +units=m +no_defs"

    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    to_wgs = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)
    return to_utm, to_wgs


# ---------------------------------------------------------------------------
# 5. Synthetic building footprint generation
# ---------------------------------------------------------------------------

def generate_building_footprint(
    lat: float,
    lng: float,
    sqm: float,
    floors: float,
    building_id: str,
) -> list[list[float]]:
    """
    Generate a synthetic rectangular building footprint using GIS methods.

    Algorithm
    ---------
    1. Project centre point (lat, lng) to local UTM (metres) via PyProj.
    2. Estimate floor area = sqm / max(1, floors).
    3. Sample deterministic aspect ratio (0.6–1.8) and rotation (0–90°).
    4. Compute width (W) and depth (D) in metres from floor area × aspect.
    5. Construct a Shapely Rectangle centred at UTM origin.
    6. Rotate the polygon using shapely.affinity.rotate.
    7. Reproject each vertex back to WGS84 via PyProj.
    8. Return list of [lng, lat] pairs for CesiumJS polygon hierarchy.

    Falls back to a simple degree-offset rectangle if reprojection fails.
    """
    rng         = _rng_from_id(building_id, "_fp")
    floors      = max(1.0, float(floors or 1))
    sqm         = max(10.0, float(sqm or 100))
    floor_area  = sqm / floors
    aspect      = 0.6 + rng.random() * 1.2      # 0.6 – 1.8
    rotation_d  = rng.random() * 90.0            # 0 – 90 degrees

    w = math.sqrt(floor_area * aspect)            # metres
    d = math.sqrt(floor_area / aspect)

    try:
        to_utm, to_wgs = _get_utm_transformers(lat, lng)
        cx, cy = to_utm.transform(lng, lat)

        # Rectangle corners in UTM space (centred at origin → translated to cx, cy)
        corners_utm = [
            (cx - w / 2, cy - d / 2),
            (cx + w / 2, cy - d / 2),
            (cx + w / 2, cy + d / 2),
            (cx - w / 2, cy + d / 2),
        ]

        poly_utm     = Polygon(corners_utm)
        poly_rotated = shapely_rotate(poly_utm, rotation_d, origin="centroid", use_radians=False)

        # Reproject vertices back to WGS84
        coords: list[list[float]] = []
        for px, py in list(poly_rotated.exterior.coords)[:-1]:   # drop closing coord
            lon_out, lat_out = to_wgs.transform(px, py)
            coords.append([round(lon_out, 7), round(lat_out, 7)])

        return coords

    except Exception as exc:
        logger.debug(
            "UTM footprint fallback for %s (reason: %s)", building_id, exc
        )
        # Degree-offset fallback
        m_per_lat = 111000.0
        m_per_lng = 111000.0 * math.cos(math.radians(lat))
        hw  = (w / 2) / m_per_lng
        hd  = (d / 2) / m_per_lat
        cos_r = math.cos(math.radians(rotation_d))
        sin_r = math.sin(math.radians(rotation_d))

        raw = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
        return [
            [round(lng + rx * cos_r - ry * sin_r, 7),
             round(lat + rx * sin_r + ry * cos_r, 7)]
            for rx, ry in raw
        ]


def shrink_footprint_for_solar(
    center_lat: float,
    center_lng: float,
    footprint: list[list[float]],
    suitability: float,
) -> list[list[float]]:
    """
    Shrink footprint toward centre by sqrt(suitability) for solar overlay.
    Uses Shapely linear interpolation toward centroid.
    """
    factor = math.sqrt(max(0.0, min(1.0, suitability)))
    shrunken = []
    for lng_pt, lat_pt in footprint:
        new_lng = center_lng + (lng_pt - center_lng) * factor
        new_lat = center_lat + (lat_pt - center_lat) * factor
        shrunken.append([round(new_lng, 7), round(new_lat, 7)])
    return shrunken


# ---------------------------------------------------------------------------
# 6. Safe scalar helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_str(val: Any, default: str = "") -> str:
    if pd.isna(val) if not isinstance(val, str) else False:
        return default
    return str(val) if val is not None else default


# ---------------------------------------------------------------------------
# 7. Main registry builder
# ---------------------------------------------------------------------------

def build_gis_registries(
    df: pd.DataFrame,
    suitability_map: dict[str, float],
    default_suitability: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Build building_registry and site_registry from a raw parquet DataFrame.

    Steps
    -----
    1. Create GeoDataFrame (Point geometry, EPSG:4326)
    2. Filter to TOP5_SITES, spatial-validate
    3. Take the last non-null row per building_id (most recent timestamp)
    4. Generate scattered positions around site centroid
    5. Generate GIS-computed rectangular footprints (UTM → Shapely → WGS84)
    6. Pre-compute solar footprints (shrunk by suitability)
    7. Compute site centroids using GeoPandas unary_union.centroid

    Returns
    -------
    building_registry : dict[building_id → full metadata + footprints]
    site_registry     : dict[site_id → {lat, lng, buildings, building_count}]
    """
    # ── Filter to TOP5 ────────────────────────────────────────────────────
    if "site_id" in df.columns:
        df = df[df["site_id"].isin(TOP5_SITES)].copy()

    # ── Spatial validation ────────────────────────────────────────────────
    df = validate_spatial(df)
    if df.empty:
        raise RuntimeError("No valid spatial records found after validation.")

    # ── One latest row per building ───────────────────────────────────────
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")

    last_df = df.groupby("building_id").last().reset_index()
    logger.info("GIS: %d unique buildings after dedup", len(last_df))

    # ── GeoDataFrame (EPSG:4326) ──────────────────────────────────────────
    gdf = to_geodataframe(last_df)

    # ── Building registry ─────────────────────────────────────────────────
    building_registry: dict[str, Any] = {}

    for _, row in gdf.iterrows():
        bid = _safe_str(row.get("building_id"), "")
        sid = _safe_str(row.get("site_id"), "")
        if not bid or sid not in TOP5_SITES:
            continue

        site_lat  = _safe_float(row.get("lat"),  0.0)
        site_lng  = _safe_float(row.get("lng"),  0.0)
        sqm_val   = _safe_float(row.get("sqm"),  500.0) or 500.0
        floors    = _safe_float(row.get("numberoffloors"), 3.0) or 1.0
        yearbuilt = _safe_float(row.get("yearbuilt"), 1990.0) or 1990.0
        b_age     = _safe_float(row.get("building_age"), _REFERENCE_YEAR - yearbuilt)
        log_sqm   = _safe_float(row.get("log_sqm"), math.log(max(sqm_val, 1.0)))
        usage     = _safe_str(row.get("primaryspaceusage"), "Other") or "Other"

        # Scatter position around site centroid (visual spread for globe)
        s_lat, s_lng = scatter_building_point(site_lat, site_lng, bid)

        # GIS footprint: UTM-projected Shapely rectangle → WGS84
        footprint = generate_building_footprint(s_lat, s_lng, sqm_val, floors, bid)

        # Solar footprint (pre-shrunk)
        suit = suitability_map.get(usage, default_suitability)
        solar_fp = shrink_footprint_for_solar(s_lat, s_lng, footprint, suit)

        building_registry[bid] = {
            "building_id":        bid,
            "site_id":            sid,
            "lat":                round(s_lat, 6),      # scattered lat for display
            "lng":                round(s_lng, 6),      # scattered lng for display
            "site_lat":           round(site_lat, 6),   # original site coordinate
            "site_lng":           round(site_lng, 6),
            "sqm":                round(sqm_val, 2),
            "numberoffloors":     floors,
            "yearbuilt":          yearbuilt,
            "primaryspaceusage":  usage,
            "timezone":           _safe_str(row.get("timezone"), "UTC"),
            "building_age":       round(b_age, 1),
            "log_sqm":            round(log_sqm, 4),
            "footprint_coords":   footprint,       # [[lng,lat], ...] for Cesium
            "solar_footprint":    solar_fp,        # pre-shrunk solar overlay
            "suitability":        suit,
        }

    logger.info("GIS: building_registry populated — %d entries", len(building_registry))

    # ── Site registry with GIS centroids ──────────────────────────────────
    site_registry: dict[str, Any] = {}

    for bid, bdata in building_registry.items():
        sid = bdata["site_id"]
        if sid not in site_registry:
            site_registry[sid] = {
                "site_id":       sid,
                "buildings":     [],
                "_points":       [],   # temp, for centroid
                "building_count": 0,
            }
        site_registry[sid]["buildings"].append(bid)
        # Use original site coordinate (not scattered) for centroid
        site_registry[sid]["_points"].append(
            Point(bdata["site_lng"], bdata["site_lat"])
        )

    for sid, sdata in site_registry.items():
        pts = sdata.pop("_points")
        site_points_gs = gpd.GeoSeries(pts, crs="EPSG:4326")
        centroid = site_points_gs.unary_union.centroid  # Shapely Point
        sdata["lat"]            = round(centroid.y, 6)
        sdata["lng"]            = round(centroid.x, 6)
        sdata["building_count"] = len(sdata["buildings"])

    logger.info("GIS: site_registry populated — %d sites", len(site_registry))
    logger.info("━" * 50)
    for sid, sd in sorted(site_registry.items(), key=lambda x: -x[1]["building_count"]):
        logger.info(
            "  %-8s  %3d buildings  centroid=(%.4f, %.4f)",
            sid, sd["building_count"], sd["lat"], sd["lng"],
        )
    logger.info("━" * 50)

    return building_registry, site_registry
