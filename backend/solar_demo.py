"""
solar_demo.py — Deterministic mock solar generation for demo mode.
Used when actual solar_generation targets are unavailable in the dataset.
"""

from __future__ import annotations
import math

SUITABILITY_MAP: dict[str, float] = {
    'Education': 0.625,
    'Office': 0.625,
    'Retail': 0.625,
    'Healthcare': 0.600,
    'Lodging': 0.500,
    'Warehouse': 0.650,
    'Residential': 0.250,
    'Other': 0.400,
    'Entertainment/public assembly': 0.625,
    'Public services': 0.625,
    'Lodging/residential': 0.375,
    'Parking': 0.800,
    'Warehouse/storage': 0.650,
    'Manufacturing/industrial': 0.650,
    'Services': 0.625,
    'Technology/science': 0.625,
    'Food sales and service': 0.625,
    'Utility': 0.400,
    'Religious worship': 0.300
}

DEFAULT_SUITABILITY = 0.5
PANEL_EFFICIENCY = 0.18  # 18% efficiency for standard panels
ROOF_AVAILABLE_FRACTION = 0.7  # Approx 70% of SQM is usable roof on average

def compute_demo_solar(
    sqm: float,
    usage_type: str,
    solar_ghi: float,
    is_daytime: float
) -> tuple[float, float, float]:
    """
    Computes a synthetic realistic solar generation in kWh.
    
    Returns:
    (solar_output, covered_roof_area, suitability)
    """
    # 1. Determine coverage
    suitability = SUITABILITY_MAP.get(usage_type, DEFAULT_SUITABILITY)
    roof_area = sqm * ROOF_AVAILABLE_FRACTION
    covered_area = roof_area * suitability
    
    # 2. Daytime cutoff
    if is_daytime <= 0 or solar_ghi <= 0:
        return 0.0, covered_area, suitability
        
    # 3. Simple irradiance formula
    # (Wh) = GHI (W/m^2) * Area (m^2) * Efficiency
    # Covert to kWh (/ 1000)
    solar_output = (solar_ghi * covered_area * PANEL_EFFICIENCY) / 1000.0
    
    # 4. Clean formatting
    solar_output = max(0.0, round(float(solar_output), 2))
    
    return solar_output, round(covered_area, 2), suitability
