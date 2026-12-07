"""Domain-grounded data cleaning and feature engineering for Tbilisi apartment listings."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

PARAM_CATEGORIES: dict[str, str] = {
    "condition": "condition",
    "project_type": "project",
    "heating_type": "heating",
    "hot_water_type": "hot_water",
    "parking_type": "parking",
}

ADDITIONAL_LABELS: dict[str, str] = {
    "listed_balcony": "აივანი",
    "listed_veranda": "ვერანდა",
    "listed_furniture": "ავეჯი",
    "listed_air_conditioning": "კონდიციონერი",
    "listed_natural_gas": "ბუნებრივი აირი",
    "listed_internet": "ინტერნეტი",
    "listed_loggia": "ლოჯი",
}

# Approximate Tbilisi Metro station locations: (latitude, longitude).
METRO_STATIONS: dict[str, tuple[float, float]] = {
    "Akhmeteli Theatre": (41.791762, 44.815913),
    "Sarajishvili": (41.783150, 44.799053),
    "Guramishvili": (41.77577, 44.79558),
    "Ghrmaghele": (41.765543, 44.789869),
    "Didube": (41.74987, 44.78005),
    "Gotsiridze": (41.74252, 44.78455),
    "Nadzaladevi": (41.73340, 44.79643),
    "Station Square": (41.72263, 44.79749),
    "Marjanishvili": (41.70963, 44.79798),
    "Rustaveli": (41.70361, 44.79000),
    "Liberty Square": (41.69472, 44.79972),
    "Avlabari": (41.69234, 44.81509),
    "300 Aragveli": (41.68752, 44.82698),
    "Isani": (41.686550, 44.840929),
    "Samgori": (41.68562, 44.85447),
    "Varketili": (41.69110, 44.87043),
    "Tsereteli": (41.72770, 44.78793),
    "Technical University": (41.718335, 44.778138),
    "Medical University": (41.72722, 44.76250),
    "Delisi": (41.72540, 44.74624),
    "Vazha-Pshavela": (41.72403, 44.73085),
    "State University": (41.72283, 44.71851),
}

CITY_CENTER: tuple[float, float] = (41.69332, 44.80150)  # Freedom Square

NUMERIC_FEATURES: list[str] = [
    "total_square",
    "rooms",
    "bedrooms",
    "toilets",
    "floor_current",
    "floor_total",
    "floor_ratio",
    "floor_from_top",
    "m2_per_room",
    "m2_per_bedroom",
    "ceiling_height",
    "district_longitude",
    "district_latitude",
    "listing_order",
    "metro_km",
    "centre_km",
]

BINARY_FEATURES: list[str] = [
    "area_missing",
    "rooms_missing",
    "floor_pair_missing",
    "is_first_floor",
    "is_top_floor",
    "ceiling_missing",
    "reported_mansard",
    "reported_adapted",
    "listed_elevator",
    "listed_storage",
    *ADDITIONAL_LABELS,
]

CATEGORICAL_FEATURES: list[str] = [
    "district_name",
    "district_group",
    "property_status",
    *PARAM_CATEGORIES,
    "district_id_cat",
]

PREDICTORS: list[str] = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def clean_label(value: object) -> str:
    """Keep a non-empty text label and handle missing labels consistently."""
    return value.strip() if isinstance(value, str) and value.strip() else "Unknown"


def ceiling_metres(value: object) -> float:
    """Parse ceiling height in metres from Georgian/Latin strings; return NaN if invalid."""
    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(მეტრი|მეტრ|metri|მ|m|სმ|sm|cm)?",
        str(value).strip().lower().replace(",", "."),
    )
    if match is None:
        return np.nan
    height = float(match[1])
    units = match[2]
    # Unitless 200–500 is plausibly centimetres; respect any explicit unit.
    if units in {"სმ", "sm", "cm"} or (units is None and 200 <= height <= 500):
        height /= 100
    return height if 2 <= height <= 5 else np.nan


def district_details(value: object) -> tuple[str, str, float, float]:
    """Extract the district name, broader group, and district-level coordinates."""
    if not isinstance(value, list) or not value or not isinstance(value[0], dict):
        return "Unknown", "Unknown", np.nan, np.nan

    district = value[0]
    name = clean_label(district.get("slug"))
    parent = district.get("parent_id")
    # Parent ID zero is a root district, so use its own geographic ID as its group.
    broader_id = district.get("id") if parent in (0, "0") else parent
    group = str(broader_id) if broader_id is not None else "Unknown"

    longitude, latitude = np.nan, np.nan
    try:
        lon, lat = map(float, str(district.get("coordinates")).split(";"))
        if -180 <= lon <= 180 and -90 <= lat <= 90:
            longitude, latitude = lon, lat
    except ValueError:
        pass
    return name, group, longitude, latitude


def listing_params(value: object) -> dict[str, object]:
    """Group Georgian labels by type and preserve multiple reported options."""
    by_type: dict[str, set[str]] = {}
    for entry in value if isinstance(value, list) else []:
        detail = entry.get("param") if isinstance(entry, dict) else None
        if not isinstance(detail, dict) or not isinstance(detail.get("type"), dict):
            continue
        slug, name = detail["type"].get("slug"), clean_label(detail.get("name"))
        if isinstance(slug, str) and name != "Unknown":
            by_type.setdefault(slug, set()).add(name)

    result: dict[str, object] = {
        column: " | ".join(sorted(by_type.get(slug, set()))) or "Unknown"
        for column, slug in PARAM_CATEGORIES.items()
    }
    building_elevator = by_type.get("building_features", set()) & {
        "სატვირთო ლიფტი",
        "სამგზავრო ლიფტი",
    }
    result["listed_elevator"] = int(bool(by_type.get("elevator") or building_elevator))
    result["listed_storage"] = int(bool(by_type.get("additional_space")))
    additional = by_type.get("additional", set())
    result.update({column: int(label in additional) for column, label in ADDITIONAL_LABELS.items()})
    return result


def listing_order(value: object) -> float:
    """Smallest params record ID. IDs grow over time, ordering listings by creation."""
    ids = (
        [entry.get("id") for entry in value if isinstance(entry, dict)]
        if isinstance(value, list)
        else []
    )
    numeric_ids = [float(record_id) for record_id in ids if isinstance(record_id, (int, float))]
    return min(numeric_ids) if numeric_ids else np.nan


def make_features(
    frame: pd.DataFrame,
    area_max: float = 1000,
    location_flag: bool = False,
    repair_area: bool = True,
    time_feature: bool = True,
    enhanced: bool = True,
) -> pd.DataFrame:
    """Build a consistent, strictly row-wise predictor table from raw listings."""

    def field(name: str) -> pd.Series:
        return frame.get(name, pd.Series(np.nan, index=frame.index))

    def number(name: str) -> pd.Series:
        return pd.to_numeric(field(name), errors="coerce").astype(float)

    def count(name: str, minimum: int, maximum: int) -> pd.Series:
        values = number(name)
        return values.where(values.between(minimum, maximum) & values.eq(np.floor(values)))

    features = pd.DataFrame(index=frame.index)

    # Broad plausibility limits plus room-proxy decimal-shift typo repair.
    area = number("total_square")
    if repair_area:
        room_proxy = count("rooms", 1, 15).fillna(count("bedrooms", 1, 10) + 1)
        area = area.mask(area.gt(10_000))  # Several entries equal the USD asking price.
        for _ in range(2):
            area = area.mask(area.gt(300) & (area / room_proxy).gt(150), area / 10)
        area = area.mask(area.gt(500) & room_proxy.isna())
    features["total_square"] = area.where(area.between(15, area_max))
    features["area_missing"] = features["total_square"].isna().astype(int)

    # A room count below the bedroom count is treated as missing.
    features["bedrooms"] = count("bedrooms", 0, 10)  # Zero bedrooms can describe a studio.
    rooms = count("rooms", 1, 15)
    features["rooms"] = rooms.mask(rooms.lt(features["bedrooms"]))
    features["rooms_missing"] = features["rooms"].isna().astype(int)
    features["toilets"] = count("toilet", 1, 8)

    # One-based floors; when current exceeds total, mask both.
    current = count("floor_current", 1, 80)
    total = count("floor_total", 1, 80)
    inconsistent = current.gt(total)
    current, total = current.mask(inconsistent), total.mask(inconsistent)
    features["floor_current"] = current
    features["floor_total"] = total
    features["floor_ratio"] = current / total
    features["floor_pair_missing"] = features["floor_ratio"].isna().astype(int)
    features["is_first_floor"] = current.eq(1).astype(int)
    features["is_top_floor"] = current.eq(total).astype(int)
    if enhanced:
        features["floor_from_top"] = total - current
        features["m2_per_room"] = features["total_square"] / features["rooms"]
        features["m2_per_bedroom"] = features["total_square"] / features["bedrooms"].replace(0, np.nan)

    # Parse heights and retain reported building characteristics.
    features["ceiling_height"] = field("ceiling_height").map(ceiling_metres).astype(float)
    features["ceiling_missing"] = features["ceiling_height"].isna().astype(int)
    features["reported_mansard"] = number("is_mansard").eq(1).astype(int)
    features["reported_adapted"] = number("is_addaptived").eq(1).astype(int)
    features["property_status"] = field("prop_status_name").map(clean_label)
    if time_feature:
        features["listing_order"] = field("params").map(listing_order).astype(float)

    # Unpack district and nested property details.
    district_columns = ["district_name", "district_group", "district_longitude", "district_latitude"]
    district = pd.DataFrame(
        field("district").map(district_details).tolist(),
        index=frame.index,
        columns=district_columns,
    )
    if enhanced:
        district["district_id_cat"] = number("district_id").fillna(0).astype(int).astype(str)
    if location_flag:
        missing_coords = district[["district_longitude", "district_latitude"]].isna().any(axis=1)
        district["location_missing"] = (district["district_name"].eq("Unknown") | missing_coords).astype(int)

    params = pd.DataFrame(
        field("params").map(listing_params).tolist(),
        index=frame.index,
        columns=list(listing_params(None)),
    )

    # A positive measurement also documents the amenity.
    for label, raw_columns in {
        "listed_balcony": ["balcony_count", "balcony_area"],
        "listed_veranda": ["veranda_area"],
        "listed_loggia": ["loggia_area"],
    }.items():
        for column in raw_columns:
            measured = number(column)
            params[label] |= (np.isfinite(measured) & measured.gt(0)).astype(int)

    return pd.concat([features, district, params], axis=1)


def add_distance_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add Haversine km to the nearest Tbilisi Metro station and to Freedom Square."""
    result = frame.copy()
    coords = frame[["district_latitude", "district_longitude"]].to_numpy(dtype=float)
    usable = np.isfinite(coords).all(axis=1)
    result["metro_km"] = np.nan
    result["centre_km"] = np.nan
    if usable.any():
        radians = np.radians(coords[usable])
        result.loc[usable, "metro_km"] = (
            6371 * haversine_distances(radians, np.radians(list(METRO_STATIONS.values()))).min(axis=1)
        )
        result.loc[usable, "centre_km"] = (
            6371 * haversine_distances(radians, np.radians([CITY_CENTER])).ravel()
        )
    return result


def build_feature_matrix(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """End-to-end 42-feature engineering pipeline for raw listing DataFrames."""
    return add_distance_features(make_features(raw_frame))
