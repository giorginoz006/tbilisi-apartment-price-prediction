"""Unit tests for data cleaning, feature engineering, and repost post-processing."""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    PREDICTORS,
    build_feature_matrix,
    ceiling_metres,
    clean_label,
    district_details,
    listing_order,
    make_features,
)
from src.postprocess import make_repost_frame, repost_adjust, repost_key


class TestCeilingMetres:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("3.0", 3.0),
            ("2,85 მ", 2.85),
            ("3.2 მეტრი", 3.2),
            ("300", 3.0),
            ("280 სმ", 2.8),
            ("310 cm", 3.1),
            ("290 sm", 2.9),
        ],
    )
    def test_valid_multilingual_heights(self, raw, expected):
        assert ceiling_metres(raw) == pytest.approx(expected)

    @pytest.mark.parametrize("raw", [None, "", "2.8-3.0", "1.5", "6.2", "unknown", "150"])
    def test_invalid_or_out_of_range_returns_nan(self, raw):
        assert np.isnan(ceiling_metres(raw))


class TestAreaAndFloorRepair:
    def test_decimal_shift_typo_repaired(self):
        raw = pd.DataFrame(
            {
                "total_square": [830.0, 41_000.0, 600.0, 85.0],
                "rooms": [3, 2, np.nan, 3],
                "bedrooms": [2, 1, np.nan, 2],
            }
        )
        feats = make_features(raw)
        assert feats.loc[0, "total_square"] == pytest.approx(83.0)
        assert np.isnan(feats.loc[1, "total_square"])
        assert np.isnan(feats.loc[2, "total_square"])
        assert feats.loc[3, "total_square"] == pytest.approx(85.0)

    def test_inconsistent_floors_masked(self):
        raw = pd.DataFrame(
            {
                "floor_current": [12, 1, 9],
                "floor_total": [9, 10, 9],
            }
        )
        feats = make_features(raw)
        assert np.isnan(feats.loc[0, "floor_current"])
        assert np.isnan(feats.loc[0, "floor_total"])
        assert feats.loc[1, "is_first_floor"] == 1
        assert feats.loc[2, "is_top_floor"] == 1
        assert feats.loc[2, "floor_from_top"] == pytest.approx(0.0)


class TestDistrictAndParams:
    def test_district_details_valid_and_missing(self):
        name, group, lon, lat = district_details(
            [{"id": 10, "parent_id": 0, "slug": "vake", "coordinates": "44.7625;41.7085"}]
        )
        assert (name, group) == ("vake", "10")
        assert lon == pytest.approx(44.7625)
        assert lat == pytest.approx(41.7085)

        assert district_details(None)[:2] == ("Unknown", "Unknown")
        assert clean_label("   ") == "Unknown"

    def test_listing_order_returns_min_id(self):
        assert listing_order([{"id": 500}, {"id": 120}, {"id": 300}]) == pytest.approx(120.0)
        assert np.isnan(listing_order([]))


class TestFeatureMatrixSchema:
    def test_build_feature_matrix_42_predictors_and_distances(self):
        raw = pd.DataFrame(
            [
                {
                    "district_id": 5,
                    "district": [{"id": 5, "parent_id": 1, "slug": "saburtalo", "coordinates": "44.7500;41.7250"}],
                    "total_square": 75.0,
                    "rooms": 3,
                    "bedrooms": 2,
                    "toilet": 1,
                    "floor_current": 5,
                    "floor_total": 12,
                    "ceiling_height": "3.0 მ",
                    "prop_status_name": "New building",
                    "params": [{"id": 1001, "param": {"name": "New", "type": {"slug": "condition"}}}],
                }
            ]
        )
        X = build_feature_matrix(raw)
        assert X.shape == (1, 42)
        assert set(X.columns) == set(PREDICTORS)
        assert np.isfinite(X.loc[0, "metro_km"]) and X.loc[0, "metro_km"] > 0
        assert np.isfinite(X.loc[0, "centre_km"]) and X.loc[0, "centre_km"] > 0


class TestRepostAdjustNoNanCollision:
    def test_nan_rows_never_collide(self):
        raw = pd.DataFrame({"district_id": [0, 0, 5, 5]})
        clean = pd.DataFrame(
            {
                "total_square": [np.nan, np.nan, 80.0, 80.0],
                "rooms": [2.0, 2.0, 3.0, 3.0],
                "bedrooms": [1.0, 1.0, 2.0, 2.0],
                "toilets": [1.0, 1.0, 1.0, 1.0],
                "floor_current": [4.0, 4.0, 5.0, 5.0],
                "floor_total": [9.0, 9.0, 10.0, 10.0],
                "condition": ["Unknown", "Unknown", "Renovated", "Renovated"],
                "property_status": ["New", "New", "New", "New"],
            }
        )
        rep = make_repost_frame(raw, clean)
        known_rep = rep.iloc[[0, 2]].reset_index(drop=True)
        new_rep = rep.iloc[[1, 3]].reset_index(drop=True)

        keys, valid = repost_key(new_rep, ["district_id", "total_square", "floor_current", "floor_total"])
        assert bool(valid[0]) is False
        assert bool(valid[1]) is True

        base_preds = np.array([200_000.0, 200_000.0])
        known_prices = np.array([999_999.0, 300_000.0])
        adj, stats = repost_adjust(base_preds, known_rep, known_prices, new_rep, return_stats=True)

        # Row 0 has missing district_id & total_square: must stay untouched (no NaN collision).
        assert adj[0] == pytest.approx(200_000.0)
        # Row 1 matches tier 1 (weight 0.95): shrinks toward 300,000 in log space, strictly < 300,000.
        assert 200_000.0 < adj[1] < 300_000.0
        assert stats["total_matches"] == 1
