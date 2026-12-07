# Tbilisi Apartment Asking Price Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](Tbilisi_Apartment_Price_Combined_Best_v3.ipynb)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](tests/test_pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end tabular machine learning pipeline predicting apartment asking prices (`full_price_gel`, in Georgian Lari) in Tbilisi, Georgia, across **4,761 labeled training listings** and **2,041 competition test listings**, optimized for **Mean Absolute Error (MAE)**.

---

## Executive Summary

| Milestone | Grouped CV MAE (GEL) | Seed SD | CV RMSE (GEL) | CV $R^2$ | $\Delta$ vs Baseline |
|---|---:|---:|---:|---:|---:|
| 1. Baseline (`35` features, `log1p` XGBoost) | 56,720 | 450 | 131,721 | 0.6513 | — |
| 2. + Area repair, `listing_order`, 80/20 `PPM` (`36` features) | 52,132 | 233 | 119,172 | 0.7146 | -4,588 |
| 3. + Legacy 2-tier repost lookup (`36` features) | 51,129 | 244 | 118,269 | 0.7189 | -5,591 |
| 4. + 5-Model LOSO-Weighted Ensemble (`42` features) | 51,449 | 168 | 118,661 | 0.7170 | -5,271 |
| **5. + Clean 4-Tier `repost_adjust` (Final Model)** | **50,669** | **210** | **117,942** | **0.7204** | **-6,051** |

- **Leakage-Safe Validation:** Exact reposts across 15 structural fields + amenity IDs are grouped into **4,696 exact-copy groups** and evaluated with **3-seed $\times$ 5-fold `GroupKFold`** plus **leave-one-seed-out (LOSO)** gating.
- **Seed Consistency:** The final 42-feature ensemble outperforms the 36-feature + legacy repost benchmark on **3 / 3** CV seeds (`-324`, `-659`, `-397 GEL`).

---

## Key Diagnostics & Visuals

### Modeling Milestone Ablation
![Ablation progression across modeling milestones](assets/ablation_milestones.png)

### TreeSHAP Feature Importance
![TreeSHAP feature importance](assets/treeshap_importance.png)

### Out-of-Fold Error by Price Segment
![Out-of-fold error analysis by price segment](assets/error_by_price_segment.png)

---

## Key Engineering Highlights

1. **Domain-Grounded Cleaning & Feature Engineering (`src/features.py` — 42 Target-Free Predictors):**
   - **Room-Proxy Area Repair:** Fixes decimal-shift typos (e.g., `830 -> 83.0 m²`, `41,000 -> NaN`) within a `15–1,000 m²` validity band.
   - **Multilingual Parsing:** Regex parser handles Georgian and Latin ceiling-height units (`მეტრი`, `სმ`, `m`, `cm`).
   - **Geospatial Features:** Unpacks nested `district` and `params` JSON and computes Haversine distances to **22 Tbilisi Metro stations** (`metro_km`) and **Freedom Square** (`centre_km`).
   - **Posting-Time Proxy:** Extracts `listing_order` from minimum `params` record IDs (verified non-drifting via adversarial ROC-AUC `0.498`).

2. **Unit-Price Target Formulation & 5-Model Ensemble (`src/models.py`):**
   - Wraps five diverse GBDT estimators (`XGB-PPM-OHE`, `XGB-PPM-NativeCat`, `XGB-PPM-AreaWt-LogMAE`, `LGB-PPM-LogMAE-Native`, `CatBoost-MAE-PPM`) inside an **80/20 `PricePerSquareMetreRegressor`** blending $\log(\text{price}/\text{m}^2) \times \text{area}$ with direct $\log(1 + \text{price})$.
   - Blends predictions using LOSO-optimized simplex weights averaged across 3 random seeds `(42, 102, 202)`.

3. **Post-Processing Audit & Diagnostics (`src/postprocess.py`):**
   - **CV-Gated Tail Calibration:** Automatically kept inactive ($\alpha = 0.0, \beta = 1.0$) because it did not improve out-of-seed CV MAE.
   - **Clean 4-Tier `repost_adjust`:** Eliminates a `NaN`-string key collision bug from naive string-key lookups (blocking **16 false matches** on `test.json`) and enforces condition-aware shrinkage strictly `< 1.0`.
   - **TreeSHAP & Error Segmentation:** Top predictors are `district_longitude` (`0.0700`), `centre_km` (`0.0600`), `condition` (`0.0572`), and `listing_order` (`0.0478`). The top 5% luxury tier drives **73.9%** of total squared error (`284,032 GEL` segment MAE).

---

## Repository Structure

```text
tbilisi-apartment-price-prediction/
├── src/
│   ├── __init__.py
│   ├── features.py                                  # Cleaning, multilingual parsing, geospatial & 42-feature builder
│   ├── models.py                                    # PricePerSquareMetreRegressor, 5-model GBDT ensemble, LOSO weights
│   └── postprocess.py                               # Exact-copy grouping, CV-gated tail calibration, 4-tier repost_adjust
├── tests/
│   └── test_pipeline.py                             # Unit tests for area repair, multilingual parsing, NaN-safe repost keys
├── assets/
│   ├── ablation_milestones.png
│   ├── treeshap_importance.png
│   └── error_by_price_segment.png
├── Tbilisi_Apartment_Price_Combined_Best_v3.ipynb   # Full executed notebook (EDA, CV, SHAP, audit)
├── submissions/
│   └── submission_combined_best.csv                 # Final verified predictions (2,041 rows)
├── data/
│   └── README.md                                    # Expected input files (train.json, test.json, sample_submission.csv)
├── requirements.txt
└── README.md
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run unit tests:**
   ```bash
   pytest -v
   ```
3. **Add competition data:** Place `train.json`, `test.json`, and `sample_submission.csv` in the project root (see [`data/README.md`](data/README.md)).
4. **Execute the notebook:** Open and run `Tbilisi_Apartment_Price_Combined_Best_v3.ipynb` end-to-end to reproduce the grouped CV ablation, TreeSHAP plots, submission health audit, and `submission_combined_best.csv`.

---

## Limitations & Next Steps

- **Centroid Coordinates:** `metro_km` and `centre_km` use district centroids, and `~10.6%` of rows lack nested coordinates (`district_id == 0`).
- **Luxury Tail Variance:** Unmeasured qualitative attributes (interior design, panoramic views, terrace prestige) drive high variance in the top 5% price tier.
- **Production Governance:** The target reflects asking prices rather than closed sale prices, and `repost_adjust` is a competition-specific post-processing step that would require explicit business-rule governance in production.

---

## License

MIT License
