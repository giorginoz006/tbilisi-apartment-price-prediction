# Dataset Schema & Setup

Raw competition data files are excluded from this repository via `.gitignore`. To reproduce the training pipeline and generate predictions, place the following three files in the root directory of the project before running `Tbilisi_Apartment_Price_Combined_Best_v3.ipynb`:

## Expected Input Files

| File | Rows | Columns | SHA-256 Checksum | Description |
|---|---:|---:|---|---|
| `train.json` | 4,761 | 19 | `703e8337ff897df7b64d0114493f1861e2469a1f0c93fae8220146c32569c540` | Labeled Tbilisi apartment listings including `full_price_gel` |
| `test.json` | 2,041 | 18 | `36d86431c91467ac2dff48b8ea4ceadcde7c8896126d6aa7f297150822500322` | Unlabeled competition test listings |
| `sample_submission.csv` | 2,041 | 2 | `61613335b5c33a8cd07f934079fa0803c00bbf705ee491...` | Official ID order template (`id`, `full_price_gel`) |

## Raw Feature Fields

- **Target:** `full_price_gel` (asking price in Georgian Lari, present in `train.json` only)
- **Identifiers & Location:** `id`, `district_id`, `district` (nested JSON with `slug`, `parent_id`, and `coordinates`)
- **Size & Layout:** `total_square`, `rooms`, `bedrooms`, `toilet`, `balcony_area`, `balcony_count`, `loggia_area`, `veranda_area`
- **Building & Floor:** `floor_current`, `floor_total`, `ceiling_height`, `prop_status_name`, `is_mansard`, `is_addaptived`
- **Attributes & Amenities:** `params` (nested JSON array containing `condition`, `project_type`, `heating_type`, `hot_water_type`, `parking_type`, and amenity IDs/labels)
