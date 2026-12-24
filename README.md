# CoffeeSpot AI

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Which locations in Almaty should a coffee shop owner visit first?** CoffeeSpot AI ranks 2,822 potential sites across eight districts. The interactive map lets an owner choose a district and neighbourhood type, set a minimum distance between visits, and compare nearby coffee shop listings with a model estimate.

[Quick start](#quick-start) · [Example](#how-to-read-a-recommendation) · [Results](#results) · [Architecture](#architecture) · [API](#api) · [Reproducibility](#reproducibility) · [Data sources](#data-sources-and-collection)

![CoffeeSpot AI map of Almaty showing ten sites at least 1 km apart and the results for site 418](docs/coffeespot-map.png)

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## Quick start

We tested the app with **Python 3.14.7**. To run it locally, get **`CoffeeSpot_ML_data.zip`** from the project team. The archive contains the precomputed results and is distributed separately from the repository. You can run the map without training a model or obtaining a 2GIS API key.

### 1. Set up the project

```bash
git clone https://github.com/muenjmtst/business-location-ai.git
cd business-location-ai
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
```

On Windows, activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell instead of the `source` command.

### 2. Load the data and start the server

In a fresh clone, place `CoffeeSpot_ML_data.zip` next to `README.md` and run the following commands. If you already have local datasets, extract the archive elsewhere first to avoid overwriting them.

```bash
python -m zipfile -e CoffeeSpot_ML_data.zip .
python -m uvicorn src.api:app --reload
```

Open the [interactive map](http://127.0.0.1:8000/), a [sample recommendation response](http://127.0.0.1:8000/recommend?top_n=10&min_distance_m=1000) or the [API documentation](http://127.0.0.1:8000/docs). These links work while the server is running on your computer. The map loads Leaflet and OpenStreetMap tiles over the internet.

### Run the tests

Run `python -m pytest -q tests` from the project root. The tests run without the data archive. The 43 tests cover scoring, distance filtering, inference, result validation and the API.

## How to read a recommendation

The map interface is in Russian. Leave the district and neighbourhood filters at their defaults to include the entire city. Request **10 sites**, set the minimum distance to **0 m** and press the button below the filters. Compare the first and fifth results.

| Site | District | Score out of 100 | Shops listed within 500 m | Estimated shops | Gap |
|---|---|---:|---:|---:|---:|
| #418 | Auezov | 98.30 | 3 | 5.79 | +2.79 |
| #847 | Bostandyk | 93.22 | 3 | 2.26 | −0.74 |

Both sites have three listed coffee shops and belong to the same neighbourhood group. The model expects almost six shops near #418 and just over two near #847. The **gap** is the estimate minus the observed count. The map rounds estimates and gaps to one decimal place.

We would visit #418 first to verify the listings, count pedestrians at different times and check rents. A positive gap can also reflect missing listings or model error. The project has no sales or lease data to establish profitability.

Now set the minimum distance to **1,000 m** and submit again. Site #418 stays first. The previous sixth choice, #417, lies only 500 m away, so #900 takes sixth place. The scores stay the same.

## Results

### What the neighbourhood data show

In the [exploratory analysis](notebooks/05c_final_eda.ipynb), we looked at sites with complete searches and at least one recorded infrastructure feature. We found 421 sites in the top quarter for potential demand with transport access at or above the median. Of these, **98 had no coffee shops listed within 500 m**. Building counts and transit access give indirect evidence about potential customers. We did not measure foot traffic.

### How accurately can we estimate the number of shops?

We compared seven regression models on the **2,811 sites with complete 2GIS searches**. The remaining 11 sites have unknown counts. Of the complete searches, 2,198 (78.2%) returned zero shops, making a constant prediction of zero a useful baseline.

| Model or baseline | Mean absolute error (shops per site) |
|---|---:|
| **Extra Trees** | **0.708** |
| Histogram gradient boosting with Poisson loss | 0.720 |
| Poisson regression | 0.751 |
| Always predict zero | 0.991 |
| Predict the training fold mean | 1.629 |

Extra Trees reduced mean absolute error by **28.6%** compared with predicting zero. Its average error was **0.208** at sites without shops and **2.499** at the 613 sites with at least one shop. The second figure matters when evaluating busy areas. See the [full comparison and error analysis](notebooks/08_expected_coffee.ipynb).

### Spatial validation

Nearby sites can count the same shop. We divided the grid into 112 occupied blocks of 3 × 3 km and used `GroupKFold` to hold out entire blocks over five folds. Within each fold, we removed training sites 1 km or less from any test site. This keeps the two 500 m search circles from overlapping across the training and test sets.

Each mapped estimate comes from the fold in which that site was held out. These **out-of-fold predictions** let us compare the model estimate with the observed count at a location excluded from training.

## Architecture

```mermaid
flowchart TD
    S["OpenStreetMap, 2GIS, district boundaries and statistics"] --> M["500 m grid with 2,822 sites and 77 columns"]
    M --> R["Scoring rule ranks sites"]
    M --> K["K-means describes the neighbourhood"]
    M --> E["Extra Trees estimates coffee shop counts"]
    R --> J["ML service joins results by candidate_id"]
    K --> J
    E --> J
    J --> A["FastAPI applies filters and minimum spacing"]
    A --> W["Leaflet displays the map and site details"]
```

We compute the score, neighbourhood profile and estimated shop count before the server starts.

| Question | Method | Role in the app |
|---|---|---|
| Where should I start? | [Scoring rule](src/scoring.py) | Ranks all sites using six OpenStreetMap features. Housing and offices indicate potential demand. Stops and metro proximity measure access. The competition penalty for nearby cafés decreases as potential demand rises. |
| What kind of area is it? | [K-means](notebooks/06b_clustering_v2.ipynb) | Describes the surroundings and lets users filter by neighbourhood type. The cluster label has no effect on the score. |
| How many coffee shops would we expect nearby? | [Extra Trees](notebooks/08_expected_coffee.ipynb) | Estimates the number of 2GIS coffee shop listings within 500 m. The site card compares this estimate with the observed count. |

K-means uses 14 features after `log1p` and standardisation. Among the 1,968 sites with at least one nonzero count, it identified predominantly detached housing (846), apartment blocks with extensive infrastructure (224) and sparse infrastructure (898). The other 854 sites have zeros for all 12 count features and carry the separate label `-1`.

Extra Trees uses the same 14 input features. They exclude both the OpenStreetMap café count used in scoring and the 2GIS coffee shop count used as the regression target.

## API

At startup, [FastAPI](src/api.py) reads three files from `data/processed/`. The [ML service](src/ml/service.py) checks the tables and joins them by `candidate_id` in `prepare_candidates()`. The app keeps the results in memory. Restart the server after replacing the files.

| Endpoint | Response |
|---|---|
| `GET /` | The [Leaflet map](web/index.html), site cards and a toggle for the full grid |
| `GET /recommend` | Up to `top_n` sites (1–100, default 10) separated by at least `min_distance_m` (0–20,000 m, default 1,000 m). Optional filters are `district` and `cluster`. |
| `GET /options` | District names, neighbourhood labels, group sizes and filter limits |
| `GET /candidates` | Coordinates, rank, score and cluster for each site in the background layer |

After FastAPI applies the district and neighbourhood filters, `get_recommendations()` scans candidates in descending score order. The [selection algorithm](src/recommendations.py) accepts a site only if it meets the minimum distance from **every** site already selected. A restrictive filter can return fewer sites than requested. The service measures straight-line distances in metres using `EPSG:32643` and converts the selected coordinates to `EPSG:4326` for the map.

<details>
<summary>Inspect a recommendation in Python without starting the server</summary>

Run this example from the project root with the data archive extracted.

```python
from src.api import load_candidates
from src.ml.service import get_recommendations

points = load_candidates()
print(get_recommendations(points, top_n=10, min_distance_m=1000)[0])
```

Each result contains `candidate_id`, `district`, `score`, `latitude`, `longitude`, `cluster`, `cluster_name`, `expected_coffee`, `actual_coffee` and `coffee_gap`. For incomplete searches such as site #797, the three coffee fields are `null` in the JSON response.

</details>

## Reproducibility

Select the project’s `.venv` kernel in Jupyter or VS Code. Restart the kernel before each notebook and run all cells in order. Rerunning the notebooks overwrites their output files.

To rebuild the three tables used by the app, run **06b, 07 and 08** in that order, then restart the API. Run **05c** after those steps if you want the exploratory analysis to reflect the new results.

| Notebook | What you can reproduce with `CoffeeSpot_ML_data.zip` |
|---|---|
| [05b. Dataset comparison](notebooks/05b_eda_master_changes.ipynb) | Feature changes between the historical 45-column table and the final 77-column table |
| [05c. Final exploratory analysis](notebooks/05c_final_eda.ipynb) | District summaries, correlations and maps using outputs from 06b, 07 and 08 plus `2gis_coffee/almaty_coffee_2gis.csv` |
| [06b. Clustering](notebooks/06b_clustering_v2.ipynb) | Neighbourhood labels and settings in `clusters_v2.parquet` and `clusters_v2_params.json` |
| [07. Site ranking](notebooks/07_compare_rankings.ipynb) | Comparison of `ranked_candidates_baseline.parquet` and `ranked_candidates_final.parquet`. Ties retain the original site order. |
| [08. Regression](notebooks/08_expected_coffee.ipynb) | Out-of-fold estimates in `expected_coffee.parquet` and a model fitted on all 2,811 complete observations in `expected_coffee_model.joblib` |

Notebook 08 reads only the feature list from the clustering settings. The [inference module](src/ml/inference.py) loads the fitted model for new inputs. The map uses the saved estimates.

<details>
<summary>Check the data archive</summary>

The archive contains 11 files. All paths below are relative to `data/processed/`.

| Purpose | Files |
|---|---|
| Map and API | `ranked_candidates_final.parquet`, `clusters_v2.parquet`, `expected_coffee.parquet` |
| Model training and validation | `master/candidates_master.parquet`, `master/manifest.json`, `clusters_v2_params.json` |
| Version comparison and exploratory analysis | `master_eda_v0_1.parquet`, `almaty_districts.parquet`, `2gis_coffee/almaty_coffee_2gis.csv` |
| Historical district assignments | `almaty_features.parquet`, `almaty_district_stats.csv` and the district boundaries listed above |

[Notebook 03 on district assignment](notebooks/03_district_spatial_join.ipynb) examines 14 sites that fell outside the district polygons. [Notebook 04b](notebooks/04b_master_eda_v0_1.ipynb) checks the saved 2,822 × 45 snapshot. Its `auto` mode can rebuild the historical features when the archived inputs are available.

</details>

## Data sources and collection

We combined OpenStreetMap (OSM) features, 2GIS categories and business listings, district boundaries from ArcGIS, and district statistics from Kazakhstan’s Bureau of National Statistics (stat.gov.kz). The map runs on precomputed results. Rebuilding the dataset from scratch requires additional source files that are outside the map archive.

<details>
<summary>Build order and source files</summary>

1. `notebooks/01_data_exploration.ipynb` writes `data/processed/cafes_points.gpkg`.
2. `notebooks/02_candidate_locations.ipynb` saves the city boundary in `almaty_boundary.gpkg`, the grid and its `candidate_id` column in `candidate_locations.gpkg`, and the original features in `almaty_features.parquet`. The final master table uses the same features recalculated from a fixed OSM snapshot in `03_base_features_districts`.
3. The stage 03 notebooks calculate features for the grid from stage 02.
   - `03_osm_commercial_features.ipynb` extracts shops, malls, restaurants, metro stations, transit stops, parking, major roads and attractions from OSM.
   - `03_2gis_all_coffee.ipynb` and `03_2gis_demand_layers.ipynb` compute 2GIS features from saved SQLite responses. Reading those files requires no API key.
   - `03_base_features_districts.ipynb` recalculates the 13 base features from stage 02 using the same OSM snapshot as the commercial features. It also prepares district boundaries and statistics from stat.gov.kz.
   - `03_statgov_exploration.ipynb` and `03_district_spatial_join.ipynb` document the original district analysis. Recreating the statistical inputs requires the original Excel files from stat.gov.kz.
   - `03_2gis_data*.ipynb`, `03_2gis_gap_fill.ipynb` and `03_2gis_enrich.ipynb` cover the original text searches, missing areas and additional business details.
4. `notebooks/04_master_dataset.ipynb` saves the candidate table with all features and the district table under `data/processed/master/`. The final analyses read the data with `load_master(root, mode="strict")`.
   - `04b_master_eda_v0_1.ipynb` checks the earlier `master_eda_v0_1.parquet` table used by `05_eda.ipynb` and the ranking comparison in 07. This snapshot includes three experimental 2GIS features based on a sample of coffee shops.

If the grid changes, rerun stages 03 and 04, then follow the reproduction steps above. Run 06b, 07 and 08 before the full analysis in 05c. The EDA notebooks save tables in `data/processed/eda/` and figures in `data/processed/eda/figures/`.

#### Required inputs

| File | Source | Used by |
|---|---|---|
| `data/raw/kazakhstan-261118.osm.pbf` | Geofabrik OSM snapshot dated 2026-11-18, 226,496,253 bytes, MD5 `57fd297ad55df539e0ec233312922ca0` | 03 |
| `data/processed/almaty_boundary.gpkg` | The section on candidate IDs, the boundary and the grid in notebook 02 | 03 |
| `data/processed/candidate_locations.gpkg` | Same section in 02. Values of `candidate_id` run from 0 to 2,821. | 03 and feature joins |
| `data/processed/cafes_points.gpkg` | 01 | 02 |
| `almaty_residential.gpkg`, `almaty_offices.gpkg`, `almaty_office_pois.gpkg`, `almaty_office_points.gpkg`, `almaty_universities_polygons.gpkg`, `almaty_universities_points.gpkg`, `almaty_colleges_polygons.gpkg`, `almaty_colleges_points.gpkg`, `almaty_schools_polygons.gpkg`, `almaty_schools_points.gpkg` | Prepared OSM layers in `data/processed/` | 02 |

Some cells in notebook 02 use absolute paths. Update them to point to your local copies of the input layers before rerunning that notebook.

Before extracting Almaty, stage 03 checks the MD5 of the Kazakhstan snapshot used for this project. Two downloads produced the same prefix, `57fd297a…`, while the Geofabrik page listed `e7568a2f…`. For an exact rebuild, request the original PBF from the project team.

</details>

<details>
<summary>OpenStreetMap, district boundaries and statistics</summary>

- `data/raw/almaty_osm_extract.gpkg` stores the Almaty extract from the PBF. We created it once, using a 2 km buffer around the city for counts and a 30 km buffer for distances to metro stations and roads. If the city boundary changes, keep a separate copy of the old extract and generate a new one.
- `data/processed/features/osm_commercial_features.csv` holds eight features. Each feature also has its own `<feature>.csv` file in the same directory.

OSM can represent the same venue as both a point and a building. The notebook checks nearby pairs and removes a duplicate when the names match or an unnamed feature falls inside the other one. It keeps different street numbers separate, as well as transit stops on opposite sides of a road.

At the end of `03_osm_commercial_features.ipynb`, the expected SHA-256 checksum for the combined CSV is `5b2feb8b693c9c461d711e0c24394046862bfbcf06d2dd4ff783ad7f5338e189`.

#### Base features and districts (`03_base_features_districts`)

Notebook 02 queried live OSM data, so rerunning it can give different results. Notebook `03_base_features_districts` recomputes the same 13 features from `kazakhstan-261118` and writes `data/processed/features/osm_base_features.csv`. The master table reads its base features from this file.

- Each school, university or college counts once, even if OSM includes its grounds, a building inside them and a point.
- The snapshot matched the counts in 02 for office buildings (262), office points (379), universities (41) and colleges (22). School counts rose from 297 to 308 and transit stop counts from 1,996 to 2,023.
- `almaty_districts.parquet` contains district boundaries from ArcGIS.
- `almaty_district_stats.csv` contains 2026 statistics from stat.gov.kz. We copied the values from `03_statgov_exploration.ipynb` and kept the original Excel files separately. To refresh the statistics, update the table in `03_base_features_districts.ipynb`.

</details>

<details>
<summary>2GIS collection and missing values</summary>

We store 2GIS responses separately in `*_progress.sqlite3` files. Set `RUN_LIVE = False` to reuse them. For a new collection, add `DGIS_API_KEY=...` to your local `.env` and set `RUN_LIVE = True`. Our key allowed 1,000 requests. The notebooks share the functions in [dgis_api.py](notebooks/dgis_api.py).

The collection covers the city and a 1 km buffer. Each search returns at most 50 businesses. When a square exceeds that limit, the collector splits it into four smaller squares and repeats the search, down to a minimum side length of 250 m.

A count of **0** means the search covered the entire circle and found no matching businesses. If coverage is incomplete, the count is **NaN**. Check `dgis_search_complete_500m` for coffee shops and `dgis_<layer>_complete_…` for other layers.

| Notebook | Coverage | Output under `data/processed/` |
|---|---|---|
| `03_2gis_all_coffee` | Coffee shops (971) and takeaway coffee outlets (490) | `2gis_coffee/almaty_coffee_2gis.csv`, `features/dgis_coffee_features.csv` |
| `03_2gis_demand_layers` | Offices (373), bakeries (512), fitness venues (443), education (266), malls (194) and coffee vending machines (485) | `2gis_layers/<layer>.csv`, `features/dgis_demand_features.csv` |
| `03_2gis_gap_fill` | Follow-up checks for 18 sites missed in the first collection | `2gis_gap/gap_centers.csv`, `2gis_gap/gap_organizations.csv` |
| `03_2gis_enrich` | Detailed business records by ID | `2gis_enriched/organizations_enriched.csv` |

- Business IDs are strings. Read the files with `dtype={"id": str}`.
- In one square, 2GIS reported 44 businesses and returned 43. This left the coffee shop count unknown (`NaN`) for 11 sites.
- The API quota ran out with 32 squares still to check for vending machines. Counts are missing at 436 sites within 500 m and 571 sites within 1,000 m.
- We excluded temporarily closed businesses. Coffee shops with missing hours do not count as opening early.

</details>

<details>
<summary>Building and validating the master dataset</summary>

`notebooks/04_master_dataset.ipynb` joins the grid, four feature files and district data into a table of 2,822 sites and 77 columns (76 without geometry). Shared functions live in `notebooks/master_dataset.py`.

| File under `data/processed/master/` | Contents |
|---|---|
| `candidates_master.parquet` | Master table with one row per site |
| `candidates_master.csv` | The same table without geometry for easy inspection |
| `data_dictionary.csv` | Description, source and missing value count for each column |
| `districts.parquet` | Boundaries and statistics for all eight districts |
| `manifest.json` | SHA-256 checksums for input and output files |

Run this check from the repository root.

```python
from notebooks.master_dataset import load_master

master = load_master(".", mode="strict")
print(master.shape)  # (2822, 77)
```

`load_master()` checks the file against `manifest.json` to detect changes since the build.

**Build checks**

- The grid matches the reference fingerprint (`GRID_FINGERPRINT`).
- Each feature table joins one-to-one on `candidate_id`. The `x` and `y` coordinates in every file agree with the grid to within 1 cm.
- Feature names are unique across files.

| Feature group | Columns | Missing values |
|---|---:|---|
| Grid | 5 | None |
| Base OSM features | 13 | None |
| OSM shops, restaurants and transport | 8 | None |
| 2GIS coffee shops | 9 | 11 sites with incomplete searches. Ratings and average bills are also missing where no nearby shops report them. |
| Other 2GIS layers | 25 | Vending machine counts at 436 sites within 500 m and 571 within 1,000 m |
| District and district statistics | 16 | None |

Of the 2,822 sites, 2,808 fell inside district polygons. The remaining 14 near the city boundary received the nearest district (`district_method = nearest`).

To add another feature file, save it under `data/processed/features/` with the columns `candidate_id`, `x` and `y`. Register it in the `files` and `owners` dictionaries in notebook 04.

</details>

<details>
<summary>Separate Python environment for raw data collection</summary>

For stages 02 and 03, use a separate environment with the package versions below. On Windows PowerShell, replace the `source` command with `.\.venv-data\Scripts\Activate.ps1`.

- The project used the PyPI build of `pyogrio` with GDAL 3.12 and its OSM driver to read `.osm.pbf` files.
- Stages 01 and 02 use `osmnx` to retrieve the city boundary and OSM layers.
- Stage 02 uses `pyarrow` for `almaty_features.parquet`. Stage 04 uses it for the master dataset. We tested version 26.0.1.

```bash
python -m venv .venv-data
source .venv-data/bin/activate
python -m pip install geopandas==1.2.0 pandas==3.1.1 shapely==2.2.0 pyogrio==0.13.0 numpy==2.4.6 networkx==3.6.1 matplotlib==3.11.2 osmnx==2.1.1 pyproj==3.7.2 pyarrow==26.0.1 ipykernel requests
```

To repeat the historical analysis of the original Excel spreadsheets, you also need the statistics files and an Excel reader such as `openpyxl`.

</details>
