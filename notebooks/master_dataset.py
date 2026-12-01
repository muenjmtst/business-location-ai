"""Мастер-датасет проекта (этап 04): единая таблица кандидатов и справочники объектов — без потерь данных.

Слои данных
-----------
- raw — исходники, которые не меняются: `data/raw/…` и SQLite-файлы сборщиков 2ГИС с ответами API целиком.
- features — признаки по `candidate_id`. Их пишут ноутбуки 03 в `data/processed/features/`.
- master — то, что собирает этот модуль в `data/processed/master/`. У исследовательской сборки к имени
  каждого файла добавляется суффикс `_exploratory`.
    - `candidates_master.parquet` — одна строка на кандидата, все признаки (GeoParquet, EPSG:32643);
    - `candidates_master.csv` — та же таблица без геометрии, только для просмотра (типы в CSV теряются);
    - `poi_2gis_responses.parquet` — все полученные ответы 2ГИС: (id, источник, тип запроса, время, JSON);
    - `poi_2gis.parquet` — одна строка на объект 2ГИС, поля слиты из всех ответов по правилам merge_poi;
    - `poi_2gis_conflicts.csv` — поля, в которых ответы по одному объекту расходятся;
    - `districts.parquet` — районы с атрибутами и статистикой;
    - `data_dictionary.csv` — каждый столбец: источник, ноутбук-владелец, тип, пропуски, описание;
    - `missing_report.csv` — пропуски по каждому столбцу каждого источника;
    - `manifest.json` — режим сборки, отпечаток сетки, входы и выходы с sha256 и числом строк, отсутствующие источники.

Режимы сборки
-------------
- `strict` — для финального датасета и модели. Нужны все источники и все обязательные столбцы, а сетка должна
  совпадать с эталонной (`GRID_FINGERPRINT`). Иначе сборка останавливается со списком проблем.
- `exploratory` — для исследования. Отсутствующие источники и столбцы допускаются, но перечисляются в отчёте.
  Файлы получают суффикс `_exploratory`. `load_master()` по умолчанию читает только строгую сборку, поэтому
  неполный датасет нельзя взять для модели случайно.
Ошибки данных (неверные координаты, повторы id, расхождение с сеткой) останавливают сборку в обоих режимах.

Правила
-------
- Единица наблюдения — кандидат, ключ — `candidate_id` из 02. Объекты (кофейни, БЦ…) и районы — отдельные
  таблицы другой гранулярности. В таблицу кандидатов попадают только их агрегаты (признаки) и атрибуты района.
- Источник, который соединяется по `candidate_id`, обязан содержать `candidate_id` и координаты: столбцы x, y
  или точечную геометрию в EPSG:32643. id — целые, без пропусков и повторов. Координаты — конечные числа.
  Набор id совпадает с сеткой, а координаты совпадают с её геометрией с допуском 1 см по каждой оси.
- Источник без `candidate_id` сопоставляется по геометрии точки с тем же допуском.
- Одинаковое имя столбца в двух источниках — ошибка, а не тихое переименование.
- После сборки значения каждого источника сравниваются с исходными, столбец за столбцом: без потерь.
"""
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

CRS_METRIC = "EPSG:32643"
N_CANDIDATES = 2822
XY_ATOL_M = 0.01
GRID_BOUNDS_MARGIN_M = 1000  # x/y дальше этого от охвата сетки — почти наверняка другая CRS или перепутанные оси
# Отпечаток эталонной сетки 02 (2 822 точки, EPSG:32643, координаты с точностью до 1 см): см. grid_fingerprint().
GRID_FINGERPRINT = "e15857e690ed7f992df408aa87dfe07dac98a78a2f4cfde04c689e2e6bfdace9"
MASTER_DIR = Path("data/processed/master")
# Сетка кандидатов: берётся первый файл со столбцом candidate_id. Правильность id подтверждает GRID_FINGERPRINT.
CANDIDATE_PATHS = ("data/processed/candidate_locations.gpkg",             # 02, ячейка «ID кандидатов, граница и сетка»
                   "data/processed/candidate_locations_with_ids.gpkg")    # запасной: сетка старого прогона 02 + id (04b)
BASE_COLUMNS = ("candidate_id", "x", "y", "lon", "lat", "geometry")
MODES = ("strict", "exploratory")


class MasterBuildError(ValueError):
    """Нарушена целостность при сборке мастер-датасета."""


@dataclass(frozen=True)
class FeatureSource:
    name: str                   # короткое имя источника
    path: str                   # путь относительно корня проекта
    owner: str                  # ноутбук, который создаёт файл
    key: str = "candidate_id"   # "candidate_id", "geometry" или "auto" (candidate_id, если он есть, иначе геометрия)
    required: bool = True       # нужен ли источник в строгом режиме
    required_columns: tuple = ()  # обязательные признаки источника
    drop: tuple = ()            # столбцы, которые сознательно не переносим (с причиной в отчёте)
    description: str = ""


LAYERS_2GIS = ("offices", "bakeries", "fitness", "education", "malls", "vending")
BASE02_COLUMNS = ("cafes_500m", "cafes_300m", "cafes_1000m", "bus_stops_500m", "residential_buildings_500m",
                  "houses_500m", "apartments_500m", "residential_unknown_500m", "office_polygons_500m",
                  "offices_pois_500m", "universities_500m", "colleges_500m", "schools_500m")
FEATURE_SOURCES = (
    FeatureSource("osm_base", "data/processed/features/osm_base_features.csv", "03_base_features_districts",
                  required_columns=BASE02_COLUMNS,
                  description="Базовые признаки 02 из снимка OSM 261118: кафе, остановки, жильё, офисы, вузы, колледжи, школы"),
    FeatureSource("osm", "data/processed/features/osm_commercial_features.csv", "03_osm_commercial_features",
                  required_columns=("shops_500m", "malls_1000m", "restaurants_500m", "metro_dist", "transit_stops_500m",
                                    "parking_500m", "major_roads_distance", "attractions_1000m"),
                  description="Коммерческое окружение по OSM: магазины, ТРЦ, рестораны, метро, остановки, парковки, дороги"),
    FeatureSource("dgis_coffee", "data/processed/features/dgis_coffee_features.csv", "03_2gis_all_coffee",
                  required_columns=("dgis_coffee_500m", "dgis_coffee_chain_500m", "dgis_coffee_early_all_weekdays_500m",
                                    "dgis_coffee_early_any_weekday_500m", "dgis_coffee_reviews_500m",
                                    "dgis_coffee_rating_mean_500m", "dgis_coffee_avg_check_median_500m",
                                    "dgis_coffee_points_500m", "dgis_search_complete_500m"),
                  description="Конкуренты по 2ГИС: кофейни и точки кофе в 500 м"),
    FeatureSource("dgis_demand", "data/processed/features/dgis_demand_features.csv", "03_2gis_demand_layers",
                  required_columns=tuple(f"dgis_{layer}_{suffix}" for layer in LAYERS_2GIS
                                         for suffix in ("500m", "1000m", "complete_500m", "complete_1000m"))
                  + ("dgis_coworking_1000m",),
                  description="Слои спроса по 2ГИС: БЦ, пекарни, фитнес, вузы, ТЦ, кофейные автоматы"),
)
# Те же 13 признаков, посчитанные в 02 по Overpass и слоям, подготовленным вручную. В мастер не входят (одна копия
# признаков — из снимка), но если файл есть, compare_base02() сверяет его с osm_base.
BASE02_PATH = "data/processed/almaty_features.parquet"
DISTRICTS_PATH = "data/processed/almaty_districts.parquet"            # 03_base_features_districts / 03_district_spatial_join
DISTRICT_STATS_PATH = "data/processed/almaty_district_stats.csv"      # 03_base_features_districts / 03_statgov_exploration
DISTRICT_OWNER = "03_base_features_districts"                          # границы ArcGIS и статистика stat.gov
DISTRICT_STATS_COLUMNS = ("housing_completed_m2", "housing_investment_mln_kzt", "population_2026", "avg_salary_kzt",
                          "active_sme_2026", "sme_per_1000_residents", "housing_m2_per_1000_residents",
                          "housing_investment_per_capita_kzt")
DISTRICT_TECHNICAL = ("OBJECTID", "GlobalID", "Shape__Area", "Shape__Length")
BOUNDARY_PATH = "data/processed/almaty_boundary.gpkg"
AREA_BUFFER_M = 1000

DGIS_AREA_CHECKPOINTS = {  # сбор по рубрикам (dgis_api.collect_area): полные ответы в JSON; все нужны в strict
    "coffee": "data/processed/2gis_coffee/coffee_progress.sqlite3",
    "offices": "data/processed/2gis_layers/offices_progress.sqlite3",
    "bakeries": "data/processed/2gis_layers/bakeries_progress.sqlite3",
    "fitness": "data/processed/2gis_layers/fitness_progress.sqlite3",
    "education": "data/processed/2gis_layers/education_progress.sqlite3",
    "malls": "data/processed/2gis_layers/malls_progress.sqlite3",
    "vending": "data/processed/2gis_layers/vending_progress.sqlite3",
}
DGIS_BYID_CHECKPOINTS = {"enrich": "data/processed/2gis_enriched/enrich_progress.sqlite3"}
DGIS_SEARCH_CHECKPOINTS = {  # текстовый поиск «кофейня»: только id, имя, координаты, рейтинг
    "gap": "data/processed/2gis_gap/gap_progress.sqlite3",
    "main": "data/processed/2gis_almaty_progress.sqlite3",           # основной сбор Давида
}
REQUEST_TYPES = {**{k: "area_search" for k in DGIS_AREA_CHECKPOINTS}, **{k: "byid" for k in DGIS_BYID_CHECKPOINTS},
                 **{k: "text_search" for k in DGIS_SEARCH_CHECKPOINTS}}
# при равной свежести и полноте: byid (запрошен адресно, со всеми полями) > поиск по рубрикам > текстовый поиск
SOURCE_PRIORITY = {"byid": 3, "area_search": 2, "text_search": 1}
POI_LAYERS = {  # флаги слоёв по рубрикам 2ГИС
    "coffee_shop": {162}, "coffee_point": {58871}, "business_center": {13796}, "coworking": {104110},
    "bakery": {111594}, "cafe_confectionery": {112658}, "fitness": {268, 267},
    "education": {232, 230, 231, 246}, "mall": {611, 19499}, "coffee_vending": {112719},
}
LIST_FIELDS = ("rubric_ids", "rubric_names", "attribute_tags", "attribute_names")  # объединяются, а не выбираются
COORD_FIELDS = ("lon", "lat")
COORD_TOLERANCE_DEG = 1e-6  # ~0,1 м: меньшее расхождение координат конфликтом не считается
RESPONSE_COLUMNS = ("id", "source", "request_type", "request", "fetched_at", "raw_json")
CONFLICT_COLUMNS = ("id", "field", "chosen_value", "chosen_source", "other_value", "other_source")


# ---------------------------------------------------------------- общие функции

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path):
    path = Path(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        try:
            return gpd.read_parquet(path)
        except ValueError:  # parquet без геометрии
            return pd.read_parquet(path)
    if path.suffix == ".gpkg":
        return gpd.read_file(path)
    raise MasterBuildError(f"Неизвестный формат: {path}")


def _examples(values, limit=5):
    values = list(values)
    return ", ".join(map(str, values[:limit])) + (f" … (всего {len(values)})" if len(values) > limit else "")


def grid_fingerprint(grid):
    """sha256 от (candidate_id, x, y с точностью до 1 см) в EPSG:32643 — «версия» сетки кандидатов."""
    g = grid.sort_values("candidate_id")
    arr = np.c_[g["candidate_id"].to_numpy(np.int64),
                np.round(g.geometry.x.to_numpy() * 100).astype(np.int64),
                np.round(g.geometry.y.to_numpy() * 100).astype(np.int64)]
    return hashlib.sha256(b"EPSG:32643|" + np.ascontiguousarray(arr).tobytes()).hexdigest()


def candidates_path(root):
    """Путь (относительно root) к первому файлу сетки из CANDIDATE_PATHS, в котором есть candidate_id."""
    seen = []
    for rel in CANDIDATE_PATHS:
        path = Path(root) / rel
        if path.is_file():
            if "candidate_id" in gpd.read_file(path, rows=1).columns:
                return rel
            seen.append(f"{rel} (нет candidate_id)")
    raise MasterBuildError("Нет сетки кандидатов с candidate_id: " + (", ".join(seen) or "файлов нет")
                           + ". Перезапустите в 02 ячейку «ID кандидатов, граница и сетка».")


def load_candidates(root, expected=N_CANDIDATES):
    """Сетка из 02 с проверками: CRS EPSG:32643, целые уникальные id, конечные координаты, число точек."""
    grid = gpd.read_file(Path(root) / candidates_path(root))
    if grid.crs is None or grid.crs.to_epsg() != 32643:
        raise MasterBuildError(f"Сетка кандидатов должна быть в EPSG:32643, а она в {grid.crs}.")
    grid = grid[["candidate_id", "geometry"]].copy()
    if expected is not None and len(grid) != expected:
        raise MasterBuildError(f"В сетке {len(grid)} точек, ожидалось {expected}.")
    ids = grid["candidate_id"]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids) or not ids.is_unique:
        raise MasterBuildError("candidate_id сетки должны быть целыми, без пропусков и повторов.")
    if not (grid.geom_type == "Point").all() or not np.isfinite(shapely.get_coordinates(grid.geometry)).all():
        raise MasterBuildError("Геометрия сетки — только точки с конечными координатами.")
    grid = grid.sort_values("candidate_id").reset_index(drop=True)
    grid["x"], grid["y"] = grid.geometry.x, grid.geometry.y
    lonlat = grid.geometry.to_crs("EPSG:4326")
    grid["lon"], grid["lat"] = lonlat.x, lonlat.y
    return grid[list(BASE_COLUMNS)]


# ---------------------------------------------------------------- признаки по candidate_id

def _fail(source, message):
    raise MasterBuildError(f"{source.name} ({source.path}): {message}")


def _source_ids(source, table):
    ids = table["candidate_id"]
    if ids.isna().any():
        _fail(source, f"пустой candidate_id в {int(ids.isna().sum())} строках.")
    numeric = pd.to_numeric(ids, errors="coerce")
    if numeric.isna().any() or not np.all(np.isfinite(numeric)) or not (numeric == np.round(numeric)).all():
        _fail(source, f"candidate_id не целые: {_examples(ids[numeric.isna() | (numeric != np.round(numeric))])}.")
    numeric = numeric.astype("int64")
    if not numeric.is_unique:
        _fail(source, f"повторяются candidate_id: {_examples(numeric[numeric.duplicated()].unique())}.")
    return numeric


def _source_coordinates(source, table, candidates):
    """x, y источника (np.array) и описание, откуда они взяты; без координат — ошибка."""
    if {"x", "y"} <= set(table.columns):
        x = pd.to_numeric(table["x"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(table["y"], errors="coerce").to_numpy(dtype=float)
        origin = "столбцы x/y"
        if isinstance(table, gpd.GeoDataFrame) and table.crs is not None and table.crs.to_epsg() != 32643:
            _fail(source, f"CRS {table.crs}, а x/y должны быть в EPSG:32643.")
    elif isinstance(table, gpd.GeoDataFrame) and "geometry" in table.columns:
        if table.crs is None:
            _fail(source, "у геометрии нет CRS.")
        if table.crs.to_epsg() != 32643:
            _fail(source, f"геометрия в {table.crs}; нужна EPSG:32643 — приведите её в ноутбуке-источнике.")
        geom = table.geometry
        if not (geom.isna() | (geom.geom_type == "Point")).all():
            _fail(source, "геометрия источника — не точки.")
        x = np.where(geom.isna() | geom.is_empty, np.nan, geom.x)
        y = np.where(geom.isna() | geom.is_empty, np.nan, geom.y)
        origin = "точечная геометрия"
    else:
        missing = [c for c in ("x", "y") if c not in table.columns]
        _fail(source, f"нет координат: не хватает столбцов {missing} и нет точечной геометрии. "
                      "Без координат нельзя проверить, что признаки относятся к той же точке, что и candidate_id.")
    bad = ~(np.isfinite(x) & np.isfinite(y))
    if bad.any():
        ids = table["candidate_id"].to_numpy()[bad] if "candidate_id" in table else np.flatnonzero(bad)
        _fail(source, f"координаты пустые или бесконечные в {int(bad.sum())} строках; candidate_id: {_examples(ids)}.")
    minx, miny = candidates["x"].min() - GRID_BOUNDS_MARGIN_M, candidates["y"].min() - GRID_BOUNDS_MARGIN_M
    maxx, maxy = candidates["x"].max() + GRID_BOUNDS_MARGIN_M, candidates["y"].max() + GRID_BOUNDS_MARGIN_M
    outside = (x < minx) | (x > maxx) | (y < miny) | (y > maxy)
    if outside.any():
        _fail(source, f"{int(outside.sum())} точек вне охвата сетки (±{GRID_BOUNDS_MARGIN_M} м): похоже, другая CRS "
                      f"или перепутаны x и y. Пример: x={x[outside][0]:.3f}, y={y[outside][0]:.3f}.")
    return x, y, origin


def align_source(source, table, candidates):
    """Таблица источника → DataFrame с индексом candidate_id и только признаками; плюс отчёт о проверках."""
    report = {"name": source.name, "path": source.path, "owner": source.owner, "rows_in": len(table), "dropped": {}}
    table = table.copy()
    for col in source.drop:
        if col in table.columns:
            report["dropped"][col] = "технический столбец (указан в FeatureSource.drop)"
            table = table.drop(columns=col)
    key = source.key
    if key == "auto":
        key = "candidate_id" if "candidate_id" in table.columns else "geometry"
    report["key"] = key
    grid = candidates.set_index("candidate_id")

    if key == "candidate_id":
        if "candidate_id" not in table.columns:
            _fail(source, "нет столбца candidate_id.")
        ids = _source_ids(source, table)
        extra, missing = sorted(set(ids) - set(grid.index)), sorted(set(grid.index) - set(ids))
        if extra or missing:
            _fail(source, f"набор id не совпадает с сеткой: лишних {len(extra)} ({_examples(extra)}), "
                          f"потерянных {len(missing)} ({_examples(missing)}).")
        x, y, origin = _source_coordinates(source, table, candidates)
        gx, gy = grid.loc[ids, "x"].to_numpy(), grid.loc[ids, "y"].to_numpy()
        dx, dy = np.abs(x - gx), np.abs(y - gy)
        off = (dx > XY_ATOL_M) | (dy > XY_ATOL_M)
        if off.any():
            rows = [f"{i}: Δx={a:.3f} м, Δy={b:.3f} м" for i, a, b in zip(ids[off], dx[off], dy[off])]
            _fail(source, f"координаты не совпадают с сеткой (допуск {XY_ATOL_M} м) у {int(off.sum())} candidate_id: "
                          f"{_examples(rows)}. Признаки относятся к другим точкам — сборка остановлена.")
        report["coordinates"] = origin
        report["xy_max_diff_m"] = float(max(dx.max(), dy.max()))
        table = pd.DataFrame(table).assign(candidate_id=ids.to_numpy()).set_index("candidate_id")
        for col in ("x", "y", "geometry"):
            if col in table.columns:
                report["dropped"][col] = f"проверочные координаты ({origin}): совпали с сеткой"
                table = table.drop(columns=col)
    elif key == "geometry":
        if not isinstance(table, gpd.GeoDataFrame) or table.crs is None:
            _fail(source, "для сопоставления по геометрии нужна точечная геометрия с CRS.")
        if table.crs.to_epsg() != 32643:
            _fail(source, f"геометрия в {table.crs}; нужна EPSG:32643.")
        if not (table.geom_type == "Point").all() or not np.isfinite(shapely.get_coordinates(table.geometry)).all():
            _fail(source, "геометрия — не точки или содержит пустые/бесконечные координаты.")
        points = table.reset_index(drop=True)
        matched = gpd.sjoin_nearest(points[["geometry"]], candidates[["candidate_id", "geometry"]],
                                    how="left", max_distance=XY_ATOL_M, distance_col="match_dist_m")
        if matched.index.duplicated().any():
            _fail(source, "точка совпала с несколькими кандидатами.")
        if matched["candidate_id"].isna().any():
            _fail(source, f"{int(matched['candidate_id'].isna().sum())} точек не совпали с сеткой (допуск {XY_ATOL_M} м).")
        if not matched["candidate_id"].is_unique or len(matched) != len(candidates):
            _fail(source, "соответствие точек и кандидатов не один к одному.")
        report["coordinates"] = "сопоставление по геометрии"
        report["xy_max_diff_m"] = float(matched["match_dist_m"].max())
        report["dropped"]["geometry"] = "совпала с геометрией сетки (сопоставление по координатам)"
        table = pd.DataFrame(points.drop(columns=["geometry"]))
        table.index = pd.Index(matched["candidate_id"].astype("int64").to_numpy(), name="candidate_id")
    else:
        _fail(source, f"неизвестный ключ {key}.")

    table = table.sort_index()
    report["columns"] = list(table.columns)
    report["rows_out"] = len(table)
    report["missing_required"] = [c for c in source.required_columns if c not in table.columns]
    return table, report


def check_collisions(frames):
    seen = {c: "base" for c in BASE_COLUMNS}
    clashes = []
    for name, frame in frames.items():
        for col in frame.columns:
            if col in seen:
                clashes.append(f"{col}: {seen[col]} и {name}")
            seen.setdefault(col, name)
    if clashes:
        raise MasterBuildError("Одинаковые столбцы в разных источниках: " + "; ".join(clashes))


def assert_lossless(master, frames):
    """Значения каждого источника в мастер-таблице совпадают с исходными (значения, пропуски и типы)."""
    indexed = master.set_index("candidate_id").sort_index()
    for name, frame in frames.items():
        got = pd.DataFrame(indexed[frame.columns])
        try:
            pd.testing.assert_frame_equal(got, frame.sort_index(), check_dtype=True, check_exact=True,
                                          check_names=False)
        except AssertionError as error:
            raise MasterBuildError(f"{name}: данные изменились при сборке: {str(error)[:300]}") from None


def check_split_copies(root, combined_path, pattern="data/processed/features/*.csv"):
    """Отдельные CSV признаков (shops_500m.csv …) должны совпадать со столбцами сводного файла."""
    root = Path(root)
    combined = pd.read_csv(root / combined_path).set_index("candidate_id").sort_index()
    checked = []
    for path in sorted(root.glob(pattern)):
        if path.stem in combined.columns:
            single = pd.read_csv(path).set_index("candidate_id").sort_index()
            pd.testing.assert_series_equal(single[path.stem], combined[path.stem], check_exact=True)
            checked.append(path.name)
    return checked


def missing_report(frames):
    rows = []
    for name, frame in frames.items():
        for col in frame.columns:
            n = int(frame[col].isna().sum())
            rows.append({"source": name, "column": col, "null": n, "null_share": round(n / max(len(frame), 1), 4)})
    return pd.DataFrame(rows, columns=["source", "column", "null", "null_share"])


# ---------------------------------------------------------------- районы

def normalize_district(name):
    text = str(name).strip().lower().replace("ё", "е").replace("э", "е")
    return re.sub(r"\s+район$", "", text).strip()


def assign_districts(candidates, districts, name_col="NAME"):
    """Район кандидата: внутри полигона, на границе двух (берём первый по имени) или ближайший (с расстоянием)."""
    polys = districts[[name_col, "geometry"]].to_crs(candidates.crs).rename(columns={name_col: "district"})
    polys["district"] = polys["district"].astype(str).str.strip()
    hits = gpd.sjoin(candidates[["candidate_id", "geometry"]], polys, how="left", predicate="intersects")
    n_hits = hits.groupby("candidate_id")["district"].count()
    hits = hits.sort_values(["candidate_id", "district"]).drop_duplicates("candidate_id").set_index("candidate_id")
    out = pd.DataFrame({"district": hits["district"]})
    out["district_method"] = np.where(n_hits.reindex(out.index) > 1, "boundary", "within")
    out["district_distance_m"] = 0.0
    lost = out["district"].isna()
    if lost.any():
        far = candidates[candidates["candidate_id"].isin(out.index[lost])][["candidate_id", "geometry"]]
        near = gpd.sjoin_nearest(far, polys, how="left", distance_col="d").sort_values(["candidate_id", "district"])
        near = near.drop_duplicates("candidate_id").set_index("candidate_id")
        out.loc[near.index, "district"] = near["district"]
        out.loc[near.index, "district_method"] = "nearest"
        out.loc[near.index, "district_distance_m"] = near["d"]
    out.index.name = "candidate_id"
    return out.sort_index()


def build_district_table(districts, stats=None, name_col="NAME"):
    """Справочник районов: все столбцы границ + статистика по нормализованному названию (1:1, без потерь).

    Без статистики (stats=None) справочник состоит из одних границ и их атрибутов.
    """
    dim = districts.copy()
    dim["district"] = dim[name_col].astype(str).str.strip()
    dim["district_key"] = dim["district"].map(normalize_district)
    if not dim["district_key"].is_unique:
        raise MasterBuildError("Названия районов в границах повторяются.")
    if stats is None:
        return dim
    stats = stats.copy()
    stats["district_key"] = stats["district"].map(normalize_district)
    stats = stats.rename(columns={"district": "district_name_statgov"})
    merged = dim.merge(stats, on="district_key", how="outer", validate="one_to_one", indicator=True)
    if not (merged["_merge"] == "both").all():
        bad = merged.loc[merged["_merge"] != "both", ["district", "district_name_statgov"]].to_dict("records")
        raise MasterBuildError(f"Районы границ и статистики не совпали: {bad}")
    return gpd.GeoDataFrame(merged.drop(columns="_merge"), geometry="geometry", crs=districts.crs)


def district_features(assigned, dim, name_col="NAME"):
    """Атрибуты района для кандидатов: всё, кроме геометрии, ключей и технических столбцов, с префиксом district_."""
    keep = [c for c in dim.columns if c not in ("geometry", "district", "district_key", name_col) + DISTRICT_TECHNICAL]
    attrs = pd.DataFrame(dim[["district"] + keep]).rename(
        columns={c: c if c.startswith("district_") else f"district_{c}" for c in keep})
    merged = assigned.reset_index().merge(attrs, on="district", how="left", validate="many_to_one")
    if merged["district"].notna().sum() != assigned["district"].notna().sum():
        raise MasterBuildError("Не у всех назначенных районов нашлись атрибуты.")
    return merged.set_index("candidate_id").sort_index()


# ---------------------------------------------------------------- объекты 2ГИС: все ответы и слияние

def _dgis():
    import sys
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import dgis_api
    return dgis_api


def empty_responses():
    return pd.DataFrame({c: pd.Series(dtype="object") for c in RESPONSE_COLUMNS})


def collect_responses(root):
    """Все ответы 2ГИС по объектам из всех файлов сборщиков: одна строка на (id, источник, версия ответа).

    Из item_versions берутся все версии. Если таблица пуста (файлы собраны до 2026-11-25), берётся последняя
    версия из items/organizations, а fetched_at остаётся пустым. Одинаковые JSON одного id из одного источника
    схлопываются. Возвращает (responses, отчёт по источникам).
    """
    dg = _dgis()
    root = Path(root)
    rows, sources = [], {}
    for name, rel in {**DGIS_AREA_CHECKPOINTS, **DGIS_BYID_CHECKPOINTS, **DGIS_SEARCH_CHECKPOINTS}.items():
        path = root / rel
        kind = REQUEST_TYPES[name]
        if not path.is_file():
            sources[name] = {"path": rel, "status": "нет файла", "responses": 0}
            continue
        try:
            versions = dg.load_versions(path)
            if kind == "area_search":
                latest = dg.load_area(path)[0]
            elif kind == "byid":
                latest = dg.load_enriched(path)[0]
            else:
                with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                    orgs = pd.read_sql_query("SELECT * FROM organizations", db)
                # строка текстового поиска → JSON той же формы, что у 2ГИС (поля, которых нет, не выдумываем)
                latest = []
                for r in orgs.itertuples(index=False):
                    item = {"id": str(r.id), "name": r.name if isinstance(r.name, str) else None}
                    if pd.notna(r.lon) and pd.notna(r.lat):
                        item["point"] = {"lon": float(r.lon), "lat": float(r.lat)}
                    reviews = {}
                    if pd.notna(r.general_rating):
                        reviews["general_rating"] = float(r.general_rating)
                    if pd.notna(r.general_review_count):
                        reviews["general_review_count"] = int(r.general_review_count)
                    if reviews:
                        item["reviews"] = reviews
                    latest.append(item)
        except (sqlite3.DatabaseError, KeyError, ValueError) as error:
            sources[name] = {"path": rel, "status": f"не читается: {type(error).__name__}", "responses": 0}
            continue
        n_before = len(rows)
        for v in versions:
            rows.append((dg.base_id(v["id"]), name, kind, v["request"], v["fetched_at"],
                         json.dumps(v["item"], ensure_ascii=False, sort_keys=True)))
        versioned = {dg.base_id(v["id"]) for v in versions}
        for item in latest:
            pid = dg.base_id(item["id"])
            if pid not in versioned:
                rows.append((pid, name, kind, "последняя версия (до item_versions)", None,
                             json.dumps(item, ensure_ascii=False, sort_keys=True)))
        n = len(rows) - n_before
        sources[name] = {"path": rel, "status": "подключён" if n else "пустой", "responses": n}
    if not rows:
        return empty_responses(), sources
    responses = pd.DataFrame(rows, columns=list(RESPONSE_COLUMNS))
    responses = responses.drop_duplicates(["id", "source", "raw_json"], keep="first")
    return responses.sort_values(["id", "source", "fetched_at"], na_position="first").reset_index(drop=True), sources


def _missing(value):
    return value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA


def _differs(field, a, b):
    if field in COORD_FIELDS:
        return abs(float(a) - float(b)) > COORD_TOLERANCE_DEG
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) > 1e-9
        except (TypeError, ValueError):
            return a != b
    return a != b


def merge_poi(responses):
    """Одна карточка на id из всех ответов. Правила:

    1. Ответы ранжируются: свежее (fetched_at) → полнее (больше заполненных полей) → приоритет типа запроса
       (byid > поиск по рубрикам > текстовый поиск) → имя источника.
    2. Скалярное поле берётся из лучшего ответа, где оно заполнено. Пустое значение (None/NaN) заполненное
       не затирает.
    3. Списочные поля (рубрики, атрибуты) объединяются по всем ответам.
    4. Если заполненные значения разных ответов расходятся, выбранное и отвергнутое пишутся в таблицу
       конфликтов. Координаты считаются совпадающими с точностью 1e-6°.
    5. Источник каждого выбранного поля записывается в field_sources (JSON), все источники — в sources.
    Возвращает (poi без геометрии, конфликты).
    """
    dg = _dgis()
    fields = [f for f in dg.parse_item({"id": "0"}).keys() if f != "id"]
    if responses.empty:
        empty = pd.DataFrame({c: pd.Series(dtype="object") for c in ["id"] + fields +
                              ["sources", "n_responses", "primary_source", "field_sources", "n_conflicts"]})
        return empty, pd.DataFrame({c: pd.Series(dtype="object") for c in CONFLICT_COLUMNS})
    # dtype=object: целые остаются целыми (иначе pandas превратит столбец с пропусками во float)
    parsed = pd.DataFrame([dg.parse_item(json.loads(s)) for s in responses["raw_json"]], dtype=object)
    parsed["source"] = responses["source"].to_numpy()
    parsed["fetched_at"] = pd.to_datetime(responses["fetched_at"], utc=True, errors="coerce").to_numpy()
    parsed["completeness"] = parsed[fields].notna().sum(axis=1)
    parsed["priority"] = responses["request_type"].map(SOURCE_PRIORITY).fillna(0).to_numpy()
    parsed = parsed.sort_values(["id", "fetched_at", "completeness", "priority", "source"],
                                ascending=[True, False, False, False, True], na_position="last", kind="stable")
    records, conflicts = [], []
    for pid, group in parsed.groupby("id", sort=True):
        rec, field_sources = {"id": pid}, {}
        srcs = group["source"].tolist()
        n_before = len(conflicts)
        for field in fields:
            values = [(v, s) for v, s in zip(group[field].tolist(), srcs) if not _missing(v)]
            if field in LIST_FIELDS:
                tokens = sorted({t for v, _ in values for t in str(v).split(";") if t})
                rec[field] = ";".join(tokens) if values else None
                if values:
                    field_sources[field] = ";".join(sorted({s for _, s in values}))
                continue
            if not values:
                rec[field] = None
                continue
            chosen, chosen_src = values[0]
            rec[field] = chosen
            field_sources[field] = chosen_src
            for other, other_src in values[1:]:
                if _differs(field, chosen, other):
                    conflicts.append((pid, field, chosen, chosen_src, other, other_src))
        rec["sources"] = ";".join(sorted(set(srcs)))
        rec["n_responses"] = len(group)
        rec["primary_source"] = srcs[0]
        rec["field_sources"] = json.dumps(field_sources, ensure_ascii=False, sort_keys=True)
        rec["n_conflicts"] = len(conflicts) - n_before
        records.append(rec)
    conflicts = pd.DataFrame(conflicts, columns=list(CONFLICT_COLUMNS))
    for col in ("chosen_value", "other_value"):
        conflicts[col] = conflicts[col].astype(str)
    return pd.DataFrame(records), conflicts


def build_poi_2gis(root, area=None, strict=False):
    """Объекты 2ГИС: все ответы (responses), одна карточка на id (poi) и конфликты полей.

    Нет ни одного файла сборщиков или все пустые: в исследовательском режиме — пустые таблицы с заданной
    схемой, в строгом — MasterBuildError со списком. В строгом режиме нужны все файлы сбора по рубрикам.
    """
    responses, sources = collect_responses(root)
    missing_area = [f"{n}: {sources[n]['status']} ({sources[n]['path']})" for n in DGIS_AREA_CHECKPOINTS
                    if sources[n]["status"] != "подключён"]
    if strict and missing_area:
        raise MasterBuildError("Строгий режим: нет данных 2ГИС — " + "; ".join(missing_area))
    merged, conflicts = merge_poi(responses)
    rubric_ids = merged.get("rubric_ids", pd.Series(dtype="object")).fillna("").map(
        lambda s: {int(r) for r in str(s).split(";") if r.isdigit()})
    for layer, ids in POI_LAYERS.items():
        merged[f"is_{layer}"] = rubric_ids.map(lambda r, ids=ids: bool(r & ids)).astype(bool)
    for col in ("org_branch_count", "brand_branch_count", "general_review_count", "avg_check_kzt", "seats_max",
                "early_weekdays_count", "n_responses", "n_conflicts"):
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype("Int64")
    for col in ("lon", "lat", "general_rating"):
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(float)
    for col in merged.columns:  # bool с пропусками → nullable boolean
        values = merged[col].dropna()
        if merged[col].dtype == object and len(values) and values.map(lambda v: isinstance(v, (bool, np.bool_))).all():
            merged[col] = merged[col].astype("boolean")
    has_xy = merged["lon"].notna() & merged["lat"].notna() if len(merged) else pd.Series(dtype=bool)
    geometry = gpd.points_from_xy(merged["lon"].where(has_xy, 0), merged["lat"].where(has_xy, 0), crs="EPSG:4326")
    poi = gpd.GeoDataFrame(merged, geometry=geometry).to_crs(CRS_METRIC)
    if len(poi):
        poi.loc[~has_xy.to_numpy(), "geometry"] = None
    poi["x"], poi["y"] = poi.geometry.x, poi.geometry.y
    if area is not None and len(poi):
        poi["in_area"] = shapely.covers(area, poi.geometry.to_numpy())
    else:
        poi["in_area"] = pd.Series(dtype="boolean") if not len(poi) else pd.NA
    if not poi["id"].is_unique:
        raise MasterBuildError("В poi_2gis повторяются id.")
    return {"poi": poi, "responses": responses, "conflicts": conflicts, "sources": sources}


def compare_base02(root, master):
    """Сверяет признаки 02 (almaty_features.parquet: Overpass и слои, подготовленные вручную) с теми же признаками
    из снимка OSM в мастер-таблице. Возвращает таблицу по столбцам или None, если файла 02 нет."""
    path = Path(root) / BASE02_PATH
    if not path.is_file():
        return None
    source = FeatureSource("base02", BASE02_PATH, "02_candidate_locations", key="auto")
    table, _ = align_source(source, read_table(path), master[list(BASE_COLUMNS)])
    rows = []
    for col in BASE02_COLUMNS:
        if col not in table.columns or col not in master.columns:
            continue
        old = table[col].reindex(master["candidate_id"]).to_numpy(dtype=float)
        new = master[col].to_numpy(dtype=float)
        rows.append({"column": col, "equal_share": round(float(np.mean(old == new)), 4),
                     "mean_02": round(float(np.mean(old)), 3), "mean_snapshot": round(float(np.mean(new)), 3),
                     "max_abs_diff": float(np.max(np.abs(new - old))),
                     "corr": round(float(np.corrcoef(old, new)[0, 1]), 4) if old.std() and new.std() else None})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- словарь данных

DESCRIPTIONS = {
    "candidate_id": "ID точки-кандидата (из 02, сетка 500 м)",
    "x": "Координата X, м (EPSG:32643)", "y": "Координата Y, м (EPSG:32643)",
    "lon": "Долгота (WGS84)", "lat": "Широта (WGS84)",
    "shops_500m": "Магазины OSM в 500 м (после склейки дублей)",
    "malls_1000m": "ТРЦ OSM в 1000 м", "restaurants_500m": "Рестораны OSM (amenity=restaurant) в 500 м",
    "metro_dist": "Расстояние до станции метро, м", "transit_stops_500m": "Остановки ОТ в 500 м (без дублей)",
    "parking_500m": "Парковки OSM в 500 м", "major_roads_distance": "Расстояние до крупной дороги, м",
    "attractions_1000m": "Достопримечательности OSM в 1000 м",
    "dgis_coffee_500m": "Кофейни 2ГИС (рубрика «Кофейни») в 500 м; NaN — сбор вокруг точки неполный",
    "dgis_coffee_chain_500m": "Из них сетевые (≥3 филиалов)",
    "dgis_coffee_early_all_weekdays_500m": "Из них открыты к 08:00 во все будни (регулярно рано)",
    "dgis_coffee_early_any_weekday_500m": "Из них открыты к 08:00 хотя бы в один будний день",
    "dgis_coffee_reviews_500m": "Сумма отзывов кофеен в 500 м", "dgis_coffee_rating_mean_500m": "Средний рейтинг кофеен в 500 м",
    "dgis_coffee_avg_check_median_500m": "Медианный средний чек кофеен в 500 м, ₸",
    "dgis_coffee_points_500m": "«Точки кофе» 2ГИС (без рубрики «Кофейни») в 500 м",
    "dgis_search_complete_500m": "Круг 500 м целиком покрыт полным сбором кофеен 2ГИС",
    "dgis_coworking_1000m": "Коворкинги 2ГИС в 1000 м",
    "district": "Район города", "district_method": "Как назначен район: within / boundary / nearest",
    "district_distance_m": "Расстояние до полигона района, если назначен ближайший, м",
    "district_RAION": "Код района (ArcGIS)", "district_Population_est": "Оценка населения района (ArcGIS)",
    "district_Schools_capacity": "Вместимость школ района (ArcGIS)",
    "district_Students_to_population": "Доля учащихся в населении района (ArcGIS)",
    "cafes_300m": "Кафе OSM (amenity=cafe, любые кафе, не только кофейни) в 300 м",
    "cafes_500m": "Кафе OSM (amenity=cafe, любые кафе, не только кофейни) в 500 м",
    "cafes_1000m": "Кафе OSM (amenity=cafe, любые кафе, не только кофейни) в 1000 м",
    "bus_stops_500m": "Записи highway=bus_stop OSM в 500 м (без склейки дублей; см. transit_stops_500m)",
    "residential_buildings_500m": "Все жилые здания OSM в 500 м (сумма трёх групп)",
    "houses_500m": "Частные дома OSM (house, detached) в 500 м",
    "apartments_500m": "Многоквартирные дома OSM (apartments) в 500 м",
    "residential_unknown_500m": "Жилые здания OSM без подтипа (residential) в 500 м",
    "office_polygons_500m": "Офисные здания OSM (building=office или тег office) в 500 м",
    "offices_pois_500m": "Офисные точки OSM (тег office) в 500 м; со зданиями не складывать",
    "universities_500m": "Уникальные кампусы вузов OSM в 500 м",
    "colleges_500m": "Уникальные колледжи OSM в 500 м",
    "schools_500m": "Уникальные школы OSM в 500 м (полигон, точки и вложенные полигоны — одна школа)",
}
LAYER_NAMES = {"offices": "БЦ и коворкинги", "bakeries": "пекарни и кафе-кондитерские", "fitness": "фитнес-клубы и залы",
               "education": "вузы и колледжи", "malls": "ТЦ и ТРЦ", "vending": "кофейные автоматы"}


def describe(col):
    if col in DESCRIPTIONS:
        return DESCRIPTIONS[col]
    m = re.fullmatch(r"dgis_(\w+?)_complete_(500|1000)m", col)
    if m and m.group(1) in LAYER_NAMES:
        return f"Круг {m.group(2)} м целиком покрыт полным сбором слоя «{LAYER_NAMES[m.group(1)]}»"
    m = re.fullmatch(r"dgis_(\w+?)_(500|1000)m", col)
    if m and m.group(1) in LAYER_NAMES:
        return f"2ГИС: {LAYER_NAMES[m.group(1)]} в {m.group(2)} м; NaN — сбор вокруг точки неполный"
    if col.startswith("district_"):
        return "Атрибут района (statgov / границы районов)"
    return ""


def data_dictionary(master, column_sources, owners):
    rows = []
    for col in master.columns:
        if col == "geometry":
            continue
        s = master[col]
        src = column_sources.get(col, "base")
        rows.append({"column": col, "source": src, "owner": owners.get(src, "02_candidate_locations"),
                     "dtype": str(s.dtype), "non_null": int(s.notna().sum()), "null": int(s.isna().sum()),
                     "description": describe(col)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- сборка

def build_master(root, *, mode="exploratory", sources=FEATURE_SOURCES, expected=N_CANDIDATES,
                 expected_grid=GRID_FINGERPRINT, write=True, out_dir=MASTER_DIR, with_poi=True):
    """Собирает мастер-датасет в режиме strict или exploratory (см. описание модуля).

    Возвращает dict с таблицами и отчётом; при write=True пишет файлы в out_dir.
    """
    if mode not in MODES:
        raise ValueError(f"mode должен быть одним из {MODES}")
    strict = mode == "strict"
    root = Path(root)
    problems = []  # чего не хватает для строгой сборки

    candidates = load_candidates(root, expected)
    fingerprint = grid_fingerprint(candidates)
    if expected_grid is not None and fingerprint != expected_grid:
        problems.append(f"сетка кандидатов отличается от эталонной (отпечаток {fingerprint[:12]}…, "
                        f"ожидался {expected_grid[:12]}…)")
    grid_path = candidates_path(root)
    inputs = {grid_path: {"sha256": sha256_file(root / grid_path), "rows": len(candidates)}}
    frames, reports, status = {}, [], []
    for source in sources:
        path = root / source.path
        if not path.is_file():
            status.append({"source": source.name, "status": "нет файла", "path": source.path, "owner": source.owner})
            if source.required:
                problems.append(f"{source.name}: нет файла {source.path} (создаёт {source.owner})")
            continue
        table, report = align_source(source, read_table(path), candidates)
        if report["missing_required"]:
            problems.append(f"{source.name}: нет обязательных столбцов {report['missing_required']}")
        frames[source.name] = table
        inputs[source.path] = {"sha256": sha256_file(path), "rows": report["rows_in"]}
        reports.append(report)
        status.append({"source": source.name, "status": "подключён", "path": source.path, "owner": source.owner,
                       "key": report["key"], "features": len(report["columns"]),
                       "missing_required": ", ".join(report["missing_required"])})

    dim_district = None
    if (root / DISTRICTS_PATH).is_file():
        districts = gpd.read_parquet(root / DISTRICTS_PATH)
        inputs[DISTRICTS_PATH] = {"sha256": sha256_file(root / DISTRICTS_PATH), "rows": len(districts)}
        stats = None
        if (root / DISTRICT_STATS_PATH).is_file():
            stats = pd.read_csv(root / DISTRICT_STATS_PATH)
            inputs[DISTRICT_STATS_PATH] = {"sha256": sha256_file(root / DISTRICT_STATS_PATH), "rows": len(stats)}
            lacking = [c for c in DISTRICT_STATS_COLUMNS if c not in stats.columns]
            if lacking:
                problems.append(f"district_stats: нет обязательных столбцов {lacking}")
            status.append({"source": "district_stats", "status": "подключён", "path": DISTRICT_STATS_PATH,
                           "owner": DISTRICT_OWNER, "missing_required": ", ".join(lacking)})
        else:
            status.append({"source": "district_stats", "status": "нет файла", "path": DISTRICT_STATS_PATH,
                           "owner": DISTRICT_OWNER})
            problems.append(f"district_stats: нет файла {DISTRICT_STATS_PATH} (создаёт {DISTRICT_OWNER})")
        dim_district = build_district_table(districts, stats)
        frames["district"] = district_features(assign_districts(candidates, districts), dim_district)
        status.append({"source": "district", "status": "подключён", "path": DISTRICTS_PATH, "owner": DISTRICT_OWNER})
    else:
        status.append({"source": "district", "status": "нет файла", "path": DISTRICTS_PATH, "owner": DISTRICT_OWNER})
        problems.append(f"district: нет файла {DISTRICTS_PATH}")

    poi_result = None
    if with_poi:
        boundary = gpd.read_file(root / BOUNDARY_PATH).to_crs(CRS_METRIC)
        area = shapely.union_all(boundary.buffer(AREA_BUFFER_M).to_numpy())
        poi_result = build_poi_2gis(root, area, strict=False)
        for name, info in poi_result["sources"].items():
            if info["status"] == "подключён":
                inputs[info["path"]] = {"sha256": sha256_file(root / info["path"]), "rows": info["responses"]}
            elif name in DGIS_AREA_CHECKPOINTS:
                problems.append(f"2ГИС {name}: {info['status']} ({info['path']})")

    if strict and problems:
        raise MasterBuildError("Строгий режим: датасет неполный, сборка остановлена.\n- " + "\n- ".join(problems))

    check_collisions(frames)
    master = candidates.set_index("candidate_id")
    row_counts = [{"step": "сетка", "rows": len(master)}]
    for name, frame in frames.items():
        master = master.join(frame, how="left", validate="one_to_one")
        row_counts.append({"step": f"+ {name}", "rows": len(master)})
        if len(master) != len(candidates) or not master.index.is_unique:
            raise MasterBuildError(f"После присоединения {name} изменилось число кандидатов или появились дубли.")
    master = gpd.GeoDataFrame(master.reset_index(), geometry="geometry", crs=CRS_METRIC)
    assert_lossless(master, frames)

    column_sources = {c: name for name, f in frames.items() for c in f.columns}
    owners = {s.name: s.owner for s in sources} | {"district": DISTRICT_OWNER}
    result = {"mode": mode, "master": master, "dictionary": data_dictionary(master, column_sources, owners),
              "missing": missing_report(frames), "status": pd.DataFrame(status), "problems": problems,
              # прежний формат отчёта о пропущенных источниках (им пользуется 04b): имя → путь
              "skipped": {s["source"]: s["path"] for s in status if s["status"] == "нет файла"},
              "row_counts": row_counts, "grid_fingerprint": fingerprint, "districts": dim_district,
              "reports": reports, "inputs": inputs,
              "poi": poi_result["poi"] if poi_result else None,
              "poi_responses": poi_result["responses"] if poi_result else None,
              "poi_conflicts": poi_result["conflicts"] if poi_result else None,
              "poi_sources": poi_result["sources"] if poi_result else {}}
    if write:
        result["outputs"] = write_outputs(root, out_dir, result)
    return result


def output_suffix(mode):
    return "" if mode == "strict" else "_exploratory"


def write_outputs(root, out_dir, result):
    import geopandas, pyarrow, shapely as shp

    sfx = output_suffix(result["mode"])
    out = Path(root) / out_dir
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}

    def done(name, rows=None, columns=None):
        outputs[name] = {"sha256": sha256_file(out / name)} | ({"rows": rows} if rows is not None else {}) \
            | ({"columns": columns} if columns is not None else {})

    tables = {f"candidates_master{sfx}.parquet": result["master"]}
    if result["poi"] is not None:
        tables[f"poi_2gis{sfx}.parquet"] = result["poi"]
        tables[f"poi_2gis_responses{sfx}.parquet"] = result["poi_responses"]
    if result["districts"] is not None:
        tables[f"districts{sfx}.parquet"] = result["districts"]
    for name, frame in tables.items():
        frame.to_parquet(out / name, index=False)
        done(name, len(frame), frame.shape[1])
    csvs = {f"candidates_master{sfx}.csv": pd.DataFrame(result["master"].drop(columns="geometry")),
            f"data_dictionary{sfx}.csv": result["dictionary"], f"missing_report{sfx}.csv": result["missing"]}
    if result["poi_conflicts"] is not None:
        csvs[f"poi_2gis_conflicts{sfx}.csv"] = result["poi_conflicts"]
    for name, frame in csvs.items():
        frame.to_csv(out / name, index=False, lineterminator="\n")
        done(name, len(frame))
    manifest = {
        "mode": result["mode"],
        "complete": not result["problems"],
        "problems_for_strict": result["problems"],
        "grid_fingerprint": result["grid_fingerprint"], "grid_fingerprint_expected": GRID_FINGERPRINT,
        "sources": result["status"].to_dict("records"),
        "row_counts": result["row_counts"],
        "feature_sources": result["reports"],
        "poi_sources": result["poi_sources"],
        "inputs": result["inputs"], "outputs": outputs,
        "versions": {"pandas": pd.__version__, "geopandas": geopandas.__version__, "shapely": shp.__version__,
                     "pyarrow": pyarrow.__version__},
    }
    (out / f"manifest{sfx}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return outputs


def load_master(root="..", mode="strict", with_geometry=True):
    """Мастер-таблица кандидатов. По умолчанию — только строгая (полная) сборка.

    Перед чтением проверяется по manifest, что файл собран в нужном режиме и не изменён после сборки (sha256).
    Для исследования неполного датасета: load_master(mode="exploratory").
    """
    if mode not in MODES:
        raise ValueError(f"mode должен быть одним из {MODES}")
    sfx = output_suffix(mode)
    out = Path(root) / MASTER_DIR
    path, manifest_path = out / f"candidates_master{sfx}.parquet", out / f"manifest{sfx}.json"
    if not path.is_file() or not manifest_path.is_file():
        hint = ("Строгая сборка ещё не выполнена (нет полного набора источников). "
                "Для исследования: load_master(mode='exploratory')." if mode == "strict" else
                "Выполните 04_master_dataset.ipynb.")
        raise FileNotFoundError(f"Нет {path.name}. {hint}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != mode:
        raise MasterBuildError(f"{path.name} собран не в режиме {mode} (manifest: {manifest.get('mode')}). Пересоберите 04.")
    expected = manifest.get("outputs", {}).get(path.name, {}).get("sha256")
    if expected != sha256_file(path):
        raise MasterBuildError(f"{path.name} изменён после сборки (sha256 не совпадает с manifest). Пересоберите 04.")
    master = gpd.read_parquet(path)
    return master if with_geometry else pd.DataFrame(master.drop(columns="geometry"))
