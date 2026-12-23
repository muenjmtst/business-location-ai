"""Общие функции мастер-датасета: проверка сетки, районы и чтение готовой таблицы.

Сама таблица собирается в 04_master_dataset.ipynb. В других ноутбуках её читают так:

    from master_dataset import load_master
    master = load_master(root)
"""
import hashlib
import json
from collections import namedtuple
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CRS = "EPSG:32643"  # координаты в метрах

# «Отпечаток» нашей сетки из 2822 точек. Если сетка изменится, изменится и он.
GRID_FINGERPRINT = "e15857e690ed7f992df408aa87dfe07dac98a78a2f4cfde04c689e2e6bfdace9"


# ---------- чтение готовой таблицы ----------

def sha256_file(path):
    """Контрольная сумма файла: меняется, если изменить в файле хоть один байт."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_master(root="..", mode="strict"):
    """Читает мастер-датасет и проверяет, что файл не изменился после сборки в 04."""
    folder = Path(root) / "data" / "processed" / "master"
    path = folder / "candidates_master.parquet"
    if not path.exists() or not (folder / "manifest.json").exists():
        raise FileNotFoundError("Нет мастер-датасета. Запустите 04_master_dataset.ipynb.")

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["mode"] != mode:
        raise ValueError(f"Есть только сборка {manifest['mode']}, а запрошена {mode}.")
    if manifest["outputs"][path.name]["sha256"] != sha256_file(path):
        raise ValueError("candidates_master.parquet изменился после сборки. Запустите 04 заново.")
    return gpd.read_parquet(path)


# ---------- сетка ----------

def grid_fingerprint(grid):
    """Контрольная сумма сетки: номера точек и координаты с точностью до 1 см."""
    grid = grid.sort_values("candidate_id")
    x = np.round(grid.geometry.x.to_numpy() * 100).astype(np.int64)
    y = np.round(grid.geometry.y.to_numpy() * 100).astype(np.int64)
    table = np.column_stack([grid["candidate_id"].to_numpy(np.int64), x, y])
    return hashlib.sha256(b"EPSG:32643|" + table.tobytes()).hexdigest()


def load_candidates(root):
    """Сетка из ноутбука 02: candidate_id, координаты в метрах и в градусах."""
    folder = Path(root) / "data" / "processed"
    grid = gpd.read_file(folder / "candidate_locations.gpkg")
    if "candidate_id" not in grid:  # старая сетка без номеров
        grid = gpd.read_file(folder / "candidate_locations_with_ids.gpkg")

    grid = grid[["candidate_id", "geometry"]].sort_values("candidate_id").reset_index(drop=True)
    if len(grid) != 2822 or not grid["candidate_id"].is_unique or grid.crs != CRS:
        raise ValueError("Сетка не та: нужны 2822 разные точки в EPSG:32643.")

    lonlat = grid.geometry.to_crs(4326)
    grid["x"], grid["y"] = grid.geometry.x, grid.geometry.y
    grid["lon"], grid["lat"] = lonlat.x, lonlat.y
    return grid[["candidate_id", "x", "y", "lon", "lat", "geometry"]]


# ---------- признаки ----------

# key="geometry" — в файле нет candidate_id, находим его по координатам
FeatureSource = namedtuple("FeatureSource", ["name", "path", "owner", "key"], defaults=["candidate_id"])


def align_source(source, table, candidates):
    """Проверяет, что признаки посчитаны для тех же точек. Возвращает таблицу по candidate_id и отчёт."""
    if source.key == "geometry":
        table = table.reset_index(drop=True)
        near = table[["geometry"]].sjoin_nearest(candidates[["candidate_id", "geometry"]], distance_col="distance")
        difference = near["distance"].to_numpy().max()
        table = table.drop(columns="geometry").assign(candidate_id=near["candidate_id"])
    else:
        same = table[["candidate_id", "x", "y"]].merge(candidates, on="candidate_id", suffixes=("", "_grid"))
        difference = np.abs(same[["x", "y"]].to_numpy() - same[["x_grid", "y_grid"]].to_numpy()).max()
        table = table.drop(columns=["x", "y"])

    if sorted(table["candidate_id"]) != sorted(candidates["candidate_id"]):
        raise ValueError(f"{source.name}: номера точек не совпадают с сеткой.")
    if not difference <= 0.01:
        raise ValueError(f"{source.name}: координаты отличаются от сетки больше чем на 1 см.")
    return pd.DataFrame(table).set_index("candidate_id").sort_index(), {"xy_max_diff_m": float(difference)}


# ---------- районы ----------

def build_district_table(districts, stats=None):
    """Границы районов вместе со статистикой."""
    table = districts.copy()
    table["district"] = table["NAME"].str.strip()
    # «Бостандыкский» и «бостандыкский район» — одно и то же
    table["district_key"] = table["district"].map(normalize_district)
    if stats is None:
        return table

    stats = stats.rename(columns={"district": "district_name_statgov"})
    stats["district_key"] = stats["district_name_statgov"].map(normalize_district)
    if set(table["district_key"]) != set(stats["district_key"]):
        raise ValueError("Районы в границах и в статистике не совпадают.")
    return table.merge(stats, on="district_key", how="outer", validate="one_to_one")


def normalize_district(name):
    return name.lower().replace("ё", "е").replace("э", "е").replace("район", "").strip()


def assign_districts(candidates, districts):
    """Район каждой точки. Если точка на границе двух районов, берём первый по алфавиту; если вне всех — ближайший."""
    districts = districts[["NAME", "geometry"]].to_crs(candidates.crs).rename(columns={"NAME": "district"})
    districts["district"] = districts["district"].str.strip()

    # ближайший район: если точка внутри, расстояние равно 0
    near = candidates[["candidate_id", "geometry"]].sjoin_nearest(districts, distance_col="district_distance_m")
    near = near.sort_values(["candidate_id", "district"])
    n_districts = near.groupby("candidate_id").size()
    near = near.drop_duplicates("candidate_id").set_index("candidate_id")

    near["district_method"] = "within"
    near.loc[n_districts > 1, "district_method"] = "boundary"
    near.loc[near["district_distance_m"] > 0, "district_method"] = "nearest"
    return pd.DataFrame(near[["district", "district_method", "district_distance_m"]])


def district_features(assigned, districts):
    """Добавляет к точкам данные их района: население, зарплату, число бизнесов."""
    technical = ["geometry", "district_key", "NAME", "OBJECTID", "GlobalID", "Shape__Area", "Shape__Length"]
    table = pd.DataFrame(districts).drop(columns=technical, errors="ignore")
    table = table.rename(columns={c: f"district_{c}" for c in table if not c.startswith("district")})
    result = assigned.reset_index().merge(table, on="district", how="left", validate="many_to_one")
    return result.set_index("candidate_id").sort_index()


# ---------- описания столбцов ----------

DESCRIPTIONS = {
    "candidate_id": "ID точки-кандидата (из 02, сетка 500 м)",
    "x": "Координата X, м (EPSG:32643)",
    "y": "Координата Y, м (EPSG:32643)",
    "lon": "Долгота (WGS84)",
    "lat": "Широта (WGS84)",
    "cafes_500m": "Кафе OSM (amenity=cafe, любые кафе, не только кофейни) в 500 м",
    "cafes_300m": "Кафе OSM (amenity=cafe, любые кафе, не только кофейни) в 300 м",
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
    "shops_500m": "Магазины OSM в 500 м (после склейки дублей)",
    "malls_1000m": "ТРЦ OSM в 1000 м",
    "restaurants_500m": "Рестораны OSM (amenity=restaurant) в 500 м",
    "metro_dist": "Расстояние до станции метро, м",
    "transit_stops_500m": "Остановки ОТ в 500 м (без дублей)",
    "parking_500m": "Парковки OSM в 500 м",
    "major_roads_distance": "Расстояние до крупной дороги, м",
    "attractions_1000m": "Достопримечательности OSM в 1000 м",
    "dgis_coffee_500m": "Кофейни 2ГИС (рубрика «Кофейни») в 500 м; NaN — сбор вокруг точки неполный",
    "dgis_coffee_chain_500m": "Из них сетевые (≥3 филиалов)",
    "dgis_coffee_early_all_weekdays_500m": "Из них открыты к 08:00 во все будни (регулярно рано)",
    "dgis_coffee_early_any_weekday_500m": "Из них открыты к 08:00 хотя бы в один будний день",
    "dgis_coffee_reviews_500m": "Сумма отзывов кофеен в 500 м",
    "dgis_coffee_rating_mean_500m": "Средний рейтинг кофеен в 500 м",
    "dgis_coffee_avg_check_median_500m": "Медианный средний чек кофеен в 500 м, ₸",
    "dgis_coffee_points_500m": "«Точки кофе» 2ГИС (без рубрики «Кофейни») в 500 м",
    "dgis_search_complete_500m": "Круг 500 м целиком покрыт полным сбором кофеен 2ГИС",
    "dgis_coworking_1000m": "Коворкинги 2ГИС в 1000 м",
    "district": "Район города",
    "district_method": "Как назначен район: within / boundary / nearest",
    "district_distance_m": "Расстояние до полигона района, если назначен ближайший, м",
    "district_RAION": "Код района (ArcGIS)",
    "district_Population_est": "Оценка населения района (ArcGIS)",
    "district_Schools_capacity": "Вместимость школ района (ArcGIS)",
    "district_Students_to_population": "Доля учащихся в населении района (ArcGIS)",
}

# столбцы слоёв 2ГИС называются одинаково: dgis_offices_500m, dgis_offices_complete_500m, ...
LAYERS = {"offices": "БЦ и коворкинги", "bakeries": "пекарни и кафе-кондитерские", "fitness": "фитнес-клубы и залы",
          "education": "вузы и колледжи", "malls": "ТЦ и ТРЦ", "vending": "кофейные автоматы"}
for layer, name in LAYERS.items():
    for radius in [500, 1000]:
        DESCRIPTIONS[f"dgis_{layer}_{radius}m"] = f"2ГИС: {name} в {radius} м; NaN — сбор вокруг точки неполный"
        DESCRIPTIONS[f"dgis_{layer}_complete_{radius}m"] = f"Круг {radius} м целиком покрыт полным сбором слоя «{name}»"
