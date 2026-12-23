"""Общие функции для ноутбуков 2ГИС: запрос, сбор по рубрикам, разбор карточек.

Все ответы 2ГИС сохраняются в файлы SQLite, поэтому таблицы можно пересчитывать без новых запросов.
"""
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
import shapely

CRS = "EPSG:32643"  # координаты в метрах
URL = "https://catalog.api.2gis.com/3.0/items"
FIELDS = ("items.point,items.reviews,items.rubrics,items.org,items.brand,items.schedule,items.flags,"
          "items.address,items.attribute_groups,items.dates")

TABLES = """
CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, plan TEXT, attempts INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS cells (cell_id TEXT PRIMARY KEY, depth INTEGER, x0 REAL, y0 REAL, side REAL, point TEXT,
    radius_m INTEGER, status TEXT DEFAULT 'pending', next_page INTEGER DEFAULT 1, expected_total INTEGER);
CREATE TABLE IF NOT EXISTS cell_items (cell_id TEXT, id TEXT, PRIMARY KEY (cell_id, id));
CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, json TEXT);
"""


# ---------- запросы ----------

def read_api_key(root):
    """Ключ 2ГИС из переменной окружения или из файла .env (строка DGIS_API_KEY=...)."""
    if os.environ.get("DGIS_API_KEY"):
        return os.environ["DGIS_API_KEY"]
    for line in (Path(root) / ".env").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("DGIS_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise ValueError("В .env нет строки DGIS_API_KEY=...")


def ask_2gis(params, key, url=URL):
    """Один запрос к 2ГИС. Возвращает, сколько всего нашлось, и список карточек."""
    try:
        answer = requests.get(url, params={**params, "key": key}, timeout=15).json()
    except requests.RequestException:
        # исходную ошибку не показываем: в ней есть ссылка с ключом
        raise RuntimeError("Нет связи с 2ГИС. Запустите ячейку ещё раз, собранное сохранилось.") from None
    time.sleep(1)  # не чаще одного запроса в секунду

    code = answer["meta"]["code"]
    if code == 404 and answer["meta"].get("error", {}).get("type") == "itemNotFound":
        return 0, []
    if code != 200:
        raise RuntimeError(f"2ГИС ответил кодом {code}. Собранное сохранилось.")
    return answer["result"]["total"], answer["result"]["items"]


# ---------- сбор по рубрикам ----------

def add_square(db, name, depth, x, y, side):
    center = gpd.GeoSeries.from_xy([x + side / 2], [y + side / 2], crs=CRS).to_crs(4326).iloc[0]
    radius = math.ceil(side * math.sqrt(2) / 2 * 1.001) + 1  # круг, в который помещается весь квадрат
    db.execute("INSERT INTO cells (cell_id, depth, x0, y0, side, point, radius_m) VALUES (?, ?, ?, ?, ?, ?, ?)",
               (name, depth, x, y, side, f"{center.x:.6f},{center.y:.6f}", radius))


def collect(rubrics, area, db_path, key, max_requests):
    """Собирает все заведения рубрик внутри area.

    2ГИС отдаёт не больше 50 заведений на один поиск. Поэтому делим город на квадраты:
    если в квадрате больше 50 заведений, режем его на 4 и ищем в каждом отдельно.
    Прогресс сохраняется после каждого запроса, так что сбор можно продолжить.
    """
    db = sqlite3.connect(db_path)
    db.executescript(TABLES)
    if db.execute("SELECT count(*) FROM cells").fetchone()[0] == 0:
        x, y, x_max, y_max = area.bounds
        add_square(db, "r", 0, x, y, max(x_max - x, y_max - y))
        db.execute("INSERT INTO run (id, plan) VALUES (1, 'rubrics')")
        db.commit()

    for _ in range(max_requests):
        square = db.execute("SELECT cell_id, depth, x0, y0, side, point, radius_m, next_page, expected_total "
                            "FROM cells WHERE status = 'pending' ORDER BY depth, cell_id LIMIT 1").fetchone()
        if square is None:
            break
        name, depth, x, y, side, point, radius, page, total_before = square

        total, items = ask_2gis({"rubric_id": ",".join(map(str, rubrics)), "region_id": 67, "type": "branch",
                                 "point": point, "radius": radius, "page": page, "page_size": 10,
                                 "fields": FIELDS}, key)
        total = max(total, total_before or 0)
        for item in items:
            item_id = item["id"].split("_")[0]
            db.execute("INSERT OR REPLACE INTO items VALUES (?, ?)",
                       (item_id, json.dumps(item, ensure_ascii=False, sort_keys=True)))
            db.execute("INSERT OR IGNORE INTO cell_items VALUES (?, ?)", (name, item_id))
        found = db.execute("SELECT count(*) FROM cell_items WHERE cell_id = ?", (name,)).fetchone()[0]

        status = "pending"
        if page == 1 and total > 50 and side / 2 >= 250:
            status = "split"
            half = side / 2
            for i, (dx, dy) in enumerate([(0, 0), (half, 0), (0, half), (half, half)]):
                if area.intersects(shapely.box(x + dx, y + dy, x + dx + half, y + dy + half)):
                    add_square(db, f"{name}{i}", depth + 1, x + dx, y + dy, half)
        elif found >= total:
            status = "complete"
        elif len(items) == 0 or page * 10 >= total:
            status = "short"   # 2ГИС отдал меньше, чем обещал
        elif page == 5:
            status = "capped"  # больше 50, но делить уже некуда

        db.execute("UPDATE cells SET status = ?, next_page = ?, expected_total = ? WHERE cell_id = ?",
                   (status, page + 1, total, name))
        db.execute("UPDATE run SET attempts = attempts + 1")
        db.commit()

    print(dict(db.execute("SELECT status, count(*) FROM cells GROUP BY status")))
    db.close()


# ---------- собранные данные ----------

def load_places(db_path):
    """Все карточки из файла SQLite одной таблицей."""
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT json FROM items ORDER BY id").fetchall()
    db.close()
    return pd.DataFrame([parse_item(json.loads(row[0])) for row in rows])


def load_squares(db_path):
    """Квадраты сбора и сколько запросов потрачено."""
    db = sqlite3.connect(db_path)
    squares = pd.read_sql("SELECT * FROM cells ORDER BY cell_id", db)
    n_requests = db.execute("SELECT attempts FROM run").fetchone()[0]
    db.close()
    return squares, n_requests


def parse_schedule(schedule):
    """Часы работы. Если 2ГИС их не прислал, везде None — «не знаем», а не «закрыто»."""
    def opening(day):
        if schedule.get("is_24x7"):
            return "00:00"
        hours = schedule.get(day, {}).get("working_hours", [])
        return min([h["from"] for h in hours], default=None)

    weekdays = [opening(day) for day in ["Mon", "Tue", "Wed", "Thu", "Fri"]]
    weekend = [opening(day) for day in ["Sat", "Sun"]]
    known = [time for time in weekdays if time is not None]
    early = [time <= "08:00" for time in known]
    has_schedule = any(weekdays + weekend)
    return {
        "has_schedule": has_schedule,
        "open_24x7": bool(schedule.get("is_24x7")) if has_schedule else None,
        "weekday_open_earliest": min(known, default=None),
        "opens_by_8_any_weekday": any(early) if has_schedule else None,
        "opens_by_8_all_weekdays": sum(early) == 5 if has_schedule else None,
        "early_weekdays_count": sum(early) if has_schedule else None,
        "open_weekend": any(weekend) if has_schedule else None,
    }


def number_from(attributes, tag):
    """Число из атрибута: «Чек 4 500 ₸» -> 4500, «До 20 мест» -> 20, «Чек 2000–4000 ₸» -> 3000."""
    for a in attributes:
        if a["tag"] == tag:
            numbers = [int(n) for n in re.findall(r"\d+", re.sub(r"\s", "", a["name"]))]
            return round(sum(numbers) / len(numbers)) if numbers else None
    return None


def parse_item(item):
    """Карточка 2ГИС (JSON) -> одна строка таблицы."""
    point, reviews = item.get("point") or {}, item.get("reviews") or {}
    org, brand = item.get("org") or {}, item.get("brand") or {}
    dates, flags = item.get("dates") or {}, item.get("flags") or {}
    rubrics = item.get("rubrics") or []
    main_rubric = ([r for r in rubrics if r.get("kind") == "primary"] + rubrics + [{}])[0]
    attributes = [a for group in item.get("attribute_groups") or [] for a in group["attributes"]]
    tags = {a["tag"] for a in attributes}
    row = {
        "id": item["id"].split("_")[0],
        "name": item.get("name"),
        "lon": point.get("lon"),
        "lat": point.get("lat"),
        "rubric_primary": main_rubric.get("name"),
        "rubric_names": ";".join(r["name"] for r in rubrics),
        "rubric_ids": ";".join(str(r["id"]) for r in rubrics),
        "org_id": org.get("id"),
        "org_name": org.get("name"),
        "org_branch_count": org.get("branch_count"),
        "brand_id": brand.get("id"),
        "brand_name": brand.get("name"),
        "brand_branch_count": brand.get("branch_count"),
        "general_rating": reviews.get("general_rating") or None,  # 0 значит «нет оценок»
        "general_review_count": reviews.get("general_review_count"),
        **parse_schedule(item.get("schedule") or {}),
        "temporary_closed": bool(flags.get("temporary_closed")),
        "temporary_closed_raw": flags.get("temporary_closed"),
        "building_name": (item.get("address") or {}).get("building_name") or item.get("building_name"),
        "avg_check_kzt": number_from(attributes, "food_service_avg_price"),
        "seats_max": number_from(attributes, "food_service_capacity"),
        "coffee_to_go": "cocktail_bars_types_coffee_take_away" in tags,
        "free_wifi": "additionally_services_freewifi" in tags,
        "laptop_friendly": "food_service_cafe_working" in tags,
        "attribute_tags": ";".join(sorted(tags)),
        "attribute_names": ";".join(sorted({a["name"] for a in attributes})),
        "created_at": dates.get("created_at"),
        "updated_at": dates.get("updated_at"),
    }
    # если 2ГИС чего-то не прислал, это «неизвестно» (None), а не «нет» (False)
    if "schedule" not in item:
        row["has_schedule"] = None
    if "flags" not in item:
        row["temporary_closed"] = None
    if "attribute_groups" not in item:
        for column in ["coffee_to_go", "free_wifi", "laptop_friendly", "attribute_tags", "attribute_names"]:
            row[column] = None
    return row


def add_coordinates(places, area):
    """Добавляет x и y в метрах и оставляет только заведения внутри area."""
    points = gpd.GeoSeries.from_xy(places["lon"], places["lat"], crs=4326).to_crs(CRS)
    places["x"] = points.x.round(2)
    places["y"] = points.y.round(2)
    places = gpd.GeoDataFrame(places, geometry=gpd.points_from_xy(places["x"], places["y"]), crs=CRS)
    return places[places.within(area)].sort_values("id").reset_index(drop=True)


# ---------- признаки ----------

def count_near(candidates, places, radius):
    """Сколько заведений не дальше radius метров от каждой точки."""
    near = gpd.sjoin(candidates, places[["geometry"]], predicate="dwithin", distance=radius)
    counts = near.groupby("candidate_id").size()
    return candidates["candidate_id"].map(counts).fillna(0).astype("Int64")


def fully_covered(candidates, squares, radius):
    """True, если весь круг вокруг точки лежит в полностью собранных квадратах."""
    done = squares[squares["status"] == "complete"]
    boxes = shapely.box(done["x0"], done["y0"], done["x0"] + done["side"], done["y0"] + done["side"])
    # 1 см запаса, чтобы между соседними квадратами не было щелей
    covered = shapely.union_all(shapely.buffer(boxes, 0.01, join_style="mitre"))
    return candidates.within(covered) & (candidates.distance(covered.boundary) >= radius)
