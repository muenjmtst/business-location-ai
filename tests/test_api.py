import geopandas as gpd
import pandas as pd
import pytest
from fastapi import HTTPException
from shapely.geometry import Point

from src import api
from src.ml.service import prepare_candidates


# Четыре точки в рейтинге по убыванию балла; файлы города не нужны
@pytest.fixture
def candidates():
    ranked = gpd.GeoDataFrame(
        {"district": ["A", "B", "A", "B"], "score": [99.0, 90.0, 85.0, 80.0]},
        index=pd.Index([418, 0, 797, 5], name="candidate_id"),
        geometry=[Point(650000 + x, 4786000) for x in [0, 500, 1000, 3000]],
        crs="EPSG:32643",
    )
    clusters = pd.DataFrame({
        "candidate_id": [418, 0, 797, 5],
        "cluster": [1, -1, 1, 2],
        "cluster_name": ["Многоэтажки", "Все нули", "Многоэтажки", "Редкая"],
    })
    coffee = pd.DataFrame({
        "candidate_id": [418, 0, 797, 5],
        "expected_coffee": [5.75, 0.0, None, 1.0],
        "actual_coffee": [3, 0, None, 1],
        "coffee_gap": [2.75, 0.0, None, 0.0],
    })
    return prepare_candidates(ranked, clusters, coffee)


def call(candidates, top_n=10, min_distance_m=0, district=None, cluster=None):
    # Прямой вызов маршрута: FastAPI-значения по умолчанию здесь не подставляются
    return api.recommend(top_n=top_n, min_distance_m=min_distance_m, district=district,
                         cluster=cluster, candidates=candidates)


def test_recommend_keeps_rating_order(candidates):
    assert [r["candidate_id"] for r in call(candidates)] == [418, 0, 797, 5]


def test_recommend_filters_district_and_cluster(candidates):
    assert [r["candidate_id"] for r in call(candidates, district="A")] == [418, 797]
    assert [r["candidate_id"] for r in call(candidates, cluster=1)] == [418, 797]
    assert [r["candidate_id"] for r in call(candidates, district="B", cluster=2)] == [5]
    assert call(candidates, district="A", cluster=2) == []


def test_recommend_min_distance_inside_filter(candidates):
    # В районе A точки 418 и 797 в 1 000 м друг от друга: при 1 500 м остаётся одна
    assert [r["candidate_id"] for r in call(candidates, district="A", min_distance_m=1500)] == [418]


def test_recommend_unknown_values(candidates):
    with pytest.raises(HTTPException) as err:
        call(candidates, district="Нет такого")
    assert err.value.status_code == 422
    with pytest.raises(HTTPException):
        call(candidates, cluster=7)


def test_recommend_returns_null_coffee_for_incomplete_search(candidates):
    row = next(r for r in call(candidates) if r["candidate_id"] == 797)
    assert row["expected_coffee"] is None and row["actual_coffee"] is None and row["coffee_gap"] is None


def test_options(candidates):
    opt = api.options(candidates=candidates)
    assert opt["districts"] == ["A", "B"]
    assert [(c["cluster"], c["points"]) for c in opt["clusters"]] == [(-1, 1), (1, 2), (2, 1)]
    assert opt["max_top_n"] == api.MAX_TOP_N


def test_candidate_layer(candidates):
    layer = api.candidate_layer(candidates)
    assert [p["candidate_id"] for p in layer] == [418, 0, 797, 5]
    assert [p["rank"] for p in layer] == [1, 2, 3, 4]
    assert all(40 < p["latitude"] < 50 and 70 < p["longitude"] < 80 for p in layer)
