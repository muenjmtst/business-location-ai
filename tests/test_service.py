import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from src.ml.service import get_recommendations, prepare_candidates


# Создаём три тестовые таблицы
@pytest.fixture
def tables():

    ranked = gpd.GeoDataFrame(
        {
            "district": ["A", "B", "C"],
            "score": [99.0, 90.0, 85.0]
        },
        index=pd.Index([418, 0, 797], name="candidate_id"),
        geometry=[
            Point(650000 + x, 4786000)
            for x in [0, 500, 1000]
        ],
        crs="EPSG:32643",
    )

    # Специально перемешиваем порядок ID
    clusters = pd.DataFrame({
        "candidate_id": [797, 418, 0],
        "cluster": [2, 1, -1],
        "cluster_name": [
            "Редкая инфраструктура",
            "Многоэтажки",
            "Все нули"
        ],
    })

    coffee = pd.DataFrame({
        "candidate_id": [0, 797, 418],
        "expected_coffee": [0.0, None, 5.75],
        "actual_coffee": [0, None, 3],
        "coffee_gap": [0.0, None, 2.75],
    })

    return ranked, clusters, coffee


# Проверяем объединение по ID и сохранение порядка рейтинга
def test_join_by_id_and_preserve_order(tables):
    ranked, _, _ = tables

    result = prepare_candidates(*tables)

    assert result.index.equals(ranked.index)
    assert result.crs == ranked.crs
    assert result.geometry.equals(ranked.geometry)

    assert result.loc[418, "cluster"] == 1
    assert result.loc[418, "coffee_gap"] == 2.75

    # Исходная таблица не должна изменяться
    assert "cluster" not in ranked.columns


# Проверяем рекомендации, расстояние и координаты
def test_recommendations_and_coordinates(tables):
    candidates = prepare_candidates(*tables)

    rows = get_recommendations(
        candidates,
        top_n=3,
        min_distance_m=1000
    )

    assert [row["candidate_id"] for row in rows] == [418, 797]

    point = candidates.to_crs(4326).geometry.loc[418]

    assert rows[0] == {
        "candidate_id": 418,
        "district": "A",
        "score": 99.0,
        "latitude": point.y,
        "longitude": point.x,
        "cluster": 1,
        "cluster_name": "Многоэтажки",
        "expected_coffee": 5.75,
        "actual_coffee": 3,
        "coffee_gap": 2.75,
    }


# Проверяем различие между нулём кофеен и отсутствием данных
def test_missing_is_not_zero(tables):
    rows = get_recommendations(
        prepare_candidates(*tables), 3, 0
    )

    # Проверяем возможность преобразования в корректный JSON
    json.dumps(rows, allow_nan=False)

    assert rows[1]["cluster"] == -1

    for field in ("expected_coffee", "actual_coffee", "coffee_gap"):
        assert rows[1][field] == 0
        assert rows[2][field] is None


# Проверяем неправильную систему координат
def test_wrong_crs(tables):
    ranked, clusters, coffee = tables

    with pytest.raises(ValueError, match="32643"):
        prepare_candidates(
            ranked.to_crs(4326),
            clusters,
            coffee
        )


# Проверяем несовпадающие ID
def test_different_ids(tables):
    ranked, clusters, coffee = tables

    with pytest.raises(ValueError, match="candidate_id"):
        prepare_candidates(
            ranked,
            clusters,
            coffee.replace({"candidate_id": {0: 30}})
        )


# Проверяем дублирующиеся ID
def test_duplicate_ids(tables):
    ranked, clusters, coffee = tables

    with pytest.raises(ValueError):
        prepare_candidates(
            ranked,
            pd.concat([clusters, clusters.iloc[:1]]),
            coffee
        )


# Проверяем нарушение порядка рейтинга
def test_unsorted_scores(tables):
    ranked, clusters, coffee = tables

    with pytest.raises(ValueError, match="рейтинг"):
        prepare_candidates(
            ranked.iloc[::-1],
            clusters,
            coffee
        )


# Проверяем частично заполненные данные по кофейням
def test_partial_missing_coffee(tables):
    ranked, clusters, coffee = tables

    coffee.loc[0, "coffee_gap"] = None

    with pytest.raises(ValueError, match="кофейням"):
        prepare_candidates(ranked, clusters, coffee)


# Проверяем неправильный расчёт coffee_gap
def test_inconsistent_gap(tables):
    ranked, clusters, coffee = tables

    coffee.loc[2, "coffee_gap"] = -2.75

    with pytest.raises(ValueError, match="coffee_gap"):
        prepare_candidates(ranked, clusters, coffee)


# Проверяем некорректные параметры рекомендаций
@pytest.mark.parametrize("top_n, distance", [(0, 0), (1, -1)])
def test_invalid_filters(tables, top_n, distance):

    with pytest.raises(ValueError):
        get_recommendations(
            prepare_candidates(*tables),
            top_n,
            distance
        )


# Проверяем допустимость отрицательного coffee_gap
def test_negative_gap_is_valid(tables):
    ranked, clusters, coffee = tables

    coffee.loc[2, ["actual_coffee", "coffee_gap"]] = [8, -2.25]

    rows = get_recommendations(
        prepare_candidates(ranked, clusters, coffee),
        1,
        0
    )

    assert rows[0]["coffee_gap"] == -2.25


# Фактическое количество кофеен должно быть целым
def test_reject_fractional_actual(tables):
    ranked, clusters, coffee = tables

    coffee.loc[2, ["actual_coffee", "coffee_gap"]] = [3.5, 2.25]

    with pytest.raises(ValueError, match="целым"):
        prepare_candidates(ranked, clusters, coffee)