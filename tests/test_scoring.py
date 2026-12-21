import geopandas as gpd
import pytest

from geopandas.testing import assert_geoseries_equal
from shapely.geometry import Point

from src import scoring


@pytest.fixture
def candidates(monkeypatch):
    frame = gpd.GeoDataFrame(
        {
            "candidate_id": [41, 90, 20, 33, 17, 60, 70],
            "district": ["Тестовый"] * 7,
            "apartments_500m":      [0, 3, 3, 0, 0, 1, 0],
            "houses_500m":          [0, 3, 3, 0, 0, 1, 0],
            "office_polygons_500m": [0, 3, 3, 0, 0, 1, 0],
            "transit_stops_500m":   [0, 3, 3, 3, 3, 1, 3],
            "metro_dist": [1100, 100, 100, 100, 100, 600, 1100],
            "cafes_500m":           [3, 3, 3, 0, 3, 1, 0],
        },
        geometry=[Point(i * 500, 0) for i in range(7)],
        crs="EPSG:32643",
    )

    monkeypatch.setattr(
        scoring, "GRID_FINGERPRINT", scoring.grid_fingerprint(frame)
    )

    return frame


# Проверяем правильность расчёта баллов
def test_score_formula(candidates):
    ranked = scoring.rank_locations(candidates)

    assert ranked["score"].to_dict() == pytest.approx({
        41: 0,
        90: 100,
        20: 100,
        33: 50,
        17: 30,
        60: 45,
        70: 25
    })


# Проверяем порядок сортировки и присвоение мест
def test_ranking_order(candidates):
    ranked = scoring.rank_locations(candidates)

    assert ranked.index.tolist() == [90, 20, 33, 60, 17, 70, 41]
    assert ranked["rank"].tolist() == [1, 2, 3, 4, 5, 6, 7]


# Проверяем соответствие координат и ID после сортировки
def test_geometry_matches_id(candidates):
    ranked = scoring.rank_locations(
        candidates,
        with_geometry=True
    )

    expected = candidates.set_index(
        "candidate_id"
    ).geometry.loc[ranked.index]

    assert_geoseries_equal(ranked.geometry, expected)


# Проверяем неправильную систему координат
def test_wrong_crs(candidates):
    with pytest.raises(ValueError, match="EPSG:32643"):
        scoring.rank_locations(candidates.to_crs(4326))


# Проверяем изменение исходной сетки
def test_changed_grid(candidates):
    with pytest.raises(ValueError, match="Сетка"):
        scoring.rank_locations(candidates.iloc[:-1])


# Проверяем отрицательные значения, NaN и бесконечность
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_feature(candidates, value):
    with pytest.raises(ValueError):
        scoring.rank_locations(
            candidates.assign(houses_500m=value)
        )


# Проверяем одинаковые расстояния до метро
def test_constant_metro_distance(candidates):
    with pytest.raises(ValueError, match="метро"):
        scoring.rank_locations(
            candidates.assign(metro_dist=500)
        )


# Проверяем невозможность нормализации конкуренции
def test_zero_cafe_cap(candidates):
    with pytest.raises(ValueError, match="кафе"):
        scoring.rank_locations(
            candidates.assign(cafes_500m=0)
        )