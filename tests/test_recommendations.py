import geopandas as gpd
from shapely.geometry import Point

from src.recommendations import select_recommendations


def make_candidates():
    return gpd.GeoDataFrame(
        index=[101, 42, 703, 19, 205],
        geometry=[
            Point(0, 0),
            Point(999, 0),
            Point(1000, 0),
            Point(1800, 0),
            Point(2000, 0),
        ],
        crs="EPSG:32643",
    )


def test_top_n():
    assert select_recommendations(
        make_candidates(), 2, 0
    ) == [101, 42]


def test_exact_distance():
    assert select_recommendations(
        make_candidates(), 2, 1000
    ) == [101, 703]


def test_distance_to_all_selected():
    assert select_recommendations(
        make_candidates(), 3, 1000
    ) == [101, 703, 205]