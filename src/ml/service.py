import geopandas as gpd
import numpy as np
import pandas as pd

from src.recommendations import select_recommendations


COFFEE = ["expected_coffee", "actual_coffee", "coffee_gap"]


def prepare_candidates(
    ranked: gpd.GeoDataFrame,
    clusters: pd.DataFrame,
    coffee: pd.DataFrame,
) -> gpd.GeoDataFrame:
    """Объединяет готовые результаты один раз при запуске API."""

    if ranked.crs is None or ranked.crs.to_epsg() != 32643:
        raise ValueError("Для отбора по расстоянию нужна EPSG:32643")

    if ranked.index.name != "candidate_id" or ranked.index.hasnans:
        raise ValueError("Индекс рейтинга должен содержать candidate_id")

    if not ranked.index.is_unique or not ranked["score"].is_monotonic_decreasing:
        raise ValueError("Проверь уникальность ID и порядок рейтинга")

    result = ranked

    for table in (clusters, coffee):
        indexed = table.set_index("candidate_id")

        if set(indexed.index) != set(ranked.index):
            raise ValueError("Наборы candidate_id в таблицах не совпадают")

        result = result.join(
            indexed,
            how="left",
            validate="one_to_one"
        )

    if result[["cluster", "cluster_name"]].isna().any().any():
        raise ValueError("Не указан тип окружения")

    # При неполном поиске 2ГИС все три поля должны быть пустыми.
    values = result[COFFEE].dropna(how="all")

    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Некорректные данные по кофейням")

    actual = values["actual_coffee"]

    if (values[["expected_coffee", "actual_coffee"]] < 0).any().any():
        raise ValueError("Прогноз и факт должны быть неотрицательными")

    if (actual % 1 != 0).any():
        raise ValueError("Фактическое число кофеен должно быть целым")

    gap = values["expected_coffee"] - actual

    if not np.allclose(gap, values["coffee_gap"]):
        raise ValueError("Проверь расчёт coffee_gap")

    return result


def get_recommendations(
    candidates: gpd.GeoDataFrame,
    top_n: int = 10,
    min_distance_m: int = 1000,
) -> list[dict]:
    """Отбирает точки в метрах и возвращает данные для карты."""

    if top_n < 1 or min_distance_m < 0:
        raise ValueError("Нужно top_n >= 1 и min_distance_m >= 0")

    ids = select_recommendations(
        candidates,
        top_n,
        min_distance_m
    )

    points = candidates.loc[ids].to_crs(4326)

    results = []

    for row in points.itertuples():
        known = pd.notna(row.actual_coffee)

        results.append({
            "candidate_id": int(row.Index),
            "district": row.district,
            "score": float(row.score),
            "latitude": row.geometry.y,
            "longitude": row.geometry.x,
            "cluster": int(row.cluster),
            "cluster_name": row.cluster_name,
            "expected_coffee": float(row.expected_coffee) if known else None,
            "actual_coffee": int(row.actual_coffee) if known else None,
            "coffee_gap": float(row.coffee_gap) if known else None,
        })

    return results