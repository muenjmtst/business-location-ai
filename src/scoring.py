import geopandas as gpd
import numpy as np
import pandas as pd

from notebooks.master_dataset import GRID_FINGERPRINT, grid_fingerprint


DEMAND_COLS = [
    "apartments_500m",
    "houses_500m",
    "office_polygons_500m"
]

FEATURES = DEMAND_COLS + [
    "transit_stops_500m",
    "metro_dist",
    "cafes_500m"
]

PENALTY_WEIGHT = 0.2


def _positive_score(values: pd.Series) -> pd.Series:
    """Нормализует положительные признаки в диапазон от 0 до 1."""

    limit = values.quantile(0.95)

    if limit == 0:
        return pd.Series(0.0, index=values.index)

    return np.log1p(values.clip(upper=limit)) / np.log1p(limit)


def rank_locations(
    frame: gpd.GeoDataFrame,
    *,
    with_geometry: bool = False
) -> pd.DataFrame:
    """Рассчитывает рейтинг локаций по полной сетке Алматы."""

    # Проверка системы координат
    if frame.crs is None or frame.crs.to_epsg() != 32643:
        raise ValueError("Ожидается система координат EPSG:32643")

    # Проверка целостности сетки
    if grid_fingerprint(frame) != GRID_FINGERPRINT:
        raise ValueError("Сетка отличается от эталона этапа 04")

    # Проверка признаков
    X = frame[FEATURES].astype(float)

    if not np.isfinite(X.to_numpy()).all() or (X < 0).any().any():
        raise ValueError(
            "Проверь пропуски, бесконечности и отрицательные значения"
        )

    # 1. Потенциальный спрос
    demand = X[DEMAND_COLS].apply(_positive_score).mean(axis=1)

    # 2. Транспортная доступность
    transit = _positive_score(X["transit_stops_500m"])

    metro = X["metro_dist"]
    low, high = metro.quantile([0.05, 0.95])

    if high == low:
        raise ValueError("Нельзя нормализовать расстояние до метро")

    metro_score = 1 - (metro.clip(low, high) - low) / (high - low)

    access = (transit + metro_score) / 2

    # 3. Конкуренция
    cafes = X["cafes_500m"]
    cap = cafes.quantile(0.99)

    if cap <= 0:
        raise ValueError("Нельзя нормализовать количество кафе")

    competition = np.log1p(cafes.clip(upper=cap)) / np.log1p(cap)

    penalty = competition * (1 - demand)

    # 4. Итоговый рейтинг
    result = frame[["candidate_id", "district"]].copy()

    base_score = (demand + access) / 2

    result["score"] = 100 * (
        base_score - PENALTY_WEIGHT * penalty
    ).clip(lower=0)

    # 5. Сортировка
    result = result.sort_values(
        "score",
        ascending=False,
        kind="stable"
    )

    result = result.set_index("candidate_id")

    result["rank"] = np.arange(1, len(result) + 1)

    # 6. Добавление геометрии для карты
    if with_geometry:
        points = frame.set_index("candidate_id").geometry
        return gpd.GeoDataFrame(result, geometry=points)

    return result