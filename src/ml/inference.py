from functools import cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data" / "processed" / "expected_coffee_model.joblib"


@cache
def load_model() -> ExtraTreesRegressor:
    """Загружает обученную модель Extra Trees."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_expected_coffee(data: pd.DataFrame) -> pd.Series:
    """Прогнозирует количество кофеен в радиусе 500 метров."""

    model = load_model()

    features = model.feature_names_in_.tolist()

    if not data.columns.is_unique:
        raise ValueError("Названия столбцов должны быть уникальными")

    missing = [col for col in features if col not in data.columns]

    if missing:
        raise ValueError(f"Не хватает признаков: {missing}")

    X = data.loc[:, features].astype(float)

    if X.empty:
        return pd.Series(
            index=data.index,
            dtype=float,
            name="expected_coffee"
        )

    values = X.to_numpy()

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(
            "Признаки должны быть конечными числами не меньше нуля"
        )

    return pd.Series(
        model.predict(X),
        index=data.index,
        name="expected_coffee"
    )


def predict_one(features: dict[str, float]) -> float:
    """Прогнозирует количество кофеен для одной локации."""

    return float(
        predict_expected_coffee(pd.DataFrame([features])).iloc[0]
    )