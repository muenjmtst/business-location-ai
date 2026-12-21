import joblib
import pandas as pd
import pytest

from sklearn.ensemble import ExtraTreesRegressor

from src.ml import inference


# Создаём временный путь для тестовой модели
@pytest.fixture
def model_path(tmp_path, monkeypatch):
    path = tmp_path / "test_model.joblib"

    monkeypatch.setattr(inference, "MODEL_PATH", path)

    inference.load_model.cache_clear()

    yield path

    inference.load_model.cache_clear()


# Обучаем и сохраняем маленькую тестовую модель
@pytest.fixture
def model(model_path):
    X = pd.DataFrame({
        "offices_pois_500m": [0, 2, 5, 10],
        "metro_dist": [5000, 3000, 1000, 200],
    })

    regressor = ExtraTreesRegressor(
        n_estimators=10,
        random_state=42
    )

    regressor.fit(X, [0, 1, 4, 8])

    joblib.dump(regressor, model_path)

    return regressor


# Создаём тестовые локации
@pytest.fixture
def points():
    return pd.DataFrame({
        "offices_pois_500m": [7, 1],
        "metro_dist": [500, 4000],
    }, index=pd.Index([418, 323], name="candidate_id"))


# Проверяем отсутствие файла модели
def test_missing_model(model_path):
    with pytest.raises(FileNotFoundError):
        inference.load_model()


# Проверяем кеширование модели
def test_model_cache(model):
    first = inference.load_model()

    assert first is inference.load_model()

    assert (
        first.feature_names_in_.tolist()
        == model.feature_names_in_.tolist()
    )


# Проверяем предсказание для нескольких точек
def test_batch_prediction(model, points):

    # Меняем порядок признаков и добавляем лишний столбец
    data = points[
        ["metro_dist", "offices_pois_500m"]
    ].assign(district="Алматы")

    result = inference.predict_expected_coffee(data)

    expected = pd.Series(
        model.predict(points),
        index=points.index,
        name="expected_coffee"
    )

    pd.testing.assert_series_equal(result, expected)


# Проверяем предсказание для одной точки
def test_predict_one(model, points):
    result = inference.predict_one(
        points.loc[418].to_dict()
    )

    assert isinstance(result, float)

    assert result == pytest.approx(
        model.predict(points.loc[[418]])[0]
    )


# Проверяем пустой DataFrame
def test_empty_input(model, points):
    result = inference.predict_expected_coffee(
        points.iloc[:0]
    )

    assert result.empty
    assert result.name == "expected_coffee"


# Проверяем отсутствие необходимого признака
def test_missing_feature(model, points):
    data = points.drop(columns="metro_dist")

    with pytest.raises(ValueError, match="metro_dist"):
        inference.predict_expected_coffee(data)


# Проверяем дублирующиеся названия столбцов
def test_duplicate_columns(model, points):
    data = pd.concat(
        [points, points[["metro_dist"]]],
        axis=1
    )

    with pytest.raises(ValueError, match="уникальными"):
        inference.predict_expected_coffee(data)


# Проверяем отрицательные значения, NaN и бесконечность
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_value(model, points, value):
    data = points.assign(metro_dist=value)

    with pytest.raises(ValueError):
        inference.predict_expected_coffee(data)