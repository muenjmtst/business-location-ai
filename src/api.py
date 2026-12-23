from contextlib import asynccontextmanager
from pathlib import Path

import geopandas as gpd
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from src.ml.service import get_recommendations, prepare_candidates

ROOT = Path(__file__).resolve().parents[1]  # корень проекта
DATA = ROOT / "data" / "processed"

# Отбор по расстоянию сравнивает каждую точку со всеми уже выбранными
MAX_TOP_N = 100
MAX_DISTANCE_M = 20_000


def load_candidates(data_dir=DATA):
    return prepare_candidates(
        gpd.read_parquet(data_dir / "ranked_candidates_final.parquet"),
        pd.read_parquet(data_dir / "clusters_v2.parquet"),
        pd.read_parquet(data_dir / "expected_coffee.parquet"),
    )


def candidate_layer(candidates):
    # Все точки сетки для фонового слоя карты: место в рейтинге, координаты и кластер
    points = candidates.to_crs(4326)
    return [
        {"candidate_id": int(cid), "rank": rank, "latitude": round(p.y, 6), "longitude": round(p.x, 6),
         "cluster": int(cluster), "score": round(float(score), 1)}
        for rank, (cid, p, cluster, score) in enumerate(
            zip(points.index, points.geometry, points["cluster"], points["score"]), start=1)
    ]


@asynccontextmanager
async def lifespan(app):
    app.state.candidates = load_candidates()
    app.state.layer = candidate_layer(app.state.candidates)
    yield


app = FastAPI(title="CoffeeSpot AI", lifespan=lifespan)


def get_candidates():
    return app.state.candidates


def get_layer():
    return app.state.layer


@app.get("/recommend")
def recommend(
    top_n: int = Query(default=10, ge=1, le=MAX_TOP_N),
    min_distance_m: int = Query(default=1000, ge=0, le=MAX_DISTANCE_M),
    district: str | None = Query(default=None, description="Район; без параметра — весь город"),
    cluster: int | None = Query(default=None, description="Тип окружения (кластер 06b)"),
    candidates=Depends(get_candidates),
):

    pool = candidates
    if district is not None:
        if district not in set(candidates["district"]):
            raise HTTPException(422, f"Нет района «{district}»")
        pool = pool[pool["district"] == district]
    if cluster is not None:
        if cluster not in set(candidates["cluster"]):
            raise HTTPException(422, f"Нет кластера {cluster}")
        pool = pool[pool["cluster"] == cluster]
    if pool.empty:
        return []
    return get_recommendations(pool, top_n, min_distance_m)


@app.get("/options")
def options(candidates=Depends(get_candidates)):
    # Значения для фильтров и легенды карты
    clusters = (candidates.groupby(["cluster", "cluster_name"]).size()
                .rename("points").reset_index().sort_values("cluster"))
    return {
        "districts": sorted(candidates["district"].unique().tolist()),
        "clusters": [{"cluster": int(r.cluster), "cluster_name": r.cluster_name, "points": int(r.points)}
                     for r in clusters.itertuples()],
        "max_top_n": MAX_TOP_N,
        "max_distance_m": MAX_DISTANCE_M,
    }


@app.get("/candidates")
def candidates_layer(layer=Depends(get_layer)):
    return layer


@app.get("/")
def home():
    # no-cache
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})
