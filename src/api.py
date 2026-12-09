from fastapi import FastAPI, Query
from src.recommendations import select_recommendations
from pathlib import Path
import geopandas as gpd
from fastapi.responses import FileResponse

#resolve - полный путь к файлу
#parents[0] - папка где файл лежит, папка на уровень выше 
root = Path(__file__).resolve().parents[1]# хранит путь к корню проекта
path = root / 'data'/ 'processed'/ 'ranked_candidates_baseline.parquet'
ranked_candidates = gpd.read_parquet(path)



app = FastAPI()

@app.get("/recommend")
def recommend(
    top_n: int = Query(default=10 ,ge=1),
    min_distance_m: int = Query(default=1000, ge=0)
):
    select_id = select_recommendations(ranked_candidates, top_n, min_distance_m)
    chosen_rows = ranked_candidates.loc[select_id]

    chosen_rows_coords = chosen_rows.to_crs('EPSG:4326')

    results = []

    for candidate_id, row in chosen_rows_coords.iterrows():

        recommendation = {
            'candidate_id': candidate_id,
            'district': row['district'],
            'score': row['score'],
            'latitude': row.geometry.y,
            'longitude': row.geometry.x
        }

        results.append(recommendation)

    return results


@app.get('/')
def home():
    return FileResponse(root / 'web'/ 'index.html')


