def select_recommendations(ranked_candidates, top_n, min_distance_m):
    selected_ids = []
    for candidate_id, point in ranked_candidates.geometry.items():
        for id in selected_ids:
            geometry_point = ranked_candidates.geometry.loc[id]
            distance = geometry_point.distance(point)
            
            if distance < min_distance_m:
                break
        else:
            selected_ids.append(candidate_id)

        if len(selected_ids) == top_n:
            break

    return selected_ids