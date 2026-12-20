"""City Pulse Lab — оцінювання локацій: PARAMS + функції скорингу в одному файлі.

Вхід: ЧИСТІ таблиці data = {"parks", "subway", "restaurants", "population"} (після 01_cleaning).
    features = compute_features(data, PARAMS)
    scored_parks = score_parks(features, PARAMS)
Нова конфігурація без правки коду: score_parks(features, make_params(weights={...}))
"""
import copy
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# ============================== ПАРАМЕТРИ ====================================
PARAMS = {
    "seed": 42,
    "earth_radius_km": 6371.0088,

    # Фільтри придатності. Площа й тип лише ПРОКСІ придатності, а не доказ фізичної доступності.
    "filters": {
        "min_acres": 0.5,
        "excluded_park_types": ["Cemetery", "Operations", "Undeveloped", "Managed Sites",
                                "Buildings/Institutions", "Parkway", "Lot", "Garden",
                                "Nature Area", "Strip"],
    },

    # Радіуси (км). Населення рахуємо за центроїдами ZIP: "linear" (вага 1 - d/R) або "hard" (усі в радіусі)
    "radii_km": {"transit": 0.5, "restaurants": 0.5, "population": 2.0},
    "population_method": "linear",

    # 4 критерії: показник, напрям (higher = більше краще, lower = менше краще), log1p для скошених
    "criteria": {
        "population":     {"feature": "population_nearby", "direction": "higher", "log": True},
        "restaurants":    {"feature": "n_restaurants",     "direction": "higher", "log": True},
        "transit_routes": {"feature": "n_routes",          "direction": "higher", "log": False},
        "access":         {"feature": "nearest_subway_km", "direction": "lower",  "log": False},
    },

    # Ваги (сума = 1):
    #  population 0.35     - мета подій: залучити мешканців, головний чинник аудиторії
    #  restaurants 0.25    - проксі соціальної активності та інфраструктури для відвідувачів
    #  transit_routes 0.25 - скільки різних маршрутів метро в пішій доступності
    #  access 0.15         - "останній кілометр": 150 м проти 500 м пішки до станції
    "weights": {"population": 0.35, "restaurants": 0.25, "transit_routes": 0.25, "access": 0.15},
    "normalize_weights": False,        # True: нормувати суму до 1 автоматично; False: вимагати sum = 1

    "normalization": {"winsor_pct": (1, 99),   # обрізання викидів перед min-max
                      "constant_value": 0.5,   # однаковий показник у всіх парків
                      "missing_value": 0.0},   # NaN отримує найгірше значення

    "selection": {"k": 5, "min_separation_km": 2.0, "max_per_borough": 2},
    "balance": {"coverage_radius_km": 1.0},
    "sensitivity": {"n_draws": 2000, "top_k": 5, "dirichlet_concentration": 30.0},
}

def make_params(**overrides) -> dict:
    """Копія PARAMS із перевизначеними ключами верхнього рівня (оригінал не змінюється)."""
    p = copy.deepcopy(PARAMS)
    p.update(copy.deepcopy(overrides))
    return p
