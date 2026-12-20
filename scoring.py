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

    # ADA-сценарій (нова умова): брати лише станції з ada == 1. Колонка `ada` має бути в таблиці метро
    # (див. merge_ada). Поріг пішої доступності той самий: radii_km.transit.
    "ada": {"enabled": False, "column": "ada", "values": [1]},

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

# ============================== ГЕОГРАФІЯ ====================================
# просторові розрахунки: як далеко парк від метро, скільки поруч ресторанів і скільки людей живе навколо.
# Усе векторизовано (NumPy та BallTree), без циклів по рядках парків.

def _xy(lat, lon):
    return np.radians(np.c_[np.asarray(lat, float), np.asarray(lon, float)])


def haversine_matrix(lat1, lon1, lat2, lon2, R=6371.0088):
    """Матриця відстаней (км) len(1) x len(2); NumPy-broadcasting."""
    la1, lo1 = np.radians(np.asarray(lat1, float))[:, None], np.radians(np.asarray(lon1, float))[:, None]
    la2, lo2 = np.radians(np.asarray(lat2, float))[None, :], np.radians(np.asarray(lon2, float))[None, :]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_distance_km(lat, lon, ref_lat, ref_lon, R=6371.0088):
    d, _ = BallTree(_xy(ref_lat, ref_lon), metric="haversine").query(_xy(lat, lon), k=1)
    return d[:, 0] * R


def count_within(lat, lon, ref_lat, ref_lon, radius_km, R=6371.0088):
    return BallTree(_xy(ref_lat, ref_lon), metric="haversine").query_radius(
        _xy(lat, lon), r=radius_km / R, count_only=True)


def distinct_routes_within(lat, lon, stations, radius_km, R=6371.0088):
    """Кількість РІЗНИХ маршрутів метро в радіусі (цикл по ~25 маршрутах, не по рядках)."""
    ex = stations.assign(route=stations["daytime_routes"].fillna("").str.split()).explode("route")
    ex = ex[ex["route"].notna() & (ex["route"] != "")]
    total = np.zeros(len(np.atleast_1d(lat)), dtype=int)
    for _, g in ex.groupby("route"):
        total += (count_within(lat, lon, g["lat"], g["lon"], radius_km, R) > 0).astype(int)
    return total


def population_nearby(lat, lon, pop, radius_km, method="linear", R=6371.0088):
    """Населення поруч за центроїдами ZIP: 'hard' - у радіусі; 'linear' - з вагою 1 - d/R."""
    d = haversine_matrix(lat, lon, pop["lat"], pop["lon"], R)
    w = (d <= radius_km).astype(float) if method == "hard" else np.clip(1 - d / radius_km, 0, None)
    return w @ pop["population"].to_numpy(float)

# ============================== СКОРИНГ ======================================
def merge_ada(subway: pd.DataFrame, ada_table: pd.DataFrame, key: str = "gtfs_stop_id",
              ada_col: str = "ada") -> pd.DataFrame:
    """Додає колонку `ada` до таблиці метро за ключем (за замовчуванням gtfs_stop_id). Невідомі станції: NaN."""
    ref = ada_table[[key, ada_col]].drop_duplicates(key)
    return subway.drop(columns=[ada_col], errors="ignore").merge(ref, on=key, how="left")


def subway_for_scoring(subway: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Таблиця метро для розрахунків. Якщо ADA-сценарій увімкнено, лишаються тільки станції з ada у values."""
    cfg = params["ada"]
    if not cfg["enabled"]:
        return subway
    if cfg["column"] not in subway.columns:
        raise ValueError(f"ADA-сценарій увімкнено, але в таблиці метро немає колонки '{cfg['column']}'")
    out = subway[subway[cfg["column"]].isin(cfg["values"])]
    if out.empty:
        raise ValueError("Після ADA-фільтра не лишилось жодної станції")
    return out.reset_index(drop=True)

def compute_features(data: dict, params: dict) -> pd.DataFrame:
    """Таблиця парків із показниками: відстань до метро, станції/маршрути ≤R, ресторани ≤R, населення поруч."""
    R, rad = params["earth_radius_km"], params["radii_km"]
    parks, sub, rest, pop = data["parks"], data["subway"], data["restaurants"], data["population"]
    lat, lon = parks["lat"].to_numpy(), parks["lon"].to_numpy()
    f = parks[["park_id", "name", "borough", "type", "acres", "lat", "lon"]].copy()
    f["nearest_subway_km"] = nearest_distance_km(lat, lon, sub["lat"], sub["lon"], R)
    f["n_stations"] = count_within(lat, lon, sub["lat"], sub["lon"], rad["transit"], R)
    f["n_routes"] = distinct_routes_within(lat, lon, sub, rad["transit"], R)
    f["n_restaurants"] = count_within(lat, lon, rest["lat"], rest["lon"], rad["restaurants"], R)
    f["population_nearby"] = population_nearby(lat, lon, pop, rad["population"], params["population_method"], R)
    return f.reset_index(drop=True)

def validate_weights(weights: dict, params: dict) -> dict:
    if any(v < 0 for v in weights.values()):
        raise ValueError("Ваги не можуть бути від'ємними")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Сума ваг має бути > 0")
    if params.get("normalize_weights"):
        return {k: v / total for k, v in weights.items()}
    if not np.isclose(total, 1.0):
        raise ValueError(f"Сума ваг = {total:.4f}, має дорівнювати 1 (або normalize_weights=True)")
    return dict(weights)

def minmax_norm(x, winsor_pct=(1, 99), log=False, invert=False, constant_value=0.5, missing_value=0.0):
    """0..1: (log1p) -> обрізання викидів -> min-max -> (інверсія). Постійне -> constant_value; NaN -> missing_value."""
    x = np.asarray(x, float)
    out = np.full(x.shape, missing_value, dtype=float)
    ok = np.isfinite(x)
    if not ok.any():
        return out
    v = np.log1p(np.clip(x[ok], 0, None)) if log else x[ok]
    lo, hi = np.percentile(v, winsor_pct)
    if hi == lo:
        out[ok] = constant_value
        return out
    n = (np.clip(v, lo, hi) - lo) / (hi - lo)
    out[ok] = 1 - n if invert else n
    return out

def eligible_mask(features: pd.DataFrame, params: dict) -> np.ndarray:
    f = params["filters"]
    return ((features["acres"] >= f["min_acres"]) &
            ~features["type"].isin(f["excluded_park_types"])).to_numpy()
    
def normalized_matrix(features: pd.DataFrame, params: dict) -> pd.DataFrame:
    n = params["normalization"]
    return pd.DataFrame({
        name: minmax_norm(features[c["feature"]].to_numpy(), n["winsor_pct"], c["log"],
                          c["direction"] == "lower", n["constant_value"], n["missing_value"])
        for name, c in params["criteria"].items()}, index=features.index)

def score_parks(features: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Фільтри -> нормалізація -> score = Σ(norm × вага). Повертає scored_parks (за спаданням score)."""
    w = validate_weights(params["weights"], params)
    f = features[eligible_mask(features, params)].reset_index(drop=True)
    norm = normalized_matrix(f, params)
    names = list(params["criteria"])
    out = f.copy()
    out["score"] = norm[names].to_numpy() @ np.array([w.get(c, 0.0) for c in names])
    out = out.join(norm.add_prefix("norm_")).sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out

# ======================= ВІДБІР, БАЛАНС, ЧУТЛИВІСТЬ ==========================
def select_top(scored: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Жадібний відбір k точок: мін. відстань між ними і ліміт на район."""
    s = params["selection"]
    D = haversine_matrix(scored["lat"], scored["lon"], scored["lat"], scored["lon"], params["earth_radius_km"])
    boroughs, chosen = scored["borough"].to_numpy(), []
    for i in range(len(scored)):
        if len(chosen) == s["k"]:
            break
        if chosen and D[i, chosen].min() < s["min_separation_km"]:
            continue
        if (boroughs[chosen] == boroughs[i]).sum() >= s["max_per_borough"]:
            continue
        chosen.append(i)
    return scored.iloc[chosen].reset_index(drop=True)

def borough_coverage(points: pd.DataFrame, pop: pd.DataFrame, radius_km: float, R=6371.0088) -> pd.DataFrame:
    """Частка населення району (за ZIP-центроїдами) в межах radius_km від хоча б однієї обраної точки."""
    d = haversine_matrix(pop["lat"], pop["lon"], points["lat"], points["lon"], R)
    g = (pop.assign(covered_pop=pop["population"] * (d <= radius_km).any(axis=1))
            .groupby("borough")[["covered_pop", "population"]].sum())
    g["coverage_share"] = g["covered_pop"] / g["population"]
    return g.reset_index()

def sensitivity_random(features: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Dirichlet-набори ваг навколо базових: частка сценаріїв, де парк у топ-k."""
    sp = params["sensitivity"]
    f = features[eligible_mask(features, params)].reset_index(drop=True)
    names = list(params["criteria"])
    X = normalized_matrix(f, params)[names].to_numpy()
    base = np.array([validate_weights(params["weights"], params)[c] for c in names])
    W = np.random.default_rng(params["seed"]).dirichlet(base * sp["dirichlet_concentration"] + 1e-9,
                                                         size=sp["n_draws"])
    S = X @ W.T
    top = np.argpartition(-S, sp["top_k"] - 1, axis=0)[:sp["top_k"]]
    hits = np.zeros(len(f))
    np.add.at(hits, top.ravel(), 1)
    out = f[["park_id", "name", "borough"]].copy()
    out["top_k_share"] = hits / S.shape[1]
    return out.sort_values("top_k_share", ascending=False).reset_index(drop=True)

def run_scenario(data: dict, params: dict) -> dict:
    """Єдина точка входу для Scoring, EDA та Map: один розрахунок, один рейтинг, один відбір.
    Повертає features, scored_parks, selected, coverage (покриття за районами)."""
    features = compute_features(data, params)
    scored = score_parks(features, params)
    selected = select_top(scored, params)
    coverage = borough_coverage(selected, data["population"], params["balance"]["coverage_radius_km"],
                                params["earth_radius_km"])
    return {"features": features, "scored_parks": scored, "selected": selected, "coverage": coverage}

