"""City Pulse Lab — очищення даних.

Параметри та функції очищення з 01_cleaning.ipynb (клітинки PARAMS і функцій), винесені в модуль,
щоб інші ноутбуки могли робити `from cleaning import *`.
"""
import numpy as np
import pandas as pd

try:
    import ipytest
except ImportError:  # поза Colab/Jupyter ipytest може бути не встановлено
    ipytest = None

PARAMS = {
    # Межі Нью-Йорка (з невеликим запасом) — усе поза ними вважаємо помилкою координат
    "nyc_bbox": {"lat_min": 40.45, "lat_max": 40.95, "lon_min": -74.30, "lon_max": -73.65},

    # Парки: частина площ записана в м² замість акрів (4046.9 м² = 1 акр)
    "sqm_per_acre": 4046.8564224,
    "acres_sqm_threshold": 1000,           # значення вище порога (не Flagship Park) вважаємо м²
    "acres_keep_types": ["Flagship Park"], # великі парки, у яких > 1000 акрів — реальні (Pelham Bay = 2772)

    # Ресторани: дата-заглушка замість пропуску
    "placeholder_date": "1900-01-01",

    # Валідні поштові індекси NYC (перші 3 цифри)
    "nyc_zip_prefixes": ["100", "101", "102", "103", "104", "110", "111", "112", "113", "114", "116"],

    # Заглушка в population
    "fake_zipcodes": ["99999"],

    # Словники районів
    "borough_restaurants": {
        "manhattan": "Manhattan", "manhatan": "Manhattan", "ny": "Manhattan",
        "brooklyn": "Brooklyn", "bklyn": "Brooklyn", "k": "Brooklyn",
        "queens": "Queens", "qns": "Queens",
        "bronx": "Bronx", "the bronx": "Bronx",
        "staten island": "Staten Island", "staten is.": "Staten Island", "si": "Staten Island",
        "0": None,  # заглушка — відновлюємо за zip
    },
    "borough_parks": {"M": "Manhattan", "B": "Brooklyn", "Q": "Queens", "X": "Bronx", "R": "Staten Island"},
    "borough_subway": {"M": "Manhattan", "Bk": "Brooklyn", "Q": "Queens", "Bx": "Bronx", "SI": "Staten Island"},

    # Варінаті помилок
    "ada_flag_map": {"1": 1, "yes": 1, "y": 1, "true": 1, "0": 0, "no": 0, "n": 0, "false": 0},

    }


CLEAN_LOG = []

def log(dataset, issue, n, decision):
    """Записуємо знайдену проблему в журнал очищення."""
    CLEAN_LOG.append({"dataset": dataset, "issue": issue, "rows_affected": int(n), "decision": decision})


# ---------- спільні допоміжні ----------
def in_bbox(lat, lon, bbox=None):
    """True там, де координати лежать у межах NYC (NaN -> False)."""
    b = bbox or PARAMS["nyc_bbox"]
    return lat.between(b["lat_min"], b["lat_max"]) & lon.between(b["lon_min"], b["lon_max"])

def to_num(s):
    """Рядок -> число; прибирає пробіли й коми-роздільники тисяч, сміття -> NaN."""
    return pd.to_numeric(s.astype("string").str.strip().str.replace(",", "", regex=False), errors="coerce")

def normalize_borough(s, mapping):
    """Приводить варіанти запису району до єдиного вигляду за словником."""
    key = s.astype("string").str.strip().str.lower()
    return key.map(mapping).astype("object")

def fix_acres(acres, ptype, threshold, sqm_per_acre, keep_types):
    """Значення > threshold у неflagship-парків вважаємо м² і переводимо в акри."""
    is_sqm = (acres > threshold) & ~ptype.isin(keep_types)
    return acres.where(~is_sqm, acres / sqm_per_acre), is_sqm

def swap_if_inverted(lat, lon):
    """Якщо lat/lon переплутані місцями (lat від'ємна, lon ~40) — міняємо."""
    inv = (lat < 0) & (lon > 0)
    return lat.where(~inv, lon), lon.where(~inv, lat), inv


# ---------- parks ----------
def clean_parks(df):
    d = df.copy()
    for c in ["name", "type", "subcategory", "address"]:
        d[c] = d[c].str.strip()

    n = d.duplicated().sum()
    d = d.drop_duplicates().reset_index(drop=True)
    log("parks", "Повні дублікати рядків", n, "Видалено, залишено перше входження")

    n = d["borough"].isna().sum()
    d["borough"] = d["borough"].fillna(d["park_id"].str[0]).map(PARAMS["borough_parks"])
    log("parks", "Пропущений borough; коди B/Q/X/M/R замість назв", n,
        "Відновлено за першою літерою park_id (збігається з borough у 100% заповнених); коди замінено на повні назви")

    d["acres"] = to_num(d["acres"])
    d["acres"], is_sqm = fix_acres(d["acres"], d["type"], PARAMS["acres_sqm_threshold"],
                                   PARAMS["sqm_per_acre"], PARAMS["acres_keep_types"])
    log("parks", "Площа в м² замість акрів (напр. 4046.9 для майданчика)", is_sqm.sum(),
        f"Значення > {PARAMS['acres_sqm_threshold']} (крім Flagship Park) поділено на {PARAMS['sqm_per_acre']:.1f}")
    log("parks", "Пропущена площа (acres)", d["acres"].isna().sum(), "Залишено NaN: вигадувати площу не можна; такі рядки виключаємо з розрахунків за площею")

    d["lat"], d["lon"] = to_num(d["lat"]), to_num(d["lon"])
    bad = d["lat"].notna() & ~in_bbox(d["lat"], d["lon"])
    d.loc[bad, ["lat", "lon"]] = np.nan
    log("parks", "Координати поза межами NYC", bad.sum(), "Замінено на NaN")
    log("parks", "Немає координат (lat/lon)", d["lat"].isna().sum(), "Рядки залишено; на мапі не відображаються")

    d["waterfront"] = d["waterfront"].map({"True": True, "False": False})
    log("parks", "Пропущений waterfront", d["waterfront"].isna().sum(), "Вважаємо False (невідомо = не доведено, що виходить до води)")
    d["waterfront"] = d["waterfront"].fillna(False).astype(bool)

    d["zipcode"] = d["zipcode"].str.zfill(5)
    return d


# ---------- subway ----------
def clean_subway(df):
    d = df.copy()
    d["lat"], d["lon"] = to_num(d["lat"]), to_num(d["lon"])
    d["lat"], d["lon"], inv = swap_if_inverted(d["lat"], d["lon"])
    log("subway", "lat і lon переплутані місцями", inv.sum(), "Поміняно місцями")

    bad = ~in_bbox(d["lat"], d["lon"])
    log("subway", "Координати поза NYC після виправлення", bad.sum(), "Немає таких рядків" if bad.sum() == 0 else "Замінено на NaN")
    d.loc[bad, ["lat", "lon"]] = np.nan

    d["borough"] = d["borough"].map(PARAMS["borough_subway"])
    log("subway", "borough у вигляді кодів (M/Bk/Q/Bx/SI)", len(d), "Замінено на повні назви, як в інших файлах")
    return d


# ---------- restaurants ----------
def build_zip_borough_lookup(df):
    """zip -> найчастіший район (за надійно заповненими рядками)."""
    ok = df.dropna(subset=["borough", "zipcode"])
    return ok.groupby("zipcode")["borough"].agg(lambda s: s.mode().iat[0])

def clean_restaurants(df):
    d = df.copy()
    d["name"] = d["name"].str.strip()
    n = d["name"].isna().sum()
    d = d.dropna(subset=["name"]).reset_index(drop=True)
    log("restaurants", "Немає назви закладу", n, "Рядки видалено")

    low = d["name"].str.islower().sum()
    d["name"] = d["name"].str.upper()
    log("restaurants", "Назви малими літерами (решта — ВЕЛИКИМИ)", low, "Усі назви приведено до верхнього регістру")

    # район
    raw_b = d["borough"]
    d["borough"] = normalize_borough(raw_b, PARAMS["borough_restaurants"])
    variants = (~raw_b.isin(["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])).sum()
    log("restaurants", "Різні написання borough (регістр, пробіли, Manhatan, NY, K, Qns, SI…)", variants,
        "Прив'язано до 5 канонічних назв за словником PARAMS")

    # zip
    d["zipcode"] = d["zipcode"].str.strip()
    bad_zip = d["zipcode"].notna() & ~d["zipcode"].str[:3].isin(PARAMS["nyc_zip_prefixes"])
    d.loc[bad_zip, "zipcode"] = np.nan
    log("restaurants", "Поштові індекси поза NYC (NJ 07xxx, 08xxx та ін.)", bad_zip.sum(), "Замінено на NaN")

    # відновлення района за zip
    lookup = build_zip_borough_lookup(d)
    miss = d["borough"].isna()
    filled = d.loc[miss, "zipcode"].map(lookup)
    d.loc[miss, "borough"] = filled
    log("restaurants", "borough невідомий (було '0')", miss.sum(),
        f"Відновлено за zip там, де можливо: {int(filled.notna().sum())}; решта залишилась NaN")

    # координати
    d["lat"], d["lon"] = to_num(d["lat"]), to_num(d["lon"])
    zero = (d["lat"] == 0) | (d["lon"] == 0)
    d.loc[zero, ["lat", "lon"]] = np.nan
    log("restaurants", "Координати (0, 0) — заглушка геокодера", zero.sum(), "Замінено на NaN")
    far = d["lat"].notna() & ~in_bbox(d["lat"], d["lon"])
    d.loc[far, ["lat", "lon"]] = np.nan
    log("restaurants", "Координати за межами NYC (Чикаго, Бостон, Київ…)", far.sum(), "Замінено на NaN")
    log("restaurants", "Немає координат (разом після очищення)", d["lat"].isna().sum(), "Рядки залишено; для мапи використовуйте dropna(subset=['lat','lon'])")

    # дата
    d["last_inspection"] = pd.to_datetime(d["last_inspection"], errors="coerce")
    ph = d["last_inspection"] == pd.Timestamp(PARAMS["placeholder_date"])
    d.loc[ph, "last_inspection"] = pd.NaT
    log("restaurants", "last_inspection = 1900-01-01 (заглушка «ніколи не перевірявся»)", ph.sum(), "Замінено на NaT")

    n = d["cuisine"].isna().sum()
    d["cuisine"] = d["cuisine"].fillna("Unknown")
    log("restaurants", "Пропущена cuisine", n, "Заповнено міткою 'Unknown' (не видаляємо, щоб не втратити заклади)")

    n = d["camis"].duplicated().sum()
    d = d.drop_duplicates("camis").reset_index(drop=True)
    log("restaurants", "Дублікати camis", n, "Немає дублікатів" if n == 0 else "Залишено перший")
    return d


# ---------- population ----------
def clean_population(df):
    d = df.copy()
    d["population"] = to_num(d["population"])
    log("population", "population у вигляді тексту з комами/пробілами ('23,072', ' 54,682 ')", len(d), "Прибрано коми й пробіли, приведено до числа")
    n_unknown = d["population"].isna().sum()
    log("population", "population = 'unknown' або порожнє", n_unknown, "Залишено NaN (не вигадуємо населення); такі зони виключаємо з розрахунків на душу населення")

    fake = d["zipcode"].isin(PARAMS["fake_zipcodes"]) | (d["population"] == 0)
    d = d.loc[~fake].reset_index(drop=True)
    log("population", "Фіктивна зона 99999 з population = 0", fake.sum(), "Рядок видалено")

    n = d["zip_label"].isna().sum()
    d["zip_label"] = d["zip_label"].fillna(d["zipcode"])
    log("population", "Пропущений zip_label", n, "Заповнено значенням zipcode")
    d["population"] = d["population"].astype("Int64")
    d["lat"], d["lon"] = to_num(d["lat"]), to_num(d["lon"])
    return d

# -------- clean_subway_accessibility(raw["subway_accessibility"])----

def to_flag(s, allowed):
    """Текст/число -> значення з allowed (напр. {0, 1}); усе інше -> NaN (Int64)."""
    key = s.astype("string").str.strip().str.lower()
    num = key.map(PARAMS["ada_flag_map"]).fillna(pd.to_numeric(key, errors="coerce"))
    return num.where(num.isin(allowed)).astype("Int64")

def ada_from_directions(north, south):
    """0 — недоступна, 1 — доступна в обох напрямках, 2 — лише в одному."""
    total = north + south
    return total.map({0: 0, 1: 2, 2: 1}).astype("Int64")

def clean_subway_accessibility(df, stations=None):
    """Очищає subway_accessibility.csv.
    stations — необов'язково: очищений subway, для перевірки gtfs_stop_id.
    gtfs_stop_id	stop_name	ada	ada_northbound	ada_southbound	ada_notes """
    d = df.copy()
    for c in ["gtfs_stop_id", "stop_name", "ada_notes"]:
        d[c] = d[c].astype("string").str.strip().replace("", pd.NA)
    d["gtfs_stop_id"] = d["gtfs_stop_id"].str.upper()

    n = d["gtfs_stop_id"].isna().sum()
    d = d.dropna(subset=["gtfs_stop_id"])
    log("subway_accessibility", "Немає gtfs_stop_id", n, "Рядки видалено: без ключа не можна з'єднати зі станціями")

    n = d.duplicated().sum()
    d = d.drop_duplicates()
    m = d["gtfs_stop_id"].duplicated().sum()
    d = d.drop_duplicates("gtfs_stop_id")
    log("subway_accessibility", "Повні дублікати рядків", n, "Видалено")
    log("subway_accessibility", "Дублікати gtfs_stop_id з різними значеннями", m, "Залишено перший рядок")

    for c, allowed in [("ada", {0, 1, 2}), ("ada_northbound", {0, 1}), ("ada_southbound", {0, 1})]:
        before = d[c].notna().sum()
        d[c] = to_flag(d[c], allowed)
        log("subway_accessibility", f"{c}: значення поза допустимими {sorted(allowed)} або нечислові",
            before - d[c].notna().sum(), "Замінено на NaN")

    expected = ada_from_directions(d["ada_northbound"], d["ada_southbound"])
    known = expected.notna()
    miss = d["ada"].isna() & known
    bad = known & d["ada"].notna() & (d["ada"] != expected)
    d.loc[miss | bad, "ada"] = expected[miss | bad]
    log("subway_accessibility", "ada пропущена, але напрямки відомі", miss.sum(), "Відновлено з ada_northbound/ada_southbound")
    log("subway_accessibility", "ada суперечить напрямкам (напр. ada=1, а south=0)", bad.sum(),
        "Довіряємо напрямкам (детальніші): ada перераховано")
    log("subway_accessibility", "Пропущена доступність (ada = NaN після відновлення)", d["ada"].isna().sum(),
        "Залишено NaN: невідомо, а не «недоступна»")

    if stations is not None:
        orphans = ~d["gtfs_stop_id"].isin(stations["gtfs_stop_id"])
        log("subway_accessibility", "gtfs_stop_id немає в subway_stations", orphans.sum(),
            "Залишено, при join буде NaN" if orphans.sum() else "Усі ключі знайдено")
        log("subway_accessibility", "Станції без запису про доступність",
            (~stations["gtfs_stop_id"].isin(d["gtfs_stop_id"])).sum(), "Залишено; при join буде NaN")
    return d.reset_index(drop=True)
