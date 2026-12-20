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
