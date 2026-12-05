"""Признаки: общие для обучения (src/train.py) и демо (app.py)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NA = "не указано"
CENTER = (51.1283, 71.4305)  # Байтерек

NUM = ["area", "rooms", "floor", "floors_total", "year", "ceiling", "first_floor", "last_floor",
       "lat", "lon", "dist_center", "view", "urgent"]
CAT = ["district", "house_type", "complex", "condition", "furniture", "bathroom"]
NAMES = {"area": "площадь", "rooms": "комнаты", "floor": "этаж", "floors_total": "этажей в доме",
         "year": "год постройки", "ceiling": "высота потолков", "first_floor": "первый этаж",
         "last_floor": "последний этаж", "lat": "широта", "lon": "долгота",
         "dist_center": "до центра", "view": "вид из окна", "urgent": "«срочно»",
         "district": "район", "house_type": "тип дома", "complex": "жилой комплекс",
         "condition": "состояние", "furniture": "мебель", "bathroom": "санузел"}

# необычные сделки: цена не сравнима с обычной продажей
ODD_DEAL = r"переуступ|коридорн|общежит|гостинк"
VIEW = r"вид на|видом на|панорамн|набережн"
URGENT = r"срочн"


def km(lat1, lon1, lat2, lon2):
    """Расстояние по прямой, км."""
    p = math.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def add_basic(d):
    """Признаки, которые демо может посчитать из формы."""
    d = d.copy()
    d.loc[~d.ceiling.between(2.2, 5), "ceiling"] = np.nan
    d["first_floor"] = (d.floor == 1).astype(int)
    d["last_floor"] = (d.floor == d.floors_total).astype(int)
    d["dist_center"] = km(d.lat, d.lon, *CENTER)
    for c in CAT:
        d[c] = d[c].fillna(NA).astype(str).str.strip()
    return d


def load(with_geo=True):
    """Таблица для обучения: одна строка на квартиру с точной ценой и районом."""
    d = pd.read_csv(ROOT / "data" / "listings.csv")
    d = d.dropna(subset=["price", "district"]).copy()
    d["district"] = d.district.str.replace(r"\s*р-н\s*", "", regex=True)
    d["address"] = d.address.fillna("").str.strip()
    text = d.text.fillna("").str.lower()
    d["odd_deal"] = text.str.contains(ODD_DEAL)
    d["view"] = text.str.contains(VIEW).astype(int)
    d["urgent"] = text.str.contains(URGENT).astype(int)
    # одна и та же квартира у разных продавцов
    d = d.drop_duplicates(["rooms", "area", "floor", "floors_total", "year", "district"])
    d["m2"] = d.price / d.area
    if with_geo:
        d = add_geo(d)
    return d.reset_index(drop=True)


def add_geo(d):
    """Координаты из data/geocode.csv. Не нашёлся дом — берём центр его ЖК, потом центр района."""
    g = pd.read_csv(ROOT / "data" / "geocode.csv").drop_duplicates("address")
    d = d.merge(g[["address", "lat", "lon", "level"]], on="address", how="left")
    d["level"] = d.level.fillna("нет")
    # по улице координата грубая: для длинных проспектов ошибка в километры
    d.loc[d.level == "улица", ["lat", "lon"]] = np.nan
    # промахи геокодера (обычно безымянные улицы вида «Е 882»): дом далеко от своего района
    mid = d[d.lat.notna()].groupby("district")[["lat", "lon"]].median()
    far = km(d.lat, d.lon, d.district.map(mid.lat), d.district.map(mid.lon)) > 7
    d.loc[far, ["lat", "lon"]] = np.nan
    d.loc[far, "level"] = "нет"
    has = d[d.lat.notna()]
    for key in ["complex", "district"]:
        centre = has[has[key].notna()].groupby(key)[["lat", "lon"]].median()
        miss = d.lat.isna() & d[key].notna()
        d.loc[miss, "lat"] = d.loc[miss, key].map(centre.lat)
        d.loc[miss, "lon"] = d.loc[miss, key].map(centre.lon)
        d.loc[miss & d.lat.notna(), "level"] = "центр ЖК" if key == "complex" else "центр района"
    return d
