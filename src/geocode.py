"""Координаты домов по адресу через OpenStreetMap (Nominatim), кэш в data/geocode.csv.

Nominatim разрешает не больше 1 запроса в секунду, поэтому скрипт медленный и всё кэширует:
повторный запуск спрашивает только новые адреса.
"""
import csv
import re
import time
from pathlib import Path

import pandas as pd
from geopy.geocoders import Nominatim

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "geocode.csv"
# прямоугольник вокруг Астаны: всё, что вне его, считаем промахом
LAT, LON = (50.95, 51.35), (71.20, 71.75)
VIEWBOX = [(LAT[1], LON[0]), (LAT[0], LON[1])]


def variants(address):
    """Несколько вариантов запроса: от точного (дом) к грубому (улица)."""
    a = address.split("—")[0].split(" - ")[0]
    a = re.sub(r"\b(ул|улица|пр|пр-т|проспект|мкр|д)\.?\s", " ", a, flags=re.I)
    a = re.sub(r"\s+", " ", a).strip(" ,")
    out = [a]
    no_block = re.sub(r"(\d+)\s*/\s*\d+\w*", r"\1", a)  # 32/1 -> 32
    if no_block != a:
        out.append(no_block)
    street = re.sub(r"\s*\d+\w*(\s*/\s*\d+\w*)?$", "", no_block).strip()
    if street and street != no_block:
        out.append(street)
    return [(v, "дом" if re.search(r"\d", v) else "улица") for v in dict.fromkeys(out) if len(v) > 2]


def main():
    d = pd.read_csv(ROOT / "data" / "listings.csv", dtype=str)
    addresses = sorted(set(d.address.dropna().str.strip()))
    done = {}
    if CACHE.exists():
        done = {r["address"]: r for r in csv.DictReader(open(CACHE, encoding="utf-8-sig"))}
    todo = [a for a in addresses if a not in done]
    print(f"адресов {len(addresses)}, в кэше {len(done)}, спросить {len(todo)}")

    geo = Nominatim(user_agent="astana-flat-price-study", timeout=15)
    new = not CACHE.exists()
    with open(CACHE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["address", "lat", "lon", "level", "query"])
        if new:
            w.writeheader()
        for i, address in enumerate(todo, 1):
            row = {"address": address, "lat": "", "lon": "", "level": "нет", "query": ""}
            for query, level in variants(address):
                time.sleep(1.1)
                try:
                    hit = geo.geocode(f"{query}, Астана, Казахстан", viewbox=VIEWBOX, bounded=True)
                except Exception as e:  # сеть или лимит: пропускаем, повторный запуск доспросит
                    print("ошибка:", e)
                    hit = None
                if hit and LAT[0] < hit.latitude < LAT[1] and LON[0] < hit.longitude < LON[1]:
                    row.update(lat=hit.latitude, lon=hit.longitude, level=level, query=query)
                    break
            w.writerow(row)
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    g = pd.read_csv(CACHE)
    print(g.level.value_counts().to_string())


if __name__ == "__main__":
    main()
