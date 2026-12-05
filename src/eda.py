"""Разведочный анализ data/listings.csv: графики в reports/, сводка в консоль."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
BLUE = "#2a6fdb"


def load():
    d = pd.read_csv(ROOT / "data" / "listings.csv")
    d = d.dropna(subset=["price", "district"]).copy()
    d["district"] = d.district.str.replace(r"\s*р-н\s*", "", regex=True)
    d["m2"] = d.price / d.area
    d["m2k"] = d.m2 / 1000
    return d


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "font.size": 10})
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    order = d.groupby("district").m2k.median().sort_values().index
    ax[0, 0].boxplot([d[d.district == x].m2k for x in order], vert=False,
                     tick_labels=list(order), medianprops={"color": BLUE, "linewidth": 2})
    ax[0, 0].set_title("Цена за м² по районам, тыс. ₸")

    ax[0, 1].scatter(d.area, d.price / 1e6, s=12, alpha=.45, color=BLUE)
    ax[0, 1].set(title="Площадь и цена", xlabel="м²", ylabel="млн ₸")

    bins = pd.cut(d.year, [0, 1990, 2005, 2015, 2020, 2024, 2030],
                  labels=["до 1991", "1991–2005", "2006–15", "2016–20", "2021–24", "2025+"])
    by_year = d.groupby(bins, observed=True).m2k.median()
    ax[1, 0].bar(by_year.index.astype(str), by_year.values, color=BLUE)
    ax[1, 0].set_title("Медиана цены за м² по году постройки, тыс. ₸")

    ax[1, 1].hist(d.m2k, bins=35, color=BLUE)
    ax[1, 1].set(title="Распределение цены за м², тыс. ₸", ylabel="объявлений")

    fig.suptitle(f"Квартиры в Астане, Krisha.kz, {len(d)} объявлений, декабрь 2026")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=130)

    print("объявлений:", len(d))
    print(d[["price", "area", "m2", "year"]].describe().round(0).to_string())
    print(by_year.round(0).to_string(), bins.value_counts(sort=False).to_string(), sep="\n")
    for col in ["rooms", "house_type"]:
        print(d.groupby(col).m2k.agg(["count", "median"]).round(0).to_string())
    first_last = (d.floor == 1) | (d.floor == d.floors_total)
    print("первый/последний этаж:", d.groupby(first_last).m2k.median().round(0).to_dict())
    print("корреляция с ценой:", d[["area", "rooms", "year", "floor", "floors_total", "ceiling", "price"]]
          .corr().price.round(2).to_dict())


if __name__ == "__main__":
    main()
