"""Обучение и сравнение моделей. Цель: log(цена за м²), метрики считаются в тенге за квартиру."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from eda import load

ROOT = Path(__file__).resolve().parents[1]
NUM = ["area", "rooms", "floor", "floors_total", "year", "ceiling", "first_floor", "last_floor"]
CAT = ["district", "house_type", "complex", "condition", "furniture", "bathroom"]
SEED = 42


def features():
    d = load().reset_index(drop=True)
    d.loc[~d.ceiling.between(2.2, 5), "ceiling"] = np.nan
    d["first_floor"] = (d.floor == 1).astype(int)
    d["last_floor"] = (d.floor == d.floors_total).astype(int)
    for c in CAT:
        d[c] = d[c].fillna("не указано").astype(str).str.strip()
    return d


def pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=4), CAT),
    ])
    return Pipeline([("prep", prep), ("model", model)])


MODELS = {
    "Линейная (Ridge)": lambda: Ridge(alpha=3),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                                   max_features=0.5, random_state=SEED, n_jobs=-1),
    "XGBoost": lambda: XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                    subsample=0.8, colsample_bytree=0.8, random_state=SEED),
}


def oof(d, make, splits):
    """Предсказание цены для каждой квартиры моделью, которая её не видела."""
    pred = np.zeros(len(d))
    y = np.log(d.price / d.area)
    for tr, te in splits:
        if make is None:  # базовый уровень: медиана за м² по району
            med = d.iloc[tr].groupby("district").m2.median()
            pred[te] = d.iloc[te].district.map(med).fillna(d.iloc[tr].m2.median()) * d.area.iloc[te]
        else:
            m = pipeline(make()).fit(d.iloc[tr][NUM + CAT], y.iloc[tr])
            pred[te] = np.exp(m.predict(d.iloc[te][NUM + CAT])) * d.area.iloc[te]
    return pred


def scores(price, pred):
    ape = np.abs(pred - price) / price
    return {"MAE, млн ₸": mean_absolute_error(price, pred) / 1e6,
            "медианная ошибка, %": 100 * np.median(ape), "R²": r2_score(price, pred)}


def main():
    d = features()
    complex_group = np.where(d.complex == "не указано", "id" + d.id.astype(str), d.complex)
    schemes = {
        "случайная CV": list(KFold(5, shuffle=True, random_state=SEED).split(d)),
        "новые ЖК (GroupKFold)": list(GroupKFold(5).split(d, groups=complex_group)),
    }
    preds = {}
    for scheme, splits in schemes.items():
        rows = {}
        for name, make in {"База: район × площадь": None, **MODELS}.items():
            p = oof(d, make, splits)
            preds[scheme, name] = p
            rows[name] = scores(d.price, p)
        table = pd.DataFrame(rows).T.round(3)
        print(f"\n== {scheme}, объектов {len(d)}\n{table.to_string()}")
        table.to_csv(ROOT / "reports" / f"metrics_{'random' if 'случ' in scheme else 'group'}.csv",
                     encoding="utf-8-sig")

    best = min(MODELS, key=lambda n: mean_absolute_error(d.price, preds["случайная CV", n]))
    print("\nлучшая:", best)

    # важность признаков на отложенной выборке
    y = np.log(d.m2)
    Xtr, Xte, ytr, yte = train_test_split(d[NUM + CAT], y, test_size=0.25, random_state=SEED)
    m = pipeline(MODELS[best]()).fit(Xtr, ytr)
    imp = permutation_importance(m, Xte, yte, n_repeats=20, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=NUM + CAT).sort_values()
    print(imp.round(3).to_string())
    names = dict(zip(NUM + CAT, ["площадь", "комнаты", "этаж", "этажей в доме", "год постройки", "высота потолков",
                                 "первый этаж", "последний этаж", "район", "тип дома", "жилой комплекс",
                                 "состояние", "мебель", "санузел"]))
    imp = imp.rename(index=names)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color="#2a6fdb")
    ax.set_title(f"Что двигает цену за м² ({best}, permutation importance)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "importance.png", dpi=130)

    # переоценённые и недооценённые: только честные (out-of-fold) предсказания
    d["fair"] = preds["случайная CV", best]
    d["diff_pct"] = 100 * (d.price / d.fair - 1)
    cols = ["id", "district", "rooms", "area", "floor", "floors_total", "year", "complex", "price", "fair", "diff_pct"]
    d[cols].sort_values("diff_pct").to_csv(ROOT / "data" / "deviations.csv", index=False, encoding="utf-8-sig")
    print("\nсамые дешёвые относительно модели")
    print(d.nsmallest(5, "diff_pct")[cols].round(0).to_string(index=False))
    print("\nсамые дорогие относительно модели")
    print(d.nlargest(5, "diff_pct")[cols].round(0).to_string(index=False))

    (ROOT / "models").mkdir(exist_ok=True)
    options = {c: d[c].value_counts().index.tolist() for c in CAT}
    joblib.dump({"model": pipeline(MODELS[best]()).fit(d[NUM + CAT], y), "name": best, "options": options,
                 "num": NUM, "cat": CAT, "rows": len(d),
                 "median_error": scores(d.price, preds["случайная CV", best])["медианная ошибка, %"]},
                ROOT / "models" / "model.joblib")


if __name__ == "__main__":
    main()
