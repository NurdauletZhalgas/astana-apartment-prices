"""Обучение и сравнение моделей.

Цель: log(цена за м²). Метрики считаются по полной цене квартиры в тенге.
Порядок: 20% квартир откладываются в тест и не трогаются до конца; на остальных 80%
кросс-валидацией сравниваются модели, подбираются параметры и калибруется интервал.
Тест используется один раз, для итоговых цифр.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, ParameterSampler, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from features import CAT, NAMES, NUM, ROOT, add_basic, load
from explain import grouped_shap

SEED = 42
GEO = ["lat", "lon", "dist_center"]
TEXT = ["view", "urgent"]
REPORTS = ROOT / "reports"


def pipeline(model, num=NUM):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=4), CAT),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def make(name, **p):
    if name == "Ridge":
        return Ridge(alpha=p.get("alpha", 3))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1,
                                     **{"min_samples_leaf": 2, "max_features": 0.5, **p})
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=4, **{
            "n_estimators": 600, "learning_rate": 0.03, "max_depth": 4,
            "subsample": 0.8, "colsample_bytree": 0.8, **p})
    raise ValueError(name)


GRIDS = {
    "Ridge": {"alpha": [0.3, 1, 3, 10, 30]},
    "Random Forest": {"min_samples_leaf": [1, 2, 3, 5], "max_features": [0.3, 0.5, 0.7, 1.0]},
    "XGBoost": {"n_estimators": [300, 600, 1000], "learning_rate": [0.02, 0.03, 0.05],
                "max_depth": [3, 4, 5, 6], "min_child_weight": [1, 3, 5],
                "subsample": [0.7, 0.8, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
                "reg_lambda": [1, 3, 10]},
}


def oof(d, splits, name=None, params=None, num=NUM):
    """Оценка каждой квартиры моделью, которая её не видела. Возвращает цену в тенге."""
    pred = np.zeros(len(d))
    y = np.log(d.m2)
    for tr, te in splits:
        if name is None:  # базовый уровень: медиана за м² по району × площадь
            med = d.iloc[tr].groupby("district").m2.median()
            pred[te] = d.iloc[te].district.map(med).fillna(d.iloc[tr].m2.median()) * d.area.iloc[te]
        else:
            m = pipeline(make(name, **(params or {})), num).fit(d.iloc[tr][num + CAT], y.iloc[tr])
            pred[te] = np.exp(m.predict(d.iloc[te][num + CAT])) * d.area.iloc[te]
    return pred


def scores(price, pred):
    price, pred = np.asarray(price), np.asarray(pred)
    ape = np.abs(pred - price) / price
    return {"MAE, млн ₸": mean_absolute_error(price, pred) / 1e6,
            "медианная ошибка, %": 100 * np.median(ape),
            "R²": r2_score(price, pred)}


def bootstrap(price, preds, n=2000):
    """95% доверительные интервалы метрик на тесте: тест маленький, одна цифра обманчива.
    Одни и те же выборки для всех моделей, чтобы их можно было сравнивать."""
    price = np.asarray(price)
    idx = np.random.default_rng(SEED).integers(0, len(price), (n, len(price)))
    rows = {}
    for name, pred in preds.items():
        pred = np.asarray(pred)
        draws = pd.DataFrame([scores(price[i], pred[i]) for i in idx])
        lo, hi = draws.quantile(0.025), draws.quantile(0.975)
        rows[name] = {f"{k}, 95% ДИ": f"{lo[k]:.2f}–{hi[k]:.2f}" for k in draws}
    return pd.DataFrame(rows).T, idx


def kfold(d):
    return list(KFold(5, shuffle=True, random_state=SEED).split(d))


def group_kfold(d):
    groups = np.where(d.complex == "не указано", "id" + d.id.astype(str), d.complex)
    return list(GroupKFold(5).split(d, groups=groups))


def tune(d, name, n_iter):
    splits = kfold(d)
    size = int(np.prod([len(v) for v in GRIDS[name].values()]))
    grid = list(ParameterSampler(GRIDS[name], n_iter=min(n_iter, size), random_state=SEED))
    best = min(grid, key=lambda p: mean_absolute_error(d.price, oof(d, splits, name, p)))
    print(f"  {name}: {best}")
    return best


def main():
    REPORTS.mkdir(exist_ok=True)
    full = add_basic(load())
    odd = full.odd_deal.sum()
    full = full[~full.odd_deal].reset_index(drop=True)
    print(f"объектов {len(full)} (исключено необычных сделок: {odd})")
    print("точность координат:", full.level.value_counts().to_dict())

    train, test = train_test_split(full, test_size=0.2, random_state=SEED, stratify=full.district)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    print(f"обучение {len(train)}, тест {len(test)}")

    # 1. подбор параметров на обучающей части
    print("\nподбор параметров (5-fold на обучающей части):")
    params = {"Ridge": tune(train, "Ridge", 5),
              "Random Forest": tune(train, "Random Forest", 16),
              "XGBoost": tune(train, "XGBoost", 30)}

    # 2. сравнение моделей кросс-валидацией на обучающей части
    names = ["База: район × площадь", "Ridge", "Random Forest", "XGBoost"]
    oofs, tables = {}, {}
    for scheme, splits in {"random": kfold(train), "group": group_kfold(train)}.items():
        rows = {}
        for n in names:
            p = oof(train, splits, None if n.startswith("База") else n, params.get(n))
            oofs[scheme, n] = p
            rows[n] = scores(train.price, p)
        tables[scheme] = pd.DataFrame(rows).T
        print(f"\n== CV ({scheme})\n{tables[scheme].round(3).to_string()}")
    best = min(names[1:], key=lambda n: tables["random"].loc[n, "MAE, млн ₸"])
    print("\nлучшая по CV:", best)

    # 3. вклад новых признаков (на лучшей модели)
    base_num = [c for c in NUM if c not in GEO + TEXT]
    ablation = {}
    for label, num in {"без координат и текста": base_num, "+ координаты": base_num + GEO,
                       "+ координаты и текст": NUM}.items():
        ablation[label] = scores(train.price, oof(train, kfold(train), best, params[best], num))
    ablation = pd.DataFrame(ablation).T
    print(f"\n== вклад признаков ({best})\n{ablation.round(3).to_string()}")

    # 4. интервал: квантили ошибок CV в логарифме (сплит-конформный подход)
    resid = np.log(train.price) - np.log(oofs["random", best])
    lo80, hi80 = np.quantile(resid, [0.1, 0.9])
    lo90, hi90 = np.quantile(resid, [0.05, 0.95])

    # 5. один раз на тесте
    y = np.log(train.m2)
    model = pipeline(make(best, **params[best])).fit(train[NUM + CAT], y)
    test_pred = np.exp(model.predict(test[NUM + CAT])) * test.area
    test_preds = {names[0]: test.district.map(train.groupby("district").m2.median()) * test.area}
    for n in names[1:]:
        m = pipeline(make(n, **params[n])).fit(train[NUM + CAT], y)
        test_preds[n] = np.exp(m.predict(test[NUM + CAT])) * test.area
    test_table = pd.DataFrame({n: scores(test.price, p) for n, p in test_preds.items()}).T
    test_ci, idx = bootstrap(test.price, test_preds)
    # насколько лучшая модель лучше базового уровня, на тех же бутстрэп-выборках
    price, base, top = test.price.values, test_preds[names[0]].values, test_preds[best].values
    gain = [mean_absolute_error(price[i], base[i]) - mean_absolute_error(price[i], top[i]) for i in idx]
    gain_ci = [float(np.quantile(gain, q)) / 1e6 for q in (0.025, 0.975)]
    cover80 = np.mean((test.price >= test_pred * np.exp(lo80)) & (test.price <= test_pred * np.exp(hi80)))
    cover90 = np.mean((test.price >= test_pred * np.exp(lo90)) & (test.price <= test_pred * np.exp(hi90)))
    print(f"\n== отложенный тест ({len(test)} квартир)\n{test_table.round(3).to_string()}")
    print(f"95% доверительные интервалы (бутстрэп, 2000 выборок):\n{test_ci.to_string()}")
    print(f"{best} точнее базы: MAE меньше на {gain_ci[0]:.2f}–{gain_ci[1]:.2f} млн ₸ (95% ДИ)")
    print(f"интервал 80%: {np.exp(lo80) - 1:+.0%}..{np.exp(hi80) - 1:+.0%}, покрытие на тесте {cover80:.0%}")
    print(f"интервал 90%: {np.exp(lo90) - 1:+.0%}..{np.exp(hi90) - 1:+.0%}, покрытие на тесте {cover90:.0%}")

    # ошибка по ценовым сегментам на тесте
    seg = pd.qcut(test.price, 4, labels=["дешёвая четверть", "2-я", "3-я", "дорогая четверть"])
    by_seg = pd.DataFrame({"price": test.price, "pred": test_pred, "seg": seg}).groupby("seg", observed=True) \
        .apply(lambda g: pd.Series(scores(g.price, g.pred)).drop("R²"))
    print(by_seg.round(3).to_string())

    # 6. что двигает цену: SHAP на тесте
    imp = grouped_shap(model, test[NUM + CAT]).abs().mean().sort_values()
    imp = imp.rename(index=NAMES)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp.index, imp.values, color="#2a6fdb")
    ax.set_title(f"Что двигает цену за м² ({best}, средний |SHAP|, лог-шкала)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "importance.png", dpi=130)
    plt.close(fig)

    # 7. карта цен за м²
    fig, ax = plt.subplots(figsize=(8, 7))
    exact = full[full.level == "дом"]
    sc = ax.scatter(exact.lon, exact.lat, c=exact.m2 / 1000, cmap="viridis", s=14, alpha=.8,
                    vmin=exact.m2.quantile(.05) / 1000, vmax=exact.m2.quantile(.95) / 1000)
    ax.scatter(71.4305, 51.1283, marker="*", s=250, color="#d62728", label="Байтерек")
    fig.colorbar(sc, label="тыс. ₸ за м²", shrink=.8)
    ax.set(title=f"Цена за м² по адресам ({len(exact)} квартир с точным адресом)",
           xlabel="долгота", ylabel="широта")
    ax.set_aspect(1 / np.cos(np.radians(51.13)))
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "map.png", dpi=130)
    plt.close(fig)

    # 8. отклонения: честная оценка каждой квартиры (5-fold по всем данным)
    full["fair"] = oof(full, kfold(full), best, params[best])
    full["diff_pct"] = 100 * (full.price / full.fair - 1)
    cols = ["id", "district", "rooms", "area", "floor", "floors_total", "year", "complex",
            "price", "fair", "diff_pct", "text"]
    full[cols].sort_values("diff_pct").to_csv(ROOT / "data" / "deviations.csv", index=False,
                                             encoding="utf-8-sig")
    share = {f"дешевле на {k}%+": float((full.diff_pct < -k).mean()) for k in (20, 30)}
    share.update({f"дороже на {k}%+": float((full.diff_pct > k).mean()) for k in (20, 30)})

    # 9. сохранить метрики и итоговую модель (обучена на всех данных)
    for name, t in {"cv_random": tables["random"], "cv_group": tables["group"],
                    "test": test_table, "test_ci": test_ci, "ablation": ablation, "test_segments": by_seg}.items():
        t.round(3).to_csv(REPORTS / f"metrics_{name}.csv", encoding="utf-8-sig")
    summary = {"rows": len(full), "train": len(train), "test": len(test), "odd_deals_removed": int(odd),
               "best": best, "params": params[best], "interval80": [float(np.exp(lo80)), float(np.exp(hi80))],
               "interval90": [float(np.exp(lo90)), float(np.exp(hi90))],
               "mae_gain_vs_baseline_ci": gain_ci, "coverage80": float(cover80), "coverage90": float(cover90),
               "deviation_share": share, "geo_level": full.level.value_counts().to_dict()}
    (REPORTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    final = pipeline(make(best, **params[best])).fit(full[NUM + CAT], np.log(full.m2))
    exact_geo = full[full.level == "дом"]
    joblib.dump({
        "model": final, "name": best, "num": NUM, "cat": CAT, "rows": len(full),
        "options": {c: full[c].value_counts().index.tolist() for c in CAT},
        "interval80": summary["interval80"], "median_error": float(test_table.loc[best, "медианная ошибка, %"]),
        "complex_geo": exact_geo.groupby("complex")[["lat", "lon"]].median().drop("не указано", errors="ignore")
                                .to_dict("index"),
        "district_geo": full.groupby("district")[["lat", "lon"]].median().to_dict("index"),
        "complex_district": full[full.complex != "не указано"].groupby("complex").district
                                .agg(lambda s: s.mode().iat[0]).to_dict(),
        # точки домов (огрублены до ~100 м): район для нового адреса = район ближайших домов
        "points": exact_geo[["lat", "lon", "district"]].round(3).to_dict("list"),
    }, ROOT / "models" / "model.joblib", compress=3)
    print("\nмодель сохранена:", best)


if __name__ == "__main__":
    main()
