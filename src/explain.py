"""Объяснение оценки: вклад каждого исходного признака (SHAP), one-hot колонки складываются обратно."""
import numpy as np
import pandas as pd


def _source(column, features):
    """'cat__district_Есиль' -> 'district', 'num__missingindicator_ceiling' -> 'ceiling'."""
    name = column.split("__", 1)[1].replace("missingindicator_", "")
    return max((f for f in features if name == f or name.startswith(f + "_")), key=len)


def grouped_shap(pipeline, X):
    """SHAP-вклады в log(цена за м²) по исходным признакам: DataFrame той же длины, что X."""
    import shap

    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    Z = prep.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    if hasattr(model, "coef_"):
        values = shap.LinearExplainer(model, Z).shap_values(Z)
    else:
        values = shap.TreeExplainer(model).shap_values(Z)
    cols = prep.get_feature_names_out()
    groups = [_source(c, list(X.columns)) for c in cols]
    return pd.DataFrame(np.asarray(values), columns=groups).T.groupby(level=0).sum().T

