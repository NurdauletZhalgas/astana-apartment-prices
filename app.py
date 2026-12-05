"""Демо: оценка «справедливой» цены квартиры в Астане. Запуск: py -m streamlit run app.py"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

NA = "не указано"
st.set_page_config(page_title="Цена квартиры в Астане", page_icon="🏢")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "models" / "model.joblib")


b = load_bundle()


def choose(label, key, allow_na=True):
    items = [x for x in b["options"][key] if x != NA]
    return st.selectbox(label, ([NA] if allow_na else []) + items)


st.title("Сколько должна стоить квартира в Астане?")
st.caption(f"Модель {b['name']}, {b['rows']} объявлений Krisha.kz, декабрь 2026. "
           "Это цены из объявлений, а не цены сделок.")

with st.form("flat"):
    left, right = st.columns(2)
    with left:
        district = choose("Район", "district", allow_na=False)
        area = st.number_input("Площадь, м²", 18.0, 250.0, 60.0, 1.0)
        rooms = st.number_input("Комнат", 1, 6, 2)
        floor = st.number_input("Этаж", 1, 40, 5)
        floors_total = st.number_input("Этажей в доме", 1, 40, 12)
        year = st.number_input("Год постройки", 1960, 2028, 2020)
    with right:
        ceiling = st.number_input("Высота потолков, м", 2.2, 5.0, 3.0, 0.1)
        house_type = choose("Тип дома", "house_type")
        condition = choose("Состояние", "condition")
        furniture = choose("Мебель", "furniture")
        bathroom = choose("Санузел", "bathroom")
        complex_name = choose("Жилой комплекс", "complex")
    asking = st.number_input("Цена в объявлении, млн ₸ (необязательно)", 0.0, 1000.0, 0.0, 0.5)
    submitted = st.form_submit_button("Оценить", type="primary")

if submitted:
    if floor > floors_total:
        st.error("Этаж не может быть выше, чем этажей в доме.")
        st.stop()
    row = pd.DataFrame([{
        "area": area, "rooms": rooms, "floor": floor, "floors_total": floors_total, "year": year,
        "ceiling": ceiling, "first_floor": int(floor == 1), "last_floor": int(floor == floors_total),
        "district": district, "house_type": house_type, "complex": complex_name,
        "condition": condition, "furniture": furniture, "bathroom": bathroom,
    }])[b["num"] + b["cat"]]
    per_m2 = float(np.exp(b["model"].predict(row)[0]))
    fair = per_m2 * area / 1e6
    first, second = st.columns(2)
    first.metric("Оценка модели", f"{fair:.1f} млн ₸")
    second.metric("За м²", f"{per_m2 / 1000:.0f} тыс. ₸")
    err = b["median_error"]
    st.write(f"На проверке половина оценок отличалась от цены объявления меньше чем на {err:.0f}%, "
             "вторая половина больше.")
    if asking > 0:
        diff = 100 * (asking / fair - 1)
        if abs(diff) <= err:
            st.info(f"Цена в объявлении отличается на {diff:+.0f}%: в пределах обычной ошибки модели.")
        elif diff > 0:
            st.warning(f"Дороже оценки на {diff:.0f}%. Стоит выяснить, за что наценка.")
        else:
            st.success(f"Дешевле оценки на {-diff:.0f}%. Проверьте состояние, документы и срок сдачи.")
