"""Демо: оценка «справедливой» цены квартиры в Астане. Запуск: streamlit run app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from explain import grouped_shap  # noqa: E402
from features import CENTER, NA, NAMES, add_basic  # noqa: E402

st.set_page_config(page_title="Цена квартиры в Астане", page_icon="🏢")


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data(show_spinner=False, ttl=86400)
def geocode(address):
    """Координаты адреса через OpenStreetMap; None, если не нашлось или сеть недоступна."""
    try:
        from geopy.geocoders import Nominatim
        hit = Nominatim(user_agent="astana-flat-price-demo", timeout=8).geocode(
            f"{address}, Астана, Казахстан", viewbox=[(51.35, 71.2), (50.95, 71.75)], bounded=True)
        return (hit.latitude, hit.longitude) if hit else None
    except Exception:
        return None


b = load_bundle()


AUTO = "определить по адресу или ЖК"


def choose(label, key, first=NA, help=None):
    items = [x for x in b["options"][key] if x != NA]
    return st.selectbox(label, [first] + items, help=help)


def nearest_district(lat, lon, k=7):
    """Район большинства из k ближайших домов выборки."""
    p = b["points"]
    dist = (np.array(p["lat"]) - lat) ** 2 + ((np.array(p["lon"]) - lon) * np.cos(np.radians(51.13))) ** 2
    near = pd.Series(np.array(p["district"])[np.argsort(dist)[:k]])
    return near.mode().iat[0]


st.title("Сколько должна стоить квартира в Астане?")
st.caption(f"Модель {b['name']}, {b['rows']} объявлений Krisha.kz, декабрь 2026. "
           "Это цены из объявлений, а не цены сделок.")

with st.form("flat"):
    address = st.text_input("Адрес (необязательно)", placeholder="например, Кенесары 54",
                            help="Если адрес не найдётся, возьмём центр жилого комплекса или района.")
    left, right = st.columns(2)
    with left:
        district = choose("Район", "district", first=AUTO)
        area = st.number_input("Площадь, м²", 18.0, 250.0, 60.0, 1.0)
        rooms = st.number_input("Комнат", 1, 6, 2)
        floor = st.number_input("Этаж", 1, 40, 5)
        floors_total = st.number_input("Этажей в доме", 1, 40, 12)
        year = st.number_input("Год постройки", 1960, 2028, 2020)
    with right:
        complex_name = choose("Жилой комплекс", "complex")
        ceiling = st.number_input("Высота потолков, м", 2.2, 5.0, 3.0, 0.1)
        house_type = choose("Тип дома", "house_type")
        condition = choose("Состояние", "condition")
        furniture = choose("Мебель", "furniture")
        bathroom = choose("Санузел", "bathroom")
    view = st.checkbox("Вид на набережную или панорамный вид")
    asking = st.number_input("Цена в объявлении, млн ₸ (необязательно)", 0.0, 1000.0, 0.0, 0.5)
    submitted = st.form_submit_button("Оценить", type="primary")

if submitted:
    if floor > floors_total:
        st.error("Этаж не может быть выше, чем этажей в доме.")
        st.stop()

    point, source = None, ""
    if address.strip():
        point = geocode(address.strip())
        source = "по адресу" if point else ""
        if not point:
            st.info("Адрес не нашёлся в OpenStreetMap, беру точку по жилому комплексу или району.")
    if not point and complex_name in b["complex_geo"]:
        g = b["complex_geo"][complex_name]
        point, source = (g["lat"], g["lon"]), f"центр ЖК {complex_name}"
    if district == AUTO:
        if point:
            district = nearest_district(*point)
        elif complex_name in b["complex_district"]:
            district = b["complex_district"][complex_name]
        else:
            st.error("Укажите район, адрес или жилой комплекс.")
            st.stop()
        st.caption(f"Район определён автоматически: {district}.")
    if not point:
        g = b["district_geo"][district]
        point, source = (g["lat"], g["lon"]), f"центр района {district}"

    row = add_basic(pd.DataFrame([{
        "area": area, "rooms": rooms, "floor": floor, "floors_total": floors_total, "year": year,
        "ceiling": ceiling, "lat": point[0], "lon": point[1], "view": int(view), "urgent": 0,
        "district": district, "house_type": house_type, "complex": complex_name,
        "condition": condition, "furniture": furniture, "bathroom": bathroom,
    }]))[b["num"] + b["cat"]]

    per_m2 = float(np.exp(b["model"].predict(row)[0]))
    fair = per_m2 * area / 1e6
    lo, hi = (fair * k for k in b["interval80"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Оценка модели", f"{fair:.1f} млн ₸")
    c2.metric("Обычный диапазон", f"{lo:.0f}–{hi:.0f} млн")
    c3.metric("За м²", f"{per_m2 / 1000:.0f} тыс. ₸")
    st.caption(f"Диапазон: на проверке 8 из 10 цен попадали в такие границы вокруг оценки. "
               f"Точка на карте: {source}, {row.dist_center.iat[0]:.1f} км до Байтерека.")

    if asking > 0:
        diff = 100 * (asking / fair - 1)
        if lo <= asking <= hi:
            st.info(f"Цена в объявлении {diff:+.0f}% к оценке: в обычном диапазоне.")
        elif asking > hi:
            st.warning(f"Дороже оценки на {diff:.0f}%, выше обычного диапазона. Стоит выяснить, за что наценка.")
        else:
            st.success(f"Дешевле оценки на {-diff:.0f}%, ниже обычного диапазона. "
                       "Проверьте состояние, документы (залог, переуступка) и срок сдачи.")

    st.subheader("Почему такая цена")
    contrib = grouped_shap(b["model"], row).iloc[0]
    effect = (np.exp(contrib) - 1) * 100  # вклад в цену за м², % к средней квартире выборки
    effect = effect[effect.abs() >= 1].sort_values(key=abs, ascending=False).head(7)
    if effect.empty:
        st.write("Все параметры близки к средним по выборке.")
    else:
        chart = pd.DataFrame({"признак": effect.index.map(NAMES), "вклад, %": effect.values.round(1)})
        st.bar_chart(chart, x="признак", y="вклад, %", horizontal=True, sort=False)
        st.caption("На сколько процентов каждый параметр поднимает или опускает цену за м² "
                   "относительно средней квартиры в выборке (SHAP).")

    st.map(pd.DataFrame({"lat": [point[0], CENTER[0]], "lon": [point[1], CENTER[1]],
                         "color": ["#2a6fdb", "#d62728"], "size": [120, 80]}),
           color="color", size="size", zoom=11)
