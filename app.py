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
from listing_text import parse_listing  # noqa: E402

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
# поля формы: ключ -> (значение по умолчанию, мин, макс)
NUMBERS = {"area": (60.0, 18.0, 250.0), "rooms": (2, 1, 6), "floor": (5, 1, 40),
           "floors_total": (12, 1, 40), "year": (2020, 1960, 2028), "ceiling": (3.0, 2.2, 5.0),
           "asking": (0.0, 0.0, 1000.0)}
LABELS = {"area": "площадь", "rooms": "комнаты", "floor": "этаж", "floors_total": "этажность",
          "year": "год", "ceiling": "потолки", "district": "район", "house_type": "тип дома",
          "complex": "ЖК", "condition": "состояние", "furniture": "мебель", "bathroom": "санузел",
          "asking": "цена", "address": "адрес", "view": "вид"}

for key, (default, _, _) in NUMBERS.items():
    st.session_state.setdefault(key, default)
st.session_state.setdefault("extra_complex", [])


def options(key, first=NA):
    items = [x for x in b["options"][key] if x != NA]
    extra = st.session_state.extra_complex if key == "complex" else []
    return [first] + [x for x in extra if x not in items] + items


def fill_from_text():
    """Колбэк кнопки: разобрать вставленный текст и заполнить форму до её отрисовки."""
    found = parse_listing(st.session_state.paste)
    st.session_state.year_note = found.pop("year_from_delivery", False)
    for key, value in list(found.items()):
        if key in NUMBERS:
            _, lo, hi = NUMBERS[key]
            if not lo <= value <= hi:  # не подставляем молча границу: пусть пользователь впишет сам
                del found[key]
                continue
            value = type(NUMBERS[key][0])(value)
        if key == "complex" and value not in b["options"]["complex"]:
            st.session_state.extra_complex = [value]
        st.session_state[key] = value
    st.session_state.found = found
    st.session_state.auto = bool(found)


def nearest_district(lat, lon, k=7):
    """Район большинства из k ближайших домов выборки."""
    p = b["points"]
    dist = (np.array(p["lat"]) - lat) ** 2 + ((np.array(p["lon"]) - lon) * np.cos(np.radians(51.13))) ** 2
    near = pd.Series(np.array(p["district"])[np.argsort(dist)[:k]])
    return near.mode().iat[0]


st.title("Сколько должна стоить квартира в Астане?")
st.caption(f"Модель {b['name']}, {b['rows']} объявлений Krisha.kz, декабрь 2026. "
           "Это цены из объявлений, а не цены сделок.")

with st.expander("📋 Оценить объявление: вставьте его текст", expanded=False):
    st.write("Откройте объявление в браузере, нажмите **Ctrl+A**, затем **Ctrl+C** и вставьте сюда. "
             "Поля заполнятся сами, и сразу появится оценка. Ссылку демо не открывает: "
             "сайт объявлений защищён от автоматического скачивания.")
    st.text_area("Текст объявления", key="paste", height=150, label_visibility="collapsed")
    st.button("Заполнить и оценить", on_click=fill_from_text, type="primary")
    if "found" in st.session_state:
        found = st.session_state.found
        if found:
            shown = [f"{LABELS[k]} {'да' if v is True else v}" for k, v in found.items() if k in LABELS]
            st.caption("Нашёл: " + "; ".join(shown) + ". Проверьте цифры, остальное заполните в форме.")
            if "year" not in found:
                st.warning("Года постройки в тексте нет. Впишите его в форме сам: год заметно влияет на оценку.")
            elif st.session_state.get("year_note"):
                st.caption("Года постройки в тексте нет, взял срок сдачи дома. Поправьте, если знаете точный год.")
        else:
            st.warning("Не нашёл в тексте параметров квартиры. Скопируйте страницу объявления целиком.")

with st.form("flat"):
    address = st.text_input("Адрес (необязательно)", key="address", placeholder="например, Кенесары 54",
                            help="Если адрес не найдётся, возьмём центр жилого комплекса или района.")
    left, right = st.columns(2)
    with left:
        district = st.selectbox("Район", options("district", AUTO), key="district")
        area = st.number_input("Площадь, м²", *NUMBERS["area"][1:], step=1.0, key="area")
        rooms = st.number_input("Комнат", *NUMBERS["rooms"][1:], key="rooms")
        floor = st.number_input("Этаж", *NUMBERS["floor"][1:], key="floor")
        floors_total = st.number_input("Этажей в доме", *NUMBERS["floors_total"][1:], key="floors_total")
        year = st.number_input("Год постройки", *NUMBERS["year"][1:], key="year")
    with right:
        complex_name = st.selectbox("Жилой комплекс", options("complex"), key="complex", accept_new_options=True,
                                    help="Нет в списке? Впишите название: оценка всё равно опирается "
                                         "в основном на адрес и параметры квартиры.")
        ceiling = st.number_input("Высота потолков, м", *NUMBERS["ceiling"][1:], step=0.1, key="ceiling")
        house_type = st.selectbox("Тип дома", options("house_type"), key="house_type")
        condition = st.selectbox("Состояние", options("condition"), key="condition")
        furniture = st.selectbox("Мебель", options("furniture"), key="furniture")
        bathroom = st.selectbox("Санузел", options("bathroom"), key="bathroom")
    view = st.checkbox("Вид на набережную или панорамный вид", key="view")
    asking = st.number_input("Цена в объявлении, млн ₸ (необязательно)", *NUMBERS["asking"][1:], step=0.5,
                             key="asking")
    submitted = st.form_submit_button("Оценить", type="primary")

submitted = submitted or st.session_state.pop("auto", False)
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
    if complex_name != NA and complex_name not in b["options"]["complex"]:
        st.info(f"ЖК «{complex_name}» нет в обучающих данных. Модель оценит квартиру по адресу и параметрам.")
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
