"""Быстрые проверки: разбор карточки, признаки, итоговая модель. Запуск: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import CAT, CENTER, NUM, add_basic, km  # noqa: E402
from parse import parse_card  # noqa: E402

CARD = """
<div class="a-card" data-id="123">
  <a class="a-card__title">2-комнатная квартира · 64.5 м² · 7/12 этаж</a>
  <div class="a-card__subtitle">Есильский р-н, Кабанбай батыра 40</div>
  <div class="a-card__price">31 500 000 ₸</div>
  <div class="a-card__text-preview">жил. комплекс Highvill, монолитный дом, 2019 г.п.,
    состояние: свежий ремонт, потолки 3м., санузел раздельный, меблирована частично, Вид на набережную</div>
</div>"""


def test_parse_card():
    row = parse_card(BeautifulSoup(CARD, "html.parser").div)
    assert row["price"] == "31500000"
    assert (row["rooms"], row["area"], row["floor"], row["floors_total"]) == ("2", "64.5", "7", "12")
    assert row["district"] == "Есильский р-н" and row["address"] == "Кабанбай батыра 40"
    assert row["complex"] == "Highvill" and row["year"] == "2019" and row["ceiling"] == "3"
    assert row["house_type"] == "монолитный"


def test_price_from_is_skipped():
    html = CARD.replace("31 500 000 ₸", "от 25 000 000 ₸")
    assert parse_card(BeautifulSoup(html, "html.parser").div)["price"] == ""


def test_distance():
    assert km(*CENTER, *CENTER) == pytest.approx(0)
    # 0.1° широты около 11.1 км
    assert km(CENTER[0], CENTER[1], CENTER[0] + 0.1, CENTER[1]) == pytest.approx(11.12, abs=0.05)


def test_add_basic():
    d = add_basic(pd.DataFrame([{"area": 50, "rooms": 2, "floor": 9, "floors_total": 9, "year": 2020,
                                 "ceiling": 27, "lat": CENTER[0], "lon": CENTER[1], "view": 0, "urgent": 0,
                                 "district": "Нура", "house_type": None, "complex": None, "condition": None,
                                 "furniture": None, "bathroom": None}]))
    assert d.last_floor.iat[0] == 1 and d.first_floor.iat[0] == 0
    assert np.isnan(d.ceiling.iat[0])  # 27 м — опечатка, а не потолок
    assert d.complex.iat[0] == "не указано"


@pytest.mark.skipif(not (ROOT / "models" / "model.joblib").exists(), reason="нет обученной модели")
def test_model_is_sane():
    import joblib
    b = joblib.load(ROOT / "models" / "model.joblib")
    base = {"rooms": 2, "floor": 5, "floors_total": 12, "year": 2020, "ceiling": 3.0, "view": 0, "urgent": 0,
            "district": "Есильский", "house_type": "монолитный", "complex": "не указано",
            "condition": "свежий ремонт", "furniture": "не указано", "bathroom": "не указано"}
    rows = [{**base, "area": a, "lat": CENTER[0], "lon": CENTER[1]} for a in (40, 60, 90)]
    X = add_basic(pd.DataFrame(rows))[NUM + CAT]
    per_m2 = np.exp(b["model"].predict(X))
    assert ((per_m2 > 200_000) & (per_m2 < 2_000_000)).all()
    assert (per_m2 * X.area).is_monotonic_increasing  # больше площадь — дороже квартира
    lo, hi = b["interval80"]
    assert lo < 1 < hi


def test_parse_listing_page_text():
    from listing_text import parse_listing
    page = """Продажа 3-комнатной квартиры
    48 500 000 〒
    Город
    Астана, Есильский р-н
    Тип дома
    монолитный дом
    Жилой комплекс
    Балауса
    Год постройки
    2016
    Этаж
    7 из 12
    Площадь, м²
    86.5 м²
    Состояние квартиры
    свежий ремонт
    Санузел
    раздельный
    Потолки
    3 м
    Квартира меблирована
    полностью
    Цена за м²  560 694 〒"""
    got = parse_listing(page)
    assert got["rooms"] == 3 and got["area"] == 86.5
    assert (got["floor"], got["floors_total"], got["year"]) == (7, 12, 2016)
    assert got["district"] == "Есильский" and got["house_type"] == "монолитный"
    assert got["complex"] == "Балауса" and got["condition"] == "свежий ремонт"
    assert got["bathroom"] == "раздельный" and got["ceiling"] == 3
    assert got["asking"] == 48.5  # а не цена за м²


def test_parse_listing_empty():
    from listing_text import parse_listing
    assert parse_listing("какой-то посторонний текст") == {}


def test_parse_listing_area_not_kitchen_and_year_priority():
    text = ("1-комнатная квартира, 27 м², 5/9 этаж, Кенесары 54\nПлощадь кухни 9 м²\n"
            "Срок сдачи 2018\nГод постройки 2019\nКвартира 95, 2 м² в описании")
    from listing_text import parse_listing
    p = parse_listing(text)
    assert p["area"] == 27 and p["year"] == 2019 and "year_from_delivery" not in p
    p = parse_listing("Площадь кухни 9 м²\nОбщая площадь 40, 6 м²\nСрок сдачи: 4 кв. 2021")
    assert p["area"] == 40.6 and p["year"] == 2021 and p["year_from_delivery"]
    assert "year" not in parse_listing("Квартира сдана в аренду до 2027 года, тел 8 701 2027")
