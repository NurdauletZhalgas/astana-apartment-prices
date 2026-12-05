"""Разбор текста объявления, скопированного со страницы (Ctrl+A, Ctrl+C), в поля формы демо.

Сайт объявлений защищён от автоматического сбора, поэтому страницу по ссылке демо не скачивает:
текст копирует сам пользователь из своего браузера. Разбор терпим к формату: ищет и заголовок
вида «2-комнатная квартира · 64.5 м² · 7/12 этаж», и пары «Этаж 7 из 12», «Год постройки 2019».
"""
import re

DISTRICTS = ["Есильский", "Нура", "Сарайшык", "Алматы", "Сарыарка", "Байконур"]
SEP = r"[\s:\-–—]*"  # между названием поля и значением: пробел, перенос строки, табуляция, двоеточие


def _num(s):
    return float(s.replace(",", ".").replace(" ", ""))


def _find(pattern, text, flags=re.I):
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


def parse_listing(raw):
    """Возвращает словарь только с теми полями, которые удалось найти."""
    t = raw.replace("\xa0", " ").replace("\u202f", " ")
    t = re.sub(r"(\d), (\d{1,2})\s*(\u043c\u00b2|\u043c2|\u043a\u0432)", r"\1.\2 \3", t, flags=re.I)  # \u00ab95, 2 \u043c\u00b2\u00bb \u2192 \u00ab95.2 \u043c\u00b2\u00bb
    low = t.lower()
    out = {}

    if m := re.search(r"(\d)\s*-?\s*комн", t, re.I):
        out["rooms"] = int(m.group(1))
    # общая площадь: заголовок «квартира, 27 м²» → «Общая площадь / Площадь, м² 27» → первое «N м²»
    # не у кухни и не жилая (раньше бралась «площадь кухни 9 м²»)
    area = (_find(r"квартир\w*\s*[,·|]?\s*(\d+(?:[.,]\d+)?)\s*м", t)
            or _find(r"(?<!кухни )(?<!жилая )(?:общая |жалпы )?(?:площадь|ауданы)(?!\s*кухн)(?:,\s*м²)?" + SEP + r"(\d+(?:[.,]\d+)?)", t)
            or _find(r"(?<!кухни )(?<!кухня )(\d+(?:[.,]\d+)?)\s*м²", t))
    if area:
        out["area"] = _num(area)
    if m := re.search(r"этаж" + SEP + r"(\d+)\s*из\s*(\d+)", t, re.I) or re.search(r"(\d+)\s*/\s*(\d+)\s*этаж", t, re.I):
        out["floor"], out["floors_total"] = int(m.group(1)), int(m.group(2))
    # год: «Год постройки» важнее «г.п.»; срок сдачи — только если года постройки нет вовсе
    if year := _find(r"год постройки" + SEP + r"(\d{4})", t) or _find(r"(\d{4})\s*г\.\s*п\.", t):
        out["year"] = int(year)
    elif year := _find(r"(?:срок сдачи|сдан\w* в эксплуатацию(?: в)?)" + SEP + r"(?:\d\s*кв\w*\.?\s*)?(\d{4})", t):
        out["year"] = int(year)
        out["year_from_delivery"] = True
    if not 1950 <= out.get("year", 2000) <= 2030:  # «2027» из телефона или цены — не год
        out.pop("year"), out.pop("year_from_delivery", None)
    if ceiling := _find(r"потолк\w*" + SEP + r"(\d+(?:[.,]\d+)?)\s*м", t):
        value = _num(ceiling)
        out["ceiling"] = value / 100 if value > 10 else value  # «270 см» или «2.7 м»

    for name in DISTRICTS:
        if re.search(rf"{name}\w*\s*р-н|р-н\s*{name}|{name}\w* район", t, re.I):
            out["district"] = name
            break
    if m := re.search(r"(монолитн|кирпичн|панельн)\w*", low):
        out["house_type"] = m.group(1) + "ый"
    if cx := _find(r"(?:жилой комплекс|жил\. комплекс|жк)" + SEP + r"[«\"]?([^\n,«»\"]{2,40})", t):
        out["complex"] = re.sub(r"\s+", " ", cx).strip(" .»\"")

    for value in ["свежий ремонт", "не новый", "черновая отделка", "требует ремонта", "свободная планировка"]:
        if value in low:
            out["condition"] = value
            break
    if re.search(r"меблирована\W*(?:\w+\W+){0,2}полностью|полностью меблир", low):
        out["furniture"] = "меблирована полностью"
    elif re.search(r"меблирована\W*частично|частично меблир", low):
        out["furniture"] = "меблирована частично"
    elif "без мебели" in low:
        out["furniture"] = "без мебели"
    if re.search(r"2 с/у и более|2 санузла", low):
        out["bathroom"] = "2 с/у и более"
    elif m := re.search(r"санузел" + SEP + r"(раздельный|совмещенный|совмещённый)", low):
        out["bathroom"] = m.group(1).replace("ё", "е")

    # цена: самое большое число с ₸ / 〒 / тг (цена за м² меньше цены квартиры)
    prices = [_num(p) for p in re.findall(r"(\d{1,3}(?:[ .]\d{3}){2,})\s*(?:₸|〒|тг|тенге)", t, re.I)]
    if prices:
        out["asking"] = max(prices) / 1e6
    if any(w in low for w in ["вид на набережн", "видом на набережн", "панорамн"]):
        out["view"] = True
    # адрес: «улица номер» после названия района или в заголовке после «этаж,»
    addr = _find(r"р-н\s*,\s*([^\n]{3,60})", t) or _find(r"этаж\s*,\s*([^\n,]{3,60})", t)
    if addr:
        out["address"] = addr.split("—")[0].strip(" ,")
    return out
