"""Разбор сохранённых вручную страниц списка Krisha.kz (data/*.html) в data/listings.csv."""
import csv
import re
from pathlib import Path

from bs4 import BeautifulSoup

DATA = Path(__file__).resolve().parents[1] / "data"
FIELDS = ["id", "price", "rooms", "area", "floor", "floors_total", "district",
          "address", "complex", "house_type", "year", "condition", "ceiling",
          "bathroom", "furniture", "seller", "date", "text"]


def clean(node):
    return " ".join(node.get_text(" ").split()) if node else ""


def grab(pattern, text):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def parse_card(card):
    title = clean(card.select_one(".a-card__title"))
    subtitle = clean(card.select_one(".a-card__subtitle"))
    preview = clean(card.select_one(".a-card__text-preview"))
    price_text = clean(card.select_one(".a-card__price"))
    district, _, address = subtitle.partition(",")
    stats = card.select(".a-card__stats-item")
    return {
        "id": card["data-id"],
        # "от ..." и цены за м² не являются ценой квартиры, их пропускаем
        "price": "" if re.search(r"от|за", price_text) else re.sub(r"\D", "", price_text),
        "rooms": grab(r"(\d+)-комнатн", title),
        "area": grab(r"([\d.]+) м²", title),
        "floor": grab(r"(\d+)(?:/\d+)? этаж", title),
        "floors_total": grab(r"\d+/(\d+) этаж", title),
        "district": district.strip() if "р-н" in district else "",
        "address": address.strip() if "р-н" in district else subtitle,
        "complex": grab(r"жил\. комплекс ([^,]+)", preview),
        "house_type": grab(r"(кирпичный|панельный|монолитный|иной) дом", preview),
        "year": grab(r"(\d{4}) г\.п\.", preview),
        "condition": grab(r"состояние: ([^,]+)", preview),
        "ceiling": grab(r"потолки ([\d.]+)\s?м", preview),
        "bathroom": grab(r"санузел (совмещенный|раздельный|2 с/у и более)", preview),
        "furniture": grab(r"(меблирована полностью|меблирована частично|без мебели)", preview),
        "seller": clean(card.select_one(".a-card__owner")),
        "date": clean(stats[1]) if len(stats) > 1 else "",
        # начало описания: нужно, чтобы найти рассрочку, доли, черновую отделку
        "text": preview,
    }


def main():
    rows, total = {}, 0
    for path in sorted(DATA.glob("*.html")):
        soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        cards = [c for c in soup.select("div.a-card[data-id]") if c.select_one(".a-card__title")]
        print(f"{len(cards):3d}  {path.name[:20]}")
        total += len(cards)
        for card in cards:
            row = parse_card(card)
            rows[row["id"]] = row
    with open(DATA / "listings.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    print(f"карточек: {total}, уникальных: {len(rows)}")
    for field in FIELDS:
        filled = sum(1 for r in rows.values() if r[field])
        print(f"{field:13s} {100 * filled / max(len(rows), 1):5.1f}%")


if __name__ == "__main__":
    main()
