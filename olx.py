"""OLX.uz dan yengil avtomobil e'lonlarini yig'ib, data/raw/olx_raw.csv ga yozadi.

OLX sahifasi ma'lumotni JSON API orqali oladi (/api/v1/offers/), biz ham shundan foydalanamiz:
bitta so'rov 40 ta e'lonni barcha parametrlari bilan qaytaradi, HTML parse kerak emas.

Muammo: API bitta qidiruv uchun ko'pi bilan 1000 ta e'lon beradi.
Yechim: narxni oraliqlarga bo'lamiz. Oraliqda 1000 dan ko'p e'lon bo'lsa, uni yana ikkiga bo'lamiz.

Ishga tushirish:  python olx_scraper.py
To'xtatib, qayta ishga tushirsangiz, oldin saqlangan e'lonlar qayta yozilmaydi.
"""
import csv
import os
import random
import time

import requests

API = "https://www.olx.uz/api/v1/offers/"
CATEGORY = 108                     # Transport -> Yengil avtomobillar
LIMIT = 40                         # bitta so'rovdagi e'lonlar soni
CAP = 1000                         # API bitta qidiruvda beradigan maksimum
OUT = os.path.join(os.path.dirname(__file__), "data", "raw", "olx_raw.csv")

# OLX parametr kaliti -> CSV ustun nomi
PARAMS = {
    "model": "model",
    "motor_year": "year",
    "motor_mileage": "mileage",
    "motor_engine_size": "engine",
    "fuel_type": "fuel",
    "transmission_type": "transmission",
    "car_body": "body",
    "color": "color",
    "condition": "condition",
    "owners": "owners",
}
COLUMNS = ["ad_id", "url", "title", "category_id", "price", "currency", "price_uzs",
           "negotiable", *PARAMS.values(), "city", "region", "created_time", "description"]

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (portfolio project)"})
WAITS = [60, 5 * 60, 15 * 60, 30 * 60]


def fetch(offset, price_from, price_to):
    params = {
        "offset": offset, "limit": LIMIT, "category_id": CATEGORY,
        "filter_float_price:from": price_from, "filter_float_price:to": price_to,
    }
    for wait in WAITS + [None]:
        try:
            r = session.get(API, params=params, timeout=20)
            if r.status_code in (403, 429, 503):
                raise requests.HTTPError(f"status {r.status_code}")
            r.raise_for_status()
            time.sleep(random.uniform(3, 6))
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if wait is None:
                break
            print(f"  sayt javob bermadi ({e.__class__.__name__}), {wait // 60} daqiqa kutaman...")
            time.sleep(wait)
    raise RuntimeError("OLX javob bermayapti, keyinroq qayta ishga tushiring.")


def to_row(o):
    row = {
        "ad_id": o["id"],
        "url": o["url"],
        "title": o["title"],
        "category_id": o["category"]["id"],
        "created_time": o.get("created_time"),
        "description": " ".join((o.get("description") or "").replace("<br />", " ").split()),
        "city": (o.get("location", {}).get("city") or {}).get("name"),
        "region": (o.get("location", {}).get("region") or {}).get("name"),
    }
    for p in o.get("params", []):
        v = p.get("value") or {}
        if p["key"] == "price":
            row["price"] = v.get("value")
            row["currency"] = v.get("currency")          # UYE = dollar, UZS = so'm
            row["price_uzs"] = v.get("converted_value") or (v.get("value") if v.get("currency") == "UZS" else None)
            row["negotiable"] = v.get("negotiable")
        elif p["key"] in PARAMS:
            row[PARAMS[p["key"]]] = v.get("label", "").strip()
    return row


def already_saved():
    if not os.path.exists(OUT):
        return set()
    with open(OUT, encoding="utf-8") as f:
        return {r["ad_id"] for r in csv.DictReader(f)}


def scrape_range(lo, hi, writer, seen, f):
    """[lo, hi] narx oralig'idagi e'lonlarni yig'adi, 1000 dan ko'p bo'lsa ikkiga bo'ladi."""
    first = fetch(0, lo, hi)
    total = first.get("metadata", {}).get("visible_total_count", 0)
    if total >= CAP and hi - lo > 1:
        mid = (lo + hi) // 2
        print(f"  {lo:,}-{hi:,}: {total}+ ta e'lon, ikkiga bo'lyapman")
        scrape_range(lo, mid, writer, seen, f)
        scrape_range(mid + 1, hi, writer, seen, f)
        return

    added, data, offset = 0, first, 0
    while True:
        for o in data.get("data", []):
            if str(o["id"]) not in seen:
                seen.add(str(o["id"]))
                writer.writerow(to_row(o))
                added += 1
        offset += LIMIT
        if offset >= min(total, CAP) or not data.get("data"):
            break
        data = fetch(offset, lo, hi)
    f.flush()
    print(f"{lo:,}-{hi:,}: {total} ta e'lon, +{added} yangi, jami {len(seen)}")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = already_saved()
    print(f"Oldin saqlangan: {len(seen)} ta e'lon")
    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        # Narx filtri so'mda ishlaydi (dollardagi e'lonlar ham so'mga o'girib solishtiriladi):
        # 0 dan 10 mlrd so'mgacha.
        scrape_range(0, 10_000_000_000, writer, seen, f)


if __name__ == "__main__":
    main()
