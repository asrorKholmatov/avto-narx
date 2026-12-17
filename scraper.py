"""Collects car listings from avtoelon.uz and writes them to data/raw/cars_raw.csv.

Run:  python scraper.py            (pages 1-200)
      python scraper.py 1 5        (pages 1-5 only, for testing)
If you stop and restart it, listings that were already collected are skipped.
"""
import csv
import os
import random
import sys
import time

import requests
from bs4 import BeautifulSoup

BASE = "https://avtoelon.uz"
OUT = os.path.join(os.path.dirname(__file__), "data", "raw", "cars_raw.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (portfolio project)"}

# Russian field name on the site -> CSV column name
LABELS = {
    "Город": "city",
    "Год": "year",
    "Объем двигателя, л": "engine",      # e.g. "1.5 (Бензин)"
    "Кузов": "body",
    "Пробег": "mileage",
    "Коробка передач": "transmission",
    "Цвет": "color",
    "Состояние краски": "paint",
    "Привод": "drive",
    "Торг есть": "bargain",
}
COLUMNS = ["ad_id", "url", "brand", "model", "price", *LABELS.values(), "description"]

session = requests.Session()
session.headers.update(HEADERS)


WAITS = [60, 5 * 60, 15 * 60, 30 * 60]          # if blocked: wait 1, 5, 15, 30 minutes


def get(url):
    for attempt, wait in enumerate(WAITS + [None]):
        try:
            r = session.get(url, timeout=20)
            if r.status_code in (403, 429, 503):  # the site asks us to slow down
                raise requests.HTTPError(f"status {r.status_code}")
            r.raise_for_status()
            time.sleep(random.uniform(3, 6))      # avoid overloading the site
            return BeautifulSoup(r.text, "html.parser")
        except requests.RequestException as e:
            if wait is None:
                break
            print(f"  no response from the site ({e.__class__.__name__}), waiting {wait // 60} min...")
            time.sleep(wait)
    raise RuntimeError(f"failed to open: {url}")


def text(soup, selector):
    el = soup.select_one(selector)
    return el.get_text(" ", strip=True) if el else ""


def ad_links(page):
    soup = get(f"{BASE}/avto/?page={page}")
    hrefs = {a["href"].split("?")[0] for a in soup.select('a[href*="/a/show/"]')}
    return [BASE + h if h.startswith("/") else h for h in hrefs]


def parse_ad(url):
    soup = get(url)
    row = {
        "ad_id": url.rstrip("/").split("/")[-1],
        "url": url,
        "brand": text(soup, 'h1 [itemprop="brand"]'),
        "model": text(soup, 'h1 [itemprop="name"]'),
        "price": text(soup, ".a-price__text"),   # raw, e.g. "11 500 y.e." or "~833 y.e."
        "description": text(soup, ".description-text"),
    }
    for dt in soup.select("dl.description-params dt"):
        col = LABELS.get(dt.get_text(strip=True))
        dd = dt.find_next_sibling("dd")
        if col and dd:
            row[col] = dd.get_text(" ", strip=True)
    return row


def already_saved():
    if not os.path.exists(OUT):
        return set()
    with open(OUT, encoding="utf-8") as f:
        return {r["ad_id"] for r in csv.DictReader(f)}


def main(first=1, last=200):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = already_saved()
    print(f"Already saved: {len(seen)} listings")
    new_file = not os.path.exists(OUT)

    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()

        for page in range(first, last + 1):
            if page > first and page % 5 == 0:   # short pause every 5 pages
                time.sleep(random.uniform(30, 60))
            try:
                links = ad_links(page)
            except RuntimeError as e:
                print(f"{e}\nThe site seems to be blocking us. Resume later with:"
                      f"  python scraper.py {page} {last}")
                break
            if not links:                         # no more listings -> stop
                print(f"Page {page} is empty, done.")
                break
            added = 0
            for link in links:
                ad_id = link.rstrip("/").split("/")[-1]
                if ad_id in seen:
                    continue
                seen.add(ad_id)
                try:
                    w.writerow(parse_ad(link))
                    added += 1
                except RuntimeError as e:         # still failing after ~50 minutes of waiting
                    print(f"{e}\nThe site seems to be blocking us. Resume later with:"
                          f"  python scraper.py {page} {last}")
                    return
                except Exception as e:            # if the page layout is different
                    print("  error:", link, e)
            f.flush()                             # write to disk after every page
            print(f"page {page}: +{added}, {len(seen)} total")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:3]]
    main(*args)
