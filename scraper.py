"""
Zameen.com web scraper: Islamabad property listings -> CSV
==========================================================
AIC354 Machine Learning Fundamentals Lab, Terminal Project (Task 1: Data Collection)
M. Nafay Anjum

What it does
------------
1. Opens the Zameen.com search result pages for homes for sale in Islamabad
   (https://www.zameen.com/Homes/Islamabad-3-<page>.html), page after page.
2. Every Zameen page embeds its data as JSON (`window.state = {...}`). From each
   search page it reads the 25 listings: price, area, city, location, property type,
   bedrooms, bathrooms and map coordinates.
3. It opens every listing's own page and reads the details block: built-in year,
   parking spaces, servant quarters, store rooms, kitchens, drawing room, dining room
   and floors.
4. It writes one row per listing to a CSV file as it goes.

Two engines
-----------
* `--engine browser` (default): drives a normal, visible Google Chrome window with
  Playwright, at a human browsing pace. Since December 2026 Zameen answers plain
  scripts with a Cloudflare "Security check" (HTTP 503), so this is the engine that
  works. If a check ever appears, the scraper pauses and you complete it yourself in
  the window. Nothing is hidden or faked.
* `--engine requests`: plain Requests + BeautifulSoup, much faster, for when the site
  allows scripted access.

Automation features
-------------------
Command-line options, automatic pagination, resume after a stop (listings already in
the CSV are skipped), automatic retries with back-off, random polite delays, duplicate
skipping, a progress log on screen and in scraper.log, and a pause for manual checks.

Usage
-----
    pip install playwright requests beautifulsoup4
    python scraper.py                                # 700 listings -> data/zameen_islamabad_raw.csv
    python scraper.py --max 50 --out data/test.csv   # quick test
    python scraper.py --no-details                   # search pages only (fast, fewer columns)
    python scraper.py --engine requests              # without a browser
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
import time

BASE = "https://www.zameen.com"
CITY = "Islamabad"
CITY_ID = 3                  # Islamabad's id on zameen.com
SQFT_PER_MARLA = 225         # Zameen's marla
SQM_PER_MARLA = 20.9032      # 225 sq ft in m² (Zameen stores areas in m²)

# Fields on a listing's page -> CSV column. Numbers keep their value; yes/no items become 1/0.
NUMERIC_DETAILS = {
    "built-in-year": "built_in_year",
    "parking-spaces": "parking_spaces",
    "servant-quarters": "servant_quarters",
    "store-rooms": "store_rooms",
    "kitchens": "kitchens",
    "floors": "floors",
}
YES_NO_DETAILS = {
    "drawing-room": "drawing_room",
    "dining-room": "dining_room",
}

COLUMNS = [
    "listing_id", "url", "title", "price", "price_text", "area_marla", "area_text",
    "city", "location", "sub_location", "property_type", "purpose",
    "bedrooms", "bathrooms",
    *NUMERIC_DETAILS.values(), *YES_NO_DETAILS.values(),
    "latitude", "longitude", "added_on",
]

CHECK_TITLES = ("security check", "just a moment", "attention required")

log = logging.getLogger("zameen")


# --------------------------------------------------------------------------- #
# Parsing (shared by both engines)
# --------------------------------------------------------------------------- #
def to_number(value):
    """'3 ' -> 3, '' -> None, '2,000' -> 2000."""
    if value is None:
        return None
    m = re.search(r"\d+(\.\d+)?", str(value).replace(",", ""))
    if not m:
        return None
    num = float(m.group())
    return int(num) if num.is_integer() else num


def format_price(pkr):
    """109500000 -> '10.95 Crore' (the way Zameen shows prices)."""
    if not pkr:
        return ""
    if pkr >= 1e7:
        return f"{pkr / 1e7:.2f} Crore"
    if pkr >= 1e5:
        return f"{pkr / 1e5:.2f} Lakh"
    return f"{pkr:,.0f}"


def format_area(marla):
    if not marla:
        return ""
    return f"{marla / 20:g} Kanal" if marla >= 20 else f"{marla:g} Marla"


def parse_hit(hit):
    """One listing from a search page's JSON -> a CSV row (without details)."""
    locs = [loc.get("name") for loc in hit.get("location") or []]
    cats = [c.get("nameSingular") or c.get("name") for c in hit.get("category") or []]
    geo = hit.get("geography") or {}
    marla = round(hit["area"] / SQM_PER_MARLA, 2) if hit.get("area") else None
    return {
        "listing_id": hit.get("externalID"),
        "url": f"{BASE}/Property/{hit.get('slug')}.html",
        "title": (hit.get("title") or "").strip(),
        "price": hit.get("price"),
        "price_text": format_price(hit.get("price")),
        "area_marla": marla,
        "area_text": format_area(marla),
        "city": locs[2] if len(locs) > 2 else CITY,
        "location": locs[3] if len(locs) > 3 else None,
        "sub_location": locs[-1] if len(locs) > 4 else None,
        "property_type": cats[-1] if cats else None,
        "purpose": hit.get("purpose"),
        "bedrooms": hit.get("rooms"),
        "bathrooms": hit.get("baths"),
        "latitude": geo.get("lat"),
        "longitude": geo.get("lng"),
        "added_on": time.strftime("%Y-%m-%d", time.gmtime(hit["createdAt"])) if hit.get("createdAt") else None,
    }


def parse_details(pairs):
    """[(slug, value), ...] from a listing's page -> detail columns."""
    out = {col: None for col in NUMERIC_DETAILS.values()}
    out.update({col: 0 for col in YES_NO_DETAILS.values()})
    for slug, value in pairs:
        if slug in NUMERIC_DETAILS:
            out[NUMERIC_DETAILS[slug]] = to_number(value)
        elif slug in YES_NO_DETAILS:
            out[YES_NO_DETAILS[slug]] = 1
        elif slug in ("bedrooms", "bathrooms"):
            out["_" + slug] = to_number(value)
    return out


def details_from_state(state):
    data = (state or {}).get("property", {}).get("data") or {}
    return [(a.get("slug"), a.get("value")) for g in data.get("amenities") or [] for a in g.get("amenities") or []]


def merge(row, details):
    for k in ("bedrooms", "bathrooms"):
        if not row.get(k) and details.get("_" + k):
            row[k] = details["_" + k]
    row.update({k: v for k, v in details.items() if not k.startswith("_")})
    return row


def search_url(page):
    return f"{BASE}/{CATEGORY}/{CITY}-{CITY_ID}-{page}.html"


CATEGORY = "Homes"   # houses, flats, portions, farm houses ... (set by --category)


# --------------------------------------------------------------------------- #
# Engine 1: real browser (Playwright)
# --------------------------------------------------------------------------- #
HITS_JS = """() => {
  const hits = window.state?.algolia?.content?.hits;
  if (!hits) return null;
  return hits.map(h => ({externalID: h.externalID, slug: h.slug, title: h.title, price: h.price,
    area: h.area, rooms: h.rooms, baths: h.baths, purpose: h.purpose, createdAt: h.createdAt,
    geography: h.geography, location: (h.location || []).map(l => ({name: l.name})),
    category: (h.category || []).map(c => ({name: c.name, nameSingular: c.nameSingular}))}));
}"""
DETAILS_JS = """() => (window.state?.property?.data?.amenities || [])
  .flatMap(g => (g.amenities || []).map(a => [a.slug, a.value ?? null]))"""


class BrowserEngine:
    def __init__(self, args):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        launch = {"headless": False} if args.bundled else {"headless": False, "channel": "chrome"}
        self.browser = self._pw.chromium.launch(**launch)
        self.page = self.browser.new_page()

    def _open(self, url, ready_js):
        for attempt in range(1, 4):
            try:
                self.page.goto(url, wait_until="domcontentloaded", timeout=60_000)
                title = (self.page.title() or "").lower()
                if any(t in title for t in CHECK_TITLES):
                    print("\n>>> Zameen is showing a security check in the browser window.")
                    print(">>> Please complete it there yourself, then press Enter here.")
                    input()
                self.page.wait_for_function(ready_js, timeout=30_000)
                return True
            except Exception as e:  # timeouts, network errors
                log.warning("Could not load %s (attempt %d): %s", url, attempt, str(e).splitlines()[0])
                time.sleep(2 ** attempt)
        return False

    def search_hits(self, page_no):
        if not self._open(search_url(page_no), "() => !!window.state?.algolia"):
            return None
        return self.page.evaluate(HITS_JS)

    def details(self, url):
        if not self._open(url, "() => !!window.state?.property?.data"):
            return None
        return self.page.evaluate(DETAILS_JS)

    def close(self):
        self.browser.close()
        self._pw.stop()


# --------------------------------------------------------------------------- #
# Engine 2: Requests + BeautifulSoup
# --------------------------------------------------------------------------- #
class RequestsEngine:
    HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
               "Accept-Language": "en-US,en;q=0.9"}

    def __init__(self, args):
        import requests
        self.session = requests.Session()

    def _state(self, url):
        from bs4 import BeautifulSoup
        for attempt in range(1, 5):
            try:
                r = self.session.get(url, headers=self.HEADERS, timeout=30)
                if r.status_code == 200:
                    for script in BeautifulSoup(r.text, "html.parser").find_all("script"):
                        text = script.string or ""
                        i = text.find("window.state = ")
                        if i != -1:
                            return json.JSONDecoder().raw_decode(text[text.index("{", i):])[0]
                    return None
                log.warning("HTTP %s for %s (attempt %d)", r.status_code, url, attempt)
            except Exception as e:
                log.warning("Network error for %s (attempt %d): %s", url, attempt, e)
            time.sleep(2 ** attempt + random.random())
        return None

    def search_hits(self, page_no):
        state = self._state(search_url(page_no))
        return ((state or {}).get("algolia", {}).get("content", {}) or {}).get("hits")

    def details(self, url):
        state = self._state(url)
        return details_from_state(state) if state else None

    def close(self):
        self.session.close()


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def load_done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["listing_id"] for row in csv.DictReader(f)}


def scrape(args):
    global CATEGORY
    CATEGORY = args.category
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = load_done_ids(args.out)
    if done:
        log.info("Resuming: %d listings already in %s", len(done), args.out)
    new_file = not os.path.exists(args.out)
    total, t0 = len(done), time.time()

    engine = BrowserEngine(args) if args.engine == "browser" else RequestsEngine(args)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        try:
            page_no = args.start_page
            while total < args.max and page_no < args.start_page + args.max_pages:
                log.info("Search page %d: %s", page_no, search_url(page_no))
                hits = engine.search_hits(page_no)
                if not hits:
                    log.info("No listings on page %d, stopping.", page_no)
                    break
                for hit in hits:
                    row = parse_hit(hit)
                    if str(row["listing_id"]) in done or total >= args.max:
                        continue
                    if args.details:
                        time.sleep(random.uniform(args.min_delay, args.max_delay))
                        pairs = engine.details(row["url"])
                        if pairs is not None:
                            merge(row, parse_details(pairs))
                    writer.writerow(row)
                    f.flush()
                    done.add(str(row["listing_id"]))
                    total += 1
                    log.info("[%d/%d] %s | %s | %s beds | %s | %s", total, args.max, row["price_text"],
                             row["area_text"], row["bedrooms"], row["property_type"], row["location"])
                page_no += 1
                time.sleep(random.uniform(args.min_delay, args.max_delay))
        except KeyboardInterrupt:
            log.info("Stopped by user. Run the same command again to resume.")
        finally:
            engine.close()
    log.info("Done. %d listings in %s after %.0f s", total, args.out, time.time() - t0)
    return total


def main(argv=None):
    p = argparse.ArgumentParser(description="Scrape Zameen.com Islamabad listings to CSV")
    p.add_argument("--max", type=int, default=700, help="number of listings (default 700)")
    p.add_argument("--out", default=os.path.join("data", "zameen_islamabad_raw.csv"))
    p.add_argument("--engine", choices=["browser", "requests"], default="browser")
    p.add_argument("--category", default="Homes", help="Homes (default) or Houses_Property, Flats_Apartments")
    p.add_argument("--no-details", dest="details", action="store_false",
                   help="skip the listing pages (faster, but no built year, parking, rooms ...)")
    p.add_argument("--start-page", type=int, default=1)
    p.add_argument("--max-pages", type=int, default=60)
    p.add_argument("--min-delay", type=float, default=2.0, help="seconds to wait between pages (random)")
    p.add_argument("--max-delay", type=float, default=4.0)
    p.add_argument("--bundled", action="store_true", help="use Playwright's Chromium instead of Google Chrome")
    args, _ = p.parse_known_args(argv)   # ignores the extra flag Jupyter/Colab adds

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler("scraper.log", encoding="utf-8")], force=True)
    return scrape(args)


if __name__ == "__main__":
    main()
