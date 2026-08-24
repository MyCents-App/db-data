#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Big C (bigc.co.th) product scraper for MyCents.

Big C Online is fully server-side rendered (Next.js), so plain requests + bs4
works. It's the richest source of the set — each product tile gives:
  * name_th   — the anchor text (Thai)
  * name_en   — derived from the English slug in /product/<slug>.<id>
  * barcode   — 13-digit EAN in the product image URL
  * product_id, price, url

USAGE
    pip install requests beautifulsoup4
    python scrape_bigc.py --discover --max-pages 80        # full sweep
    python scrape_bigc.py --categories beverages snacks-desserts --max-pages 5

Output: bigc_products.json + .csv

Category slugs are the last path part of /category/<slug> (e.g. beverages, water,
tea, snacks-desserts, household-essentials). --discover harvests them from the
homepage + each category's subcategory links.
"""
import argparse, csv, json, re, sys, time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

BASE = "https://www.bigc.co.th"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"),
    "Accept-Language": "th,en;q=0.9",
}
PROD_RE   = re.compile(r"/product/(.+)\.(\d+)$")      # /product/<slug>.<id>
BARCODE_RE = re.compile(r"/(\d{8,14})[/_]")            # EAN in image URL
PRICE_RE  = re.compile(r"(\d[\d,]*\.\d{2})")

# ---- categorizer: MyCents 8 categories, "all edibles -> Food & Dining" -------
KW = {
    "Health & Wellness": ["รังนก","ซุปไก่","วิตามิน","คอลลาเจน","อาหารเสริม","ยาสีฟัน",
        "แชมพู","สบู่","ครีมอาบน้ำ","โลชั่น","เซรั่ม","กันแดด","แปรงสีฟัน","ผ้าอนามัย",
        "ผ้าอ้อม","น้ำยาบ้วนปาก","โฟมล้างหน้า"],
    "Groceries": ["ซักผ้า","ผงซักฟอก","ปรับผ้านุ่ม","น้ำยาล้างจาน","ล้างห้องน้ำ",
        "ทำความสะอาด","ทิชชู","กระดาษชำระ","กระดาษเช็ด","ปรับอากาศ","ถุงขยะ","น้ำยาถูพื้น"],
    "Shopping": ["หม้อ","กระทะ","เตา","ตู้เย็น","ไมโครเวฟ","เครื่องปั่น","กาต้มน้ำ",
        "พัดลม","แก้ว","จาน","ช้อน","กรรไกร","เครื่องใช้ไฟฟ้า"],
}
def categorize(name_th: str) -> str:
    for cat in ("Health & Wellness", "Groceries", "Shopping"):
        if any(k in name_th for k in KW[cat]):
            return cat
    return "Food & Dining"

def en_from_slug(slug: str) -> str:
    slug = re.sub(r"-?\d{8,14}$", "", slug)           # drop trailing barcode in some slugs
    s = slug.replace("-", " ").strip()
    s = re.sub(r"\b(\d+)\s(\d+)\s(l|ml|g|kg)\b", r"\1.\2 \3", s)
    return s.title()

def parse_products(html: str):
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for a in soup.select('a[href*="/product/"]'):
        href = a.get("href", "").split("?")[0]
        m = PROD_RE.search(href)
        if not m:
            continue
        slug, pid = m.group(1), m.group(2)
        name = a.get_text(" ", strip=True)
        if not name:                      # image-only anchor; skip, text anchor has the name
            out.setdefault(pid, {})["url"] = urljoin(BASE, href)
            out[pid].setdefault("slug", slug)
            # barcode from nested img
            img = a.find("img")
            if img:
                bm = BARCODE_RE.search(img.get("src", ""))
                if bm:
                    out[pid]["barcode"] = bm.group(1)
            continue
        rec = out.setdefault(pid, {})
        rec.update({"name_th": name, "slug": slug, "url": urljoin(BASE, href)})
        # price: first N.NN in the surrounding tile
        tile = a
        for _ in range(4):
            tile = tile.parent
            if tile is None:
                break
            pm = PRICE_RE.search(tile.get_text(" ", strip=True))
            if pm:
                rec["price_thb"] = float(pm.group(1).replace(",", ""))
                break
    # finalize
    rows = {}
    for pid, r in out.items():
        if "name_th" not in r:
            continue
        rows[pid] = {
            "name_th": r["name_th"], "name_en": en_from_slug(r.get("slug", "")),
            "brand": r["name_th"].split()[0], "category": categorize(r["name_th"]),
            "price_thb": r.get("price_thb"), "barcode": r.get("barcode", ""),
            "source": "bigc", "product_id": pid, "url": r["url"],
        }
    return rows

def fetch(session, url):
    try:
        r = session.get(url, timeout=30)
        if r.status_code == 200:
            return r.text
        print(f"  ! {url} -> HTTP {r.status_code}", file=sys.stderr)
    except requests.RequestException as e:
        print(f"  ! {url} -> {e}", file=sys.stderr)
    return None

def discover(session):
    slugs = set()
    html = fetch(session, f"{BASE}/en")
    seeds = set(re.findall(r"/category/([a-z0-9\-]+)", html or ""))
    slugs |= seeds
    for s in list(seeds):                 # one level of subcategories
        h = fetch(session, f"{BASE}/category/{s}")
        slugs |= set(re.findall(r"/category/([a-z0-9\-]+)", h or ""))
        time.sleep(1.0)
    return sorted(slugs)

def scrape(session, slugs, max_pages, delay):
    products = {}
    for slug in slugs:
        for p in range(1, max_pages + 1):
            url = f"{BASE}/category/{slug}" + (f"?page={p}" if p > 1 else "")
            html = fetch(session, url)
            if not html:
                break
            found = parse_products(html)
            new = {k: v for k, v in found.items() if k not in products}
            products.update(new)
            print(f"  {slug} p{p}: +{len(new)} (total {len(products)})")
            if not new:
                break
            time.sleep(delay)
    return list(products.values())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=["beverages"])
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--max-pages", type=int, default=80)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--out", default="bigc_products.json")
    args = ap.parse_args()

    s = requests.Session(); s.headers.update(HEADERS)
    slugs = discover(s) if args.discover else args.categories
    print(f"categories: {len(slugs)}")
    rows = scrape(s, slugs, args.max_pages, args.delay)

    print(f"\nTOTAL unique products: {len(rows)}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    csv_path = args.out.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name_th","name_en","brand","category",
                                          "price_thb","barcode","source","product_id","url"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out} and {csv_path}")

if __name__ == "__main__":
    main()
