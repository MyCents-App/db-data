#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
7-Eleven Thailand (ALL Online) product scraper for MyCents.

WHY THIS IS SIMPLE: www.allonline.7eleven.co.th is server-side rendered — the
product listing HTML is in the initial response. So plain requests + BeautifulSoup
works; you do NOT need Playwright / __NEXT_DATA__ parsing (unlike the Lotus's flow).

Each product on a listing page is an <a> whose href is /p/<slug>/<id>/ and whose
`title` attribute is:  "<product name> - <brand>, <page name>"
Price shows up in the same card as "฿ 265".

USAGE:
    pip install requests beautifulsoup4
    python scrape_7eleven_allonline.py --max-pages 20 --out 7eleven_products.csv

Then import the CSV/JSON into your Product DB (map to your product_db schema).

Be polite: it sleeps between requests. This is for your capstone dataset only.
"""
import argparse, csv, json, re, time, sys
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

BASE = "https://www.allonline.7eleven.co.th"

# Category listing pages that paginate with ?p=N.
# The /bestseller/eat-drink/drink/ pattern is confirmed to paginate to ~20 pages.
# Verified 2026-08-24 by probing each slug for HTTP 200 vs 404 directly against
# the live site. "/bestseller/eat-drink/snack/" and ".../dry-food/" 404 (the
# site has no dedicated snack/dry-food category outside /supermarket/) and
# were dropped; the rest below returned 200 and were added after checking the
# links surfaced on /bestseller/ and /supermarket/.
SEEDS = {
    # url path                                          -> hint for the auto-categorizer
    "/bestseller/eat-drink/drink/":                      "food",
    "/supermarket/":                                     "mixed",
    "/health/":                                          "health",
    "/beauty/":                                          "health",
    "/home-garden/":                                     "groceries",
    "/mom-kids/":                                         "mixed",
    "/books-magazine-stationery/":                       "education",
    "/home-appliances/":                                  "shopping",
    "/home-appliances/small-home-appliances/":            "shopping",
    "/home-garden/kitchen-and-equipment/":                "shopping",
    "/lifestyle-fashion/":                                "shopping",
    "/mobile-tablet/":                                    "shopping",
}

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/125.0 Safari/537.36"),
    "Accept-Language": "th,en;q=0.9",
}

# ---------------------------------------------------------------------------
# Auto-categorizer — maps a Thai product name to one of MyCents' 8 categories.
# Order matters: non-food buckets are checked first, then edibles default to
# Food & Dining (per the project rule "all edibles -> Food & Dining").
# ---------------------------------------------------------------------------
CATEGORIES = ["Food & Dining", "Groceries", "Transport", "Shopping",
              "Health & Wellness", "Bills & Utilities", "Entertainment", "Education"]

KW = {
    "Groceries": [  # non-edible household consumables
        "ซักผ้า", "ผงซักฟอก", "ปรับผ้านุ่ม", "ล้างจาน", "ล้างห้องน้ำ",
        "น้ำยาล้าง", "ปรับอากาศ", "ดักแมลง", "ยาจุดกันยุง", "ไล่ยุง",
        "กระดาษเช็ดหน้า", "กระดาษชำระ", "ทิชชู", "ทาวเวล", "ถุงขยะ",
    ],
    "Health & Wellness": [  # personal care + supplements + medical
        "ยาสีฟัน", "แชมพู", "ครีมนวด", "ครีมอาบน้ำ", "สบู่", "โลชั่น",
        "เซรั่ม", "กันแดด", "ซันสกรีน", "บ้วนปาก", "โรลออน", "แป้งเย็น",
        "แป้งหอม", "คลีนเซอร์", "ล้างหน้า", "โฟมล้าง", "ล้างจุดซ่อนเร้น",
        "วิตามิน", "คอลลาเจน", "แคปซูล", "ฟิชออย", "ไฟเบอร์", "โพรไบโอติก",
        "ซุปไก่", "รังนก", "ผ้าอ้อมผู้ใหญ่", "แผ่นรองซับ", "เอนชัวร์",
        "กลูต้า", "ถั่งเช่า", "ซิงค์", "โปรตีน",
    ],
    "Shopping": [  # durable goods, kitchenware, appliances, religious/gift
        "หม้อทอด", "หม้อหุง", "หม้อ", "กระทะ", "เตาแก๊ส", "เตาแม่เหล็ก",
        "ตู้เย็น", "ไมโครเวฟ", "เครื่องปั่น", "กาต้มน้ำ", "กระติก",
        "แก้วน้ำ", "แก้วเก็บความเย็น", "ช้อน", "ส้อม", "กรรไกร", "เขียง",
        "ธูป", "เทียน", "สังฆทาน", "กระเช้า", "ผ้าไตร", "ตักบาตร", "ไม้ขีดไฟ",
    ],
}

FOOD_HINTS = [
    "น้ำดื่ม", "น้ำแร่", "โซดา", "กาแฟ", "นม", "ชา", "เยลลี่", "ลูกอม",
    "ช็อกโกแลต", "เวเฟอร์", "ขนม", "มันฝรั่ง", "สาหร่าย", "ข้าว", "น้ำมัน",
    "น้ำตาล", "ซอส", "ซีอิ๊ว", "น้ำปลา", "ผงชูรส", "มาม่า", "บะหมี่",
    "ไส้กรอก", "โยเกิร์ต", "เค้ก", "ขนมปัง", "เครื่องดื่ม", "รส",
]

def categorize(name_th: str, page_hint: str = "mixed") -> str:
    n = name_th
    for cat in ("Groceries", "Health & Wellness", "Shopping"):
        if any(k in n for k in KW[cat]):
            return cat
    if page_hint == "groceries" and not any(k in n for k in FOOD_HINTS):
        return "Groceries"
    if page_hint == "health":
        return "Health & Wellness"
    if any(k in n for k in FOOD_HINTS) or page_hint == "food":
        return "Food & Dining"
    if page_hint == "education":
        return "Education"
    if page_hint == "shopping":
        return "Shopping"
    return "Food & Dining"  # convenience-store default; user-review loop fixes tail

# ---------------------------------------------------------------------------
PROMO_MARKERS = ("เมื่อซื้อ", "รับฟรี", "ตั้งแต่วันที่", "สะสมครบ", "แลกรับ", "คูปอง")
PID_RE = re.compile(r"/p/[^/]+/(\d+)/?")
PRICE_RE = re.compile(r"฿\s*([\d,]+)")

def parse_products(html: str, page_hint: str):
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for a in soup.select('a[href*="/p/"]'):
        href = a.get("href", "")
        m = PID_RE.search(href)
        if not m:
            continue
        pid = m.group(1)
        title = (a.get("title") or a.get_text(" ", strip=True) or "").strip()
        if not title or any(p in title for p in PROMO_MARKERS):
            continue
        # title format: "<name> - <brand>, <page name>"
        name = title.split(" - ")[0].strip()
        brand = ""
        if " - " in title:
            brand = title.split(" - ", 1)[1].split(",")[0].strip()
        if not name or any(p in name for p in PROMO_MARKERS):
            continue
        # price: look at the enclosing card text
        price = None
        card = a
        for _ in range(4):
            card = card.parent
            if card is None:
                break
            pm = PRICE_RE.search(card.get_text(" ", strip=True))
            if pm:
                price = int(pm.group(1).replace(",", ""))
                break
        out[pid] = {
            "name_th": name, "name_en": "", "brand": brand,
            "category": categorize(name, page_hint),
            "price_thb": price, "source": "7-eleven-allonline",
            "product_id": pid, "url": urljoin(BASE, href),
        }
    return out

def scrape(max_pages: int, delay: float):
    session = requests.Session()
    session.headers.update(HEADERS)
    products = {}
    for path, hint in SEEDS.items():
        for p in range(1, max_pages + 1):
            url = urljoin(BASE, path) + (f"?p={p}" if p > 1 else "")
            try:
                r = session.get(url, timeout=30)
            except requests.RequestException as e:
                print(f"  ! {url} -> {e}", file=sys.stderr)
                break
            if r.status_code != 200:
                print(f"  ! {url} -> HTTP {r.status_code}", file=sys.stderr)
                break
            found = parse_products(r.text, hint)
            new = {k: v for k, v in found.items() if k not in products}
            products.update(new)
            print(f"  {path} p{p}: +{len(new)} (total {len(products)})")
            if not new:            # no new products => end of this category
                break
            time.sleep(delay)
    return list(products.values())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=20)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--out", default="7eleven_products.csv")
    args = ap.parse_args()

    rows = scrape(args.max_pages, args.delay)
    print(f"\nTOTAL unique products: {len(rows)}")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name_th", "name_en", "brand", "category",
                                          "price_thb", "source", "product_id", "url"])
        w.writeheader()
        w.writerows(rows)
    with open(args.out.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out} and .json")

if __name__ == "__main__":
    main()
