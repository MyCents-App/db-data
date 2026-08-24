#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Makro PRO (makro.pro) product scraper for MyCents.

Makro PRO is server-side rendered (Next.js), so plain requests + BeautifulSoup
works — no headless browser needed. Each product is an <a href="/xx/p/<slug>-<id>">
whose visible text is roughly:  NAME NAME NAME  "<N> unit(s)"  <BRAND>฿<PRICE>
(the name is repeated 3x by the card markup). The numeric <id> at the end of the
URL is a stable barcode-like key that is IDENTICAL on the /en/ and /th/ sites,
so we scrape both languages and JOIN on it to get name_en + name_th.

USAGE
    pip install requests beautifulsoup4
    # smoke test one category, English only, first 3 pages:
    python scrape_makro.py --categories c/buymoresavemore/grocery --max-pages 3 --no-th
    # full run: auto-discover categories, both languages
    python scrape_makro.py --discover --max-pages 30
    # output: makro_products.json + makro_products.csv

NOTES
  * Be polite: it sleeps between requests (--delay). This is for your capstone only.
  * Pagination param is auto-detected (?page=N vs ?p=N). Override with --page-param.
  * If Makro changes its markup, fix parse_products() — that's the only fragile bit.
  * --discover crawls /en (or /th) for category links (href contains '/c/').
    You can also pass explicit --categories "c/a/b c/c/d ...".
"""
import argparse, csv, json, re, sys, time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

BASE = "https://www.makro.pro"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"),
    "Accept-Language": "th,en;q=0.9",
}
ID_RE    = re.compile(r"/p/[^/?]*?-(\d{6,})(?:\?|$)")   # numeric id at end of /p/ slug
PRICE_RE = re.compile(r"฿\s*([\d,]+)")
UNIT_RE  = re.compile(r"\s*\d+\s*unit\(s\)\s*")

# ----- categorizer: MyCents' 8 categories, "all edibles -> Food & Dining" -----
KW = {
    "Groceries": ["detergent","softener","dishwash","dish wash","cleaner","tissue",
                  "toilet","bleach","air freshener","insect","garbage","trash bag",
                  "ซักผ้า","ผงซักฟอก","ปรับผ้านุ่ม","ล้างจาน","ล้างห้องน้ำ","น้ำยาล้าง",
                  "ทิชชู","กระดาษชำระ","ปรับอากาศ","ถุงขยะ"],
    "Health & Wellness": ["shampoo","conditioner","soap","body wash","toothpaste","mouthwash",
                  "lotion","serum","sunscreen","facial","cleanser","deodorant","vitamin",
                  "collagen","supplement","diaper","sanitary","ยาสีฟัน","แชมพู","สบู่",
                  "ครีมอาบน้ำ","โลชั่น","เซรั่ม","กันแดด","วิตามิน","คอลลาเจน","ผ้าอ้อม"],
    "Shopping": ["fryer","kettle","rice cooker","microwave","refrigerator","blender","stove",
                 "pan","pot","tumbler","cutlery","scissors","หม้อ","กระทะ","เตา","ตู้เย็น",
                 "ไมโครเวฟ","เครื่องปั่น","กาต้มน้ำ","แก้วน้ำ","กรรไกร","ธูป","เทียน","สังฆทาน"],
}
def categorize(name: str) -> str:
    low = name.lower()
    for cat in ("Groceries", "Health & Wellness", "Shopping"):
        if any(k.lower() in low for k in KW[cat]):
            return cat
    return "Food & Dining"   # convenience/grocery default; user-review loop fixes the tail

def _derepeat(s: str) -> str:
    """Card text repeats the name ~3x with no delimiter. Return one copy by
    finding the shortest prefix p such that p+p is a prefix of s (the first two
    copies are always intact even when the 3rd merges with the unit count)."""
    s = s.strip()
    for k in range(len(s) // 2, 0, -1):     # longest period first
        if s[:k] * 2 == s[:2 * k]:
            return s[:k].strip()
    return s

def _from_text(anchor_text: str) -> tuple[str, str, int | None]:
    """Fallback: pull (name, brand, price) from the concatenated card text."""
    t = " ".join(anchor_text.split())
    price = None
    pm = PRICE_RE.search(t)
    if pm:
        price = int(pm.group(1).replace(",", ""))
        t = t[:pm.start()]
    # brand is the run right before the price, after 'N unit(s)'
    parts = UNIT_RE.split(t, maxsplit=1)
    head, brand = parts[0], (parts[1].strip() if len(parts) > 1 else "")
    return _derepeat(head), brand, price

def parse_products(html: str):
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    for a in soup.select('a[href*="/p/"]'):
        href = a.get("href", "")
        m = ID_RE.search(href)
        if not m:
            continue
        pid = m.group(1)
        full = a.get_text(" ", strip=True)
        # price always comes from the card text
        pm = PRICE_RE.search(full)
        price = int(pm.group(1).replace(",", "")) if pm else None
        # PREFER a clean single name from img alt or the link title attribute
        name = ""
        img = a.find("img", alt=True)
        if img and img.get("alt", "").strip():
            name = img["alt"].strip()
        elif a.get("title", "").strip():
            name = a["title"].strip()
        brand = ""
        if not name:                       # fallback to text de-repeat
            name, brand, price2 = _from_text(full)
            price = price if price is not None else price2
        else:                              # still try to grab brand from text tail
            _, brand, _ = _from_text(full)
        if not name:
            continue
        out[pid] = {"name": name, "brand": brand, "price_thb": price,
                    "url": urljoin(BASE, href)}
    return out

def fetch(session, url):
    try:
        r = session.get(url, timeout=30)
        if r.status_code == 200:
            return r.text
        print(f"  ! {url} -> HTTP {r.status_code}", file=sys.stderr)
    except requests.RequestException as e:
        print(f"  ! {url} -> {e}", file=sys.stderr)
    return None

def discover_categories(session, lang):
    html = fetch(session, f"{BASE}/{lang}")
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    cats = set()
    for a in soup.select(f'a[href*="/{lang}/c/"]'):
        href = a.get("href", "")
        m = re.search(rf"/{lang}/(c/[^?#]+)", href)
        if m:
            cats.add(m.group(1).rstrip("/"))
    return sorted(cats)

def crawl_lang(session, lang, categories, max_pages, page_param, delay):
    products = {}
    for cat in categories:
        seen_first = None
        for p in range(1, max_pages + 1):
            if p == 1:
                url = f"{BASE}/{lang}/{cat}"
            else:
                url = f"{BASE}/{lang}/{cat}?{page_param}={p}"
            html = fetch(session, url)
            if not html:
                break
            found = parse_products(html)
            if p == 1:
                seen_first = set(found)
            elif set(found) == seen_first or not found:
                break            # param ignored or no more pages
            new = {k: v for k, v in found.items() if k not in products}
            products.update(new)
            print(f"  [{lang}] {cat} p{p}: +{len(new)} (total {len(products)})")
            if not new:
                break
            time.sleep(delay)
    return products

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=["c/buymoresavemore/grocery"],
                    help="category paths like c/a/b (ignored if --discover)")
    ap.add_argument("--discover", action="store_true", help="auto-find category links")
    ap.add_argument("--max-pages", type=int, default=30)
    ap.add_argument("--page-param", default="page", help="pagination query param (page or p)")
    ap.add_argument("--no-th", action="store_true", help="English only, skip Thai join")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--out", default="makro_products.json")
    args = ap.parse_args()

    s = requests.Session(); s.headers.update(HEADERS)

    en_cats = discover_categories(s, "en") if args.discover else args.categories
    print(f"EN categories: {len(en_cats)}")
    en = crawl_lang(s, "en", en_cats, args.max_pages, args.page_param, args.delay)

    th = {}
    if not args.no_th:
        th_cats = discover_categories(s, "th") if args.discover else args.categories
        th = crawl_lang(s, "th", th_cats, args.max_pages, args.page_param, args.delay)

    rows = []
    for pid, e in en.items():
        t = th.get(pid, {})
        name_en = e["name"]
        name_th = t.get("name", "")
        rows.append({
            "name_th": name_th, "name_en": name_en,
            "brand": e["brand"] or t.get("brand", ""),
            "category": categorize(name_en or name_th),
            "price_thb": e["price_thb"], "source": "makro-pro",
            "product_id": pid, "url": e["url"],
        })
    # Thai-only products (present on /th but missed on /en)
    for pid, t in th.items():
        if pid not in en:
            rows.append({
                "name_th": t["name"], "name_en": "", "brand": t["brand"],
                "category": categorize(t["name"]), "price_thb": t["price_thb"],
                "source": "makro-pro", "product_id": pid, "url": t["url"],
            })

    print(f"\nTOTAL unique products: {len(rows)}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    csv_path = args.out.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name_th","name_en","brand","category",
                                          "price_thb","source","product_id","url"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out} and {csv_path}")

if __name__ == "__main__":
    main()
