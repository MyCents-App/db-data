#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Watsons Thailand (watsons.co.th) product scraper for MyCents.

WHY WATSONS IS DIFFERENT FROM 7-ELEVEN / MAKRO
  * Products live on /<lang>/.../c/<code> PLP pages (e.g. c/010407 = serum),
    NOT on /lc/<code> "landing" pages (those are marketing shells with no items).
  * Watsons is behind Akamai bot protection. A plain requests.get() MAY be
    challenged/blocked (HTTP 403 or a JS wall). See the two run modes below.
  * The site runs SAP Commerce (Spartacus). Product code in the /p/<code> URL is
    stable across /en and /th, so we JOIN the two languages on it to get
    name_en + name_th.

TWO RUN MODES
  A) LIVE (may hit Akamai):
       python scrape_watsons.py --codes 010407 010401 --max-pages 5
  B) OFFLINE / AKAMAI-PROOF (recommended if live is blocked):
       # save PLP pages from a real browser (or Playwright) into ./watsons_html/
       # name files <code>.<lang>.html  e.g.  010407.en.html  010407.th.html
       python scrape_watsons.py --html-dir ./watsons_html
     This decouples fetching (do it however you like) from parsing.

  Discover category codes:
       python scrape_watsons.py --discover        # crawls /en/lc/* landing pages

OUTPUT: watsons_products.json + .csv

If live mode is blocked, the cleanest alternative is Watsons' OCC REST API
(base is exposed on the page as meta 'occ-backend-base-url' = api.watsons.co.th).
The SAP Commerce v2 shape is roughly:
    {base}/api/v2/<basesite>/products/search?query=:relevance:category:<code>
          &fields=FULL&pageSize=48&currentPage=<n>&lang=<en|th>&curr=THB
Confirm <basesite> and facet names in your browser devtools (Network tab) while
loading a /c/ page, then swap parse for JSON. That returns code+name+brand+price
directly and is the most robust route — but needs one devtools look to pin down.
"""
import argparse, csv, glob, json, os, re, sys, time
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

BASE = "https://www.watsons.co.th"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en,th;q=0.9",
}
CODE_RE  = re.compile(r"/p/(?:BP_)?([A-Za-z0-9_]+)")          # product code in /p/ url
PRICE_RE = re.compile(r"฿\s*([\d,]+(?:\.\d{2})?)")
# leading run of ALL-CAPS brand tokens (allow digits, &, -, spaces); name starts
# at the first token containing a lowercase letter.
BRAND_RE = re.compile(r"^((?:[A-Z0-9&][A-Z0-9&\-]*(?:\s+|$))+)")

# ---- categorizer: Watsons is health&beauty, so default Health & Wellness ----
def categorize(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("snack","chocolate","candy","biscuit","cookie","drink",
                              "coffee","tea ","instant noodle","jelly")):
        return "Food & Dining"
    if any(k in low for k in ("tissue","wet wipe","detergent","cleaner","air freshener")):
        return "Groceries"
    return "Health & Wellness"

def parse_price(text: str):
    m = PRICE_RE.search(text)
    return float(m.group(1).replace(",", "")) if m else None

def split_brand_name(text: str):
    """From '<BRAND> <Mixed-case name> ...' return (brand, name)."""
    t = " ".join(text.split())
    m = BRAND_RE.match(t)
    if m:
        brand = m.group(1).strip()
        name = t[m.end():].strip()
        # drop trailing price/rating junk from the name
        name = PRICE_RE.split(name)[0].strip()
        name = re.sub(r"\(\d+\)\s*$", "", name).strip()
        return brand, name
    return "", PRICE_RE.split(t)[0].strip()

def parse_plp(html: str, lang: str):
    """Return {code_or_synthetic: {name, brand, price}} from a PLP page."""
    soup = BeautifulSoup(html, "html.parser")
    out = {}
    # Strategy 1: real product tiles that link to /p/<code>
    anchors = soup.select('a[href*="/p/"]')
    if anchors:
        for a in anchors:
            m = CODE_RE.search(a.get("href", ""))
            if not m:
                continue
            code = m.group(1)
            # tile = nearest ancestor that also contains a ฿ price
            tile = a
            text = ""
            for _ in range(5):
                tile = tile.parent
                if tile is None:
                    break
                text = tile.get_text(" ", strip=True)
                if "฿" in text:
                    break
            brand, name = split_brand_name(text or a.get_text(" ", strip=True))
            price = parse_price(text)
            if name:
                out[code] = {"name": name, "brand": brand, "price_thb": price}
        if out:
            return out
    # Strategy 2 (fallback): no /p/ anchors in HTML (JS-only). Split the visible
    # product grid text on the ฿...(rating) boundary. Codes unavailable here.
    grid = soup.get_text(" ", strip=True)
    for i, chunk in enumerate(re.split(r"(?<=\))\s+(?=[A-Z0-9&][A-Z0-9&\-]*\s)", grid)):
        if "฿" not in chunk:
            continue
        brand, name = split_brand_name(chunk)
        price = parse_price(chunk)
        if name and len(name) > 3:
            out[f"{lang}#{i}"] = {"name": name, "brand": brand, "price_thb": price}
    return out

def fetch(session, url):
    try:
        r = session.get(url, timeout=30)
        if r.status_code == 200:
            return r.text
        print(f"  ! {url} -> HTTP {r.status_code} (Akamai? try --html-dir mode)",
              file=sys.stderr)
    except requests.RequestException as e:
        print(f"  ! {url} -> {e}", file=sys.stderr)
    return None

def discover_codes(session):
    codes = set()
    for top in ("010000","020000","030000","050000","100000"):  # skin/personal/makeup/health/lifestyle
        html = fetch(session, f"{BASE}/en/lc/{top}")
        if not html:
            continue
        for a in BeautifulSoup(html, "html.parser").select('a[href*="/c/0"]'):
            m = re.search(r"/c/(\d{6})", a.get("href", ""))
            if m:
                codes.add(m.group(1))
        time.sleep(1.0)
    return sorted(codes)

def crawl_live(session, codes, langs, max_pages, delay):
    data = {lang: {} for lang in langs}
    for code in codes:
        for lang in langs:
            for p in range(0, max_pages):
                url = f"{BASE}/{lang}/c/{code}" + (f"?currentPage={p}" if p else "")
                html = fetch(session, url)
                if not html:
                    break
                found = parse_plp(html, lang)
                new = {k: v for k, v in found.items() if k not in data[lang]}
                data[lang].update(new)
                print(f"  [{lang}] c/{code} p{p}: +{len(new)} (total {len(data[lang])})")
                if not new:
                    break
                time.sleep(delay)
    return data

def crawl_offline(html_dir, langs):
    data = {lang: {} for lang in langs}
    for path in glob.glob(os.path.join(html_dir, "*.html")):
        base = os.path.basename(path)
        m = re.match(r"(\w+)\.(en|th)\.html$", base)
        lang = m.group(2) if m else ("th" if ".th." in base else "en")
        if lang not in langs:
            continue
        with open(path, encoding="utf-8") as f:
            found = parse_plp(f.read(), lang)
        data[lang].update(found)
        print(f"  [{lang}] {base}: {len(found)} products")
    return data

def merge(data):
    rows = []
    en, th = data.get("en", {}), data.get("th", {})
    for code, e in en.items():
        t = th.get(code, {})
        name_en = e["name"]
        rows.append({
            "name_th": t.get("name", ""), "name_en": name_en,
            "brand": e["brand"] or t.get("brand", ""),
            "category": categorize(name_en), "price_thb": e["price_thb"],
            "source": "watsons-th", "product_code": code if "#" not in code else "",
            "url": f"{BASE}/en/p/{code}" if "#" not in code else "",
        })
    for code, t in th.items():                     # th-only products
        if code not in en:
            rows.append({
                "name_th": t["name"], "name_en": "", "brand": t["brand"],
                "category": categorize(t["name"]), "price_thb": t["price_thb"],
                "source": "watsons-th", "product_code": code if "#" not in code else "",
                "url": "",
            })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="*", default=["010407"], help="category codes")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--html-dir", help="parse saved <code>.<lang>.html files instead of fetching")
    ap.add_argument("--langs", nargs="*", default=["en", "th"])
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--out", default="watsons_products.json")
    args = ap.parse_args()

    if args.html_dir:
        data = crawl_offline(args.html_dir, args.langs)
    else:
        s = requests.Session(); s.headers.update(HEADERS)
        codes = discover_codes(s) if args.discover else args.codes
        print(f"category codes: {len(codes)}")
        data = crawl_live(s, codes, args.langs, args.max_pages, args.delay)

    rows = merge(data)
    print(f"\nTOTAL unique products: {len(rows)}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    csv_path = args.out.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name_th","name_en","brand","category",
                                          "price_thb","source","product_code","url"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {args.out} and {csv_path}")

if __name__ == "__main__":
    main()
