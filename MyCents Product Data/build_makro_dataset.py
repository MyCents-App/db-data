#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a real MyCents product database from Makro PRO (makro.pro), live.

Reuses parse_products() from scrape_makro.py, but instead of the keyword-guess
categorize() in that script, assigns MyCents categories from Makro's OWN
category taxonomy (extracted from the page's embedded __NEXT_DATA__ JSON),
which is far more reliable ground truth.
"""
import json, re, time, sys
import requests
from bs4 import BeautifulSoup
sys.path.insert(0, ".")
from scrape_makro import parse_products, BASE, HEADERS

# MyCents category <- Makro top-level taxonomy group
GROUP_TO_MYCENTS = {
    "dry-grocery": "Food & Dining",
    "beverages": "Food & Dining",
    "snacks-confectionery": "Food & Dining",
    "fish-seafood": "Food & Dining",
    "meat": "Food & Dining",
    "fruit-vegetables": "Food & Dining",
    "alcoholic-beverages": "Food & Dining",
    "household-supplies": "Groceries",
    "health-beauty": "Health & Wellness",
    "mom-baby": "Health & Wellness",
    "kitchen-dining": "Shopping",
    "office-supplies": "Shopping",
    "pet-supplies": "Shopping",
    "lifestyle": "Shopping",
}

# Hand-picked everyday leaf categories per group (diverse, common items,
# skip ultra-niche/B2B leaves like bulk catering equipment).
LEAVES = {
    "dry-grocery": [
        "dry-grocery/eggs/chicken-egg",
        "dry-grocery/canned-packaged-food/canned-fish",
        "dry-grocery/grains-rice-cereal/white-rice",
        "dry-grocery/instant-meals/instant-noodles",
        "dry-grocery/cooking-oil-vinegar/soybean-oil",
        "dry-grocery/sauce-seasoning/soy-sauce",
        "dry-grocery/sweet-condiment/sugar",
        "dry-grocery/canned-packaged-food/coffee-creamers",
    ],
    "beverages": [
        "beverages/milk/uht-milk", "beverages/drinking-water",
        "beverages/soda", "beverages/ready-to-drink-instant-coffee",
        "beverages/juice", "beverages/sports-energy-drinks",
    ],
    "snacks-confectionery": [
        "snacks-confectionery/snacks/chips",
        "snacks-confectionery/snacks/wafer-cookies-crackers",
        "snacks-confectionery/snacks/nuts-seeds-fruits-snacks",
        "snacks-confectionery/snacks/other-snacks",
    ],
    "fish-seafood": [
        "fish-seafood/fish/fresh", "fish-seafood/fish/frozen",
        "fish-seafood/shrip-prawns/fresh",
    ],
    "meat": [
        "meat/pork/chilled", "meat/poultry/chilled", "meat/beef/chilled",
    ],
    "fruit-vegetables": [
        "fruit-vegetables/fruit/local-fruit",
        "fruit-vegetables/fruit/imported-fruit",
    ],
    "alcoholic-beverages": [
        "alcoholic-beverages/beer", "alcoholic-beverages/champagne-wine",
    ],
    "household-supplies": [
        "household-supplies/garbage-bags/garbage-bags",
        "household-supplies/all-purpose-cleaners",
        "household-supplies/dish-detergent-soap",
        "household-supplies/bathroom-cleaners",
        "household-supplies/floor-cleaners",
    ],
    "health-beauty": [
        "health-beauty/health-care/adult-food-supplement",
        "health-beauty/health-care/first-aid-kits",
        "health-beauty/health-care/medical-surgical-masks",
    ],
    "mom-baby": [
        "mom-baby/baby-care/baby-diapers",
        "mom-baby/baby-care/baby-milk-powder",
    ],
    "kitchen-dining": [
        "kitchen-dining/cookware-bakeware/cookware",
        "kitchen-dining/tableware/dinnerware-plates",
    ],
    "office-supplies": [
        "office-supplies/batteries/alkaline-and-batteries",
    ],
    "pet-supplies": [
        "pet-supplies/cat-supplies/cat-food",
        "pet-supplies/dog-supplies/dog-food",
    ],
    "lifestyle": [
        "lifestyle/clothings/top",
    ],
}


def fetch(session, url):
    try:
        r = session.get(url, timeout=30)
        if r.status_code == 200:
            return r.text
        print(f"  ! {url} -> HTTP {r.status_code}", file=sys.stderr)
    except requests.RequestException as e:
        print(f"  ! {url} -> {e}", file=sys.stderr)
    return None


def crawl(session, group, slug, lang, delay):
    """Scrape up to 2 pages of one leaf category in one language."""
    out = {}
    for p in range(1, 3):
        url = f"{BASE}/{lang}/c/{slug}" + (f"?page={p}" if p > 1 else "")
        html = fetch(session, url)
        if not html:
            break
        found = parse_products(html)
        new = {k: v for k, v in found.items() if k not in out}
        out.update(new)
        print(f"  [{lang}] {slug} p{p}: +{len(new)} (total {len(out)})")
        if not new:
            break
        time.sleep(delay)
    return out


def main():
    delay = 1.2
    s = requests.Session()
    s.headers.update(HEADERS)

    all_rows = {}
    for group, slugs in LEAVES.items():
        mycents_cat = GROUP_TO_MYCENTS[group]
        for slug in slugs:
            en = crawl(s, group, slug, "en", delay)
            th = crawl(s, group, slug, "th", delay)
            for pid, e in en.items():
                if pid in all_rows:
                    continue
                t = th.get(pid, {})
                all_rows[pid] = {
                    "name_th": t.get("name", ""),
                    "name_en": e["name"],
                    "brand": e["brand"] or t.get("brand", ""),
                    "category": mycents_cat,
                    "price_thb": e["price_thb"],
                    "source": "makro-pro",
                    "product_id": pid,
                    "url": e["url"],
                    "makro_leaf_category": slug,
                }
            for pid, t in th.items():
                if pid in all_rows or pid in en:
                    continue
                all_rows[pid] = {
                    "name_th": t["name"], "name_en": "",
                    "brand": t["brand"], "category": mycents_cat,
                    "price_thb": t["price_thb"], "source": "makro-pro",
                    "product_id": pid, "url": t["url"],
                    "makro_leaf_category": slug,
                }

    rows = list(all_rows.values())
    print(f"\nTOTAL unique products: {len(rows)}")
    with open("makro_products_real.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("wrote makro_products_real.json")


if __name__ == "__main__":
    main()
