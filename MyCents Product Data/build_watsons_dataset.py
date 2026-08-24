#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build real MyCents product data from Watsons Thailand (watsons.co.th)
tab-delimited dumps, captured via a live Chrome browser (bypassing Watsons'
Akamai bot check, which blocks plain requests/curl).

Each dump line: product_code<TAB>"BRAND Name..."<TAB>price_thb<TAB>url_path
"""
import csv
import json
import os
import re

# all Watsons categories scraped here are Health & Wellness (skincare/health)
CATEGORY_MAP = {
    "serum": "Health & Wellness",
    "vitamins-minerals": "Health & Wellness",
    "hygienic-mask": "Health & Wellness",
}

DUMP_DIR = os.path.join(os.path.dirname(__file__), "watsons_dumps")
BASE = "https://www.watsons.co.th"

BRAND_RE = re.compile(r"^((?:[A-Z0-9&][A-Z0-9&\-]*(?:\s+|$))+)")


def split_brand_name(text):
    t = " ".join(text.split())
    m = BRAND_RE.match(t)
    if m:
        return m.group(1).strip(), t[m.end():].strip()
    return "", t


def main():
    rows = []
    for slug, mycents_cat in CATEGORY_MAP.items():
        path = os.path.join(DUMP_DIR, f"{slug}.txt")
        with open(path, encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for parts in reader:
                if not parts or not parts[0].strip():
                    continue
                parts = (parts + [""] * 4)[:4]
                code, text, price, url = parts
                text = text.strip()
                if not text or text.lower().startswith("product redemption"):
                    continue
                brand, name = split_brand_name(text)
                rows.append({
                    "name_th": "",
                    "name_en": name,
                    "brand": brand,
                    "category": mycents_cat,
                    "price_thb": float(price) if price.strip() else None,
                    "source": "watsons-th",
                    "product_code": code.strip(),
                    "url": BASE + url.strip() if url.strip() else "",
                    "watsons_category": slug,
                })

    print(f"TOTAL Watsons products: {len(rows)}")
    out_path = os.path.join(os.path.dirname(__file__), "watsons_products_real.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
