#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build real MyCents product data from Big C (bigc.co.th) tab-delimited dumps.

Each dump was produced by loading a real category page in a live Chrome
browser (bypassing Big C's Cloudflare bot check, which blocks plain
requests/curl), extracting product tiles via JS (pid, name_th, price_thb,
barcode, url), and saving as tab-separated text (bigc_dumps/<category>.txt).
"""
import csv
import json
import os

CATEGORY_MAP = {
    "pantry-and-ingredients": "Food & Dining",
    "snacks-and-desserts": "Food & Dining",
    "beverages": "Food & Dining",
    "eggs-milk-dairy-products": "Food & Dining",
    "prepared-meal": "Food & Dining",
    "pure-pharmacy": "Health & Wellness",
    "household-essentials": "Groceries",
}

DUMP_DIR = os.path.join(os.path.dirname(__file__), "bigc_dumps")


def brand_from_name(name_th):
    return name_th.split()[0] if name_th else ""


def main():
    rows = []
    for slug, mycents_cat in CATEGORY_MAP.items():
        path = os.path.join(DUMP_DIR, f"{slug}.txt")
        with open(path, encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for parts in reader:
                if not parts or not parts[0].strip():
                    continue
                parts = (parts + [""] * 5)[:5]
                pid, name_th, price, barcode, url = parts
                if not name_th.strip():
                    continue
                rows.append({
                    "name_th": name_th.strip(),
                    "name_en": "",
                    "brand": brand_from_name(name_th.strip()),
                    "category": mycents_cat,
                    "price_thb": float(price) if price.strip() else None,
                    "barcode": barcode.strip(),
                    "source": "bigc",
                    "product_id": pid.strip(),
                    "url": "https://www.bigc.co.th" + url.strip() if url.strip() else "",
                    "bigc_category": slug,
                })

    print(f"TOTAL Big C products: {len(rows)}")
    out_path = os.path.join(os.path.dirname(__file__), "bigc_products_real.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
