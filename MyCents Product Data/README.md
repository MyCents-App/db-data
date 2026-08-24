# MyCents Product Database — Real Scrape (2026-08-20)

Live data pulled directly from **Makro PRO**, **Big C**, and **Watsons Thailand**,
for the MyCents Product Database that powers the categorization pipeline's
Stage 1 (exact match) and Stage 3 (brand lookup) described in Chapter 2/3.

## Files

- `products.json` — **1,250 real products** merged from all three retailers
  (name_th, name_en, brand, category, price_thb, source, product id, url)
- `categories.json` — per-MyCents-category counts, breakdown by retailer, and
  sample brand lists
- `build_makro_dataset.py`, `build_bigc_dataset.py`, `build_watsons_dataset.py`
  — the scripts that produced each retailer's slice (rerunnable)
- `bigc_dumps/`, `watsons_dumps/` — the raw tab-separated captures the BigC
  and Watsons scripts parse (kept so those two builds don't require Chrome
  automation to rerun)

## Totals by category

| MyCents category | Count | Sources |
|---|---|---|
| Food & Dining | 715 | Makro (551), Big C (164) |
| Health & Wellness | 289 | Watsons (149), Makro (100), Big C (40) |
| Groceries | 136 | Makro (100), Big C (36) |
| Shopping | 110 | Makro (110) |
| Transport | 20 merchants | curated, see `merchants.json` |
| Bills | 15 merchants | curated, see `merchants.json` |
| Entertainment | 12 merchants | curated, see `merchants.json` |

## `merchants.json` — Transport / Bills / Entertainment

These three MyCents categories are services (rides, transit fares, utility
bills, subscriptions) — there is no retailer product catalog to scrape for
them (no SKU, no barcode, no per-unit price). Instead of leaving them empty,
`merchants.json` is a **hand-curated** list of the Thai brands/merchants
users are most likely to see on bank-transfer screenshots or receipts in
these categories (Grab, BTS, PTT, AIS, True, MEA/PEA, Netflix, Major
Cineplex, etc.), each tagged with English/Thai name, a `type`, and matching
`keywords`. This is meant to feed the categorization pipeline's Stage 3
(brand lookup) and Stage 4 (keyword match) — the stages designed for
merchant-name matching rather than item-name matching — not Stage 1's exact
product-name match, which only makes sense for itemized grocery receipts.

## How each retailer was scraped

**Makro PRO** (makro.pro) — works with plain `requests`, no bot protection.
`build_makro_dataset.py` pulls Makro's own ~960-leaf category taxonomy out of
the page's embedded Next.js `__NEXT_DATA__` JSON, picks 44 everyday leaf
categories across 14 top-level groups, and maps each group directly to a
MyCents category (ground truth from Makro's own taxonomy, not a keyword
guess). Scrapes both `/en/` and `/th/`, joined on Makro's numeric product id.

**Big C** (bigc.co.th) — blocked by **Cloudflare** ("Just a moment...") for
plain HTTP requests (confirmed: `curl`/`requests` get HTTP 403). Fetched
instead through a **live, real Chrome browser session** (Cloudflare passes a
real browser's JS challenge), extracting product tiles via injected JS
(pid, Thai name, price, EAN barcode from the image URL) across 7 categories:
pantry-and-ingredients, snacks-and-desserts, beverages,
eggs-milk-dairy-products, prepared-meal (→ Food & Dining), pure-pharmacy
(→ Health & Wellness), household-essentials (→ Groceries). Output saved to
`bigc_dumps/*.txt`, parsed by `build_bigc_dataset.py`.

**Watsons Thailand** (watsons.co.th) — blocked by **Akamai** ("Access
Denied") for plain HTTP requests. Same live-browser approach: 3 categories
(serum, vitamins-minerals, hygienic-mask), all Health & Wellness. Output
saved to `watsons_dumps/*.txt`, parsed by `build_watsons_dataset.py`.

Note: the original `scrape_bigc.py` / `scrape_watsons.py` in this repo's
other folders assume `requests` can reach these sites directly — that no
longer works (Cloudflare/Akamai now block it outright), which is why this
pass went through a real browser instead and saved the results as text dumps
that the `build_*_dataset.py` scripts parse offline.

## To refresh

- Makro: `python3 build_makro_dataset.py` (no browser needed)
- Big C / Watsons: revisit the listed category URLs in a real Chrome session,
  re-run the same JS extraction snippet (see `build_bigc_dataset.py` /
  `build_watsons_dataset.py` docstrings for the category → MyCents-category
  mapping), save new `bigc_dumps/*.txt` or `watsons_dumps/*.txt`, then rerun
  the corresponding build script.
