"""Selects a small sample from data/val.jsonl for the Claude zero-shot baseline (done by the
orchestrating Claude Code session directly, not via API -- see reports/claude_baseline_raw.jsonl).

Excludes any row whose shop_name was directly viewed by the orchestrator earlier in this session
(during dataset exploration), plus the exact rows of a first sampling attempt (seed=7) that got
read in full -- including the "target" field -- while double-checking file contents, which
contaminated those 20 rows for a blind zero-shot test. That first attempt's exact rows are
reconstructed deterministically below (same seed, same filter, same algorithm) rather than
re-read from disk, specifically to avoid the read-then-overwrite aliasing bug the first fix
attempt had (output path and "previously contaminated" path must never be the same file).

Run: .venv\\Scripts\\python.exe sample_claude_baseline.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VAL_PATH = ROOT / "data" / "val.jsonl"
OUT_PATH = ROOT / "reports" / "claude_baseline_sample.jsonl"
INPUTS_ONLY_PATH = ROOT / "reports" / "claude_baseline_inputs_only.jsonl"

SEEN_SHOP_NAMES = {
    "After You",
    "ร้านอาหารสุกี้ตี๋น้อย",
    "BIG C SUPERCENTER",
    "Fuji Japanese Restaurant",
    "Swensen's",
    "MIXUE",
    "MK Restaurants",
}

QUOTAS = {(False, False): 8, (True, False): 5, (False, True): 5, (True, True): 2}
N_SAMPLE = 20

RUN1_SEED = 7  # contaminated attempt -- reconstructed for exclusion, never reused as output
RUN_SEED = 23  # this run


def stratum_key(row: dict) -> tuple[bool, bool]:
    t = row["target"]
    has_discount = "basket-wide_discount" in t
    has_vat = any(it["name"].strip().lower() in ("vat", "tax") for it in t["items"])
    return (has_discount, has_vat)


def stratified_sample(candidates: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[tuple[bool, bool], list[dict]] = defaultdict(list)
    for r in candidates:
        groups[stratum_key(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)

    sample = []
    for key, quota in QUOTAS.items():
        sample.extend(groups.get(key, [])[:quota])

    shortfall = N_SAMPLE - len(sample)
    if shortfall > 0:
        chosen_inputs = {r["input"] for r in sample}
        leftovers = [r for r in candidates if r["input"] not in chosen_inputs]
        rng.shuffle(leftovers)
        sample.extend(leftovers[:shortfall])

    rng.shuffle(sample)
    return sample


def main() -> None:
    rows = [json.loads(l) for l in VAL_PATH.open(encoding="utf-8")]
    base_candidates = [r for r in rows if r["target"]["shop_name"] not in SEEN_SHOP_NAMES]

    # Reconstruct the exact contaminated run-1 sample (same filter + seed + algorithm as the
    # original attempt, before any contamination-exclusion logic existed) purely to get its
    # input texts for exclusion -- this is never written anywhere.
    run1_sample = stratified_sample(base_candidates, RUN1_SEED)
    run1_inputs = {r["input"] for r in run1_sample}
    print(f"reconstructed run-1 (seed={RUN1_SEED}) contaminated sample: {len(run1_inputs)} rows")

    candidates = [r for r in base_candidates if r["input"] not in run1_inputs]
    print(f"val rows: {len(rows)}  candidates after shop-name + run-1 exclusion: {len(candidates)}")
    print("candidate stratum mix:", Counter(stratum_key(r) for r in candidates))

    # val's vat-carrying strata are fully exhausted by the exclusions above (SEEN_SHOP_NAMES
    # apparently overlaps heavily with vat-issuing merchants). This sample is a one-off manual
    # reference check, not part of the reusable val-based harness other phases rely on, so
    # topping up from train.jsonl (also never viewed by the orchestrator) is fine here -- it
    # keeps the sample able to actually exercise the VAT rule instead of silently dropping it.
    have_vat_stratum = any(k[1] for k in Counter(stratum_key(r) for r in candidates))
    if not have_vat_stratum:
        train_path = ROOT / "data" / "train.jsonl"
        train_rows = [json.loads(l) for l in train_path.open(encoding="utf-8")]
        train_vat_candidates = [
            r
            for r in train_rows
            if r["target"]["shop_name"] not in SEEN_SHOP_NAMES and stratum_key(r)[1]
        ]
        print(f"val has no uncontaminated vat rows left; topping up from train.jsonl: {len(train_vat_candidates)} candidates")
        candidates = candidates + train_vat_candidates
        print("candidate stratum mix (after top-up):", Counter(stratum_key(r) for r in candidates))

    sample = stratified_sample(candidates, RUN_SEED)
    print("sample stratum mix:", Counter(stratum_key(r) for r in sample))
    assert len(sample) == N_SAMPLE, f"expected {N_SAMPLE} rows, got {len(sample)}"
    assert len(set(r["input"] for r in sample) & run1_inputs) == 0, "contamination leak!"

    ROOT.joinpath("reports").mkdir(exist_ok=True)

    # Answer key (input + gold target): used only by the scoring script, never read directly by
    # the orchestrator before it produces its own completions.
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Input-only file: this is the one the orchestrator actually reads to produce its blind
    # zero-shot completions -- no "target" field present at all, so there's nothing to leak.
    with INPUTS_ONLY_PATH.open("w", encoding="utf-8") as f:
        for i, r in enumerate(sample):
            f.write(json.dumps({"index": i, "input": r["input"]}, ensure_ascii=False) + "\n")

    print(f"wrote {len(sample)} rows to {OUT_PATH} (answer key, NOT for direct reading)")
    print(f"wrote {len(sample)} rows to {INPUTS_ONLY_PATH} (read this one to produce completions)")


if __name__ == "__main__":
    main()
