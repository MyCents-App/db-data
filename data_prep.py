"""Phase 1: load, validate, stratify-split, and format the receipt-extraction dataset.

Reads synthesizedData.jsonl (the merge of synthesizedData-1 + -2), validates every row against
the task.md contract (schema shape, price formatting, the sum(items) - discount ~= total
invariant), splits into train/val/test stratified on (has_basket_discount, has_vat_line) so
both minority classes stay proportionally represented in every split, and writes:

  data/train.jsonl, data/val.jsonl, data/test.jsonl
      raw {"input": ..., "target": ...} rows, pass-through from the source. val.jsonl and
      test.jsonl are the fixed eval sets reused identically by baseline_eval.py (Phase 3) and
      the fine-tuned-model eval (Phase 5), so the two are directly comparable.

  data/train_sft.jsonl, data/val_sft.jsonl
      chat-format {"messages": [...]} rows (system/user/assistant) for SFT training and for
      loss-based monitoring during training. No test_sft.jsonl on purpose -- the test split
      should never exist in a format that embeds the answer next to a training-shaped prompt.

  data/split_report.md
      human-readable summary of validation results and split composition.

Run: .venv\\Scripts\\python.exe data_prep.py
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from prompts import build_messages

ROOT = Path(__file__).resolve().parent
INPUT_FILES = [ROOT / "synthesizedData.jsonl"]
REAL_FILE = ROOT / "realData.jsonl"
OUT_DIR = ROOT / "data"

PRICE_RE = __import__("re").compile(r"^\d+\.\d{2}$")
RECONCILIATION_TOLERANCE = 0.03  # 3%, per task.md Section 5


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name}:{line_no}: invalid JSON ({e})") from e
    return rows


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    source: str
    index: int
    reason: str


@dataclass
class ValidationResult:
    valid_rows: list[dict] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)


def _validate_price(value, field_name: str) -> str | None:
    if not isinstance(value, str) or not PRICE_RE.match(value):
        return f"{field_name} is not a valid 'NN.DD' string: {value!r}"
    return None


def validate_row(row: dict) -> str | None:
    """Return None if valid, else a human-readable reason it was rejected."""
    if set(row.keys()) != {"input", "target"}:
        return f"unexpected top-level keys: {sorted(row.keys())}"

    ocr = row.get("input")
    if not isinstance(ocr, str) or not ocr.strip():
        return "input is missing or empty"

    target = row.get("target")
    if not isinstance(target, dict):
        return "target is not an object"

    keys = list(target.keys())
    if keys not in (
        ["shop_name", "items", "total_price"],
        ["shop_name", "items", "basket-wide_discount", "total_price"],
    ):
        return f"unexpected/misordered target keys: {keys}"

    shop_name = target.get("shop_name")
    if not isinstance(shop_name, str) or not shop_name.strip():
        return "shop_name is missing or empty"

    items = target.get("items")
    if not isinstance(items, list) or not items:
        return "items is missing or empty"

    items_sum = 0.0
    for i, item in enumerate(items):
        if not isinstance(item, dict) or set(item.keys()) != {"name", "price"}:
            return f"items[{i}] has unexpected shape: {item!r}"
        if not isinstance(item["name"], str) or not item["name"].strip():
            return f"items[{i}].name is missing or empty"
        err = _validate_price(item["price"], f"items[{i}].price")
        if err:
            return err
        items_sum += float(item["price"])

    err = _validate_price(target.get("total_price"), "total_price")
    if err:
        return err
    total_price = float(target["total_price"])

    discount = 0.0
    if "basket-wide_discount" in target:
        err = _validate_price(target["basket-wide_discount"], "basket-wide_discount")
        if err:
            return err
        discount = float(target["basket-wide_discount"])

    if total_price <= 0:
        return f"total_price is not positive: {total_price}"

    residual = total_price - (items_sum - discount)
    pct = abs(residual) / total_price
    if pct > RECONCILIATION_TOLERANCE:
        return (
            f"reconciliation invariant violated: sum(items)={items_sum:.2f} "
            f"discount={discount:.2f} total={total_price:.2f} residual%={pct * 100:.1f}"
        )

    return None


def load_and_validate(files: list[Path] | None = None) -> ValidationResult:
    result = ValidationResult()
    seen_inputs: dict[str, str] = {}  # input text -> "source:index" of first occurrence
    for path in files if files is not None else INPUT_FILES:
        rows = load_jsonl(path)
        for idx, row in enumerate(rows):
            reason = validate_row(row)
            if reason is not None:
                result.issues.append(ValidationIssue(path.name, idx, reason))
                continue

            ocr = row["input"]
            if ocr in seen_inputs:
                result.issues.append(
                    ValidationIssue(
                        path.name, idx, f"duplicate input, first seen at {seen_inputs[ocr]}"
                    )
                )
                continue
            seen_inputs[ocr] = f"{path.name}:{idx}"
            result.valid_rows.append(row)
    return result


# --------------------------------------------------------------------------------------
# Stratification key
# --------------------------------------------------------------------------------------

def stratum_key(row: dict) -> tuple[bool, bool]:
    target = row["target"]
    has_discount = "basket-wide_discount" in target
    has_vat = any(
        it["name"].strip().lower() in ("vat", "tax") for it in target["items"]
    )
    return (has_discount, has_vat)


# --------------------------------------------------------------------------------------
# Stratified split
# --------------------------------------------------------------------------------------

def stratified_split(
    rows: list[dict], val_frac: float, test_frac: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    assert 0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1

    groups: dict[tuple[bool, bool], list[dict]] = defaultdict(list)
    for row in rows:
        groups[stratum_key(row)].append(row)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for key, group in sorted(groups.items()):
        group = group[:]  # copy before shuffling
        rng.shuffle(group)
        n = len(group)
        n_test = round(n * test_frac)
        n_val = round(n * val_frac)
        n_train = n - n_test - n_val
        train.extend(group[:n_train])
        val.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------

def write_raw_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_sft_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            messages = build_messages(row["input"], row["target"])
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")


def char_len_stats(rows: list[dict]) -> dict:
    if not rows:
        return {}
    in_lens = [len(r["input"]) for r in rows]
    tgt_lens = [len(json.dumps(r["target"], ensure_ascii=False)) for r in rows]
    return {
        "input_chars_mean": sum(in_lens) / len(in_lens),
        "input_chars_max": max(in_lens),
        "target_chars_mean": sum(tgt_lens) / len(tgt_lens),
        "target_chars_max": max(tgt_lens),
    }


def write_report(
    path: Path,
    result: ValidationResult,
    splits: dict[str, list[dict]],
    val_frac: float,
    test_frac: float,
    seed: int,
    real_result: ValidationResult | None = None,
    real_upsample: int = 1,
) -> None:
    lines = ["# Data Prep Report (Phase 1)\n"]
    lines.append(
        f"Loaded from: {', '.join(f.name for f in INPUT_FILES)}"
        + (f" + {REAL_FILE.name}\n" if real_result is not None else "\n")
    )
    lines.append(f"Valid synthetic rows: {len(result.valid_rows)}\n")
    lines.append(f"Rejected synthetic rows: {len(result.issues)}\n")
    if real_result is not None:
        lines.append(f"Valid real rows: {len(real_result.valid_rows)}\n")
        lines.append(f"Rejected real rows: {len(real_result.issues)}\n")
    all_issues = list(result.issues) + list(real_result.issues if real_result else [])
    if all_issues:
        lines.append("\n## Rejected rows\n")
        for issue in all_issues:
            lines.append(f"- {issue.source}[{issue.index}]: {issue.reason}\n")
    else:
        lines.append("\nAll rows passed schema + reconciliation-invariant validation.\n")

    lines.append(f"\n## Split (seed={seed}, val_frac={val_frac}, test_frac={test_frac})\n")
    lines.append("Stratified on (has_basket_discount, has_vat_line).\n\n")
    if real_result is not None:
        lines.append(
            f"The real receipts in `{REAL_FILE.name}` are the deployment distribution and get\n"
            f"larger held-out fractions than the synthetic set (167 rows total -- a 5% test split\n"
            f"would be 8 rows). `real_train` is repeated **x{real_upsample}** in the SFT mix so the\n"
            f"synthetic rows do not drown it. `real_val` drives checkpoint selection; `real_test`\n"
            f"is scored once, at the end.\n\n"
        )
    lines.append("| split | n | has_discount | has_vat | both | neither | " "input_chars_mean | target_chars_mean |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for name, rows in splits.items():
        combo = Counter(stratum_key(r) for r in rows)
        stats = char_len_stats(rows)
        lines.append(
            f"| {name} | {len(rows)} | {combo[(True, False)]} | {combo[(False, True)]} | "
            f"{combo[(True, True)]} | {combo[(False, False)]} | "
            f"{stats.get('input_chars_mean', 0):.0f} | {stats.get('target_chars_mean', 0):.0f} |\n"
        )

    path.write_text("".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--test-frac", type=float, default=0.05)
    parser.add_argument("--real-val-frac", type=float, default=0.20)
    parser.add_argument("--real-test-frac", type=float, default=0.20)
    parser.add_argument(
        "--real-upsample",
        type=int,
        default=6,
        help="times to repeat each real training receipt in the SFT mix (see main())",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading + validating {', '.join(f.name for f in INPUT_FILES)} ...")
    result = load_and_validate()
    print(f"  valid: {len(result.valid_rows)}  rejected: {len(result.issues)}")
    for issue in result.issues[:20]:
        print(f"  REJECTED {issue.source}[{issue.index}]: {issue.reason}")
    if len(result.issues) > 20:
        print(f"  ... and {len(result.issues) - 20} more (see split_report.md)")

    if not result.valid_rows:
        print("FATAL: no valid rows survived validation.")
        return 1

    train, val, test = stratified_split(
        result.valid_rows, args.val_frac, args.test_frac, args.seed
    )
    print(f"\nSynthetic split: train={len(train)} val={len(val)} test={len(test)}")

    # ----------------------------------------------------------------------------------
    # Real receipts. These are the deployment distribution; the synthetic set is only a
    # proxy for it. They get their own train/val/test split (much larger held-out fracs --
    # 167 rows total, so a 5% test split would be 8 rows and measure nothing), and the real
    # TRAIN portion is upsampled into the SFT mix so the 2880 synthetic rows do not drown it.
    # real_val is what checkpoint selection reads; real_test is touched once, at the end.
    # ----------------------------------------------------------------------------------
    real_result = load_and_validate([REAL_FILE])
    print(f"\nLoading + validating {REAL_FILE.name} ...")
    print(f"  valid: {len(real_result.valid_rows)}  rejected: {len(real_result.issues)}")
    for issue in real_result.issues[:20]:
        print(f"  REJECTED {issue.source}[{issue.index}]: {issue.reason}")

    real_train, real_val, real_test = stratified_split(
        real_result.valid_rows, args.real_val_frac, args.real_test_frac, args.seed
    )
    print(
        f"Real split: train={len(real_train)} val={len(real_val)} test={len(real_test)}"
        f"  (upsample x{args.real_upsample} into the SFT mix)"
    )

    # Leakage guard: an input appearing in both a training file and an eval file would make
    # every downstream number meaningless, so assert it rather than trust the split code.
    train_inputs = {r["input"] for r in train} | {r["input"] for r in real_train}
    for name, rows in [
        ("val", val), ("test", test), ("real_val", real_val), ("real_test", real_test),
    ]:
        overlap = train_inputs & {r["input"] for r in rows}
        if overlap:
            print(f"FATAL: {len(overlap)} input(s) appear in both train and {name}.")
            return 1
    print("Leakage check: no train input appears in any eval split.")

    mixed_train = train + real_train * args.real_upsample
    random.Random(args.seed).shuffle(mixed_train)
    mixed_val = val + real_val  # loss-monitoring only; generation-based selection uses real_val

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_raw_jsonl(OUT_DIR / "train.jsonl", train)
    write_raw_jsonl(OUT_DIR / "val.jsonl", val)
    write_raw_jsonl(OUT_DIR / "test.jsonl", test)
    write_raw_jsonl(OUT_DIR / "real_train.jsonl", real_train)
    write_raw_jsonl(OUT_DIR / "real_val.jsonl", real_val)
    write_raw_jsonl(OUT_DIR / "real_test.jsonl", real_test)
    write_sft_jsonl(OUT_DIR / "train_sft.jsonl", mixed_train)
    write_sft_jsonl(OUT_DIR / "val_sft.jsonl", mixed_val)
    print(
        f"\nSFT mix: {len(mixed_train)} rows "
        f"({len(train)} synthetic + {len(real_train)}x{args.real_upsample}="
        f"{len(real_train) * args.real_upsample} real, "
        f"{len(real_train) * args.real_upsample / len(mixed_train):.1%} real)"
    )

    write_report(
        OUT_DIR / "split_report.md",
        result,
        {
            "train (synthetic)": train,
            "val (synthetic)": val,
            "test (synthetic)": test,
            "real_train": real_train,
            "real_val": real_val,
            "real_test": real_test,
            "SFT mix": mixed_train,
        },
        args.val_frac,
        args.test_frac,
        args.seed,
        real_result=real_result,
        real_upsample=args.real_upsample,
    )

    print(f"\nWrote outputs to {OUT_DIR}\\")
    for name in [
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "real_train.jsonl",
        "real_val.jsonl",
        "real_test.jsonl",
        "train_sft.jsonl",
        "val_sft.jsonl",
        "split_report.md",
    ]:
        print(f"  {name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
