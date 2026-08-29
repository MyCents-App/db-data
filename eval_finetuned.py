"""Phase 5: evaluate fine-tuned QLoRA checkpoints and compare against a zero-shot control.

Splits (see data_prep.py):
  real_val   : the 34 held-out REAL receipts used to SELECT a checkpoint. Selection must never
               touch a test split.
  real_test  : the 34 real receipts scored ONCE, with the checkpoint chosen on real_val.
  val / test : the synthetic splits, kept for regression-checking against Phase 3.

Real receipts are the deployment distribution, so real_val/real_test are the numbers that
matter; the synthetic splits only answer "did fitting the real data break anything".

Uses the identical prompt (prompts.build_messages) and identical scorer (eval_metrics) as
baseline_eval.py, so fine-tuned and zero-shot numbers are directly comparable.

Run:
  .venv\\Scripts\\python.exe eval_finetuned.py --split real_val --base-model Qwen/Qwen3.5-2B
  .venv\\Scripts\\python.exe eval_finetuned.py --split real_val
  .venv\\Scripts\\python.exe eval_finetuned.py --split real_test --checkpoint checkpoints/qwen3.5-2b-qlora/checkpoint-N
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from unsloth import FastLanguageModel  # noqa: I001  (must precede transformers imports)

import torch

import eval_metrics
from eval_metrics import score_example
from prompts import build_messages

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints" / "qwen3.5-2b-qlora"

_PRICE_RE = __import__("re").compile(r"^\d+\.\d{2}$")


def assert_gold_is_contract_clean(rows: list[dict], source: str) -> None:
    """Fail loudly if any gold price violates the NN.DD contract.

    This used to be a silent normalizer, because realData.jsonl labelled 29 totals with a Baht
    sign and a further 22 values with THB/$/thousands-separators. Those are now fixed at the
    source and data_prep.py validates them on every run, so a violation here means the data
    regressed -- and silently repairing it would hide that. Predictions are held to the contract
    either way; only the answer key is checked here.
    """
    bad = []
    for i, row in enumerate(rows):
        t = row.get("target", {})
        vals = [("total_price", t.get("total_price"))]
        if "basket-wide_discount" in t:
            vals.append(("basket-wide_discount", t["basket-wide_discount"]))
        vals += [(f"items[{j}].price", it.get("price")) for j, it in enumerate(t.get("items", []))]
        bad += [
            (i, k, v) for k, v in vals if not (isinstance(v, str) and _PRICE_RE.match(v))
        ]
    if bad:
        preview = "".join(f"\n  row {i} {k} = {v!r}" for i, k, v in bad[:10])
        raise SystemExit(
            f"FATAL: {len(bad)} gold price(s) in {source} violate the NN.DD contract."
            f"{preview}\nRe-run data_prep.py; do not score against an unnormalized answer key."
        )


MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 1024


def find_checkpoints() -> list[Path]:
    """Every per-epoch checkpoint plus the final adapter, sorted by step."""
    found = []
    if CHECKPOINTS.exists():
        for p in sorted(CHECKPOINTS.glob("checkpoint-*")):
            if p.is_dir():
                try:
                    step = int(p.name.split("-")[-1])
                except ValueError:
                    step = 1 << 30
                found.append((step, p))
        final = CHECKPOINTS / "final"
        if final.is_dir():
            found.append((1 << 30, final))
    return [p for _, p in sorted(found)]


def build_prompt(tokenizer, ocr_text: str) -> str:
    messages = build_messages(ocr_text)  # user turn only
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def text_tokenizer(tokenizer):
    """Unsloth returns a MULTIMODAL PROCESSOR for Qwen3.5 (it is a VL model). Calling it
    positionally routes the string into image preprocessing and dies with a confusing
    'cannot identify image file' / base64 error. Always tokenize through the inner text
    tokenizer; use the processor only for apply_chat_template."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def generate_one(model, tokenizer, prompt: str) -> tuple[str, float, int]:
    inner = text_tokenizer(tokenizer)
    inputs = inner(text=prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=inner.pad_token_id or inner.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    new_tokens = out.shape[1] - input_len
    text = inner.decode(out[0][input_len:], skip_special_tokens=True)
    return text, dt, new_tokens


def run_checkpoint(ckpt: str | Path, rows: list[dict], tag: str) -> dict:
    # NOTE: keep HF repo ids as plain strings. Wrapping "Qwen/Qwen3.5-9B" in Path() on Windows
    # rewrites the separator to a backslash and the hub rejects it as an invalid repo id.
    ckpt = str(ckpt).replace("\\", "/") if not Path(ckpt).exists() else str(ckpt)
    print(f"\n=== {tag} :: {ckpt} ===")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ckpt,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    scores, records = [], []
    for i, row in enumerate(rows):
        prompt = build_prompt(tokenizer, row["input"])
        raw, latency_s, n_tokens = generate_one(model, tokenizer, prompt)
        scores.append(
            score_example(
                raw, row["target"], row["input"], latency_s=latency_s, output_tokens=n_tokens
            )
        )
        records.append({"input": row["input"], "target": row["target"], "raw_completion": raw})
        if (i + 1) % 20 == 0 or (i + 1) == len(rows):
            me = sum(s.money_exact for s in scores) / len(scores)
            print(f"    {i + 1}/{len(rows)}  money_exact_so_far={me:.1%}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    agg = eval_metrics.aggregate(scores)
    eval_metrics.write_examples_jsonl(REPORTS / f"finetuned_{tag}_examples.jsonl", scores)
    with open(REPORTS / f"finetuned_{tag}_raw.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"    done. MONEY_EXACT={agg['money_exact_rate']:.1%} "
        f"prices_exact={agg['price_multiset_exact_rate']:.1%} "
        f"count_exact={agg['item_count_exact_rate']:.1%} "
        f"total_exact={agg['total_price_exact_rate']:.1%} "
        f"name_sim={agg['name_quality_mean']:.1f} recon_pass={agg['reconciliation_pass_rate']:.1%}"
    )
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=["val", "test", "real_val", "real_test"], default="real_val",
        help="real_val drives checkpoint selection; real_test is the final held-out number",
    )
    parser.add_argument("--checkpoint", default=None, help="specific checkpoint dir (required for a test split)")
    parser.add_argument("--data", default=None, help="score an arbitrary jsonl instead of a split")
    parser.add_argument("--base-model", default=None, help="score an unadapted base model instead of a checkpoint (zero-shot control)")
    parser.add_argument("--label", default="qwen3.5-2b-qlora", help="model name shown in the comparison table")
    parser.add_argument("--tag", default=None, help="label for report filenames")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.split.endswith("test") and not args.checkpoint and not args.data and not args.base_model:
        print("FATAL: a test split requires an explicit --checkpoint chosen on a val split.")
        print("       Selecting a checkpoint by its test score would leak the held-out set.")
        return 1

    data_path = Path(args.data) if args.data else (DATA / f"{args.split}.jsonl")
    rows = [json.loads(l) for l in data_path.open(encoding="utf-8")]
    assert_gold_is_contract_clean(rows, data_path.name)
    if args.limit:
        rows = rows[: args.limit]
    print(f"Evaluating on {len(rows)} rows from {data_path.name}")
    REPORTS.mkdir(exist_ok=True)

    label_base = args.tag or data_path.stem

    if args.base_model:
        results = {
            f"{args.base_model} ZERO-SHOT": run_checkpoint(
                args.base_model, rows, f"{label_base}_zeroshot"
            )
        }
    else:
        checkpoints = [Path(args.checkpoint)] if args.checkpoint else find_checkpoints()
        if not checkpoints:
            print(f"FATAL: no checkpoints found under {CHECKPOINTS}")
            return 1
        results = {}
        for ckpt in checkpoints:
            results[f"{args.label} @ {ckpt.name}"] = run_checkpoint(
                ckpt, rows, f"{label_base}_{ckpt.name}"
            )

    # Fold in a previously-scored zero-shot run on the SAME rows, for a like-for-like delta.
    # Keyed on the split so a table never puts two different distributions side by side.
    zs_path = REPORTS / f"finetuned_{args.split}_zeroshot_examples.jsonl"
    if args.data is None and not args.base_model and zs_path.exists():
        from dataclasses import fields

        from eval_metrics import ExampleScore

        names = {f.name for f in fields(ExampleScore)}
        zs_scores = [
            ExampleScore(**{k: v for k, v in json.loads(l).items() if k in names})
            for l in zs_path.open(encoding="utf-8")
        ]
        results["Qwen3.5-2B ZERO-SHOT (same rows)"] = eval_metrics.aggregate(zs_scores)

    # The Phase 3 qwen3.5-9b zero-shot baseline was measured on data/val.jsonl only.
    base_path = REPORTS / "baseline_qwen3.5-9b_examples.jsonl"
    if args.data is None and args.split == "val" and base_path.exists():
        from dataclasses import fields

        from eval_metrics import ExampleScore

        names = {f.name for f in fields(ExampleScore)}
        base_scores = [
            ExampleScore(**{k: v for k, v in json.loads(l).items() if k in names})
            for l in base_path.open(encoding="utf-8")
        ]
        results["qwen3.5-9b ZERO-SHOT (Phase 3 baseline)"] = eval_metrics.aggregate(base_scores)

    table = eval_metrics.format_comparison_table(results)
    print("\n" + table)
    (REPORTS / f"phase5_{label_base}_comparison.md").write_text(table + "\n", encoding="utf-8")
    eval_metrics.write_csv(results, REPORTS / f"phase5_{label_base}_comparison.csv")
    print(f"\nWrote reports/phase5_{label_base}_comparison.md / .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
