"""Rebuilds the full Phase 3 comparison table from each model's saved per-example scores
(reports/baseline_<key>_examples.jsonl, written by every baseline_eval.py run regardless of
whether it was a full sweep or a single --only run) plus the Claude zero-shot reference.

This avoids the fragile CSV-round-trip approach in score_claude_baseline.py, which only kept
whichever single model's results were in reports/baseline_comparison.csv at the time it last
ran (each `--only` invocation overwrites that file with just its own model).

Run: .venv\\Scripts\\python.exe build_phase3_report.py
"""
import json
from dataclasses import fields
from pathlib import Path

import eval_metrics
from eval_metrics import ExampleScore

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

LOCAL_MODEL_KEYS = [
    "qwen3.5-2b",
    "gemma-4-e4b-it",
    "typhoon2-qwen2.5-7b",
    "qwen3.5-9b",
    "llama-sea-lion-v3-8b-it",
]

_FIELD_NAMES = {f.name for f in fields(ExampleScore)}


def load_scores(path: Path) -> list[ExampleScore]:
    scores = []
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        scores.append(ExampleScore(**{k: v for k, v in d.items() if k in _FIELD_NAMES}))
    return scores


def rescore_from_raw(key: str) -> list[ExampleScore] | None:
    """Re-run the CURRENT scorer over a run's saved raw completions.

    Reading the stored *_examples.jsonl directly would freeze each run's metrics at whatever
    eval_metrics computed on the day it ran: any field added since (the money_exact family)
    is absent from those files and would silently default to False, making every older
    baseline look like it scored 0% on the new columns. The raw completions are the durable
    artifact -- re-scoring them costs no GPU and keeps every row of the table on one scorer.

    Latency and token counts cannot be recovered from raw text, so they are carried across
    from the stored per-example file, matched by position (both files are written in the same
    single pass over the eval rows, by the same loop).
    """
    raw_path = REPORTS / f"baseline_{key}_raw.jsonl"
    if not raw_path.exists():
        return None
    records = [json.loads(l) for l in raw_path.open(encoding="utf-8")]

    perf = []
    ex_path = REPORTS / f"baseline_{key}_examples.jsonl"
    if ex_path.exists():
        perf = [
            (d.get("latency_s"), d.get("output_tokens"))
            for d in (json.loads(l) for l in ex_path.open(encoding="utf-8"))
        ]
    if perf and len(perf) != len(records):
        print(f"  NOTE: {key}: {len(perf)} scored rows vs {len(records)} raw rows -- dropping latency")
        perf = []

    scores = []
    for i, rec in enumerate(records):
        latency, tokens = perf[i] if perf else (None, None)
        scores.append(
            eval_metrics.score_example(
                rec["raw_completion"], rec["target"], rec["input"],
                latency_s=latency, output_tokens=tokens,
            )
        )
    return scores


def main() -> None:
    results: dict[str, dict] = {}

    for key in LOCAL_MODEL_KEYS + ["claude-sonnet-5-zeroshot"]:
        scores = rescore_from_raw(key)
        if scores is None:
            print(f"WARNING: no raw completions for {key}, skipping")
            continue
        label = (
            "claude-sonnet-5-zeroshot (n=20, reference only)"
            if key == "claude-sonnet-5-zeroshot"
            else key
        )
        results[label] = eval_metrics.aggregate(scores)
        # Refresh the stored per-example file so it carries the current metric set too.
        eval_metrics.write_examples_jsonl(REPORTS / f"baseline_{key}_examples.jsonl", scores)

    table = eval_metrics.format_comparison_table(results)
    print(table)

    (REPORTS / "phase3_final_comparison.md").write_text(
        "# Phase 3 - Zero-shot baseline comparison\n\n"
        "Eval set: `data/val.jsonl` (160 rows, stratified). Prompt: the shared system prompt in\n"
        "`prompts.py`. Scoring: `eval_metrics.py`. Decoding: greedy (`do_sample=False`).\n\n"
        "## Methodology note - the two row types are NOT equivalent\n\n"
        "**Local model rows (the first five)** are real automated benchmarks: each checkpoint was\n"
        "downloaded, loaded in 4-bit (bitsandbytes NF4) on the local RTX 5070, and run through\n"
        "`model.generate()` over all 160 val rows by `baseline_eval.py`. The `s/receipt` and\n"
        "`tok/s` columns are measured on that GPU. These are reproducible: re-run\n"
        "`baseline_eval.py --only <key>`.\n\n"
        "**The `claude-sonnet-5-zeroshot` row is not an API benchmark.** No Anthropic API key is\n"
        "configured on this machine and no API call was made. It was produced by the orchestrating\n"
        "Claude Code session (Sonnet 5) reading 20 receipts' raw OCR text from\n"
        "`reports/claude_baseline_inputs_only.jsonl` (a deliberately target-free file) and writing\n"
        "the JSON extractions by hand into `reports/claude_baseline_completions.jsonl`, which were\n"
        "then scored by the same harness. It is a genuine blind zero-shot data point - the gold\n"
        "answers were not visible when the completions were written - but it is **not** rerunnable\n"
        "as a script, has no sampling/temperature control, has no latency numbers (hence `-`), and\n"
        "covers only 20 rows vs 160. An earlier 20-row sample was discarded after its gold targets\n"
        "were read by accident; `sample_claude_baseline.py` excludes those rows by reconstruction.\n\n"
        "Treat it as a rough upper-bound reference for what a frontier model does on this task,\n"
        "not as a directly comparable benchmark entry. **The local-model rows are what the Phase 4\n"
        "base-model decision rests on.**\n\n"
        "## Reading the table\n\n"
        "The leading columns are the stated objective for this model -- get the number of items\n"
        "and their prices exactly right; names only need to be recognizable. All three ignore\n"
        "item names completely.\n\n"
        "- **MONEY EXACT** - `Prices exact` AND the receipt total is also exact. The headline number.\n"
        "- **Prices exact** - the multiset of item prices matches gold exactly (so the item count\n"
        "  matches too). Order-insensitive; duplicate prices must appear the right number of times.\n"
        "- **Count exact** - the item count matches, prices aside.\n"
        "- **Name sim / Name ok** - name similarity over price-matched lines only, so name quality is\n"
        "  reported on lines the model already priced correctly rather than being dragged down by\n"
        "  price errors. `Name ok` is the fraction scoring >= 60/100.\n"
        "- `Item F1` and `Exact match` are the older name-coupled metrics, kept for continuity. They\n"
        "  can look flattering: dropping one line of a 3-line receipt still scores 80% Item F1.\n\n"
        "Every row is scored by the CURRENT `eval_metrics.py`, re-run over each model's saved raw\n"
        "completions, so no row is frozen at an older metric set.\n\n"
        "## Results\n\n" + table + "\n",
        encoding="utf-8",
    )
    eval_metrics.write_csv(results, REPORTS / "phase3_final_comparison.csv")
    print(f"\nWrote {REPORTS / 'phase3_final_comparison.md'} and phase3_final_comparison.csv")


if __name__ == "__main__":
    main()
