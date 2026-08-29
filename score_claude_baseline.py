"""Scores the manually-produced Claude (Sonnet 5) zero-shot completions in
reports/claude_baseline_completions.jsonl against the answer key in
reports/claude_baseline_sample.jsonl, using the exact same eval_metrics harness as the local
HF models, and folds the result into reports/baseline_comparison.{md,csv} if present.

Run: .venv\\Scripts\\python.exe score_claude_baseline.py
"""
import json
from pathlib import Path

import eval_metrics

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
ANSWER_KEY_PATH = REPORTS / "claude_baseline_sample.jsonl"
COMPLETIONS_PATH = REPORTS / "claude_baseline_completions.jsonl"


def main() -> None:
    answer_key = {}
    for line in ANSWER_KEY_PATH.open(encoding="utf-8"):
        row = json.loads(line)
        answer_key[len(answer_key)] = row  # relies on write order == read order, same as sampling script

    completions = [json.loads(l) for l in COMPLETIONS_PATH.open(encoding="utf-8")]
    assert len(completions) == len(answer_key), f"{len(completions)} completions vs {len(answer_key)} answer-key rows"

    scores = []
    records = []
    for c in completions:
        idx = c["index"]
        gold_row = answer_key[idx]
        score = eval_metrics.score_example(c["raw_completion"], gold_row["target"], gold_row["input"])
        scores.append(score)
        records.append({"input": gold_row["input"], "target": gold_row["target"], "raw_completion": c["raw_completion"]})

        status = "OK" if score.exact_match else ("PARTIAL" if score.item_f1 > 0.5 else "WEAK")
        print(f"[{idx:2d}] {status:8s} item_f1={score.item_f1:.0%} total_exact={score.total_price_exact} recon={score.reconciliation_status}")

    agg = eval_metrics.aggregate(scores)
    print("\n" + eval_metrics.format_comparison_table({"claude-sonnet-5-zeroshot": agg}))

    eval_metrics.write_examples_jsonl(REPORTS / "baseline_claude-sonnet-5-zeroshot_examples.jsonl", scores)
    with open(REPORTS / "baseline_claude-sonnet-5-zeroshot_raw.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # fold into the running comparison table/csv if local-model results already exist
    results = {"claude-sonnet-5-zeroshot": agg}
    csv_path = REPORTS / "baseline_comparison.csv"
    if csv_path.exists():
        import csv as csv_mod

        with open(csv_path, encoding="utf-8") as f:
            for row in csv_mod.DictReader(f):
                name = row.pop("model")
                results[name] = {
                    k: (float(v) if v not in ("", None) else None) for k, v in row.items() if k != "n"
                }
                results[name]["n"] = int(row.get("n", 0)) if row.get("n") else 0
                if "reconciliation_status_breakdown" in results[name]:
                    del results[name]["reconciliation_status_breakdown"]

    table = eval_metrics.format_comparison_table(results)
    (REPORTS / "baseline_comparison_with_claude.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nWrote combined comparison to {REPORTS / 'baseline_comparison_with_claude.md'}")


if __name__ == "__main__":
    main()
