"""Phase 3: zero-shot baseline evaluation of local open-weight models against data/val.jsonl.

For each model in MODEL_REGISTRY: load 4-bit via transformers+bitsandbytes, generate a
completion for every row in the (already stratified, 160-row) val split using the exact same
system prompt that will later be used to build SFT training data, score with eval_metrics.py,
then free the model before loading the next one (single 12GB GPU, one model resident at a time).

Models that fail to load or crash mid-run are logged and skipped -- some of these architectures
are brand new (weeks old) and transformers/bitsandbytes support can lag; a failure here is a
real, reportable data point ("not usable off-the-shelf yet"), not a reason to abort the sweep.

Run: .venv\\Scripts\\python.exe baseline_eval.py [--limit N] [--only KEY]
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import eval_metrics
from eval_metrics import score_example
from prompts import build_messages

ROOT = Path(__file__).resolve().parent
VAL_PATH = ROOT / "data" / "val.jsonl"
REPORTS_DIR = ROOT / "reports"

# --------------------------------------------------------------------------------------
# Model registry -- per plan.md Phase 3 shortlist (verified against primary sources: HF model
# pages, deepmind.google). chat_template_kwargs are passed to tokenizer.apply_chat_template;
# models that don't accept a given kwarg (TypeError) fall back to calling without it.
# --------------------------------------------------------------------------------------

# Ordered by download cost, not importance -- this connection measured ~500KB/s, so a 14-18GB
# fp16 7-9B download can take many hours while a prequantized 4-bit mirror (~2-5GB) takes minutes.
# Run cheap/cached ones first for fast signal, then the expensive ones in the background.
MODEL_REGISTRY = [
    dict(
        key="qwen3.5-2b",
        repo_candidates=["Qwen/Qwen3.5-2B"],  # already downloaded during the smoke test
        chat_template_kwargs={"enable_thinking": False},
        max_new_tokens=1024,
        notes="current-gen small/fast data point",
    ),
    dict(
        key="gemma-4-e4b-it",
        repo_candidates=["unsloth/gemma-4-E4B-it-unsloth-bnb-4bit", "google/gemma-4-E4B-it"],
        chat_template_kwargs={},
        max_new_tokens=1024,
        notes="current-gen, ~4.5B effective params, prequantized mirror confirmed to exist",
    ),
    dict(
        key="typhoon2-qwen2.5-7b",
        repo_candidates=["scb10x/typhoon2-qwen2.5-7b-instruct"],  # no prequant mirror found -- fp16, slow
        chat_template_kwargs={},
        max_new_tokens=1024,
        notes="Thai-specialized, Qwen2.5-7B base, 128K context -- highest task-relevance, worth the wait",
    ),
    dict(
        key="qwen3.5-9b",
        repo_candidates=["Qwen/Qwen3.5-9B"],  # no prequant mirror found -- fp16, slow
        chat_template_kwargs={"enable_thinking": False},
        max_new_tokens=1024,
        notes="current-gen, 201-language support",
    ),
    dict(
        key="llama-sea-lion-v3-8b-it",
        repo_candidates=["aisingapore/Llama-SEA-LION-v3-8B-IT"],  # no prequant mirror found -- fp16, slow
        chat_template_kwargs={},
        max_new_tokens=1024,
        notes="SEA-region specialist, Llama3 base (newer than the v2 in plan.md -- found during"
        " HF verification; using v3 as the more current version of the same family). Lowest"
        " priority of the slow downloads since Typhoon2 already covers Thai-specialization.",
    ),
]


# --------------------------------------------------------------------------------------
# Model loading / generation
# --------------------------------------------------------------------------------------

def _load_one(repo: str, prequantized: bool):
    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if prequantized:
        # the checkpoint already carries its own bnb-4bit quantization_config in config.json;
        # passing another one ourselves would conflict with it.
        model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto", trust_remote_code=True)
    else:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo, quantization_config=quant_config, device_map="auto", trust_remote_code=True
        )
    model.eval()
    return model, tokenizer


def load_model(repo_candidates: list[str]):
    """Tries each repo in order (prequantized bnb-4bit mirrors first when listed, to save
    bandwidth on a slow connection), falling back to the next on failure (e.g. repo doesn't
    exist / private / gated)."""
    last_error = None
    for repo in repo_candidates:
        prequantized = "bnb-4bit" in repo.lower() or "-4bit" in repo.lower()
        try:
            print(f"    trying {repo} (prequantized={prequantized}) ...")
            return _load_one(repo, prequantized), repo
        except Exception as e:  # noqa: BLE001
            print(f"    {repo} failed: {e}")
            last_error = e
    raise RuntimeError(f"all repo candidates failed for {repo_candidates}: {last_error}")


def build_prompt(tokenizer, ocr_text: str, chat_template_kwargs: dict) -> str:
    messages = build_messages(ocr_text)  # no target -> ends after user turn
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **chat_template_kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_one(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, float, int]:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0

    new_tokens = out.shape[1] - input_len
    text = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return text, dt, new_tokens


def free_model(model) -> None:
    del model
    gc.collect()
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Per-model run
# --------------------------------------------------------------------------------------

def run_model(spec: dict, rows: list[dict]) -> tuple[list[eval_metrics.ExampleScore], list[dict]]:
    print(f"\n=== {spec['key']} ({spec['repo_candidates']}) ===")
    print(f"    {spec['notes']}")

    (model, tokenizer), used_repo = load_model(spec["repo_candidates"])
    print(f"    loaded {used_repo}. peak VRAM so far: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB")

    scores = []
    records = []
    for i, row in enumerate(rows):
        prompt = build_prompt(tokenizer, row["input"], spec["chat_template_kwargs"])
        raw, latency_s, n_tokens = generate_one(model, tokenizer, prompt, spec["max_new_tokens"])
        score = score_example(raw, row["target"], row["input"], latency_s=latency_s, output_tokens=n_tokens)
        scores.append(score)
        records.append({"input": row["input"], "target": row["target"], "raw_completion": raw})

        if (i + 1) % 20 == 0 or (i + 1) == len(rows):
            print(f"    {i + 1}/{len(rows)}  json_valid_so_far={sum(s.json_valid for s in scores) / len(scores):.1%}")

    free_model(model)
    return scores, records


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only score the first N val rows (for a quick smoke test)")
    parser.add_argument("--only", type=str, default=None, help="only run the model with this registry key")
    args = parser.parse_args()

    rows = [json.loads(l) for l in VAL_PATH.open(encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Evaluating against {len(rows)} rows from {VAL_PATH.name}")

    REPORTS_DIR.mkdir(exist_ok=True)

    registry = MODEL_REGISTRY
    if args.only:
        registry = [m for m in MODEL_REGISTRY if m["key"] == args.only]
        if not registry:
            print(f"FATAL: no registry entry with key={args.only!r}")
            return 1

    results: dict[str, dict] = {}
    failures: dict[str, str] = {}

    for spec in registry:
        try:
            scores, records = run_model(spec, rows)
        except Exception as e:  # noqa: BLE001 -- a bleeding-edge model failing to load is expected, not fatal
            print(f"    FAILED: {e}")
            traceback.print_exc()
            failures[spec["key"]] = f"{type(e).__name__}: {e}"
            gc.collect()
            torch.cuda.empty_cache()
            continue

        agg = eval_metrics.aggregate(scores)
        results[spec["key"]] = agg
        eval_metrics.write_examples_jsonl(REPORTS_DIR / f"baseline_{spec['key']}_examples.jsonl", scores)
        with open(REPORTS_DIR / f"baseline_{spec['key']}_raw.jsonl", "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"    done. n={agg['n']} json_valid={agg['json_validity_rate']:.1%} item_f1={agg['item_f1_mean']:.1%} recon_pass={agg['reconciliation_pass_rate']:.1%}")

    if results:
        table = eval_metrics.format_comparison_table(results)
        print("\n" + table)
        (REPORTS_DIR / "baseline_comparison.md").write_text(table + "\n", encoding="utf-8")
        eval_metrics.write_csv(results, REPORTS_DIR / "baseline_comparison.csv")

    if failures:
        print("\nFailed models:")
        for k, v in failures.items():
            print(f"  {k}: {v}")
        (REPORTS_DIR / "baseline_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
