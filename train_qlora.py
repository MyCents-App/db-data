"""Phase 4: QLoRA fine-tune of Qwen3.5-2B on the receipt-extraction task.

Trains on data/train_sft.jsonl with completion-only loss (the prompt is masked, so gradient
flows only through the JSON the model must produce), checkpointing on a step cadence for the
Phase 5 checkpoint selection.

Why 2B and not the Phase 3 winner (9B): the 9B run never finished -- it was repeatedly stalled
by VRAM spill on this 12GB card (see CacheCleanupCallback) and only ever produced an
intermediate checkpoint-180. A 2B fits the card with real headroom, trains to completion in a
fraction of the time, and the objective here is numeric extraction rather than reasoning.

Training data is a MIX, not the synthetic set alone (see data_prep.py): 2880 synthetic rows
plus the 99-row real-receipt training split repeated x6 (~17% of the mix). The synthetic set is
a proxy; the real receipts are the deployment distribution, and the earlier synthetic-only 9B
run visibly overfit synthetic quirks (it hallucinated a basket-wide discount on 10 of 167 real
receipts, a field that occurs zero times in the real data).

Chat-template note (verified empirically against Qwen/Qwen3.5-2B's tokenizer, not assumed --
its render is byte-identical to the 9B's, including the stub below):
Qwen3.5's `enable_thinking=False` does NOT drop the reasoning block -- it emits an EMPTY
`<think>\\n\\n</think>\\n\\n` stub as part of the assistant turn. Since `add_generation_prompt=True`
emits that same stub at inference time, the stub is part of the PROMPT, not the completion.
RESPONSE_PART below therefore includes it, so the masking boundary is exactly where real
generation begins and training matches serving. Getting this wrong would train the model to
re-emit the stub (wasted tokens) or to condition on a prefix it never sees at inference.

Run: .venv\\Scripts\\python.exe train_qlora.py [--max-steps N] [--epochs N] [--model REPO]
"""
from __future__ import annotations

import os

# MUST be set before torch initializes its CUDA allocator, hence before the unsloth import
# below -- setting it later is silently ignored.
#
# Why: sequence lengths here span median 903 / p95 1552 / p99 2114 tokens, and the loss-layer
# logits for Qwen3.5's ~248k vocab are huge and transient (seq x 248046 x 2 bytes, plus an fp32
# CE copy and a gradient copy). The allocator therefore repeatedly carves and frees big blocks
# of *different* sizes, and the pool fragments until a request cannot be served from it. On
# Windows/WDDM that does not raise OOM -- it silently spills to system RAM over PCIe, and the
# run degrades ~10x instead of failing. Measured twice on this box at 12GB: 4.8 s/step holding
# steady, then 43 -> 47 s/step with VRAM pinned at 11.8GB and power collapsing 191W -> 64W.
# The usual fix, expandable_segments:True, is NOT available here -- torch 2.11 on Windows warns
# "expandable_segments not supported on this platform" and ignores it. max_split_size_mb is
# supported: it stops the allocator from splitting large cached blocks into small ones, so the
# big transient logit buffers keep finding reusable blocks instead of stranding the pool.
# Paired with group_by_length below (consecutive steps get similar-sized allocations) and a
# 10-step empty_cache cadence.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import argparse
import json
from pathlib import Path

# unsloth must be imported before transformers/trl for its patches to apply cleanly
from unsloth import FastLanguageModel  # noqa: I001  (import order is load-bearing)
from unsloth.chat_templates import train_on_responses_only

import gc

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer


class CacheCleanupCallback(TrainerCallback):
    """Periodically release cached-but-unused CUDA blocks.

    Why this exists: on a 12GB card with Qwen3.5's ~248k vocab, the loss-layer logits for a long
    sequence are large and transient (2048 x 248046 x 2 bytes ~= 1GB, plus an fp32 CE copy and a
    gradient copy). Sequence lengths here vary a lot (median 914, p99 2099 tokens), so the
    allocator repeatedly carves and frees differently-sized big blocks and the pool fragments.

    Observed signature when this goes unmanaged: training starts at 7 s/step from a clean state,
    then decays 18 -> 60 -> 130 s/step while GPU power drops 173W -> 60W and temperature 71C ->
    47C. That is not compute -- Windows/WDDM silently spills to system RAM over PCIe instead of
    raising OOM, so the run degrades ~20x rather than failing. Reclaiming the pool on a fixed
    cadence keeps headroom below the ceiling and avoids the spill.
    """

    def __init__(self, every_n_steps: int = 25):
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step and state.global_step % self.every_n_steps == 0:
            gc.collect()
            torch.cuda.empty_cache()
        return control

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CHECKPOINTS = ROOT / "checkpoints"

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
MAX_SEQ_LENGTH = 2048

# Exact literals from the rendered template (see module docstring).
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load_sft_dataset(path: Path) -> Dataset:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return Dataset.from_list(rows)


def drop_overlength(ds: Dataset, tokenizer, max_len: int) -> Dataset:
    """Drop rows that would be truncated, rather than letting the trainer cut them.

    Truncation happens at the RIGHT, which is where the assistant's target JSON lives -- so a
    truncated row does not merely lose information, it teaches the model that a JSON object may
    stop mid-structure. Measured on this dataset: median 914, p99 2099, max 2528 tokens, so 39
    rows (1.35%) exceed 2048. Dropping is strictly better than training on a corrupted target.
    """
    # NOTE: pass text= explicitly. Unsloth hands back a MULTIMODAL PROCESSOR for Qwen3.5 (it is a
    # VL model), and a positional call is interpreted as an image source -- it fails deep inside
    # qwen3_vl image preprocessing with a confusing "Incorrect padding" base64 error.
    inner = getattr(tokenizer, "tokenizer", tokenizer)

    keep, dropped = [], 0
    for row in ds:
        n = len(inner(text=row["text"])["input_ids"])
        if n <= max_len:
            keep.append(row)
        else:
            dropped += 1
    print(f"drop_overlength: kept {len(keep)}, dropped {dropped} rows longer than {max_len} tokens")
    return Dataset.from_list(keep)


def format_dataset(ds: Dataset, tokenizer) -> Dataset:
    def _fmt(batch):
        texts = [
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    return ds.map(_fmt, batched=True, remove_columns=list(ds.features))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="override epochs; -1 disables (use for smoke tests)")
    # micro-batch MUST stay at 1 on this card, even though the 2B model itself is small.
    # Measured, not assumed: micro-batch 2 was tried and reproduced the exact spill signature
    # this file documents elsewhere -- 5.2 s/step for ~35 steps, then 47 -> 59 -> 71 s/step with
    # VRAM pinned at 11.8/12.2 GB and power collapsing 173W -> 59W at "100% utilization".
    # The binding constraint is NOT model size: it is the loss layer, whose logits cost
    # micro_batch x seq_len x 248046 x 2 bytes (plus an fp32 CE copy and a gradient copy).
    # That term is identical for the 2B and the 9B because they share the ~248k vocabulary, so
    # a smaller model buys no room for a bigger micro-batch. Raise grad-accum instead.
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    # dropout=0 keeps Unsloth's fast LoRA path (any nonzero value makes it fall back to a
    # slower patched path -- measured ~23s/step either way is already the bulk of a ~3.5h run).
    # Regularization instead comes from the small step count + per-epoch checkpoint selection
    # on val metrics in Phase 5, which is what actually guards against overfitting here.
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--output", default=None, help="default: checkpoints/<model-slug>-qlora")
    parser.add_argument("--resume", default=None, help="path to a checkpoint-N dir to resume from")
    # 10, not 25: at 25 the pool was observed drifting most of the way to the ceiling between
    # reclaims, recovering once, then spilling for good. Reclaiming more often is cheap.
    parser.add_argument("--cache-cleanup-steps", type=int, default=10, help="empty the CUDA cache every N steps (see CacheCleanupCallback)")
    parser.add_argument("--save-steps", type=int, default=55, help="checkpoint every N steps (~epoch/4) so a stall costs little and selection has candidates")
    # In-training eval is OFF by default and that is deliberate, not an oversight.
    # Qwen3.5's vocabulary is ~248k tokens, so eval logits cost roughly
    # seq_len x 248046 x 4 bytes ~= 800 MB PER SAMPLE. The first attempt at this run did
    # complete its epoch-1 eval (eval_loss 0.062) but left the CUDA caching allocator expanded
    # and fragmented at the 12GB ceiling; training then resumed into a nearly-full pool and
    # WDDM silently spilled to system RAM over PCIe -- step time collapsed 22s -> 260s with
    # power draw dropping 178W -> 59W (memory thrash, not compute). Nothing is lost by
    # disabling it: checkpoint selection is generation-based via eval_finetuned.py, which
    # scores real item-F1 / total-exact / reconciliation. eval_loss was only cosmetic.
    parser.add_argument("--in-training-eval", action="store_true", help="re-enable per-epoch eval loss (see caveat above)")
    args = parser.parse_args()
    if args.output is None:
        args.output = str(CHECKPOINTS / f"{args.model.split('/')[-1].lower()}-qlora")
    print(f"Output dir: {args.output}")

    print(f"Loading {args.model} in 4-bit ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,  # auto -> bf16 on this GPU
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.rank * 2,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
    )

    train_ds = format_dataset(load_sft_dataset(DATA / "train_sft.jsonl"), tokenizer)
    val_ds = format_dataset(load_sft_dataset(DATA / "val_sft.jsonl"), tokenizer)
    train_ds = drop_overlength(train_ds, tokenizer, MAX_SEQ_LENGTH)
    print(f"train rows: {len(train_ds)}  val rows: {len(val_ds)}")
    print(f"\n--- sample formatted row (first 600 chars) ---\n{train_ds[0]['text'][:600]}\n---\n")

    # Guard: the masking literals must actually occur in the rendered text, otherwise
    # train_on_responses_only silently trains on everything (or nothing).
    sample_text = train_ds[0]["text"]
    for label, part in [("instruction", INSTRUCTION_PART), ("response", RESPONSE_PART)]:
        if part not in sample_text:
            raise SystemExit(
                f"FATAL: {label} marker {part!r} not found in the rendered chat template. "
                "The template changed -- re-probe it before training, do not guess."
            )

    config = SFTConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        bf16=True,
        max_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,  # one receipt per example; packing would blur example boundaries
        # Batch similar-length rows together. With micro_batch=1 this is not about padding
        # waste -- it is an allocator measure. Lengths here span 903 (median) to 2114 (p99), and
        # feeding them in random order makes every step request a differently-sized logit buffer,
        # which is what fragments the pool and triggers the WDDM spill described at the top of
        # this file. Grouping makes consecutive requests near-identical in size, so blocks get
        # reused instead of stranded.
        group_by_length=True,
        eval_strategy="epoch" if (args.in_training_eval and args.max_steps == -1) else "no",
        per_device_eval_batch_size=1,
        eval_accumulation_steps=1,  # never hold all eval logits (248k vocab) on GPU at once
        # Save every N steps rather than only per-epoch: this run has twice been stalled by VRAM
        # spill mid-epoch, and per-epoch saves meant a stall cost every step since the last epoch
        # boundary. Step saves cap the blast radius at ~N steps.
        save_strategy="steps" if args.max_steps == -1 else "no",
        save_steps=args.save_steps,
        # Keep every checkpoint of this run: Phase 5 selects among them on real_val, so
        # silently evicting the early ones would remove the under-trained end of the curve --
        # exactly where the best checkpoint sits when a small real split is being fitted.
        save_total_limit=None,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds if args.in_training_eval else None,
        args=config,
        callbacks=[CacheCleanupCallback(every_n_steps=args.cache_cleanup_steps)],
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    # Verify masking actually took effect: the labels for a sample must be -100 over the prompt
    # and real token ids over the JSON completion only.
    sample = trainer.train_dataset[0]
    labels = sample["labels"]
    n_masked = sum(1 for t in labels if t == -100)
    n_kept = len(labels) - n_masked
    decoded_kept = tokenizer.decode([t for t in labels if t != -100])
    print(f"masking check: {n_masked} masked / {n_kept} trained tokens")
    print(f"trained span decodes to: {decoded_kept[:300]!r}")
    if n_kept == 0 or n_kept == len(labels):
        raise SystemExit("FATAL: completion-only masking did not apply correctly.")

    print(f"\nStarting training. VRAM before: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    if args.resume:
        print(f"Resuming from {args.resume}")
    stats = trainer.train(resume_from_checkpoint=args.resume)
    print(f"\nDone. peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
    print(stats)

    final_dir = Path(args.output) / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved final adapter to {final_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
