"""Phase 0 smoke test: confirm Unsloth's 4-bit QLoRA load + LoRA attach + train step
actually works end-to-end on the RTX 5070 (Blackwell/sm_120) + Windows, using a tiny model
so this stays fast. This is a plumbing check, not a quality check -- Phase 3 evaluates the
real candidate models.

Run: .venv\\Scripts\\python.exe smoke_test_unsloth.py
"""
import torch

from unsloth import FastLanguageModel

MODEL = "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit"  # tiny, pre-quantized -> fast download


def main() -> int:
    print(f"Loading {MODEL} in 4-bit via Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=2048,
        dtype=None,  # auto
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=0,
    )

    FastLanguageModel.for_training(model)

    text = "receipt: MANGO STICKY RICE 295.00 TOTAL 295.00 -> JSON:"
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    print(f"forward loss: {loss.item():.4f}")

    loss.backward()
    print("OK: backward pass through LoRA-wrapped 4-bit model succeeded")

    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"peak VRAM used: {peak_mb:.1f} MiB")

    FastLanguageModel.for_inference(model)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    print("generated:", tokenizer.decode(gen[0], skip_special_tokens=True))

    print("\nPhase 0 Unsloth smoke test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
