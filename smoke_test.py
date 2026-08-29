"""Phase 0 smoke test: verify the GPU/CUDA/PyTorch stack works end-to-end on the RTX 5070
(Blackwell, sm_120) before committing to the full baseline/fine-tuning pipeline.

Run: .venv\\Scripts\\python.exe smoke_test.py
"""
import sys
import time


def main() -> int:
    print(f"Python: {sys.version}")

    import torch

    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        return 1

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"device: {name}")
    print(f"compute capability: {cap}")

    if cap[0] < 12:
        print(
            f"WARNING: expected sm_120 (Blackwell) capability (12, x) for RTX 5070, "
            f"got {cap}. Kernels may fall back to a slower path or fail outright."
        )

    # Tiny matmul + backward pass to confirm kernels actually execute on this arch,
    # not just that torch reports CUDA as "available".
    torch.manual_seed(0)
    x = torch.randn(2048, 2048, device="cuda", requires_grad=True)
    w = torch.randn(2048, 2048, device="cuda", requires_grad=True)

    torch.cuda.synchronize()
    t0 = time.time()
    y = (x @ w).sum()
    y.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0

    assert x.grad is not None and w.grad is not None
    print(f"OK: matmul + backward on GPU succeeded in {dt * 1000:.1f} ms")

    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"peak VRAM used: {peak_mb:.1f} MiB")

    print("\nPhase 0 GPU smoke test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
