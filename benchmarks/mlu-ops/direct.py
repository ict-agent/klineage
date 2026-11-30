"""Load one generated kernel directly and compare against torch; prints real errors."""
import importlib.util
import sys
import traceback
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from torch_mlu.utils.cpp_extension import load

sys.path.insert(0, "/mlu-env/opbench")
import opbench  # noqa: E402

NEUWARE = "/usr/local/neuware"


def build(name):
    op = next(o for o in opbench.ops() if o["name"] == name)
    opbench.write_op(op)
    src = opbench.KERNELS / name / "submission" / "solution" / "kernel.mlu"
    return op, load(name=f"opb_{name}", sources=[str(src)], extra_cflags=["-O3"],
                    extra_bang_cflags=["-O3", "--bang-mlu-arch=mtp_372"], with_bang=True, verbose=False)


def reference(op):
    ns = {"torch": torch}
    exec(op["ref"], ns)
    return ns["run"]


def main(name):
    op, mod = build(name)
    defn, bindings = opbench.definition(op)
    torch.manual_seed(0)
    inputs = {}
    for key, spec in defn["inputs"].items():
        shape = [bindings[a] for a in spec["shape"]]
        inputs[key] = torch.randn(shape, dtype=getattr(torch, spec["dtype"])).to("mlu")
    out_spec = defn["outputs"]["output"]
    out = torch.empty([bindings[a] for a in out_spec["shape"]], dtype=getattr(torch, out_spec["dtype"]), device="mlu")
    expected = reference(op)(*list(inputs.values()))
    try:
        mod.kernel(*(list(inputs.values()) + [out]))
        torch.mlu.synchronize()
    except Exception:
        traceback.print_exc()
        return
    if out.shape != expected.shape:
        print("shape", tuple(out.shape), tuple(expected.shape))
    ok = torch.allclose(out.float(), expected.float(), rtol=1e-2, atol=1e-2)
    diff = (out.float() - expected.float()).abs()
    print(f"{name}: ok={ok} max_abs_diff={diff.max().item():.4g} mean={diff.mean().item():.4g} "
          f"bad={(diff > 1e-2 + 1e-2 * expected.float().abs()).sum().item()}/{out.numel()}")
    if not ok:
        flat = diff.flatten()
        idx = flat.argmax().item()
        print("  worst: out", out.flatten()[idx].item(), "exp", expected.flatten()[idx].item())
        print("  sample out", out.flatten()[:6].tolist(), "exp", expected.flatten()[:6].tolist())
    for trial in range(3):
        start, end = torch.mlu.Event(enable_timing=True), torch.mlu.Event(enable_timing=True)
        for _ in range(5):
            mod.kernel(*(list(inputs.values()) + [out]))
        torch.mlu.synchronize()
        start.record()
        for _ in range(50):
            mod.kernel(*(list(inputs.values()) + [out]))
        end.record()
        end.synchronize()
        print(f"  bang {start.elapsed_time(end) / 50:.3f} ms")
        start.record()
        for _ in range(50):
            reference(op)(*list(inputs.values()))
        end.record()
        end.synchronize()
        print(f"  torch {start.elapsed_time(end) / 50:.3f} ms")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        try:
            main(name)
        except Exception:
            traceback.print_exc()
