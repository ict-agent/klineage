---
name: bangc
description: Write or inspect KLineage BANG C bundles for Cambricon MLU, including cncc compilation, torch_mlu bindings, caller-stream ordering, and cnperf profiling.
---

# BANG C

The service uses Cambricon Neuware and PyTorch with torch_mlu. Tensors use `device="mlu"`.
Use `klineage.info()` for its SoC and toolchain.
Generation agents are device-free by default: the evaluation worker owns MLU
access. Use `klineage.info()` and `klineage.evaluate()`; local `cnmon` and
`torch.mlu` checks do not describe the evaluator's device availability.
Inspect the actual SoC's cores per cluster, NRAM/SRAM/WRAM sizes, alignment,
supported types, and synchronization rules; CUDA thread and shared-memory
assumptions do not describe a BANG C kernel.

## Bundle

Write `submission/config.toml` and implementation text under `submission/solution/`:

```toml
[solution]
name = "candidate"
definition = "<problem definition name>"
author = "klineage"

[build]
language = "bangc"
entry_point = "kernel.mlu::kernel"
destination_passing_style = true
```

The service compiles `.mlu` sources with cncc and `.cpp` host sources with the
C++ compiler through torch_mlu, then loads the pybind11 export. The controller
sets `NEUWARE_HOME`; `BANG_ARCH` may pin the exact `--bang-mlu-arch` target,
otherwise the target comes from the device. Do not guess an architecture from a
marketing model name; read `architecture` and `device_architecture` from
`klineage.info()`.
The default layout has `config.toml` and `solution/kernel.mlu`. Keep binaries,
caches, expert repositories and measurements outside submission/.
Follow an exact layout from `MluKernel.kernel_spec()` (`from klineage.backend.mlu import MluKernel`); other
filenames or headers must be declared in the Kernel class's Node layout.

## Binding and execution

- Export one `PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)` and
  `module.def("kernel", &kernel)` matching entry_point.
- Accept ordered input tensors followed by preallocated outputs. Derive types,
  shapes, and strides from Problem, and write every output on every call.
- Check device, device index, dtype, shape, and strides. `data_ptr<T>()` includes
  the tensor's storage offset; MLU tensors keep PyTorch's strided layout.
- Include `"framework/core/MLUStream.h"` and `"framework/core/mlu_guard.h"` with
  `using namespace torch_mlu;`. Construct `torch_mlu::mlu::MLUGuard guard(tensor.device())`
  and obtain `cnrtQueue_t queue = torch_mlu::getCurMLUStream(tensor.get_device())`.
  Pass that queue to every launch; never create, synchronize, or destroy queues
  inside the measured callable.
- Define the device entry with `__mlu_entry__` and launch with
  `kernel<<<dim, ktype, queue>>>(...)`: `cnrtDim3_t dim` is the task count and
  `cnrtFunctionType_t ktype` selects BLOCK (one task per core) or UNION1/2/4/8/16
  (one task per cluster of cores). Compute `dim` from the inputs on each call.
- Use the installed BANG C API: `__nram__`, `__sram__`, `__wram__` and `__constant__`
  buffers; `__memcpy`/`__memcpy_async` between GDRAM and on-chip memory with
  `GDRAM2NRAM`, `NRAM2GDRAM`, `GDRAM2SRAM`, `SRAM2NRAM`, `NRAM2SRAM` and the
  reverse directions; `__sync_io()`, `__sync_compute()`, `__sync_all()` between
  dependent steps. Vector instructions (`__bang_*`) need 64-byte aligned
  addresses and aligned element counts; handle tails explicitly.
- Expand expert abstractions into native BANG C. Hardware-required execution and
  data transfers remain necessary in a naive implementation. Keep compilation,
  host tensor reads, and device synchronization outside the measured callable.
- The candidate must not call expert libraries (CNNL, CNNL Extra, BangOP) or cache
  outputs. Only the original expert adapter may depend on the supplied repository.

Use `klineage.evaluate(Path("current_kernel"))`; evaluation automatically appends
the complete result under `versions/0`, `versions/1`, ... including failures.
Finish with an accepted latest version; use `klineage.result(best_reply)`
to append an earlier accepted job as the latest version.
Read [bench](../bench/SKILL.md) for correctness, MLU event timing, and evidence.

## Verified intrinsics on MLU370

Measured with cncc 4.15 (`--bang-mlu-arch=mtp_372`, torch_mlu 1.24.1). Headers
carry no documentation; re-verify on other releases with a patterned probe.

- Declarations live in `bang_device_functions_decls.h` under
  `$NEUWARE/lib/clang/*/include/`; grep it for names before using them.
- `__bang_sub_scalar(dst, value, src, n)` computes `value - src`. Subtract with
  `__bang_add_scalar(dst, src, -value, n)`.
- `__bang_relun(dst, src, n, v)` is `max(src, v)`, not leaky ReLU. Compose
  leaky ReLU from `__bang_maxeq_scalar` / `__bang_mineq_scalar` (the scalar
  clamp names; `maximum_scalar` does not exist) and `__bang_mul_scalar`.
- `__bang_reduce_sum` reduces fixed groups and leaves one partial sum per
  group at `dst[0], dst[stride], ...`; other lanes are garbage. The stride is
  32 for `float` and 64 for `half`. Finish with a scalar loop over the partials.
  `__bang_max` and `__bang_argmax` do not share this layout: `__bang_max`
  writes `dst[0]`; `__bang_argmax` returned unusable data, so scan for argmax.
- `__bang_matmul(float*, const float*, const float*, M, K, N)` needs `src1` in
  `__wram__` and its output layout is neither row- nor column-major. Tiled
  scalar or outer-product loops are the predictable fallback.
- `__bang_div` and `__bang_neg` have no float overload; use
  `__bang_active_recip` + `__bang_mul` and `__bang_mul_scalar(-1)`.

## Profile with cnperf

After correctness passes, use Cambricon's performance tool to investigate kernel
bottlenecks. Recent Neuware ships `cnperf-cli` (`record`, `kernel`, `timechart`,
`layer`); older releases ship `cnperf`. Check `cnperf-cli --help` or
`cnperf --help` for the installed version and supported PMU metrics.

Run profiling in a controller-provided MLU-enabled diagnostic environment while
the evaluator is idle; exit that process before the next evaluation. Default
agents have no MLU access, and the evaluation API does not collect cnperf reports.
If profiling is unavailable, retain the error and continue with evaluation timings.

Write `workspace/profile_kernel.py` to build/load a fixed candidate and replay
the problem's shapes, dtypes, layouts and inputs on the caller's stream. Prepare
inputs and warm up before the selected capture. The script must launch the
kernel itself; `klineage.evaluate()` executes in a separate worker.

```bash
profile_script=workspace/profile_kernel.py
profile_python=$(command -v python)
mkdir -p workspace/cnperf
cnperf-cli record -o workspace/cnperf/data "$profile_python" "$profile_script"
cnperf-cli kernel -i workspace/cnperf/data
cnperf-cli timechart -i workspace/cnperf/data -o workspace/cnperf
```

Filter by kernel name so input generation and reference operations are excluded.
Inspect core utilization, IO bandwidth, NRAM/SRAM traffic and queue stalls.
Retain the candidate version, workload, command and report paths under `workspace/`.

Profiling adds overhead. Validate each resulting change with an unprofiled
`klineage.evaluate()` run; its timings determine acceptance.

References: [BANG C operator development guide](https://raw.githubusercontent.com/cambricon/mlu-ops/master/docs/BANG-C-OPS-Develop-Guide.md),
[Cambricon developer docs](https://developer.cambricon.com/),
[torch_mlu extension example](https://github.com/Cambricon/torch_mlu/tree/master/examples/mlu_extension).

The config.toml entry_point is a host callable with all launch parameters defined
in source. Compute dynamic launch dimensions from the inputs and acquire the
current stream on each call. The caller supplies only problem inputs.
