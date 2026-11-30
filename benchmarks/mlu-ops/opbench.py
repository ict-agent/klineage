"""BANG C operator benchmark: generate problems + kernels, evaluate vs torch on MLU.

Runs inside the Cambricon container. Each op becomes a klineage Problem whose
reference is the torch implementation executed on the same device, so the
harness checks correctness and times both under one policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROBLEMS = ROOT / "problems"
KERNELS = ROOT / "kernels"
RESULTS = ROOT / "results"
TASKS = 16  # MLU370: 4 clusters x 4 cores, BLOCK tasks
ALIGN = 128  # vector instructions need 64-byte aligned addresses and counts
FP32_CHUNK = 16384  # 64 KB per buffer
FP16_CHUNK = 32768
TYPES = {"float32": "float", "float16": "half"}
AT = {"float": "float", "half": "at::Half"}
TEMPS = ("tbuf", "a1buf", "a2buf", "a3buf")
ROW_M, ROW_N = 4096, 1024  # reduction shapes
REDUCE_STRIDE = {"float": 32, "half": 64}  # __bang_reduce_sum group size per dtype
BCAST_M, BCAST_N = 1024, 1024
OP_TOL = 1e-2  # same rtol/atol as the harness
# Half partial sums overflow the 1e-2 tolerance for O(100) row sums, so half rows reduce in float.
ROW_SUM = {"float": "__bang_reduce_sum(tbuf, xbuf, N); __sync_compute(); z[r] = row_sum(tbuf, N);",
           "half": "__bang_half2float(fbuf, xbuf, N); __bang_reduce_sum(fbuf, fbuf, N); __sync_compute(); z[r] = (half)row_sumf(fbuf, N);"}


# --------------------------------------------------------------------------- ops
def ops():
    out = []

    def ew(name, dtype, ref, body, scalar, n_in=1, out_dtype=None, category="elementwise"):
        temps = max([TEMPS.index(t) + 1 for t in TEMPS if re.search(rf"\b{t}\b", body)] or [0])
        out.append(dict(name=name, kind="elementwise", dtype=dtype, out_dtype=out_dtype or dtype, ref=ref,
                        body=body, scalar=scalar, n_in=n_in, temps=temps, category=category))

    def bc(name, dtype, ref, body, scalar, category="broadcast"):
        out.append(dict(name=name, kind="broadcast", dtype=dtype, out_dtype=dtype, ref=ref, body=body,
                        scalar=scalar, category=category))

    def rd(name, dtype, ref, body, out_rank, category="reduction"):
        temps = max([TEMPS.index(t) + 1 for t in TEMPS if re.search(rf"\b{t}\b", body)] or [0])
        out.append(dict(name=name, kind="reduction", dtype=dtype, out_dtype=dtype, ref=ref, body=body,
                        out_rank=out_rank, temps=temps, category=category))

    for dtype in TYPES:
        T = TYPES[dtype]
        h = "" if T == "float" else "f16_"
        # --- binary
        for name, instr, expr, tname, scal in (("add", "add", "+", "add", "{x} + {y}"), ("sub", "sub", "-", "sub", "{x} - {y}"), ("mul", "mul", "*", "mul", "{x} * {y}"),
                                               ("maximum", "maximum", "", "maximum", "fmaxf({x}, {y})"), ("minimum", "minimum", "", "minimum", "fminf({x}, {y})")):
            ref = f"def run(x, y): return torch.{tname}(x, y)" if tname in ("maximum", "minimum") else f"def run(x, y): return x {expr} y"
            ew(h + name, dtype, ref, f"__bang_{instr}(zbuf, xbuf, ybuf, vlen);", scal, n_in=2, category="binary")
        ew(h + "div", dtype, "def run(x, y): return x / (y.abs() + 0.5)",
           "__bang_abs(tbuf, ybuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_recip(tbuf, tbuf, vlen); __bang_mul(zbuf, xbuf, tbuf, vlen);",
           "{x} / (fabsf({y}) + 0.5f)", n_in=2, category="binary")
        for name, instr, cmp in (("gt", "gt", ">"), ("ge", "ge", ">="), ("eq", "eq", "==")):
            ew(h + name + "_mask", dtype, f"def run(x, y): return (x {cmp} y).to(x.dtype)",
               f"__bang_{instr}(zbuf, xbuf, ybuf, vlen);", f"({{x}} {cmp} {{y}}) ? 1.0f : 0.0f", n_in=2, category="compare")
        # --- unary
        unary = [
            ("relu", "torch.relu(x)", "__bang_active_relu(zbuf, xbuf, vlen);", "fmaxf({x}, 0.0f)"),
            ("sigmoid", "torch.sigmoid(x)", "__bang_active_sigmoid(zbuf, xbuf, vlen);", "1.0f / (1.0f + expf(-{x}))"),
            ("tanh", "torch.tanh(x)", "__bang_active_tanh(zbuf, xbuf, vlen);", "tanhf({x})"),
            ("exp", "torch.exp(x)", "__bang_active_exp(zbuf, xbuf, vlen);", "expf({x})"),
            ("gelu", "torch.nn.functional.gelu(x)", "__bang_active_gelu(zbuf, xbuf, vlen);", "0.5f * {x} * (1.0f + erff({x} * 0.70710678f))"),
            ("log_abs", "torch.log(x.abs() + 0.5)", "__bang_abs(tbuf, xbuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_log(zbuf, tbuf, vlen);", "logf(fabsf({x}) + 0.5f)"),
            ("sqrt_abs", "torch.sqrt(x.abs() + 0.5)", "__bang_abs(tbuf, xbuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_sqrt(zbuf, tbuf, vlen);", "sqrtf(fabsf({x}) + 0.5f)"),
            ("rsqrt_abs", "torch.rsqrt(x.abs() + 0.5)", "__bang_abs(tbuf, xbuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_rsqrt(zbuf, tbuf, vlen);", "(1.0f / sqrtf(fabsf({x}) + 0.5f))"),
            ("abs", "torch.abs(x)", "__bang_abs(zbuf, xbuf, vlen);", "fabsf({x})"),
            ("neg", "torch.neg(x)", "__bang_mul_scalar(zbuf, xbuf, -1.0, vlen);", "-({x})"),
            ("floor", "torch.floor(x)", "__bang_floor(zbuf, xbuf, vlen);", "floorf({x})"),
            ("ceil", "torch.ceil(x)", "__bang_mul_scalar(tbuf, xbuf, -1.0, vlen); __bang_floor(tbuf, tbuf, vlen); __bang_mul_scalar(zbuf, tbuf, -1.0, vlen);", "ceilf({x})"),
            ("round", "(torch.sign(x) * torch.floor(torch.sign(x).float() * x.float() + 0.5)).to(x.dtype)", "__bang_round(zbuf, xbuf, vlen);", "roundf({x})"),
            ("sin", "torch.sin(x)", "__bang_active_sin(zbuf, xbuf, vlen);", "sinf({x})"),
            ("cos", "torch.cos(x)", "__bang_active_cos(zbuf, xbuf, vlen);", "cosf({x})"),
            ("sign", "torch.sign(x)", "__bang_active_sign(zbuf, xbuf, vlen); __bang_eq_scalar(tbuf, xbuf, 0.0, vlen); __bang_mul_scalar(tbuf, tbuf, -1.0, vlen); __bang_add(zbuf, zbuf, tbuf, vlen);", "({x} > 0.0f) ? 1.0f : (({x} < 0.0f) ? -1.0f : 0.0f)"),
            ("square", "torch.square(x)", "__bang_square(zbuf, xbuf, vlen);", "{x} * {x}"),
            ("recip", "torch.reciprocal(x.abs() + 0.5)", "__bang_abs(tbuf, xbuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_recip(zbuf, tbuf, vlen);", "1.0f / (fabsf({x}) + 0.5f)"),
        ]
        for name, ref, body, scalar in unary:
            ew(h + name, dtype, f"def run(x): return {ref}", body, scalar, category="unary")
        # --- scalar
        for name, ref, body, scalar in (
            ("add_scalar", "x + 0.5", "__bang_add_scalar(zbuf, xbuf, 0.5, vlen);", "{x} + 0.5f"),
            ("sub_scalar", "x - 0.5", "__bang_add_scalar(zbuf, xbuf, -0.5, vlen);", "{x} - 0.5f"),
            ("mul_scalar", "x * 0.5", "__bang_mul_scalar(zbuf, xbuf, 0.5, vlen);", "{x} * 0.5f"),
            ("clamp_min", "torch.clamp(x, min=0.25)", "__bang_maxeq_scalar(zbuf, xbuf, 0.25, vlen);", "fmaxf({x}, 0.25f)"),
            ("clamp_max", "torch.clamp(x, max=0.75)", "__bang_mineq_scalar(zbuf, xbuf, 0.75, vlen);", "fminf({x}, 0.75f)"),
        ):
            ew(h + name, dtype, f"def run(x): return {ref}", body, scalar, category="scalar")
        # --- fused (torch needs several kernels)
        for name, ref, body, scalar, n_in in (
            ("silu", "torch.nn.functional.silu(x)", "__bang_active_sigmoid(zbuf, xbuf, vlen); __bang_mul(zbuf, zbuf, xbuf, vlen);", "{x} / (1.0f + expf(-{x}))", 1),
            ("hardswish", "torch.nn.functional.hardswish(x)", "__bang_add_scalar(zbuf, xbuf, 3.0, vlen); __bang_maxeq_scalar(zbuf, zbuf, 0.0, vlen); __bang_mineq_scalar(zbuf, zbuf, 6.0, vlen); __bang_mul(zbuf, zbuf, xbuf, vlen); __bang_mul_scalar(zbuf, zbuf, 1.0f / 6.0f, vlen);", "{x} * fminf(fmaxf({x} + 3.0f, 0.0f), 6.0f) / 6.0f", 1),
            ("hardsigmoid", "torch.nn.functional.hardsigmoid(x)", "__bang_add_scalar(zbuf, xbuf, 3.0, vlen); __bang_maxeq_scalar(zbuf, zbuf, 0.0, vlen); __bang_mineq_scalar(zbuf, zbuf, 6.0, vlen); __bang_mul_scalar(zbuf, zbuf, 1.0f / 6.0f, vlen);", "fminf(fmaxf({x} + 3.0f, 0.0f), 6.0f) / 6.0f", 1),
            ("mish", "torch.nn.functional.mish(x)", "__bang_taylor3_softplus(tbuf, xbuf, a1buf, a2buf, vlen); __bang_active_tanh(tbuf, tbuf, vlen); __bang_mul(zbuf, xbuf, tbuf, vlen);", "{x} * tanhf(log1pf(expf({x})))", 1),
            ("softplus", "torch.nn.functional.softplus(x)", "__bang_taylor3_softplus(zbuf, xbuf, a1buf, a2buf, vlen);", "log1pf(expf({x}))", 1),
            ("leaky_relu", "torch.nn.functional.leaky_relu(x, 0.1)", "__bang_maxeq_scalar(tbuf, xbuf, 0.0, vlen); __bang_mineq_scalar(zbuf, xbuf, 0.0, vlen); __bang_mul_scalar(zbuf, zbuf, 0.1, vlen); __bang_add(zbuf, zbuf, tbuf, vlen);", "({x} > 0.0f) ? {x} : 0.1f * {x}", 1),
            ("clamp", "torch.clamp(x, -0.5, 0.5)", "__bang_maxeq_scalar(zbuf, xbuf, -0.5, vlen); __bang_mineq_scalar(zbuf, zbuf, 0.5, vlen);", "fminf(fmaxf({x}, -0.5f), 0.5f)", 1),
            ("bias_relu", "torch.relu(x + y)", "__bang_add(zbuf, xbuf, ybuf, vlen); __bang_active_relu(zbuf, zbuf, vlen);", "fmaxf({x} + {y}, 0.0f)", 2),
            ("scale_add", "0.5 * x + y", "__bang_mul_scalar(zbuf, xbuf, 0.5, vlen); __bang_add(zbuf, zbuf, ybuf, vlen);", "0.5f * {x} + {y}", 2),
            ("addcmul", "x + y * y", "__bang_mul(tbuf, ybuf, ybuf, vlen); __bang_add(zbuf, xbuf, tbuf, vlen);", "{x} + {y} * {y}", 2),
            ("gelu_mul", "torch.nn.functional.gelu(x) * y", "__bang_active_gelu(tbuf, xbuf, vlen); __bang_mul(zbuf, tbuf, ybuf, vlen);", "0.5f * {x} * (1.0f + erff({x} * 0.70710678f)) * {y}", 2),
            ("sigmoid_mul", "torch.sigmoid(x) * y", "__bang_active_sigmoid(tbuf, xbuf, vlen); __bang_mul(zbuf, tbuf, ybuf, vlen);", "1.0f / (1.0f + expf(-{x})) * {y}", 2),
            ("div_relu", "torch.relu(x / (y.abs() + 0.5))", "__bang_abs(tbuf, ybuf, vlen); __bang_add_scalar(tbuf, tbuf, 0.5, vlen); __bang_active_recip(tbuf, tbuf, vlen); __bang_mul(zbuf, xbuf, tbuf, vlen); __bang_active_relu(zbuf, zbuf, vlen);", "fmaxf({x} / (fabsf({y}) + 0.5f), 0.0f)", 2),
        ):
            ew(h + name, dtype, f"def run(x{', y' if n_in == 2 else ''}): return {ref}", body, scalar, n_in=n_in, category="fused")
        # --- broadcast over rows: x[M, N] op b[N]
        for name, instr, expr in (("add", "cycle_add", "+"), ("mul", "cycle_mul", "*")):
            bc(h + "row_bcast_" + name, dtype, f"def run(x, b): return x {expr} b", f"__bang_{instr}(zbuf, xbuf, ybuf, vlen, N);", f"{{x}} {expr} {{b}}")
        # --- reductions over the last dim
        rd(h + "row_max", dtype, "def run(x): return x.max(dim=-1).values", "__bang_max(tbuf, xbuf, N); z[r] = tbuf[0];", 1)
        rd(h + "row_sum", dtype, "def run(x): return x.sum(dim=-1)", ROW_SUM["float" if T == "float" else "half"], 1)
        rd(h + "row_mean", dtype, "def run(x): return x.mean(dim=-1)", ROW_SUM["float" if T == "float" else "half"].rstrip(";") + (" / N;" if T == "float" else " / (float)N;"), 1)
        rd(h + "row_argmax", dtype, "def run(x): return x.argmax(dim=-1).to(x.dtype)", "int best = 0; T bestv = xbuf[0]; for (int i = 1; i < N; ++i) if (xbuf[i] > bestv) { bestv = xbuf[i]; best = i; } z[r] = (T)best;", 1)
        rd(h + "softmax", dtype, "def run(x): return torch.softmax(x, dim=-1)",
           "__bang_max(tbuf, xbuf, N); __sync_compute(); __bang_add_scalar(xbuf, xbuf, -tbuf[0], N); __bang_active_exp(xbuf, xbuf, N); __bang_reduce_sum(tbuf, xbuf, N); __sync_compute(); __bang_mul_scalar(xbuf, xbuf, (T)(1.0f / row_sum(tbuf, N)), N); __memcpy(z + r * N, xbuf, N * sizeof(T), NRAM2GDRAM);", 2)
        rd(h + "layernorm", dtype, "def run(x): return torch.nn.functional.layer_norm(x, (x.shape[-1],))",
           "__bang_reduce_sum(tbuf, xbuf, N); __sync_compute(); T mean = row_sum(tbuf, N) / (T)N; __bang_add_scalar(xbuf, xbuf, -mean, N); __bang_mul(tbuf, xbuf, xbuf, N); __bang_reduce_sum(a1buf, tbuf, N); __sync_compute(); T rstd = (T)(1.0f / sqrtf(row_sum(a1buf, N) / N + 1e-5f)); __bang_mul_scalar(xbuf, xbuf, rstd, N); __memcpy(z + r * N, xbuf, N * sizeof(T), NRAM2GDRAM);", 2)
        rd(h + "rmsnorm", dtype, "def run(x): return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)",
           "__bang_mul(tbuf, xbuf, xbuf, N); __bang_reduce_sum(tbuf, tbuf, N); __sync_compute(); T rstd = (T)(1.0f / sqrtf(row_sum(tbuf, N) / N + 1e-5f)); __bang_mul_scalar(xbuf, xbuf, rstd, N); __memcpy(z + r * N, xbuf, N * sizeof(T), NRAM2GDRAM);", 2)
        rd(h + "l2norm", dtype, "def run(x): return torch.nn.functional.normalize(x, dim=-1)",
           "__bang_mul(tbuf, xbuf, xbuf, N); __bang_reduce_sum(tbuf, tbuf, N); __sync_compute(); T rstd = (T)(1.0f / sqrtf(row_sum(tbuf, N) + 1e-12f)); __bang_mul_scalar(xbuf, xbuf, rstd, N); __memcpy(z + r * N, xbuf, N * sizeof(T), NRAM2GDRAM);", 2)
    # --- memory
    out.append(dict(name="copy_fp32", kind="elementwise", dtype="float32", out_dtype="float32", ref="def run(x): return x.clone()",
                    body="__memcpy(zbuf, xbuf, vlen * sizeof(float), NRAM2NRAM);", scalar="{x}", n_in=1, temps=0, category="memory"))
    out.append(dict(name="cast_f32_to_f16", kind="elementwise", dtype="float32", out_dtype="float16", ref="def run(x): return x.half()",
                    body="__bang_float2half_rn(zbuf, xbuf, vlen);", scalar="(half){x}", n_in=1, temps=0, category="memory"))
    out.append(dict(name="cast_f16_to_f32", kind="elementwise", dtype="float16", out_dtype="float32", ref="def run(x): return x.float()",
                    body="__bang_half2float(zbuf, xbuf, vlen);", scalar="(float){x}", n_in=1, temps=0, category="memory"))
    out.append(dict(name="copy_f16", kind="elementwise", dtype="float16", out_dtype="float16", ref="def run(x): return x.clone()",
                    body="__memcpy(zbuf, xbuf, vlen * sizeof(half), NRAM2NRAM);", scalar="{x}", n_in=1, temps=0, category="memory"))
    # --- GEMM: y[M, N] = x[M, K] @ w[K, N]
    for m, k, n in ((128, 256, 256), (256, 512, 512)):
        out.append(dict(name=f"matmul_fp32_outer_{m}x{k}x{n}", kind="gemm_outer", dtype="float32", out_dtype="float32",
                        ref="def run(x, w): return x @ w", category="gemm", shape=(m, k, n)))
        out.append(dict(name=f"gemm_fp32_vecdot_{m}x{k}x{n}", kind="gemm_vecdot", dtype="float32", out_dtype="float32",
                        ref="def run(x, w): return x @ w.t()", category="gemm", shape=(m, k, n)))
    return out


# --------------------------------------------------------------------------- codegen
def chunk_for(dtype):
    return FP16_CHUNK if dtype == "float16" else FP32_CHUNK


def buffers(dtype, out_dtype, n_in, temps, chunk):
    T, O = TYPES[dtype], TYPES[out_dtype]
    lines = [f"  __nram__ {T} xbuf[{chunk}];"]
    if n_in == 2:
        lines.append(f"  __nram__ {T} ybuf[{chunk}];")
    lines.append(f"  __nram__ {O} zbuf[{chunk}];")
    lines += [f"  __nram__ {T} {TEMPS[i]}[{chunk}];" for i in range(temps)]
    return "\n".join(lines)


def ptr(dtype, tensor, const=True):
    return f"reinterpret_cast<{'const ' if const else ''}{TYPES[dtype]}*>({tensor}.data_ptr<{AT[TYPES[dtype]]}>())"


def wrapper(dtype, out_dtype, args, device, host_body):
    return f'''#include <torch/extension.h>
#include "framework/core/MLUStream.h"
#include "framework/core/mlu_guard.h"
#include <bang.h>
#include <math.h>

using namespace torch_mlu;
#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))
#define TASKS {TASKS}

{device}

void kernel({", ".join(f"torch::Tensor {a}" for a in args)}) {{
  const torch_mlu::mlu::MLUGuard guard({args[0]}.device());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream({args[0]}.get_device());
  cnrtDim3_t dim = {{TASKS, 1, 1}};
  auto z = {ptr(out_dtype, "output", const=False)};
{host_body}
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {{
  module.def("kernel", &kernel);
}}
'''


def elementwise_source(op):
    dtype, out_dtype = op["dtype"], op["out_dtype"]
    T, O = TYPES[dtype], TYPES[out_dtype]
    chunk, unit, n_in = chunk_for(dtype), ALIGN, op["n_in"]
    yparam = f", const {T}* y" if n_in == 2 else ""
    ycopy = f"      __memcpy(ybuf, y + start + off, vlen * sizeof({T}), GDRAM2NRAM);\n" if n_in == 2 else ""
    compute = f"      {op['body']}\n      __sync_compute();\n" if op["body"] else ""
    scalar = op["scalar"].format(x="x[idx]", y="y[idx]")
    scalar_line = f"z[idx] = ({O})((float)({scalar}));"
    device = f'''
#define CHUNK {chunk}
#define ALIGN {unit}

__mlu_entry__ void op_kernel(const {T}* x{yparam}, {O}* z, int n) {{
{buffers(dtype, out_dtype, n_in, op["temps"], chunk)}
  int per = CEIL_DIV(CEIL_DIV(n, taskDim), ALIGN) * ALIGN;
  int start = taskId * per;
  if (start >= n) return;
  int count = per < n - start ? per : n - start;
  for (int off = 0; off < count; off += CHUNK) {{
    int len = CHUNK < count - off ? CHUNK : count - off;
    int vlen = len / ALIGN * ALIGN;
    if (vlen > 0) {{
      __memcpy(xbuf, x + start + off, vlen * sizeof({T}), GDRAM2NRAM);
{ycopy}      __sync_io();
{compute}      __memcpy(z + start + off, zbuf, vlen * sizeof({O}), NRAM2GDRAM);
      __sync_io();
    }}
    for (int i = vlen; i < len; ++i) {{
      int idx = start + off + i;
      {scalar_line}
    }}
  }}
}}'''
    ycall = f", {ptr(dtype, 'y')}" if n_in == 2 else ""
    host = f"  const int n = x.numel();\n  op_kernel<<<dim, CNRT_FUNC_TYPE_BLOCK, queue>>>({ptr(dtype, 'x')}{ycall}, z, n);"
    return wrapper(dtype, out_dtype, ["x"] + (["y"] if n_in == 2 else []) + ["output"], device, host)


def broadcast_source(op):
    dtype = op["dtype"]
    T = TYPES[dtype]
    chunk = 16384
    scalar = op["scalar"].format(x="x[idx]", b="b[col]")
    device = f'''
#define CHUNK {chunk}

__mlu_entry__ void op_kernel(const {T}* x, const {T}* b, {T}* z, int M, int N) {{
{buffers(dtype, dtype, 2, 0, chunk)}
  __memcpy(ybuf, b, N * sizeof({T}), GDRAM2NRAM);
  __sync_io();
  int rows = CEIL_DIV(M, taskDim);
  int r0 = taskId * rows;
  int r1 = r0 + rows < M ? r0 + rows : M;
  int total = (r1 - r0) * N;
  const {T}* xr = x + (size_t)r0 * N;
  {T}* zr = z + (size_t)r0 * N;
  for (int off = 0; off < total; off += CHUNK) {{
    int len = CHUNK < total - off ? CHUNK : total - off;
    int vlen = len / N * N;
    __memcpy(xbuf, xr + off, vlen * sizeof({T}), GDRAM2NRAM);
    __sync_io();
    {op["body"]}
    __sync_compute();
    __memcpy(zr + off, zbuf, vlen * sizeof({T}), NRAM2GDRAM);
    __sync_io();
    for (int i = vlen; i < len; ++i) {{
      int idx = r0 * N + off + i, col = (off + i) % N;
      z[idx] = ({T})((float)({scalar}));
    }}
  }}
}}'''
    host = f"  const int M = x.size(0), N = x.size(1);\n  op_kernel<<<dim, CNRT_FUNC_TYPE_BLOCK, queue>>>({ptr(dtype, 'x')}, {ptr(dtype, 'b')}, z, M, N);"
    return wrapper(dtype, dtype, ["x", "b", "output"], device, host)


def reduction_source(op):
    dtype = op["dtype"]
    T = TYPES[dtype]
    body = op["body"].replace("(T)", f"({T})").replace("T mean", f"{T} mean").replace("T rstd", f"{T} rstd").replace("T bestv", f"{T} bestv").replace("sizeof(T)", f"sizeof({T})")
    device = f'''
#define MAX_N {ROW_N}
#define REDUCE_STRIDE {REDUCE_STRIDE[T]}

// __bang_reduce_sum on this arch sums fixed-size groups (32 for float, 64 for half);
// partial sums land at buf[0], buf[stride], ... and the other lanes hold garbage.
__mlu_func__ {T} row_sum(const {T}* buf, int n) {{
  float total = 0.f;
  for (int i = 0; i < n; i += REDUCE_STRIDE) total += (float)buf[i];
  return ({T})total;
}}

__mlu_func__ float row_sumf(const float* buf, int n) {{
  float total = 0.f;
  for (int i = 0; i < n; i += 32) total += buf[i];
  return total;
}}

__mlu_entry__ void op_kernel(const {T}* x, {T}* z, int M, int N) {{
{buffers(dtype, dtype, 1, op["temps"], ROW_N)}
  __nram__ float fbuf[MAX_N];
  for (int r = taskId; r < M; r += taskDim) {{
    __memcpy(xbuf, x + (size_t)r * N, N * sizeof({T}), GDRAM2NRAM);
    __sync_io();
    {body}
    __sync_io();
  }}
}}'''
    host = (f"  const int M = x.size(0), N = x.size(1);\n"
            f"  cnrtDim3_t dim2 = {{(unsigned)(M < TASKS ? M : TASKS), 1, 1}};\n"
            f"  op_kernel<<<dim2, CNRT_FUNC_TYPE_BLOCK, queue>>>({ptr(dtype, 'x')}, z, M, N);")
    return wrapper(dtype, dtype, ["x", "output"], device, host)


def gemm_bang_source(op):
    m, k, n = op["shape"]
    RB, KB, NB = 16, 64, 128
    device = f'''
#define M {m}
#define K {k}
#define N {n}
#define RB {RB}
#define KB {KB}
#define NB {NB}

// Tiled GEMM on the vector engine: y[M, N] = x[M, K] @ w[K, N].
__mlu_entry__ void gemm_kernel(const float* x, const float* w, float* y) {{
  __nram__ float xb[RB * KB];
  __wram__ float wb[KB * NB];
  __nram__ float yb[RB * NB];
  __nram__ float tb[RB * NB];
  for (int mb = taskId * RB; mb < M; mb += taskDim * RB) {{
    for (int nb = 0; nb < N; nb += NB) {{
      __bang_write_zero(yb, RB * NB);
      __sync_compute();
      for (int kb = 0; kb < K; kb += KB) {{
        for (int i = 0; i < RB; ++i)
          __memcpy(xb + i * KB, x + (size_t)(mb + i) * K + kb, KB * sizeof(float), GDRAM2NRAM);
        for (int i = 0; i < KB; ++i)
          __memcpy(wb + i * NB, w + (size_t)(kb + i) * N + nb, NB * sizeof(float), GDRAM2WRAM);
        __sync_io();
        __bang_matmul(tb, xb, wb, RB, KB, NB);
        __sync_compute();
        __bang_add(yb, yb, tb, RB * NB);
        __sync_compute();
      }}
      for (int i = 0; i < RB; ++i)
        __memcpy(y + (size_t)(mb + i) * N + nb, yb + i * NB, NB * sizeof(float), NRAM2GDRAM);
      __sync_io();
    }}
  }}
}}'''
    host = (f"  cnrtDim3_t dim2 = {{(unsigned)({m} / RB < TASKS ? {m} / RB : TASKS), 1, 1}};\n"
            "  gemm_kernel<<<dim2, CNRT_FUNC_TYPE_BLOCK, queue>>>(x.data_ptr<float>(), w.data_ptr<float>(), z);")
    return wrapper("float32", "float32", ["x", "w", "output"], device, host)


def gemm_outer_source(op):
    m, k, n = op["shape"]
    TN = 128
    device = f'''
#define M {m}
#define K {k}
#define N {n}
#define TN {TN}

// Outer-product accumulation on the vector engine: y[M, N] = x[M, K] @ w[K, N].
__mlu_entry__ void gemm_kernel(const float* x, const float* w, float* y) {{
  __nram__ float xb[K];
  __nram__ float acc[TN];
  __nram__ float wr[TN];
  for (int i = taskId; i < M; i += taskDim) {{
    __memcpy(xb, x + (size_t)i * K, K * sizeof(float), GDRAM2NRAM);
    __sync_io();
    for (int j0 = 0; j0 < N; j0 += TN) {{
      __bang_write_zero(acc, TN);
      __sync_compute();
      for (int p = 0; p < K; ++p) {{
        __memcpy(wr, w + (size_t)p * N + j0, TN * sizeof(float), GDRAM2NRAM);
        __sync_io();
        __bang_mul_scalar(wr, wr, xb[p], TN);
        __bang_add(acc, acc, wr, TN);
        __sync_compute();
      }}
      __memcpy(y + (size_t)i * N + j0, acc, TN * sizeof(float), NRAM2GDRAM);
      __sync_io();
    }}
  }}
}}'''
    host = "  cnrtDim3_t dim2 = {(unsigned)(M < TASKS ? M : TASKS), 1, 1};\n  gemm_kernel<<<dim2, CNRT_FUNC_TYPE_BLOCK, queue>>>(x.data_ptr<float>(), w.data_ptr<float>(), z);".replace("(M ", f"({m} ")
    return wrapper("float32", "float32", ["x", "w", "output"], device, host)


def gemm_vecdot_source(op):
    m, k, n = op["shape"]
    TN = 32
    device = f'''
#define M {m}
#define K {k}
#define N {n}
#define TN {TN}

// Row-wise dot products on the vector engine: y[M, N] = x[M, K] @ w[N, K].T.
__mlu_entry__ void gemm_kernel(const float* x, const float* w, float* y) {{
  __nram__ float xb[K];
  __nram__ float wb[TN * K];
  __nram__ float tb[K];
  __nram__ float s[K];
  for (int i = taskId; i < M; i += taskDim) {{
    __memcpy(xb, x + (size_t)i * K, K * sizeof(float), GDRAM2NRAM);
    __sync_io();
    for (int j0 = 0; j0 < N; j0 += TN) {{
      int tn = TN < N - j0 ? TN : N - j0;
      for (int j = 0; j < tn; ++j)
        __memcpy(wb + j * K, w + (size_t)(j0 + j) * K, K * sizeof(float), GDRAM2NRAM);
      __sync_io();
      for (int j = 0; j < tn; ++j) {{
        __bang_mul(tb, xb, wb + j * K, K);
        __bang_reduce_sum(s, tb, K);
        __sync_compute();
        float acc = 0.f;
        for (int q = 0; q < K; q += 32) acc += s[q];
        y[(size_t)i * N + j0 + j] = acc;
      }}
      __sync_io();
    }}
  }}
}}'''
    host = "  cnrtDim3_t dim2 = {(unsigned)(M < TASKS ? M : TASKS), 1, 1};\n  gemm_kernel<<<dim2, CNRT_FUNC_TYPE_BLOCK, queue>>>(x.data_ptr<float>(), w.data_ptr<float>(), z);".replace("(M ", f"({m} ")
    return wrapper("float32", "float32", ["x", "w", "output"], device, host)


def kernel_source(op):
    return {"elementwise": elementwise_source, "broadcast": broadcast_source, "reduction": reduction_source,
            "gemm_bang": gemm_bang_source, "gemm_outer": gemm_outer_source, "gemm_vecdot": gemm_vecdot_source}[op["kind"]](op)


# --------------------------------------------------------------------------- problems
def definition(op):
    dtype = op["dtype"]
    if op["kind"] == "elementwise":
        inputs = {"x": {"shape": ["N"], "dtype": dtype, "description": "Input."}}
        if op["n_in"] == 2:
            inputs["y"] = {"shape": ["N"], "dtype": dtype, "description": "Second input."}
        axes, shape = {"N": {"type": "var"}}, ["N"]
        bindings = {"N": 1 << 20 if dtype == "float32" else 1 << 21}
    elif op["kind"] == "broadcast":
        inputs = {"x": {"shape": ["M", "N"], "dtype": dtype}, "b": {"shape": ["N"], "dtype": dtype}}
        axes, shape = {"M": {"type": "var"}, "N": {"type": "var"}}, ["M", "N"]
        bindings = {"M": BCAST_M, "N": BCAST_N}
    elif op["kind"] == "reduction":
        inputs = {"x": {"shape": ["M", "N"], "dtype": dtype}}
        axes = {"M": {"type": "var"}, "N": {"type": "var"}}
        shape = ["M", "N"] if op["out_rank"] == 2 else ["M"]
        bindings = {"M": ROW_M, "N": ROW_N}
    else:
        inputs = {"x": {"shape": ["M", "K"], "dtype": dtype},
                  "w": {"shape": ["N", "K"] if op["kind"] == "gemm_vecdot" else ["K", "N"], "dtype": dtype}}
        axes = {"M": {"type": "var"}, "K": {"type": "var"}, "N": {"type": "var"}}
        shape = ["M", "N"]
        bindings = dict(zip("MKN", op["shape"]))
    return {"name": op["name"], "op_type": op["name"], "description": f"{op['name']} (BANG C) vs torch on MLU.",
            "axes": axes, "inputs": inputs,
            "outputs": {"output": {"shape": shape, "dtype": op["out_dtype"], "description": "Result."}},
            "constraints": [], "reference": f"import torch\n\n{op['ref']}\n"}, bindings


def write_op(op):
    from klineage.artifact.problem import load_problem, problem_reference

    defn, bindings = definition(op)
    pdir = PROBLEMS / op["name"]
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "definition.json").write_text(json.dumps(defn, indent=1))
    (pdir / "workloads.jsonl").write_text(json.dumps({
        "definition": op["name"],
        "workload": {"uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, "klineage-mlu-opbench/" + op["name"])),
                     "axes": bindings, "inputs": {k: {"type": "random"} for k in defn["inputs"]}}}) + "\n")
    (pdir / "target.json").write_text(json.dumps({"name": op["name"], "language": "bangc", "platform": "mlu"}) + "\n")
    kdir = KERNELS / op["name"] / "submission"
    (kdir / "solution").mkdir(parents=True, exist_ok=True)
    (kdir.parent / "metadata.json").write_text(json.dumps({
        "name": op["name"], "problem": problem_reference(pdir, load_problem(pdir)), "compile_flags": []}))
    (kdir / "config.toml").write_text(
        f'[solution]\nname = "{op["name"]}"\ndefinition = "{op["name"]}"\nauthor = "opbench"\n\n'
        f'[build]\nlanguage = "bangc"\nentry_point = "kernel.mlu::kernel"\ndestination_passing_style = true\n')
    (kdir / "solution" / "kernel.mlu").write_text(kernel_source(op))


# --------------------------------------------------------------------------- runner
def compile_check(op):
    """Compile kernel.mlu with cncc exactly as torch_mlu's JIT would; return the first error."""
    import subprocess
    import sysconfig
    from torch_mlu.utils.cpp_extension import include_paths

    src = KERNELS / op["name"] / "submission" / "solution" / "kernel.mlu"
    out = ROOT / "check" / f"{op['name']}.o"
    out.parent.mkdir(exist_ok=True)
    cmd = ["cncc", "-c", "-O3", f"--bang-mlu-arch={BANG_ARCH}", "-std=c++17", f"-I{sysconfig.get_paths()['include']}",
           *map(lambda p: f"-I{p}", include_paths()), str(src), "-o", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode == 0:
        return ""
    errors = [line for line in proc.stderr.splitlines() if "error" in line and "Werror" not in line]
    return " | ".join(errors[:3])[:600] or proc.stderr[-600:]


BANG_ARCH = "mtp_372"


def steady_state(op, repeat=50, trials=3):
    """Back-to-back latency of the candidate and the torch reference (no per-call sync).

    The harness policy syncs after every call, so launch latency dominates small
    kernels; this is the throughput view. Elementwise inputs are 4x larger here.
    """
    import statistics
    import torch
    import torch_mlu  # noqa: F401
    from torch_mlu.utils.cpp_extension import load

    defn, bindings = definition(op)
    if op["kind"] == "elementwise":
        bindings = {**bindings, "N": bindings["N"] * 4}
    torch.manual_seed(0)
    inputs = [torch.randn([bindings[a] for a in spec["shape"]], dtype=getattr(torch, spec["dtype"])).to("mlu")
              for spec in defn["inputs"].values()]
    spec = defn["outputs"]["output"]
    out = torch.empty([bindings[a] for a in spec["shape"]], dtype=getattr(torch, spec["dtype"]), device="mlu")
    ns = {"torch": torch}
    exec(op["ref"], ns)
    src = KERNELS / op["name"] / "submission" / "solution" / "kernel.mlu"
    mod = load(name=f"opb_{op['name']}", sources=[str(src)], extra_cflags=["-O3"],
               extra_bang_cflags=["-O3", f"--bang-mlu-arch={BANG_ARCH}"], with_bang=True, verbose=False)

    def timeit(fn):
        medians = []
        for _ in range(trials):
            for _ in range(10):
                fn()
            torch.mlu.synchronize()
            start, end = torch.mlu.Event(enable_timing=True), torch.mlu.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):
                fn()
            end.record()
            end.synchronize()
            medians.append(start.elapsed_time(end) / repeat)
        return statistics.median(medians)

    mod.kernel(*inputs, out)
    torch.mlu.synchronize()
    ok = torch.allclose(out.float(), ns["run"](*inputs).float(), rtol=OP_TOL, atol=OP_TOL)
    return {"ss_correct": ok, "bang_ss_ms": timeit(lambda: mod.kernel(*inputs, out)),
            "torch_ss_ms": timeit(lambda: ns["run"](*inputs)), "ss_axes": bindings}


def evaluate(op):
    import klineage
    from klineage.artifact.problem import load_problem

    rec = {"name": op["name"], "category": op["category"], "dtype": op["dtype"]}
    try:
        write_op(op)
        if (err := compile_check(op)):
            rec.update(compile=False, correct=False, error=f"cncc: {err}")
            return rec
        reply = klineage.evaluate(KERNELS / op["name"], work=RESULTS / op["name"] / "work")
        case = load_problem(PROBLEMS / op["name"]).workloads[0]
        r = reply.validation.workloads.get(case["uuid"])
        rec.update(axes=case["axes"], accepted=reply.accepted, compile=r.compile_passed if r else None,
                   correct=r.correctness_passed if r else None, bang_ms=r.latency_ms if r else None,
                   torch_ms=r.reference_latency_ms if r else None)
        if rec["bang_ms"] and rec["torch_ms"]:
            rec["speedup"] = round(rec["torch_ms"] / rec["bang_ms"], 3)
        if not rec["correct"] or not rec["compile"]:
            logs = sorted((RESULTS / op["name"] / "work").rglob("*.log")) + sorted((RESULTS / op["name"]).rglob("*process.json"))
            detail = ""
            for path in logs[:4]:
                text = path.read_text(errors="replace")
                for line in text.splitlines():
                    if any(key in line for key in ("error", "Error", "mismatch", "exceed", "assert", "Mismatched", "Greatest")) and "Werror" not in line and "bwrap" not in line:
                        detail += line.strip()[:300] + " | "
            rec["diagnostics"] = (str(reply.diagnostics)[:200] + " " + detail)[:900]
        if rec["correct"]:
            rec.update(steady_state(op))
            rec["ss_speedup"] = round(rec["torch_ss_ms"] / rec["bang_ss_ms"], 3)
    except Exception as error:  # noqa: BLE001
        rec["error"] = f"{type(error).__name__}: {error}"[:700]
    return rec


def summarize(records):
    rows = [r for r in records if "error" not in r]
    with (ROOT / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op", "category", "dtype", "axes", "bang_ms", "torch_ms", "speedup", "correct", "bang_ss_ms", "torch_ss_ms", "ss_speedup"])
        for r in rows:
            w.writerow([r["name"], r["category"], r["dtype"], json.dumps(r["axes"]), r["bang_ms"], r["torch_ms"], r.get("speedup"), r["correct"],
                        r.get("bang_ss_ms"), r.get("torch_ss_ms"), r.get("ss_speedup")])
    ok = [r for r in rows if r["correct"]]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else "-"
    lines = ["# BANG C operators vs torch.mlu on MLU370", "",
             f"{len(rows)} evaluated, {len(ok)} numerically correct ({OP_TOL:.0e} tolerance), {len(records) - len(rows)} failed to run.", "",
             "Two timing policies, both on MLU stream events, ms, lower is better:",
             "- **sync** = KLineage harness policy: one call per event pair with a stream sync after each (launch latency included).",
             "- **ss** = steady state: 50 back-to-back calls (throughput view). Elementwise ss inputs are 4x the sync shape.",
             "speedup = torch / BANG; above 1 means the BANG kernel is faster.", "",
             "## Sync policy (harness)", "",
             "| op | dtype | shape | BANG ms | torch ms | speedup | correct |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["category"], r["name"])):
        axes = "x".join(str(v) for v in r["axes"].values())
        lines.append(f"| {r['name']} | {r['dtype']} | {axes} | {fmt(r['bang_ms'])} | {fmt(r['torch_ms'])} | {r.get('speedup', '-')} | {'yes' if r['correct'] else 'NO'} |")
    ss = [r for r in rows if r.get("bang_ss_ms")]
    lines += ["", "## Steady state", "", "| op | shape | BANG ms | torch ms | speedup |", "|---|---|---|---|---|"]
    for r in sorted(ss, key=lambda r: (r["category"], r["name"])):
        axes = "x".join(str(v) for v in r["ss_axes"].values())
        lines.append(f"| {r['name']} | {axes} | {r['bang_ss_ms']:.4f} | {r['torch_ss_ms']:.4f} | {r['ss_speedup']} |")
    wins = [r for r in ss if r["ss_speedup"] > 1]
    geo = lambda key: (math.prod(r[key] for r in ss)) ** (1 / len(ss)) if ss else 0
    lines += ["", f"Steady-state: {len(ss)} ops, BANG faster on {len(wins)}; geometric-mean speedup {geo('ss_speedup'):.2f} "
              f"(sync policy {geo('speedup'):.2f})."]
    bad = [r for r in records if "error" in r or not r.get("correct") or not r.get("compile")]
    if bad:
        lines += ["", "## Failures", ""] + [f"- **{r['name']}**: {(r.get('error') or r.get('diagnostics', '') or '')[:260].replace(chr(10), ' ')}" for r in bad]
    (ROOT / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--category", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="cncc-compile every selected kernel, no evaluation")
    ap.add_argument("--ss-only", action="store_true", help="only add steady-state timing to correct records")
    args = ap.parse_args()
    selected = ops()
    if args.category:
        selected = [o for o in selected if o["category"] == args.category]
    if args.only:
        selected = [o for o in selected if o["name"] in set(args.only.split(","))]
    if args.limit:
        selected = selected[: args.limit]
    if args.check_only:
        import concurrent.futures as cf
        write_op_all = [None] * len(selected)
        with cf.ThreadPoolExecutor(max_workers=16) as pool:
            for op in selected:
                write_op(op)
            errs = dict(zip([o["name"] for o in selected], pool.map(compile_check, selected)))
        bad = {k: v for k, v in errs.items() if v}
        print(f"compiled {len(selected) - len(bad)}/{len(selected)}")
        for k, v in bad.items():
            print(f"- {k}: {v}")
        return
    log = ROOT / "records.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["name"]] = r
    with log.open("a") as f:
        for op in selected:
            prev = done.get(op["name"], {})
            if args.ss_only:
                if not prev.get("correct") or prev.get("bang_ss_ms"):
                    continue
                print(f"== ss {op['name']}", flush=True)
                rec = {**prev, **steady_state(op)}
                rec["ss_speedup"] = round(rec["torch_ss_ms"] / rec["bang_ss_ms"], 3)
            else:
                if prev.get("correct") and prev.get("bang_ss_ms"):
                    continue
                if prev.get("correct"):
                    print(f"== ss {op['name']}", flush=True)
                    rec = {**prev, **steady_state(op)}
                    rec["ss_speedup"] = round(rec["torch_ss_ms"] / rec["bang_ss_ms"], 3)
                else:
                    print(f"== {op['name']}", flush=True)
                    rec = evaluate(op)
            done[rec["name"]] = rec
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps({k: v for k, v in rec.items() if k != "diagnostics"}), rec.get("diagnostics", "")[:400], flush=True)
            summarize(list(done.values()))
    summarize(list(done.values()))
    print("DONE", len(done), flush=True)


if __name__ == "__main__":
    sys.exit(main())
