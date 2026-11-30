from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kernel_fixtures import make_kernel
from problem_fixtures import problem_spec

from klineage.artifact import kernel_layouts
from klineage.backend import get_backend
from klineage.backend.mlu import BANG_ARCH_ENV, MluKernel
from klineage.backend.mlu.timing import DEFAULT_POLICY, check_timing
from klineage.backend.timing import EVENT_SCOPE, TimingPolicy

RUN_MLU = os.environ.get("KLINEAGE_MLU_TESTS") == "1"
SMOKE_TIMEOUT = 60
DEVICE_LIMITS = {
    "name": "MLU580",
    "major": 5,
    "minor": 0,
    "cluster_count": 8,
    "core_num_per_cluster": 4,
    "multi_processor_count": 32,
    "total_memory": 34359738368,
}
FILL_KERNEL = '''
#include <torch/extension.h>
#include "framework/core/MLUStream.h"
#include "framework/core/mlu_guard.h"

__mlu_entry__ void fill_device(float* output, int n) {
  for (int i = taskId; i < n; i += taskDim) {
    output[i] = 1.0f;
  }
}

void fill(torch::Tensor output) {
  const torch_mlu::mlu::MLUGuard guard(output.device());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(output.get_device());
  cnrtDim3_t dim = {1, 1, 1};
  fill_device<<<dim, CNRT_FUNC_TYPE_BLOCK, queue>>>(
      output.data_ptr<float>(), static_cast<int>(output.numel()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fill", &fill);
}
'''


def fake_modules(root, available):
    """Stand in for torch, torch_mlu and its JIT loader without a device."""
    runtime = SimpleNamespace(
        is_available=lambda: available,
        current_device=Mock(return_value=0),
        get_device_properties=Mock(return_value=SimpleNamespace(**DEVICE_LIMITS)),
    )
    torch = SimpleNamespace(
        __version__="2.5.0",
        version=SimpleNamespace(hip=None, cuda=None),
        _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True),
        mlu=runtime,
    )
    torch_mlu = SimpleNamespace(
        __file__=str(root / "torch_mlu/__init__.py"), __version__="2.4.0"
    )
    return {"torch": torch, "torch_mlu": torch_mlu}


class MluTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(
            patch("klineage.backend.mlu.kernel.shutil.which", return_value=None)
        )
        self.modules = fake_modules(self.root, False)
        self.loader = Mock(return_value=object())
        self.extension = SimpleNamespace(load=self.loader)
        self.enterContext(patch.dict(sys.modules, self.modules))
        self.backend = get_backend("bangc")

    def install_toolchain(self):
        home = self.root / "neuware"
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "cncc").write_bytes(b"")
        self.enterContext(patch.dict(os.environ, {"NEUWARE_HOME": str(home)}))
        self.enterContext(patch.dict(sys.modules, {"torch_mlu.utils.cpp_extension": self.extension}))
        return home

    def use_device(self):
        self.modules["torch"].mlu.is_available = lambda: True

    def test_unavailable(self):
        info = self.backend.info()
        self.assertFalse(info["available"])
        self.assertEqual(info["device_type"], "mlu")
        self.assertEqual(info["runtime_version"], "2.4.0")
        self.assertEqual(info["platform"], "cambricon")
        self.assertIsNone(info["architecture"])
        self.assertEqual(info["device_limits"], {})
        json.dumps(info)

    def test_device_info(self):
        self.use_device()
        info = self.backend.info()
        self.assertEqual(info["device"], "mlu:0")
        self.assertEqual(info["device_architecture"], "MLU580")
        self.assertEqual(info["platform"], "cambricon-mlu580")
        self.assertEqual(info["architecture"], "5.0")
        self.assertEqual(info["device_limits"], DEVICE_LIMITS)

    def test_arch_env_overrides_device(self):
        self.use_device()
        self.enterContext(patch.dict(os.environ, {BANG_ARCH_ENV: "mtp_592"}))
        self.assertEqual(self.backend.info()["architecture"], "mtp_592")

    def test_toolchain(self):
        from klineage.backend.mlu.kernel import neuware_home

        home = self.install_toolchain()
        self.assertEqual(neuware_home(), home)
        info = self.backend.info()
        self.assertEqual(Path(info["toolkit"]), home)
        self.assertEqual(Path(info["compiler"]), home / "bin" / "cncc")

    def test_compile_requires_arch(self):
        from klineage.backend.mlu.kernel import compile_native

        self.install_toolchain()
        with self.assertRaisesRegex(RuntimeError, BANG_ARCH_ENV):
            compile_native({"kernel.mlu": FILL_KERNEL}, self.root / "build")

    def test_compile_requires_cncc(self):
        from klineage.backend.mlu.kernel import compile_native

        self.use_device()
        with self.assertRaisesRegex(RuntimeError, "cncc"):
            compile_native({"kernel.mlu": FILL_KERNEL}, self.root / "build")

    def test_compile_passes_arch(self):
        from klineage.backend.mlu.kernel import compile_native

        self.install_toolchain()
        self.use_device()
        self.enterContext(patch.dict(os.environ, {BANG_ARCH_ENV: "mtp_592"}))
        compile_native({"kernel.mlu": FILL_KERNEL}, self.root / "build")
        kwargs = self.loader.call_args.kwargs
        self.assertTrue(kwargs["with_bang"])
        self.assertEqual([Path(p).name for p in kwargs["sources"]], ["kernel.mlu"])
        self.assertEqual(kwargs["extra_bang_cflags"][0], "--bang-mlu-arch=mtp_592")
        self.assertIn("-O3", kwargs["extra_bang_cflags"])
        self.assertIn("-std=c++17", kwargs["extra_cflags"])

    def test_extension_without_jit_load(self):
        from klineage.backend.mlu.kernel import compile_extension

        self.enterContext(patch.dict(sys.modules, {"torch_mlu.utils.cpp_extension": SimpleNamespace()}))
        with self.assertRaisesRegex(RuntimeError, "cpp_extension.load"):
            compile_extension(
                "n", ["k.mlu"], self.root, [], {"extra_cflags": [], "extra_bang_cflags": []}
            )

    def test_layouts(self):
        native, _, python = kernel_layouts(MluKernel)
        self.assertIsNotNone(native.find("submission/solution/kernel.mlu"))
        self.assertIsNotNone(python.find("submission/solution/kernel.py"))
        self.assertEqual(MluKernel.entry_suffixes, (".mlu", ".cpp"))
        self.assertEqual(self.backend.kernel_type, MluKernel)

    def test_timing_rejects_cold_l2(self):
        with self.assertRaisesRegex(ValueError, "cold_l2"):
            check_timing({"scope": EVENT_SCOPE}, TimingPolicy(cold_l2=True))
        check_timing({"scope": EVENT_SCOPE}, DEFAULT_POLICY)
        with self.assertRaisesRegex(ValueError, "current-stream"):
            check_timing({"scope": "other"}, DEFAULT_POLICY)


@unittest.skipUnless(RUN_MLU, "set KLINEAGE_MLU_TESTS=1 on a Cambricon MLU device")
class MluExecutionTests(unittest.TestCase):
    def test_native_compile(self):
        # Exercise the installed cncc, linker and runtime, not a mocked subprocess.
        import torch

        from klineage.backend.mlu.kernel import compile_native

        with tempfile.TemporaryDirectory() as directory:
            module = compile_native({"kernel.mlu": FILL_KERNEL}, Path(directory))
            value = torch.full((32,), float("nan"), device="mlu")
            module.fill(value)
            torch.testing.assert_close(value.cpu(), torch.ones(32))

    def test_sandbox_matmul(self):
        from klineage.harness.sandbox import AgentRuntime, Sandbox, runtime_paths

        runtime = AgentRuntime.local(get_backend("bangc"))
        source = """
import torch, torch_mlu
SIDE = 16
value = torch.ones((SIDE, SIDE), device="mlu")
torch.testing.assert_close((value @ value).cpu(), torch.full((SIDE, SIDE), float(SIDE)))
"""
        with tempfile.TemporaryDirectory() as directory:
            sandbox = Sandbox(
                directory, devices=runtime.device_nodes,
                read_only=(*runtime_paths(runtime.python), *runtime.read_only),
                environment=runtime.environment,
            )
            result = subprocess.run(
                sandbox.command([str(runtime.python), "-c", source]),
                env=sandbox.environment, capture_output=True, text=True,
                timeout=SMOKE_TIMEOUT, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_python_kernel(self):
        from klineage.harness.sandbox import AgentRuntime
        from klineage.server.worker import WorkerRuntime

        runtime = AgentRuntime.local(get_backend("bangc"))
        worker = WorkerRuntime(
            python=runtime.python, device_nodes=runtime.device_nodes,
            read_only=runtime.read_only, environment=runtime.environment,
            timeout=SMOKE_TIMEOUT,
        )
        problem = problem_spec(language="python", platform="mlu", size=16)
        kernel = make_kernel("smoke", problem, {"kernel.py": "def run(a, b): return a @ b\n"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = worker.evaluate(
                kernel, include_paths=(), build_root=root / "build", log_dir=root / "logs"
            )
            diagnostics = "\n".join(
                path.read_text() for path in (root / "logs").rglob("*.log")
            )
            self.assertTrue(result.compile_passed, diagnostics)
            self.assertTrue(result.correctness_passed, diagnostics)
            self.assertGreater(result.latency_ms or 0, 0)


if __name__ == "__main__":
    unittest.main()
