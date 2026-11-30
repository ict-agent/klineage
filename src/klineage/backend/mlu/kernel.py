"""BANG C kernel format, compiler and device metadata."""

import importlib
import os
import shutil
from pathlib import Path
from typing import Any

from klineage.artifact.kernel import KERNEL, Kernel
from klineage.artifact.tree import Node
from klineage.backend.kernel import Backend, BackendKind
from klineage.constants import BUILD_DIRECTORY, KERNEL_METADATA, KNOWLEDGE_ROOT
from klineage.utils import safe_name

from . import timing

CFLAGS = ("-O3", "-std=c++17")
BANG_FLAGS = ("-O3",)

# Exact cncc --bang-mlu-arch target; unset lets torch_mlu pick from the device.
BANG_ARCH_ENV = "BANG_ARCH"
# Compute-architecture list torch_mlu reads itself, such as "5.0".
BANG_ARCH_LIST_ENV = "TORCH_BANG_ARCH_LIST"
NEUWARE_HOME_ENV = "NEUWARE_HOME"
NEUWARE_HOME = Path("/usr/local/neuware_home")
DEVICE_LIMITS = (
    "name",
    "major",
    "minor",
    "cluster_count",
    "core_num_per_cluster",
    "multi_processor_count",
    "total_memory",
    "frequency",
    "dram_bandwidth",
)


def neuware_home() -> Path | None:
    """Locate Neuware like torch_mlu: env, cncc on PATH, then the default root."""
    home = os.environ.get(NEUWARE_HOME_ENV)
    if home:
        return Path(home).resolve()
    compiler = shutil.which("cncc")
    if compiler:
        return Path(compiler).resolve().parent.parent
    return NEUWARE_HOME if NEUWARE_HOME.is_dir() else None


class MluKernel(Kernel):
    """BANG C artifact supporting native sources and Python host entries.

    Native .mlu entries build with cncc through torch_mlu; .cpp host sources
    build with the C++ compiler. The host entry declared in config.toml owns
    bindings and launches; the shared loader adapts the problem's tensor ABI.
    """

    __slots__ = ()
    artifact_kind = "kernel.bangc"
    entry_suffixes = (".mlu", ".cpp")

    @classmethod
    def kernel_spec(cls):
        submission = Node.directory(
            "submission",
            description="BANG C host entry and device implementation. Use cncc through torch_mlu; native entry sources use .mlu or .cpp.",
            children=(
                Node.file(
                    "config.toml",
                    description="[solution] declares name, definition and author. "
                    "[build] declares language, entry_point and destination_passing_style. "
                    "entry_point names a host callable that owns all device launch parameters. "
                    "The entry source supplies its Python/pybind11 binding and obtains the current stream. "
                    'Use language="bangc" for native sources or language="python" for a Python host entry.',
                ),
                Node.directory(
                    "solution",
                    (Node.file("kernel.mlu", description="BANG C host entry and device code."),),
                    description="Complete sources and local headers. An implementation requires config.toml and this directory; "
                    "only a source-free input may omit them.",
                ),
            ),
        )
        return Node.directory(
            ".",
            description="BANG C kernel artifact.\n" + KERNEL.description,
            children=(KERNEL.find(KERNEL_METADATA), submission),
        )

    def build_kernel(
        self, build_root=BUILD_DIRECTORY, *, include_paths=(), strides=None, workload=None
    ):
        from klineage.backend.runtime import BundleLoader

        return BundleLoader(
            build_root, include_paths=include_paths, compiler=compile_native
        ).build(self, backend=MluBackend(), strides=strides, workload=workload)


class MluBackend(Backend):
    """Cambricon discovery and current-stream MLU event timing through torch_mlu.

    Metadata describes the device, the Neuware toolchain and the compilation
    target from BANG_ARCH or the device capability. Event timing rejects
    cold-L2 requests.
    """

    kind = BackendKind.MLU
    language = "bangc"
    device_type = "mlu"
    platform_prefixes = ("mlu", "cambricon", "bang")
    skill_root = KNOWLEDGE_ROOT / "mlu"
    kernel_type = MluKernel
    timing = timing
    # Driver 6.x names cards cambricon_dev<N>; older releases used cambricon<N>.
    device_patterns = ("cambricon_dev[0-9]*", "cambricon[0-9]*", "cambricon_ctl")
    bench = staticmethod(timing.bench)

    def info(self):
        from klineage.backend.runtime import load_torch, runtime_info

        torch = load_torch(self)
        info = runtime_info(self, torch)
        mlu = importlib.import_module("torch_mlu")
        properties = (
            torch.mlu.get_device_properties(torch.mlu.current_device())
            if info["available"]
            else None
        )
        capability = (
            f"{properties.major}.{properties.minor}" if properties is not None else None
        )
        name = getattr(properties, "name", None)
        home = neuware_home()
        compiler = shutil.which("cncc") or (
            str(home / "bin/cncc") if home and (home / "bin/cncc").is_file() else None
        )
        return info | {
            "device_limits": {
                key: getattr(properties, key)
                for key in DEVICE_LIMITS
                if hasattr(properties, key)
            },
            "architecture": (
                os.environ.get(BANG_ARCH_ENV)
                or os.environ.get(BANG_ARCH_LIST_ENV)
                or capability
            ),
            "device_architecture": name,
            "platform": f"cambricon-{safe_name(name.lower(), default='mlu')}"
            if name
            else "cambricon",
            "arch_env": BANG_ARCH_ENV,
            "compiler": compiler,
            "toolkit": str(home) if home else None,
            "torch_mlu": str(Path(mlu.__file__).resolve().parent),
            "runtime_version": getattr(mlu, "__version__", "unknown"),
            "pybind_abi": {
                key: value
                for key in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI")
                if (value := getattr(torch._C, f"_PYBIND11_{key}", None)) is not None
            },
        }


def compile_native(sources, build_root, *, include_paths=(), compile_flags=()):
    from klineage.backend.runtime import COMPILE_LOCK, compile_sources

    # Architecture discovery must not see another build's temporary environment.
    with COMPILE_LOCK:
        options = MluBackend().info() | {
            "extra_cflags": CFLAGS,
            "extra_bang_cflags": (*BANG_FLAGS, *compile_flags),
        }
        if not options["compiler"]:
            raise RuntimeError(f"BANG C requires cncc; set {NEUWARE_HOME_ENV}")
        if not options["architecture"]:
            raise RuntimeError(
                f"Set {BANG_ARCH_ENV} when building without an MLU device"
            )
        return compile_sources(
            sources,
            build_root,
            include_paths,
            options,
            MluKernel.entry_suffixes,
            compile_extension,
        )


def compile_extension(
    name: str, sources: list[str], directory: Path, includes: list[str], options: dict[str, Any]
):
    """Build a pybind extension through torch_mlu's JIT loader."""
    extension = importlib.import_module("torch_mlu.utils.cpp_extension")
    loader = getattr(extension, "load", None)
    if loader is None:
        raise RuntimeError("BANG C kernels require torch_mlu with JIT cpp_extension.load")

    # An explicit target overrides torch_mlu's device-derived --bang-arch.
    bang = list(options["extra_bang_cflags"])
    if arch := os.environ.get(BANG_ARCH_ENV):
        bang.insert(0, f"--bang-mlu-arch={arch}")

    return loader(
        name=name,
        sources=sources,
        extra_cflags=list(options["extra_cflags"]),
        extra_bang_cflags=bang,
        extra_include_paths=includes,
        build_directory=str(directory),
        with_bang=True,
        verbose=False,
    )
