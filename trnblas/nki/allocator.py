"""Per-kernel choice of the NKI allocator for device launches (#148).

On the TorchNeuron path NKI compiles every trnblas kernel with neuronx-cc
allocation and scheduling: ``CompileKernel._compile_opts`` applies
``disable_backend_optimizations()`` unless the environment variable
``NKI_COMPILE_MODE`` names a compile mode. ``NKI_COMPILE_MODE=enable-alloc=linear``
selects NKI's linear-scan allocator (ring mode) instead. On Trn2 (window 9,
SDK 2.33.1, nki 0.7.0, trnblas#147) linear-scan allocation made
``pair_energy_sym`` 1.17x faster at LNC=2 and 1.21x at LNC=1 with bitwise
equal outputs: the DF-MP2 energy step at (nocc, nvir, naux) = (64, 512, 2048)
went from 127.1 to 108.3 ms. Most other kernels got slower: the GEMM tiles,
ragged and LNC GEMMs 0.32-0.99x, ``fused_gemm_energy`` 0.48x, SYRK 0.87x, the
Ozaki GEMM 0.93x. A process-wide ``NKI_COMPILE_MODE`` is therefore no
option, and trnblas chooses the allocator per kernel.

Policies (case-insensitive):

- ``auto`` (default): the measured per-kernel table `DEFAULTS`, which has
  linear-scan for ``pair_energy_sym_kernel`` and neuronx-cc allocation for
  every other kernel;
- ``linear``: NKI linear-scan allocation (``enable-alloc=linear``);
- ``neuronx-cc``: the kernel as launched through 0.16.0. trnblas leaves
  ``NKI_COMPILE_MODE`` as it is, so neuronx-cc allocates unless the
  process sets that variable itself.

Sources, highest priority first:

1. :func:`set_allocator` (module level, for the process);
2. the ``TRNBLAS_ALLOCATOR`` environment variable, read at each launch: a
   comma-separated list whose entries are a policy (the default for every
   kernel) or ``pattern=policy`` (``fnmatch`` against the kernel function
   name without its leading underscores), for example
   ``TRNBLAS_ALLOCATOR=neuronx-cc`` or
   ``TRNBLAS_ALLOCATOR=auto,syrk_kernel=linear``;
3. ``auto``.

Within a source, the last matching pattern wins over that source's default.

How a launch gets linear-scan allocation. The kernel is launched as a
distinct kernel object, so it gets its own torch-neuronx registry entry and
eager dispatch cache (keyed by kernel, not by compile mode), and can never
be served the other allocator's NEFF. NKI's own compile and trace caches key
on the pipeline options. NKI compiles at the first call for each input
shape, inside the launch.

- nki >= 0.8: ``kernel.with_allocation(Allocation.LINEAR)`` with the
  fallback off. The kernel itself selects the ``enable-alloc=linear`` compile
  mode, so no environment variable is set.
- nki 0.7 (SDK 2.33.1, as measured in window 9):
  ``kernel.disable_nki_alloc_fallback()``, launched with
  ``NKI_COMPILE_MODE=enable-alloc=linear`` set around the launch (under a
  lock, then restored), because NKI reads the mode from the environment when
  it compiles.

Because NKI's silent fallback is off, a linear-scan allocation failure
raises. trnblas then launches the kernel as shipped (neuronx-cc allocation),
warns once, and does not try linear-scan again for that kernel and those
operand shapes.

This applies to the native TorchNeuron launches only: the eager handles,
the ``trnblas::`` custom ops and the ``trnblas.fp64`` kernels. The XLA
path, the simulator and the CPU paths never see it, and neither does a
``torch.compile`` graph, whose kernels compile after tracing.

One caveat for the nki 0.7 route: ``NKI_COMPILE_MODE`` is process-wide
while it is set, so a kernel that another thread compiles during a
linear-scan launch's first call gets that mode too.
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import threading
import warnings
from collections.abc import Iterable
from typing import Any

import torch

POLICIES = ("auto", "linear", "neuronx-cc")
ENV_VAR = "TRNBLAS_ALLOCATOR"
MODE_ENV = "NKI_COMPILE_MODE"
LINEAR_MODE = "enable-alloc=linear"

# Measured per-kernel defaults of `auto` (trnblas#147, Trn2 window 9: rule
# "bitwise and >= 5% faster at every measured shape"). Kernels not listed
# take neuronx-cc allocation.
DEFAULTS: dict[str, str] = {
    "pair_energy_sym_kernel": "linear",  # 1.17x LNC=2, 1.21x LNC=1, bitwise
}


class AllocatorFallbackWarning(UserWarning):
    """A linear-scan launch failed and ran with neuronx-cc allocation."""


def _check(policy: Any, what: str = "allocator policy") -> str:
    value = policy.strip().lower() if isinstance(policy, str) else None
    if value not in POLICIES:
        raise ValueError(f"{what} must be one of {POLICIES}; got {policy!r}")
    return value


def _patterns(kernels: str | Iterable[str] | None) -> tuple[str, ...] | None:
    if kernels is None:
        return None
    if isinstance(kernels, str):
        kernels = (kernels,)
    pats = tuple(str(k).lstrip("_") for k in kernels)
    if not pats:
        raise ValueError("kernels= needs at least one name or pattern")
    return pats


class _Setting:
    """One source: a default (None = no opinion) and per-kernel overrides."""

    __slots__ = ("default", "overrides")

    def __init__(self, default: str | None = None, overrides: tuple = ()):
        self.default = default
        self.overrides = overrides  # ((pattern, policy), ...), last wins

    def updated(self, policy: str, pats: tuple[str, ...] | None) -> _Setting:
        if pats is None:
            return _Setting(policy, ())
        return _Setting(self.default, self.overrides + tuple((p, policy) for p in pats))

    def lookup(self, name: str) -> str | None:
        for pat, policy in reversed(self.overrides):
            if fnmatch.fnmatchcase(name, pat):
                return policy
        return self.default


_module = _Setting()
_version = 0  # bumped by every set / reset (keys the resolution cache)
_env_cache: dict[str, _Setting] = {}


def _parse_env(raw: str) -> _Setting:
    s = _env_cache.get(raw)
    if s is not None:
        return s
    s = _Setting()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" in entry:
            pat, policy = (x.strip() for x in entry.split("=", 1))
            if not pat.lstrip("_"):
                raise ValueError(f"{ENV_VAR}: empty kernel pattern in {entry!r}")
            s = s.updated(_check(policy, ENV_VAR), _patterns(pat))
        else:
            s = s.updated(_check(entry, ENV_VAR), None)
    _env_cache[raw] = s
    return s


def set_allocator(policy: str, kernels: str | Iterable[str] | None = None) -> None:
    """Set the allocator policy for the process.

    ``kernels=None`` sets the default for every kernel and clears earlier
    per-kernel settings. A name or pattern, or a list of them, sets only the
    matching kernels. ``set_allocator("auto")`` uses the measured table
    whatever ``TRNBLAS_ALLOCATOR`` says. :func:`reset_allocator` hands the
    choice back to the variable.
    """
    global _module, _version
    _module = _module.updated(_check(policy), _patterns(kernels))
    _version += 1


def reset_allocator() -> None:
    """Forget every :func:`set_allocator` call."""
    global _module, _version
    _module = _Setting()
    _version += 1


def kernel_name(kernel: Any) -> str:
    """The name the patterns and `DEFAULTS` match: the kernel function's
    ``__name__`` without its leading underscores."""
    if isinstance(kernel, str):
        return kernel.lstrip("_")
    name = getattr(kernel, "__name__", None) or getattr(
        getattr(kernel, "func", None), "__name__", ""
    )
    return str(name).lstrip("_")


def get_allocator(kernel: Any = None) -> str:
    """The policy a launch of ``kernel`` (a kernel object or its name) would
    use now: ``"linear"`` or ``"neuronx-cc"``, after the ``auto`` table. With
    ``kernel=None``, the configured default (``"auto"`` unless set)."""
    name = None if kernel is None else kernel_name(kernel)
    policy = None
    for source in (_module, _parse_env(os.environ.get(ENV_VAR, ""))):
        policy = source.default if name is None else source.lookup(name)
        if policy is not None:
            break
    policy = policy or "auto"
    if name is None or policy != "auto":
        return policy
    return DEFAULTS.get(name, "neuronx-cc")


# id(kernel) -> (kernel, linear-scan launch object, NKI_COMPILE_MODE to set or None)
_variants: dict[int, tuple[Any, Any, str | None]] = {}
_resolved: dict[tuple, tuple[Any, Any, str | None, str | None]] = {}
_failed: set = set()
_lock = threading.RLock()
_warned_unsupported = False


def _allocation_linear():
    """nki >= 0.8's ``Allocation.LINEAR``, or None."""
    for mod in ("nki.compiler", "nki.framework.kernel"):
        try:
            return __import__(mod, fromlist=["Allocation"]).Allocation.LINEAR
        except (ImportError, AttributeError):
            continue
    return None


def _make_linear(kernel: Any) -> tuple[Any, str | None] | None:
    """(launch object, env mode) for linear-scan allocation of ``kernel``,
    or None when this nki cannot give a distinct one."""
    if hasattr(kernel, "with_allocation"):  # nki >= 0.8: the kernel selects the mode
        linear = _allocation_linear()
        if linear is not None:
            variant = kernel.with_allocation(linear)
            if hasattr(variant, "disable_nki_alloc_fallback"):
                variant = variant.disable_nki_alloc_fallback()
            if variant != kernel:
                return variant, None
    make = getattr(kernel, "disable_nki_alloc_fallback", None)
    if make is not None:  # nki 0.7: the mode comes from NKI_COMPILE_MODE
        variant = make()
        if variant is not kernel and variant != kernel:
            return variant, LINEAR_MODE
    return None


def _linear_variant(kernel: Any):
    """The linear-scan launch object of ``kernel`` (cached, so handles keyed
    on it stay valid), or None if this nki cannot make a distinct one."""
    entry = _variants.get(id(kernel))
    if entry is not None and entry[0] is kernel:
        return entry[1]
    made = _make_linear(kernel)
    if made is None:
        global _warned_unsupported
        if not _warned_unsupported:
            _warned_unsupported = True
            warnings.warn(
                f"trnblas: linear-scan allocation requested for {kernel_name(kernel)!r}, but "
                "this nki cannot make a distinct linear-scan kernel (needs nki >= 0.7: "
                "Kernel.with_allocation or Kernel.disable_nki_alloc_fallback); launching "
                "with neuronx-cc allocation",
                RuntimeWarning,
                stacklevel=4,
            )
        return None
    _variants[id(kernel)] = (kernel, *made)
    return made[0]


def _resolve(kernel: Any) -> tuple[Any, str | None, str | None]:
    """(launch object, compile mode or None, NKI_COMPILE_MODE to set or None)."""
    if kernel is None or torch.compiler.is_compiling():
        return kernel, None, None
    key = (id(kernel), os.environ.get(ENV_VAR, ""), _version)
    hit = _resolved.get(key)
    if hit is not None and hit[0] is kernel:
        return hit[1], hit[2], hit[3]
    out: tuple[Any, str | None, str | None] = (kernel, None, None)
    if get_allocator(kernel) == "linear":
        variant = _linear_variant(kernel)
        if variant is not None:
            out = (variant, LINEAR_MODE, _variants[id(kernel)][2])
    if len(_resolved) > 4096:
        _resolved.clear()
    _resolved[key] = (kernel, *out)
    return out


def resolve(kernel: Any) -> tuple[Any, str | None]:
    """(kernel object to launch, compile mode or None) for ``kernel`` under
    the current policy: ``(kernel, None)`` launches it as is, ``(variant,
    LINEAR_MODE)`` with linear-scan allocation."""
    k, mode, _env = _resolve(kernel)
    return k, mode


@contextlib.contextmanager
def compile_mode(mode: str | None):
    """``NKI_COMPILE_MODE=mode`` for the block (under a lock, restored
    after); ``None`` changes nothing."""
    if mode is None:
        yield
        return
    with _lock:
        saved = os.environ.get(MODE_ENV)
        os.environ[MODE_ENV] = mode
        try:
            yield
        finally:
            if saved is None:
                os.environ.pop(MODE_ENV, None)
            else:
                os.environ[MODE_ENV] = saved


def _shapes(args) -> tuple:
    return tuple(
        (tuple(a.shape), str(a.dtype)) if isinstance(a, torch.Tensor) else repr(a) for a in args
    )


def launch(kernel: Any, fn, *args):
    """``fn(k, *args)`` with ``k`` the launch object of ``kernel`` under the
    current allocator policy. A linear-scan launch that raises is redone as
    ``fn(kernel, *args)`` (neuronx-cc allocation), with one
    `AllocatorFallbackWarning`, and those operand shapes keep neuronx-cc
    allocation from then on."""
    k, mode, env = _resolve(kernel)
    if mode is None:
        return fn(kernel, *args)
    fkey = (id(kernel), _shapes(args)) if _failed else None
    if fkey is not None and fkey in _failed:
        return fn(kernel, *args)
    try:
        with compile_mode(env):
            return fn(k, *args)
    except Exception as exc:
        with _lock:
            _failed.add((id(kernel), _shapes(args)))
        lines = str(exc).splitlines()
        warnings.warn(
            f"trnblas: {kernel_name(kernel)} with linear-scan allocation failed; launching "
            "it with neuronx-cc allocation for these shapes (TRNBLAS_ALLOCATOR=neuronx-cc "
            f"skips the attempt). First error: {type(exc).__name__}: "
            f"{(lines[0] if lines else '')[:200]}",
            AllocatorFallbackWarning,
            stacklevel=3,
        )
        return fn(kernel, *args)


def _call(k, *args):
    return k(*args)


def run(kernel: Any, *args):
    """``kernel(*args)`` under the allocator policy (`launch`): the body of a
    ``trnblas::`` custom op."""
    return launch(kernel, _call, *args)


__all__ = [
    "DEFAULTS",
    "ENV_VAR",
    "LINEAR_MODE",
    "POLICIES",
    "AllocatorFallbackWarning",
    "compile_mode",
    "get_allocator",
    "kernel_name",
    "launch",
    "reset_allocator",
    "resolve",
    "run",
    "set_allocator",
]
