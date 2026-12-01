"""NKI address-rotation policy for the kernels trnblas launches (#143).

By default (``AddressRotation.AUTO``) NKI opts every memory location with a
fixed address out of the backend's address rotation, so a tile kernel's
per-k-step load buffers are reused in place and the DMA of step k+1 waits for
the matmul of step k. ``ENABLE`` keeps rotation on for every memloc. On the
window-9 Trn2 box (SDK 2.33.1, nki 0.7.0) that made the fp32 GEMM tile
kernels 3.03-4.28x faster with bitwise-equal outputs and no kernel change,
measured on standalone ``CompileOptions`` NEFF builds.

Fixed addresses come from NKI's linear-scan allocator. On the TorchNeuron
path NKI compiles a kernel with neuronx-cc allocation and scheduling instead
(``CompileKernel`` applies ``disable_backend_optimizations()`` unless
``NKI_COMPILE_MODE`` selects a mode), so no memloc has a fixed address,
``AUTO`` already leaves rotation on, and ``ENABLE`` emits the same BIR: there
the policy changes nothing (measured on Trn2 for every trnblas kernel, #147).
It changes the kernel under ``NKI_COMPILE_MODE=enable-alloc=linear`` or a
standalone NKI build (``scripts/probe_rotation.py`` measures both).

The policy is applied to the ``@nki.jit`` kernel object at launch time with
``Kernel.with_address_rotation`` (nki >= 0.7). NKI keys its compile cache on
the policy and its BIR, so a policy that changes the kernel compiles a new
NEFF instead of reusing the old one.

Policies (case-insensitive):

- ``auto`` (default): launch each kernel as trnblas defines it. Today every
  trnblas kernel uses NKI's own ``AUTO``, so ``auto`` changes nothing.
- ``enable`` / ``disable``: force rotation on / off.

Sources, highest priority first:

1. :func:`address_rotation` (a context manager, for one call or one block);
2. :func:`set_address_rotation` (module level, for the process);
3. the ``TRNBLAS_ADDRESS_ROTATION`` environment variable, read at each launch;
4. ``auto``.

Within a source, ``kernels=`` patterns (``fnmatch`` against the kernel
function name without its leading underscore, e.g. ``"gemm_kernel_*"``,
``"gemm_lnc*"``, ``"syrk_kernel"``, ``"pair_energy_sym_kernel"``,
``"ozaki_*"``, ``"fp64_*"``) override that source's default for the
matching kernels; the last matching pattern wins.

The knob only reaches device launches: the simulator, the PyTorch backend
and the CPU reference paths never see it.
"""

from __future__ import annotations

import contextlib
import contextvars
import fnmatch
import os
import threading
import warnings
from collections.abc import Iterable
from typing import Any

POLICIES = ("auto", "enable", "disable")
ENV_VAR = "TRNBLAS_ADDRESS_ROTATION"


def _check(policy: Any, what: str = "address rotation policy") -> str:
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
_scoped: contextvars.ContextVar[_Setting | None] = contextvars.ContextVar(
    "trnblas_address_rotation", default=None
)


def set_address_rotation(policy: str, kernels: str | Iterable[str] | None = None) -> None:
    """Set the process-wide address-rotation policy.

    ``kernels=None`` sets the default for every kernel and clears earlier
    per-kernel settings; a name or pattern (or a list of them) sets only the
    matching kernels. ``set_address_rotation("auto")`` launches the shipped
    kernels whatever the environment variable says;
    :func:`reset_address_rotation` hands the choice back to the variable.
    """
    global _module
    _module = _module.updated(_check(policy), _patterns(kernels))


def reset_address_rotation() -> None:
    """Forget every :func:`set_address_rotation` call (the environment
    variable and any active :func:`address_rotation` scope still apply)."""
    global _module
    _module = _Setting()


@contextlib.contextmanager
def address_rotation(policy: str, kernels: str | Iterable[str] | None = None):
    """Apply ``policy`` to the launches inside the ``with`` block (this
    thread / async task only); nested scopes stack."""
    base = _scoped.get() or _Setting()
    token = _scoped.set(base.updated(_check(policy), _patterns(kernels)))
    try:
        yield
    finally:
        _scoped.reset(token)


def kernel_name(kernel: Any) -> str:
    """The name the ``kernels=`` patterns match: the kernel function's
    ``__name__`` without its leading underscores."""
    name = getattr(kernel, "__name__", None) or getattr(
        getattr(kernel, "func", None), "__name__", ""
    )
    return str(name).lstrip("_")


def get_address_rotation(kernel: Any = None) -> str:
    """The policy a launch of ``kernel`` (a kernel object or its name; None
    for the default of every kernel) would use right now."""
    name = kernel if isinstance(kernel, str) or kernel is None else kernel_name(kernel)
    name = name.lstrip("_") if isinstance(name, str) else ""
    for source in (_scoped.get(), _module):
        if source is not None:
            found = source.lookup(name)
            if found is not None:
                return found
    env = os.environ.get(ENV_VAR, "").strip()
    return _check(env, ENV_VAR) if env else "auto"


_variants: dict[tuple[int, str], tuple[Any, Any]] = {}
_lock = threading.Lock()
_warned_unsupported = False


def _enum(policy: str):
    try:
        from nki.compiler import AddressRotation
    except ImportError:
        from nki.framework.kernel import AddressRotation
    return AddressRotation(policy)


def apply(kernel: Any) -> Any:
    """``kernel`` with the current policy applied: the same object for
    ``auto``, else a cached ``kernel.with_address_rotation(...)`` variant
    (one per kernel and policy, so torch-neuronx handles keyed on the
    kernel object stay valid). A kernel without the nki >= 0.7 method is
    returned unchanged, with one warning."""
    policy = get_address_rotation(kernel)
    if policy == "auto" or kernel is None:
        return kernel
    if not hasattr(kernel, "with_address_rotation"):
        global _warned_unsupported
        if not _warned_unsupported:
            _warned_unsupported = True
            warnings.warn(
                f"trnblas: address rotation {policy!r} requested, but this nki has no "
                "Kernel.with_address_rotation (nki >= 0.7); launching unchanged",
                RuntimeWarning,
                stacklevel=3,
            )
        return kernel
    key = (id(kernel), policy)
    entry = _variants.get(key)
    if entry is None or entry[0] is not kernel:
        with _lock:
            entry = _variants.get(key)
            if entry is None or entry[0] is not kernel:
                entry = (kernel, kernel.with_address_rotation(_enum(policy)))
                _variants[key] = entry
    return entry[1]


__all__ = [
    "ENV_VAR",
    "POLICIES",
    "address_rotation",
    "apply",
    "get_address_rotation",
    "kernel_name",
    "reset_address_rotation",
    "set_address_rotation",
]
