"""Typed ownership of one fixed native stack DSO per worker process."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from pathlib import Path
from typing import TypeAlias

import torch

TensorBuffers: TypeAlias = Mapping[str, torch.Tensor]


class NativeStack:
    def __init__(self, library: Path, weights: Path) -> None:
        self.lib = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
        self.lib.native_stack_last_error.argtypes = []
        self.lib.native_stack_last_error.restype = ctypes.c_char_p
        self.lib.native_stack_configure.argtypes = [ctypes.c_int, ctypes.c_double]
        self.lib.native_stack_configure.restype = ctypes.c_int
        self.lib.native_stack_init.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.native_stack_init.restype = ctypes.c_int
        self.lib.native_stack_run.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        self.lib.native_stack_run.restype = ctypes.c_int
        self.lib.native_stack_scratch_bytes.argtypes = []
        self.lib.native_stack_scratch_bytes.restype = ctypes.c_size_t
        for name in ("native_stack_memory_generation", "native_stack_scratch_releases"):
            function = getattr(self.lib, name)
            function.argtypes = []
            function.restype = ctypes.c_uint64
        self.lib.native_stack_vmm_inactive.argtypes = []
        self.lib.native_stack_vmm_inactive.restype = ctypes.c_int
        self.lib.native_stack_short_pair.argtypes = [ctypes.c_int]
        self.lib.native_stack_short_pair.restype = ctypes.c_int
        self.lib.native_stack_set_candidate.argtypes = [ctypes.c_int]
        self.lib.native_stack_set_candidate.restype = ctypes.c_int
        self.lib.native_attention_probe.argtypes = (
            [ctypes.c_void_p] * 4
            + [ctypes.c_int] * 3
            + [ctypes.c_size_t] * 2
            + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        self.lib.native_attention_probe.restype = ctypes.c_int
        self.check(self.lib.native_stack_configure(1, 18.0))
        self.prefixes = (ctypes.c_char_p * 2)(b"block0", b"block1")
        self.check(self.lib.native_stack_init(str(weights).encode(), self.prefixes, 2, 1))

    def check(self, code: int) -> None:
        if code:
            raise RuntimeError(self.lib.native_stack_last_error().decode())

    def run(self, buffers: TensorBuffers, stream: int, first: int, count: int) -> None:
        self.check(
            self.lib.native_stack_run(
                buffers["pair"].data_ptr(),
                buffers["single"].data_ptr(),
                buffers["mask"].data_ptr(),
                buffers["seq"].data_ptr(),
                buffers["single"].shape[0],
                first,
                count,
                0,
                0,
                stream,
            )
        )

    def scratch_bytes(self) -> int:
        return int(self.lib.native_stack_scratch_bytes())

    def short_pair(self, tokens: int) -> int:
        return int(self.lib.native_stack_short_pair(tokens))

    def memory_token(self) -> tuple[int, int, int, int]:
        return (
            self.scratch_bytes(),
            int(self.lib.native_stack_memory_generation()),
            int(self.lib.native_stack_scratch_releases()),
            int(self.lib.native_stack_vmm_inactive()),
        )

    def select(self, flags: int) -> None:
        self.check(self.lib.native_stack_set_candidate(flags))
