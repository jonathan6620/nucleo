"""Prepare only the released post-CASP Nucleo weights for cf-af3, without PyTorch.

The pinned ColabFold JS converter owns the tensor mapping and the configuration
checks. This reader interprets only the verified release's CPU float storages.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import pickle
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

CHECKPOINT = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
CONVERTER = "bdabd5357b30150fd343540c9ee0487f209ba364339e6e19beac19575a837bf8"
# The pinned converter run on CPU against the release with torch.load(weights_only=True).
RAW_BLOB = "3e71169b93b6e6ee83ccc17e898c1897abfe37928a2f0c118c3af537ac69e0e1"


def digest(stream: BinaryIO) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def tensor(
    storage: bytes,
    offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    hooks: dict[Any, Any],
) -> np.ndarray[Any, np.dtype[np.float32]]:
    if offset or requires_grad or hooks or len(storage) != 4 * math.prod(shape):
        raise ValueError("Unexpected Nucleo tensor descriptor")
    array = np.ndarray(
        shape, dtype="<f4", buffer=storage, strides=tuple(i * 4 for i in stride)
    )
    if not array.flags.c_contiguous:
        raise ValueError("Expected a contiguous Nucleo tensor")
    return array


class ReleaseReader(pickle.Unpickler):
    """Allow only three inert replacements after verifying the whole archive."""

    def __init__(self, archive: zipfile.ZipFile):
        super().__init__(io.BytesIO(archive.read("archive/data.pkl")))
        self.archive = archive

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor
        if (module, name) == ("torch", "FloatStorage"):
            return "float32"
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        raise pickle.UnpicklingError(f"Unexpected checkpoint global {module}.{name}")

    def persistent_load(self, pid: Any) -> bytes:
        kind, dtype, key, location, size = pid
        if (kind, dtype, location) != (
            "storage",
            "float32",
            "cpu",
        ) or not key.isdecimal():
            raise pickle.UnpicklingError("Unexpected storage type")
        data = self.archive.read(f"archive/data/{key}")
        if len(data) != 4 * size:
            raise ValueError("Storage size mismatch")
        return data


def prepare(checkpoint: Path, converter: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    code = converter.read_bytes()
    if hashlib.sha256(code).hexdigest() != CONVERTER:
        raise ValueError("Converter checksum mismatch")
    with checkpoint.open("rb") as f:
        if digest(f) != CHECKPOINT:
            raise ValueError("Expected the published nucleo_post_casp.pt checkpoint")
        f.seek(0)
        with zipfile.ZipFile(f) as archive:
            if archive.read("archive/byteorder") != b"little":
                raise ValueError("Unexpected archive byte order")
            ckpt = ReleaseReader(archive).load()
    # Execute the exact checked bytes under a library name, never its torch-based CLI.
    module: dict[str, Any] = {
        "__name__": "nucleo_converter",
        "__file__": str(converter),
    }
    exec(compile(code, str(converter), "exec"), module)
    records, stats = module["convert_state_dict"](
        ckpt["model"], nucleo_config=ckpt["nucleo_config"]
    )
    counts = tuple(
        stats[k]
        for k in (
            "total_checkpoint_tensors",
            "mapped_checkpoint_tensors",
            "skipped_checkpoint_tensors",
            "unaccounted_tensors",
            "exported_haiku_records",
        )
    )
    if counts != (4712, 4083, 629, 0, 361):
        raise ValueError(f"Unexpected converter coverage {counts}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        raw = Path(tmp) / "nucleo1.bin"
        module["write_blob"](raw, records)
        with raw.open("rb") as stream:
            if digest(stream) != RAW_BLOB:
                raise ValueError("Output differs from the reference conversion")
        stats["raw_sha256"] = RAW_BLOB
        blob = raw.with_suffix(".bin.zst")
        subprocess.run(
            ["zstd", "-q", "-T2", "-3", str(raw), "-o", str(blob)], check=True
        )
        subprocess.run(["zstd", "-qt", str(blob)], check=True)
        with blob.open("rb") as b:
            stats["blob_sha256"] = digest(b)
        stats.update(
            checkpoint_sha256=CHECKPOINT,
            converter_sha256=CONVERTER,
            numpy_version=np.__version__,
            torch_available=importlib.util.find_spec("torch") is not None,
        )
        output.mkdir()
        blob.rename(output / blob.name)
        (output / "conversion.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if not isinstance(v, dict)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("converter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.checkpoint, args.converter, args.output)
