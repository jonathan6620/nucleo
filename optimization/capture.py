"""Capture the actual first trunk-block boundary after templates, MSA and contacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import profiled_predict
import torch

ROOT = Path(__file__).resolve().parent


class Captured(BaseException):
    pass


original = profiled_predict.upstream.NucleoInferenceRunner.predict


def predict(self: Any, data: Any) -> Any:
    model = getattr(self.model, "module", self.model)
    block = model.pairformer_stack.blocks[0]

    def capture(module: Any, args: Any, kwargs: Any) -> None:
        s, z = args[:2]
        result = {
            "s": s.detach().cpu(),
            "z": z.detach().cpu(),
            "state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()},
        }
        torch.save(result, ROOT / "export/capture.pt")
        (ROOT / "export/capture.json").write_text(
            json.dumps(
                {
                    "boundary": (
                        "first main Pairformer block, cycle 0, "
                        "after RNA template/MSA/contact modules"
                    ),
                    "s_shape": list(s.shape),
                    "z_shape": list(z.shape),
                    "s_dtype": str(s.dtype),
                    "z_dtype": str(z.dtype),
                    "tf32": torch.backends.cuda.matmul.allow_tf32,
                    "triangle_multiplicative": str(self.configs.triangle_multiplicative),
                    "triangle_attention": str(self.configs.triangle_attention),
                    "weights": len(result["state_dict"]),
                    "full_prediction": False,
                },
                indent=2,
            )
            + "\n"
        )
        raise Captured()

    handle = block.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        return original(self, data)
    finally:
        handle.remove()


profiled_predict.upstream.NucleoInferenceRunner.predict = predict
if __name__ == "__main__":
    try:
        profiled_predict.upstream.run()
    except Captured:
        print("Actual trunk block captured; no full prediction requested.", flush=True)
