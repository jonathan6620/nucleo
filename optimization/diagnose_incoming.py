"""Compare the failing incoming update with direct matrix equations."""
from __future__ import annotations

import json

import torch
from nucleo.model.modules.pairformer import PairformerBlock

from stages import OUT, Native, diagnostics, reference


def main() -> None:
    c = torch.load(OUT / "capture.pt", map_location="cpu", weights_only=True)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    torch.backends.cuda.matmul.allow_tf32 = False
    b = PairformerBlock(c_z=128, c_s=384).eval().cuda()
    b.load_state_dict(c["state_dict"], strict=True)
    native = Native(OUT / "weights")
    with torch.inference_mode():
        s = c["s"][:128].float().contiguous().cuda()
        z = c["z"][:128, :128].float().contiguous().cuda()
        mask = torch.ones(128, 128, device="cuda")
        seq = torch.ones(128, device="cuda")
        _, z1 = reference(b, s.clone(), z.clone(), 1, "torch")
        _, nr = native.run(s.clone(), z.clone(), mask, seq, 2, False)
        _, ref = reference(b, s.clone(), z.clone(), 2, "torch")
        m = b.tri_mul_in
        normalized = m.layer_norm_in(z1)
        a = m.linear_a_p(normalized) * torch.sigmoid(m.linear_a_g(normalized))
        v = m.linear_b_p(normalized) * torch.sigmoid(m.linear_b_g(normalized))
        gate = torch.sigmoid(m.linear_g(normalized))
        candidates = {}
        for name, equation in {"ATB": "kic,kjc->ijc", "BTA": "kjc,kic->ijc",
                               "ABT": "ikc,jkc->ijc", "BAT": "jkc,ikc->ijc"}.items():
            p = torch.einsum(equation, a, v)
            result = z1 + m.linear_z(m.layer_norm_out(p)) * gate
            candidates[name] = {"native": diagnostics(result, nr),
                                "reference": diagnostics(result, ref)}
        direct = z1 + m(z1.clone(), mask=None, inplace_safe=False,
                         _add_with_inplace=False, triangle_multiplicative="torch")
        d = {"equations": candidates, "noninplace_vs_inplace": diagnostics(direct, ref),
             "native_vs_noninplace": diagnostics(direct, nr)}
        (OUT / "incoming_diagnostic.json").write_text(json.dumps(d, indent=2) + "\n")
        print(json.dumps(d))


if __name__ == "__main__":
    main()
