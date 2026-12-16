# Related optimization projects

Checked 16 December 2026, before this fork was created.

## Existing Nucleo forks

The [public fork network](https://github.com/RNA-Structure-AI-HHMI/nucleo/forks)
contained seven forks. GitHub API branch listing and comparison against upstream
`main` found only `main` in each fork and zero commits ahead of upstream:

| Fork owner | Commits behind upstream |
|---|---:|
| Chunde | 0 |
| LiZhang30 | 2 |
| wenliangz | 2 |
| ONERAI | 2 |
| chaitjo | 3 |
| Walnosimaj | 5 |
| avilella | 6 |

No additional optimization implementation was found in those inspected branches.
This is a dated public-repository check, not a claim about private or future work.

## Closest implementations

| Project | Relevant approach | Relationship to this work |
|---|---|---|
| [sokrypton/colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) | Standalone C++/CUDA inference, including Protenix-2; no Python/PyTorch at runtime | Source already being adapted. Tested revisions are pinned, rather than following changing main. Nucleo-specific modules and production equivalence still need validation. |
| [NVIDIA BioNeMo Inference Runtime](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime) | Protenix support with fused kernels and CUDA graphs while retaining PyTorch nn.Modules | Evaluate before further custom implementation. No Nucleo adapter was found in the inspected README/tree at `4a7516e0115611c78cba516663bab50da978babe`. Its published benchmark gains do not establish gains for Nucleo or this laptop. |
| [ByteDance Protenix](https://github.com/bytedance/Protenix/blob/main/docs/training_inference_instructions.md) | Existing CuEq kernels, fusion and diffusion caching | Preserve these in the baseline; comparisons against an unnecessarily slow uncached original would overstate gains. |

BioNeMo's [benchmark documentation](https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime/blob/main/docs/ref/benchmark.md)
is useful for understanding its comparison setup. First compare its adapter
boundaries against Nucleo's checkpoint, RNA conditioning and sampler; only then
choose whether to reuse it, continue standalone CUDA work, or combine both.
