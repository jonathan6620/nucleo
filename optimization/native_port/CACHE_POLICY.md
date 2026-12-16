# Diffusion crop protocol: cache and precision

Source review on16December2026, before any native denoiser benchmark: `configs_inference.py` defaults both `enable_diffusion_shared_vars_cache` and `enable_efficient_fusion` to true. `configs_inference_rna.py` inherits those defaults; `runner/predict_rna.py:1019` merges them into its inference config. The retained CP11 capture CLI has no override for these flags. The next actual capture must verify and record the fully resolved configuration rather than assume uncached production execution.

The first native ABI deliberately implements an uncached FP32 unit comparison. Its preparation executes inside every call. This does not establish production speed against an original runner whose shared work is cached. Capturing a cached original call then silently dropping its cache inputs would change the reference. Either retain cached entry evidence and compare original cached/uncached outputs under matched FP32 preparation, or declare a derived uncached capture protocol. Shared-cache integration and a matched cached comparison remain required before production/whole-fold performance claims.

The pinned runner uses FP32 diffusion (skip_amp=True) for every size up to3,840 tokens, including the128/256-token crops and1434-token parent. Only targets above3,840 switch sample diffusion to AMP. The crop comparison therefore retains the parent FP32 policy naturally; it must still record the resolved flag through cache preparation and the actual first denoiser call. The earlier draft's statement that these smaller crops could switch to BF16 was incorrect and was corrected against runner lines718–725 before any capture or benchmark. Widening an already BF16-prepared cache is not an original FP32 cache. The original sampler's schedule values, RNG and configured recycle count remain unchanged unless an explicit new protocol says otherwise.

Raw CPU features, the first Pairformer input and a post-trunk denoiser entry are distinct artifacts. No post-trunk/denoiser-entry artifact currently exists. C14's trunk-only memory fit does not establish that full features and all model weights fit on Dell. A source-defined crop must enumerate named axes and preserve/remap atom/token/MSA/template/contact fields; unknown fields must stop derivation rather than be cropped by matching dimensions.

Pinned Nucleo revision: `030a0045a32b4961a38cdaddc690b4726255287a`.

| Source | SHA256 |
| --- | --- |
| configs/configs_inference.py | 256447468a9ebaf71803308af55700d22ae4c936cbdf139f713295ee15a73aa3 |
| configs/configs_inference_rna.py | e988fce384172affb25afce27d130bbe9626c2797e8371840337dfac31af8162 |
| runner/predict_rna.py | e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8 |
