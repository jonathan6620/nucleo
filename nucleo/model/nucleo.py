# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Nucleo, the model of Supplementary Algorithm 1.

`Nucleo` keeps the AlphaFold 3 loop (AF3 Algorithm 1) and changes three steps: the RNA template module
(`RnaTemplateEmbedder`, Supplementary Algorithm 3) replaces the template embedder, the contact map module
(`ContactMapModule`, Supplementary Algorithm 4) runs after the MSA module when the input holds a contact map, and the
chemical mapping head (`ChemicalMappingHead`, Supplementary Algorithm 5) reads each predicted structure. The module
also holds the training step, the switch of the confidence stage and the token mask of the RNA pTM (Supplementary
Algorithm 6).
"""

import random
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from nucleo.model import sample_confidence
from nucleo.model.dell_cache import sampling_cache
from nucleo.model.generator import (
    InferenceNoiseScheduler,
    TrainingNoiseSampler,
    sample_diffusion,
    sample_diffusion_training,
)
from nucleo.model.triangular.layers import LayerNorm
from nucleo.model.utils import simple_merge_dict_list
from nucleo.utils.logger import get_logger
from nucleo.utils.permutation.permutation import SymmetricPermutation
from nucleo.utils.torch_utils import autocasting_disable_decorator

from .modules.confidence import ConfidenceHead
from .modules.conditioning import ContactMapModule
from .modules.diffusion import DiffusionModule
from .modules.embedders import (
    InputFeatureEmbedder,
    RelativePositionEncoding,
)
from .modules.head import DistogramHead, ChemicalMappingHead
from .modules.pairformer import MSAModule, PairformerStack
from .modules.rna_template import RnaTemplateEmbedder
from .modules.primitives import LinearNoBias

logger = get_logger(__name__)


# AF3 atom-level local-attention window sizes. Each query block of
# LOCAL_ATTN_N_QUERIES atoms attends to a centered key window of
# LOCAL_ATTN_N_KEYS atoms. These values are baked into AtomAttentionEncoder's
# default constructor too; keep the three call sites in sync.
LOCAL_ATTN_N_QUERIES = 32
LOCAL_ATTN_N_KEYS = 128


def update_input_feature_dict(input_feature_dict):
    """Add the atom-pair features of the diffusion atom encoder's local attention to `input_feature_dict`, in place.

    d_lm [..., n_blocks, n_queries, n_keys, 3] holds the offsets between reference positions and v_lm
    [..., n_blocks, n_queries, n_keys, 1] the same-reference-space mask, in the dense-trunk layout of
    `rearrange_qk_to_dense_trunk` (blocks of 32 query atoms, windows of 128 key atoms); pad_info records the padding.
    With atom templates in the input it also adds atom_template_d_lm and atom_template_pair_mask_lm
    [..., T, n_blocks, n_queries, n_keys]: the distances and pair masks within each template slot, which the diffusion
    atom encoder reads under atom_template_inject_mode both. Returns the same dict.
    """
    from nucleo.model.modules.transformer import rearrange_qk_to_dense_trunk

    with torch.no_grad():
        # Prepare tensors in dense trunks for local operations
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=LOCAL_ATTN_N_QUERIES,
            n_keys=LOCAL_ATTN_N_KEYS,
            compute_mask=True,
        )
        # Compute atom pair feature
        d_lm = (
            q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        )  # [..., n_blocks, n_queries, n_keys, 3]
        v_lm = (q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()).unsqueeze(
            dim=-1
        )  # [..., n_blocks, n_queries, n_keys, 1]
        input_feature_dict["d_lm"] = d_lm
        input_feature_dict["v_lm"] = v_lm
        input_feature_dict["pad_info"] = pad_info

        # Atom-template chunked pairwise distance + pair mask, in the same
        # local-attention layout as d_lm/v_lm. Consumed by the
        # diffusion-side injection (inject mode 'both') in AtomAttentionEncoder.prepare_cache
        # (frame-invariant: ||p_i - p_j|| is unchanged by per-sample
        # CenterRandomAugmentation, so the same signal reaches every
        # N_sample diffusion trajectory consistently).
        atom_template_coords = input_feature_dict.get("atom_template_coords")
        atom_template_mask = input_feature_dict.get("atom_template_mask")
        if atom_template_coords is not None and atom_template_mask is not None:
            at_q_list, at_k_list, _ = rearrange_qk_to_dense_trunk(
                q=[atom_template_coords, atom_template_mask],
                k=[atom_template_coords, atom_template_mask],
                dim_q=[-2, -1],
                dim_k=[-2, -1],
                n_queries=LOCAL_ATTN_N_QUERIES,
                n_keys=LOCAL_ATTN_N_KEYS,
                compute_mask=False,
            )
            # at_q_list[0]: [..., T, n_blocks, n_queries, 3]
            # at_k_list[0]: [..., T, n_blocks, n_keys, 3]
            at_disp = at_q_list[0][..., None, :] - at_k_list[0][..., None, :, :]
            # → [..., T, n_blocks, n_queries, n_keys, 3]
            atom_template_d_lm = (at_disp**2).sum(dim=-1).sqrt()
            # → [..., T, n_blocks, n_queries, n_keys]
            atom_template_pair_mask_lm = (at_q_list[1][..., None] * at_k_list[1][..., None, :]).to(
                dtype=atom_template_d_lm.dtype
            )
            # → [..., T, n_blocks, n_queries, n_keys]
            input_feature_dict["atom_template_d_lm"] = atom_template_d_lm
            input_feature_dict["atom_template_pair_mask_lm"] = atom_template_pair_mask_lm
        return input_feature_dict


def _token_is_rna(input_feature_dict):
    """Token-level RNA mask [N_token] bool from the atom-level is_rna feature, or None when the feature is absent.

    It is the token set D of the RNA pTM (Supplementary Algorithm 6), which inference reports as ptm_rna.
    """
    is_rna = input_feature_dict.get("is_rna")
    if is_rna is None:
        return None
    a2t = input_feature_dict["atom_to_token_idx"].long()
    out = torch.zeros(input_feature_dict["has_frame"].shape[-1], dtype=torch.bool, device=a2t.device)
    out[a2t[is_rna.bool()]] = True
    return out


class Nucleo(nn.Module):
    """Nucleo (Supplementary Algorithm 1).

    The AlphaFold 3 loop (AF3 Algorithm 1) with the RNA template module in place of the template embedder, the contact
    map module after the MSA module, and the chemical mapping head after the diffusion module. `main_inference_loop`
    predicts and `main_train_loop` runs one training step. `train_confidence_only` selects the confidence stage: the
    trunk runs without gradients and the trainer leaves only the confidence head trainable.
    """

    def __init__(self, configs) -> None:
        super(Nucleo, self).__init__()
        self.configs = configs
        torch.backends.cuda.matmul.allow_tf32 = self.configs.enable_tf32
        # Some constants
        self.enable_diffusion_shared_vars_cache = self.configs.enable_diffusion_shared_vars_cache
        self.enable_efficient_fusion = self.configs.enable_efficient_fusion
        self.N_cycle = self.configs.model.N_cycle
        self.N_model_seed = self.configs.model.N_model_seed
        self.train_confidence_only = configs.train_confidence_only
        if self.train_confidence_only:  # the confidence stage
            assert configs.loss.weight.alpha_diffusion == 0.0
            assert configs.loss.weight.alpha_distogram == 0.0

        # Diffusion scheduler
        self.train_noise_sampler = TrainingNoiseSampler(**configs.train_noise_sampler)
        self.inference_noise_scheduler = InferenceNoiseScheduler(**configs.inference_noise_scheduler)
        self.diffusion_batch_size = self.configs.diffusion_batch_size

        # Model
        self.input_embedder = InputFeatureEmbedder(**configs.model.input_embedder)
        self.relative_position_encoding = RelativePositionEncoding(**configs.model.relative_position_encoding)
        # Dedicated contact-map conditioning module (configs.model.contact_map_module; conditioning.py).
        _cmm_cfg = configs.model.get("contact_map_module", {})
        self.contact_map_module = (
            ContactMapModule(**{k: v for k, v in dict(_cmm_cfg).items() if k != "enable"})
            if bool(_cmm_cfg.get("enable", False))
            else None
        )
        _tpl_cfg = dict(configs.data.get("template", {}))
        if self.contact_map_module is not None:
            # Contacts go to the ContactMapModule only.
            _tpl_cfg["enable_contact"] = False
        self.template_embedder = RnaTemplateEmbedder(
            **configs.model.template_embedder,
            template_configs=_tpl_cfg,
        )
        self.msa_module = MSAModule(
            **configs.model.msa_module,
            msa_configs=configs.data.get("msa", {}),
        )
        self.pairformer_stack = PairformerStack(**configs.model.pairformer)
        self.diffusion_module = DiffusionModule(**configs.model.diffusion_module)
        self.distogram_head = DistogramHead(**configs.model.distogram_head)
        self.confidence_head = ConfidenceHead(**configs.model.confidence_head)
        self.chemical_mapping_head = ChemicalMappingHead(**configs.model.chemical_mapping_head)

        self.c_s, self.c_z, self.c_s_inputs = (
            configs.c_s,
            configs.c_z,
            configs.c_s_inputs,
        )

        self.linear_no_bias_sinit = LinearNoBias(in_features=self.c_s_inputs, out_features=self.c_s)
        self.linear_no_bias_zinit1 = LinearNoBias(in_features=self.c_s, out_features=self.c_z)
        self.linear_no_bias_zinit2 = LinearNoBias(in_features=self.c_s, out_features=self.c_z)
        self.linear_no_bias_token_bond = LinearNoBias(in_features=1, out_features=self.c_z)
        self.linear_no_bias_z_cycle = LinearNoBias(in_features=self.c_z, out_features=self.c_z)
        self.linear_no_bias_s = LinearNoBias(in_features=self.c_s, out_features=self.c_s)
        self.layernorm_z_cycle = LayerNorm(self.c_z)
        self.layernorm_s = LayerNorm(self.c_s)

        # Zero init the recycling layer
        nn.init.zeros_(self.linear_no_bias_z_cycle.weight)
        nn.init.zeros_(self.linear_no_bias_s.weight)

    def _run_conditioning_modules(self, input_feature_dict, s_inputs, s, z, cm_on, inplace_safe, chunk_size):
        """The contact map module (Supplementary Algorithm 4; Supplementary Algorithm 1, lines 12-15): s += Δs, z += Δz.

        Skipped when `cm_on` is False, that is when the model has no contact map module or the input holds no
        contact map. Returns the updated (s, z).
        """
        kw = dict(
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        if cm_on:
            dz, ds = self.contact_map_module(input_feature_dict, s_inputs, s, z, **kw)
            z = z + dz
            s = s + ds
        return s, z

    def get_pairformer_output(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, ...]:
        """
        The trunk: Supplementary Algorithm 1, lines 1-17, from the input features to the single and pair
        representations.

        The steps of the box, in order: input embedding (lines 1-5), zero initialisation (line 6), then per cycle the
        recycling update (lines 8-9), the RNA template module (line 10), the MSA module (line 11), the contact map
        module (lines 12-15) and the Pairformer stack (line 16). The dtype casts, the CPU spill of z_init above 4,096
        tokens and the in-place variants interleaved with these steps manage memory and are not part of the algorithm.
        Only the last cycle carries gradients. In the confidence stage the trunk runs in eval mode and s_inputs is
        detached; with confidence_trunk_dropout_prob the Pairformer stack runs with dropout on that share of samples.

        Args:
            input_feature_dict (dict[str, Any]): input features
            N_cycle (int): number of cycles
            inplace_safe (bool): Whether it is safe to use inplace operations. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.

        Returns:
            Tuple[torch.Tensor, ...]: s_inputs [..., N_token, c_s_inputs], s [..., N_token, c_s],
                z [..., N_token, N_token, c_z]
        """
        freeze_trunk = self.train_confidence_only
        if freeze_trunk:
            self.input_embedder.eval()
            self.template_embedder.eval()
            self.msa_module.eval()
            self.pairformer_stack.eval()
            if self.contact_map_module is not None:
                self.contact_map_module.eval()
            p_drop = float(self.configs.get("confidence_trunk_dropout_prob", 0.0))
            if self.training and self.train_confidence_only and p_drop > 0 and torch.rand(1).item() < p_drop:
                self.pairformer_stack.train()  # as inference_dropout (runner/predict_rna.py)

        # Supplementary Algorithm 1, lines 1-5
        s_inputs = self.input_embedder(
            input_feature_dict, inplace_safe=False, chunk_size=chunk_size
        )  # [..., N_token, 449]

        s_init = self.linear_no_bias_sinit(s_inputs)  #  [..., N_token, c_s]
        # Memory: z_init is [N_token, N_token, c_z]; at 8540 tokens and c_z=128
        # it takes 34.8 GiB in FP32. The broadcast add of the FP32 RPE and
        # token-bond embeddings below upcasts bf16 linear outputs to FP32, so
        # under bf16 autocast s_init and the added terms are cast to bf16.
        _autocast_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
        # Targets with N_token > 4096 use bf16 whatever the autocast state.
        _force_bf16_z = s_init.size(-2) > 4096
        if _autocast_dtype == torch.bfloat16 or _force_bf16_z:
            s_init = s_init.to(torch.bfloat16)
            if _force_bf16_z:
                _autocast_dtype = torch.bfloat16
        z_init = (
            self.linear_no_bias_zinit1(s_init)[..., None, :] + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        )  #  [..., N_token, N_token, c_z]
        if _autocast_dtype == torch.bfloat16:
            z_init = z_init.to(torch.bfloat16)
        if inplace_safe:
            z_init += self.relative_position_encoding(input_feature_dict["relp"])
            z_init += self.linear_no_bias_token_bond(input_feature_dict["token_bonds"].unsqueeze(dim=-1))
        else:
            _rpe = self.relative_position_encoding(input_feature_dict["relp"])
            _tbe = self.linear_no_bias_token_bond(input_feature_dict["token_bonds"].unsqueeze(dim=-1))
            if _autocast_dtype == torch.bfloat16:
                _rpe = _rpe.to(torch.bfloat16)
                _tbe = _tbe.to(torch.bfloat16)
            z_init = z_init + _rpe
            z_init = z_init + _tbe
        # Line 6
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)

        # Under inplace_safe with N_token > 4096 and z_init on a GPU (~17.4 GiB
        # in bf16 at 8540 tokens), keep z_init on CPU during the recycling loop
        # and move it back only
        # for each cycle's add; the template, MSA and pairformer modules do
        # not read it.
        _N_token_outer = z.size(-2)
        _large_spill = inplace_safe and _N_token_outer > 4096 and z_init.is_cuda
        if _large_spill:
            _z_init_device = z_init.device
            _z_init_cpu = z_init.to("cpu", non_blocking=True)
            del z_init
            torch.cuda.empty_cache()

        # Decide explicit profile dropout once per sample (before recycling loop)
        if self.training:
            input_feature_dict["_drop_profile_1D"] = torch.rand(1).item() < self.template_embedder.explicit_dropout_1D
            input_feature_dict["_drop_profile_2D"] = torch.rand(1).item() < self.template_embedder.explicit_dropout_2D

        # Dedicated conditioning module.
        _cm_on = self.contact_map_module is not None and ContactMapModule.has_input(input_feature_dict)

        # Lines 7-18: the recycling loop
        for cycle_no in range(N_cycle):
            with torch.set_grad_enabled(
                self.training
                and (not self.train_confidence_only)
                and cycle_no == (N_cycle - 1)
            ):
                # Recycling update. Out-of-place `z_init + linear(ln(z))` keeps
                # about five pair reps alive at peak (~87 GiB at N=8540 in
                # bf16). Under inplace_safe the update goes through one buffer,
                # so at most layernorm_out + linear_out + z_init are alive.
                if inplace_safe:
                    if _large_spill:
                        # z_init is on CPU; move it back only for the add.
                        # Layernorm and linear run in row chunks in place over
                        # z, so only z and one chunk-sized buffer are alive.
                        _N_token = z.size(-2)
                        _chunk = 2048
                        for _i in range(0, _N_token, _chunk):
                            z[_i : _i + _chunk] = self.layernorm_z_cycle(z[_i : _i + _chunk])
                        for _i in range(0, _N_token, _chunk):
                            z[_i : _i + _chunk] = self.linear_no_bias_z_cycle(z[_i : _i + _chunk])
                        z_init = _z_init_cpu.to(_z_init_device, non_blocking=True)
                        z += z_init
                        # Re-spill for the rest of the cycle (template/msa/
                        # pairformer) so their allocations have headroom.
                        del z_init
                        torch.cuda.empty_cache()
                    else:
                        _z_upd = self.layernorm_z_cycle(z)
                        _z_upd = self.linear_no_bias_z_cycle(_z_upd)
                        _z_upd += z_init
                        z = _z_upd
                    _s_upd = self.layernorm_s(s)
                    _s_upd = self.linear_no_bias_s(_s_upd)
                    _s_upd += s_init
                    s = _s_upd
                else:
                    s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                    z = z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))

                # The template embedder allocates an [N, N, c_z] accumulator
                # even when a sample has no template, 1D, 2D or contact input.
                # For N_token > 4096 without such input it is skipped.
                #
                # With a modality enabled but no content, the template module
                # returns `z` (empty_returns_zero false) and the `z += ...` below
                # doubles the pair rep (see `RnaTemplateEmbedder.forward`,
                # nucleo/model/modules/rna_template.py). The CASP fleet and the
                # specialists trained with this doubling, so it is kept for
                # N_token <= 4096.
                _tpl_has_inputs = (
                    (input_feature_dict.get("n_templates", 0) > 0)
                    or (
                        input_feature_dict.get("profile_1D_mask") is not None
                        and input_feature_dict.get("profile_1D_mask").sum() > 0
                    )
                    or (
                        input_feature_dict.get("profile_2D_mask") is not None
                        and input_feature_dict.get("profile_2D_mask").sum() > 0
                    )
                    or (
                        input_feature_dict.get("contact_map_mask") is not None
                        and input_feature_dict.get("contact_map_mask").sum() > 0
                    )
                )
                _tpl_configured = hasattr(self.configs.data, "template") and (
                    getattr(self.configs.data.template, "enable_3D", False)
                    or getattr(self.configs.data.template, "enable_2D", False)
                    or getattr(self.configs.data.template, "enable_1D", False)
                    or getattr(self.configs.data.template, "enable_contact", False)
                )
                # N_token <= 4096: call the template embedder whenever
                # templates are configured.
                _N_token_outer_tpl = z.size(-2)
                _run_tpl = _tpl_configured and (_tpl_has_inputs or _N_token_outer_tpl <= 4096)

                if inplace_safe:
                    if _run_tpl:
                        _z_tpl = self.template_embedder(
                            input_feature_dict,
                            s_inputs,
                            s,
                            z,
                            pair_mask=input_feature_dict.get("pair_mask"),
                            triangle_multiplicative=self.configs.triangle_multiplicative,
                            triangle_attention=self.configs.triangle_attention,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                        # None = no template content and empty_returns_zero (no 2z doubling).
                        if _z_tpl is not None:
                            z += _z_tpl
                        del _z_tpl
                    z = self.msa_module(
                        input_feature_dict,
                        z,
                        s_inputs,
                        pair_mask=None,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                else:
                    if _run_tpl:
                        _z_tpl = self.template_embedder(
                            input_feature_dict,
                            s_inputs,
                            s,
                            z,
                            pair_mask=input_feature_dict.get("pair_mask"),
                            triangle_multiplicative=self.configs.triangle_multiplicative,
                            triangle_attention=self.configs.triangle_attention,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                        if _z_tpl is not None:
                            z = z + _z_tpl
                        del _z_tpl
                    z = self.msa_module(
                        input_feature_dict,
                        z,
                        s_inputs,
                        pair_mask=None,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )

                # Contacts: the last update before the trunk.
                s, z = self._run_conditioning_modules(
                    input_feature_dict, s_inputs, s, z, _cm_on, inplace_safe, chunk_size
                )

                s, z = self.pairformer_stack(
                    s,
                    z,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )

        if freeze_trunk:
            self.input_embedder.train()
            self.template_embedder.train()
            self.msa_module.train()
            self.pairformer_stack.train()
            if self.contact_map_module is not None:
                self.contact_map_module.train()
            # Detach s_inputs so downstream consumers (e.g. ChemicalMappingHead,
            # ConfidenceHead) cannot backprop gradients into the frozen trunk.
            # s_inputs is computed from input_embedder before the no_grad recycling
            # loop, so it retains a grad_fn that would otherwise leak gradients.
            s_inputs = s_inputs.detach()

        return s_inputs, s, z

    def sample_diffusion(self, **kwargs) -> torch.Tensor:
        """
        Samples diffusion process based on the provided configurations.

        Returns:
            torch.Tensor: The result of the diffusion sampling process.
        """
        _configs = {
            key: self.configs.sample_diffusion.get(key)
            for key in [
                "gamma0",
                "gamma_min",
                "noise_scale_lambda",
                "step_scale_eta",
            ]
        }
        _configs.update(
            {
                "attn_chunk_size": (self.configs.infer_setting.chunk_size if not self.training else None),
                "diffusion_chunk_size": (
                    self.configs.infer_setting.sample_diffusion_chunk_size if not self.training else None
                ),
            }
        )
        skip_amp = self.configs.skip_amp.sample_diffusion
        with sampling_cache(kwargs, enabled=not self.training and skip_amp):
            return autocasting_disable_decorator(skip_amp)(sample_diffusion)(**_configs, **kwargs)

    def run_confidence_head(self, *args, **kwargs):
        """
        Runs the confidence head with optional automatic mixed precision (AMP) disabled.

        Returns:
            Any: The output of the confidence head.
        """
        return autocasting_disable_decorator(self.configs.skip_amp.confidence_head)(self.confidence_head)(
            *args, **kwargs
        )

    def run_chemical_mapping_head(
        self,
        input_feature_dict: dict,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        x_pred_coords: torch.Tensor,
        triangle_multiplicative: str = "torch",
        triangle_attention: str = "torch",
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        noise_level: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Runs the chemical mapping head (Supplementary Algorithm 5; Supplementary Algorithm 1, line 22) on the
        predicted structures x_pred_coords [..., N_sample, N_atom, 3]. Returns (None, None) when the config enables
        neither 1D nor 2D chemical mapping.

        Returns:
            tuple: (profile_1D, profile_2D) where each is a torch.Tensor or None
                - profile_1D: [*, N_token, N_experiments_1D] or None
                - profile_2D: [*, N_token, N_token, N_experiments_2D] or None
        """
        if self.chemical_mapping_head is None:
            return None, None

        # Check if at least one of 1D or 2D chemical mapping is enabled
        # Return (None, None) only when BOTH are disabled or config doesn't exist
        enable_1D = hasattr(self.configs.data, "chemical_mapping") and getattr(
            self.configs.data.chemical_mapping, "enable_1D", False
        )
        enable_2D = hasattr(self.configs.data, "chemical_mapping") and getattr(
            self.configs.data.chemical_mapping, "enable_2D", False
        )

        if not (enable_1D or enable_2D):
            return None, None

        # Chemical mapping head runs under default autocast (mixed precision)
        return self.chemical_mapping_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_mask=input_feature_dict.get("pair_mask"),
            x_pred_coords=x_pred_coords,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            noise_level=noise_level,
        )

    def main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_dict: dict[str, Any],
        N_cycle: int,
        mode: str,
        inplace_safe: bool = True,
        chunk_size: Optional[int] = 4,
        N_model_seed: int = 1,
        symmetric_permutation: SymmetricPermutation = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Main inference loop (multiple model seeds) for Nucleo.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_dict (dict[str, Any]): Label dictionary.
            N_cycle (int): Number of cycles.
            mode (str): Mode of operation (e.g., 'inference').
            inplace_safe (bool): Whether to use inplace operations safely. Defaults to True.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to 4.
            N_model_seed (int): Number of model seeds. Defaults to 1.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object. Defaults to None.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        pred_dicts = []
        log_dicts = []
        time_trackers = []
        for _ in range(N_model_seed):
            pred_dict, log_dict, time_tracker = self._main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=label_dict,
                N_cycle=N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                symmetric_permutation=symmetric_permutation,
            )
            pred_dicts.append(pred_dict)
            log_dicts.append(log_dict)
            time_trackers.append(time_tracker)

        # Combine outputs of multiple models
        def _cat(dict_list, key):
            return torch.cat([x[key] for x in dict_list], dim=0)

        def _list_join(dict_list, key):
            return sum([x[key] for x in dict_list], [])

        all_pred_dict = {
            "coordinate": _cat(pred_dicts, "coordinate"),
            "summary_confidence": _list_join(pred_dicts, "summary_confidence"),
            "full_data": _list_join(pred_dicts, "full_data"),
            "plddt": _cat(pred_dicts, "plddt"),
            "pae": _cat(pred_dicts, "pae"),
            "pde": _cat(pred_dicts, "pde"),
            "resolved": _cat(pred_dicts, "resolved"),
        }

        if hasattr(self.configs.data, "chemical_mapping") and getattr(
            self.configs.data.chemical_mapping, "enable_1D", False
        ):
            all_pred_dict["profile_1D"] = _cat(pred_dicts, "profile_1D")

        if hasattr(self.configs.data, "chemical_mapping") and getattr(
            self.configs.data.chemical_mapping, "enable_2D", False
        ):
            all_pred_dict["profile_2D"] = _cat(pred_dicts, "profile_2D")

        all_log_dict = simple_merge_dict_list(log_dicts)
        all_time_dict = simple_merge_dict_list(time_trackers)
        return all_pred_dict, all_log_dict, all_time_dict

    def _main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_dict: dict[str, Any],
        N_cycle: int,
        mode: str,
        inplace_safe: bool = True,
        chunk_size: Optional[int] = 4,
        symmetric_permutation: SymmetricPermutation = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Main inference loop (single model seed) for Nucleo: Supplementary Algorithm 1 for one seed.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        step_st = time.time()

        log_dict = {}
        pred_dict = {}
        time_tracker = {}

        s_inputs, s, z = self.get_pairformer_output(
            input_feature_dict=input_feature_dict,
            N_cycle=N_cycle,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        if mode == "inference":
            keys_to_delete = []
            for key in input_feature_dict.keys():
                if key.startswith("atom_template_"):
                    continue  # the diffusion module reads these (the atom-template pair channel)
                if "template_" in key or key in [
                    "msa",
                    "has_deletion",
                    "deletion_value",
                    "profile_1D",
                    "profile_1D_mask",
                    "profile_2D",
                    "profile_2D_mask",
                    "deletion_mean",
                    "token_bonds",
                ]:
                    keys_to_delete.append(key)

            for key in keys_to_delete:
                del input_feature_dict[key]
        step_trunk = time.time()
        time_tracker.update({"pairformer": step_trunk - step_st})
        # Sample diffusion
        # [..., N_sample, N_atom, 3]
        N_sample = self.configs.sample_diffusion["N_sample"]
        N_step = self.configs.sample_diffusion["N_step"]

        noise_schedule = self.inference_noise_scheduler(N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype)
        cache = dict()
        if self.enable_diffusion_shared_vars_cache:
            cache["pair_z"] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(
                self.diffusion_module.diffusion_conditioning.prepare_cache
            )(input_feature_dict["relp"], z, False)
            cache["p_lm/c_l"] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(
                self.diffusion_module.atom_attention_encoder.prepare_cache
            )(
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_element"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                "",
                cache["pair_z"],
                False,
                input_feature_dict.get("atom_template_d_lm"),
                input_feature_dict.get("atom_template_pair_mask_lm"),
                input_feature_dict.get("atom_template_inject_mode", "both"),
            )
        else:
            cache["pair_z"] = None
            cache["p_lm/c_l"] = [None, None]
        pred_dict["coordinate"] = self.sample_diffusion(
            denoise_net=self.diffusion_module,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=None if cache["pair_z"] is not None else z,
            pair_z=cache["pair_z"],
            p_lm=cache["p_lm/c_l"][0],
            c_l=cache["p_lm/c_l"][1],
            N_sample=N_sample,
            noise_schedule=noise_schedule,
            inplace_safe=inplace_safe,
            enable_efficient_fusion=self.enable_efficient_fusion,
        )

        step_diffusion = time.time()
        time_tracker.update({"diffusion": step_diffusion - step_trunk})
        # Distogram logits: log contact_probs only, to reduce the dimension
        pred_dict["contact_probs"] = autocasting_disable_decorator(True)(sample_confidence.compute_contact_prob)(
            distogram_logits=self.distogram_head(z),
            **sample_confidence.get_bin_params(self.configs.loss.distogram),
        )  # [N_token, N_token]

        # Confidence logits
        (
            pred_dict["plddt"],
            pred_dict["pae"],
            pred_dict["pde"],
            pred_dict["resolved"],
        ) = self.run_confidence_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            pair_mask=None,
            x_pred_coords=pred_dict["coordinate"],
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

        step_confidence = time.time()
        time_tracker.update({"confidence": step_confidence - step_diffusion})

        # Chemical mapping head (auxiliary).
        pred_dict["profile_1D"], pred_dict["profile_2D"] = self.run_chemical_mapping_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            x_pred_coords=pred_dict["coordinate"],
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

        time_tracker.update({"model_forward": time.time() - step_st})

        # Permutation: when label is given, permute coordinates and other heads
        if label_dict is not None and symmetric_permutation is not None:
            pred_dict, log_dict = symmetric_permutation.permute_inference_pred_dict(
                input_feature_dict=input_feature_dict,
                pred_dict=pred_dict,
                label_dict=label_dict,
            )
            last_step_seconds = step_confidence
            time_tracker.update({"permutation": time.time() - last_step_seconds})

        # Summary Confidence & Full Data
        # Computed after coordinates and logits are permuted
        if label_dict is None:
            interested_atom_mask = None
        else:
            interested_atom_mask = label_dict.get("interested_ligand_mask", None)
        (
            pred_dict["summary_confidence"],
            pred_dict["full_data"],
        ) = autocasting_disable_decorator(True)(sample_confidence.compute_full_data_and_summary)(
            configs=self.configs,
            pae_logits=pred_dict["pae"],
            plddt_logits=pred_dict["plddt"],
            pde_logits=pred_dict["pde"],
            contact_probs=pred_dict.get("per_sample_contact_probs", pred_dict["contact_probs"]),
            token_asym_id=input_feature_dict["asym_id"],
            token_has_frame=input_feature_dict["has_frame"],
            atom_coordinate=pred_dict["coordinate"],
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            atom_is_polymer=1 - input_feature_dict["is_ligand"],
            N_recycle=N_cycle,
            interested_atom_mask=interested_atom_mask,
            return_full_data=True,
            mol_id=(input_feature_dict["mol_id"] if mode != "inference" else None),
            elements_one_hot=(input_feature_dict["ref_element"] if mode != "inference" else None),
            token_is_rna=_token_is_rna(input_feature_dict),
        )

        return pred_dict, log_dict, time_tracker

    def main_train_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: dict[str, Any],
        label_dict: dict,
        N_cycle: int,
        symmetric_permutation: SymmetricPermutation,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Main training loop for Nucleo.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_full_dict (dict[str, Any]): Full label dictionary (uncropped).
            label_dict (dict): Label dictionary (cropped).
            N_cycle (int): Number of cycles.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object.
            inplace_safe (bool): Whether to use inplace operations safely. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
                Prediction, updated label, and log dictionaries.
        """
        s_inputs, s, z = self.get_pairformer_output(
            input_feature_dict=input_feature_dict,
            N_cycle=N_cycle,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

        log_dict = {}
        pred_dict = {}

        cache = dict()
        if self.enable_diffusion_shared_vars_cache:
            cache["pair_z"] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(
                self.diffusion_module.diffusion_conditioning.prepare_cache
            )(input_feature_dict["relp"], z, False)
            cache["p_lm/c_l"] = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(
                self.diffusion_module.atom_attention_encoder.prepare_cache
            )(
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_element"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                "",
                cache["pair_z"],
                False,
                input_feature_dict.get("atom_template_d_lm"),
                input_feature_dict.get("atom_template_pair_mask_lm"),
                input_feature_dict.get("atom_template_inject_mode", "both"),
            )
        else:
            cache["pair_z"] = None
            cache["p_lm/c_l"] = [None, None]
        # Mini-rollout: used for confidence and label permutation
        with torch.no_grad():
            # [..., 1, N_atom, 3]
            N_sample_mini_rollout = self.configs.sample_diffusion["N_sample_mini_rollout"]  # =1
            N_step_mini_rollout = self.configs.sample_diffusion["N_step_mini_rollout"]

            coordinate_mini = self.sample_diffusion(
                denoise_net=self.diffusion_module,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs.detach(),
                s_trunk=s.detach(),
                z_trunk=None if cache["pair_z"] is not None else z.detach(),
                pair_z=None if cache["pair_z"] is None else cache["pair_z"].detach(),
                p_lm=(None if cache["p_lm/c_l"][0] is None else cache["p_lm/c_l"][0].detach()),
                c_l=(None if cache["p_lm/c_l"][1] is None else cache["p_lm/c_l"][1].detach()),
                N_sample=N_sample_mini_rollout,
                noise_schedule=self.inference_noise_scheduler(
                    N_step=N_step_mini_rollout,
                    device=s_inputs.device,
                    dtype=s_inputs.dtype,
                ),
                enable_efficient_fusion=self.enable_efficient_fusion,
            )
            coordinate_mini.detach_()
            pred_dict["coordinate_mini"] = coordinate_mini

            # Permute ground truth to match mini-rollout prediction
            label_dict, perm_log_dict = symmetric_permutation.permute_label_to_match_mini_rollout(
                coordinate_mini,
                input_feature_dict,
                label_dict,
                label_full_dict,
            )
            log_dict.update(perm_log_dict)

        # Confidence: use mini-rollout prediction, and detach token embeddings
        drop_embedding = random.random() < self.configs.model.confidence_embedding_drop_rate
        # When train_confidence_only=True, block gradient flow into the trunk
        # (input_embedder, msa, template, pairformer). Without this, gradients
        # from the confidence loss flow back through s/z/s_inputs and silently
        # update the entire trunk under the small alpha_confidence weight.
        if self.train_confidence_only:
            s_inputs_for_conf = s_inputs.detach()
            s_for_conf = s.detach()
            z_for_conf = z.detach()
        else:
            s_inputs_for_conf = s_inputs
            s_for_conf = s
            z_for_conf = z
        plddt_pred, pae_pred, pde_pred, resolved_pred = self.run_confidence_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs_for_conf,
            s_trunk=s_for_conf,
            z_trunk=z_for_conf,
            pair_mask=None,
            x_pred_coords=coordinate_mini,
            use_embedding=not drop_embedding,
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        pred_dict.update(
            {
                "plddt": plddt_pred,
                "pae": pae_pred,
                "pde": pde_pred,
                "resolved": resolved_pred,
            }
        )

        if self.train_confidence_only:
            # Skip diffusion loss and distogram loss. Return now.
            return pred_dict, label_dict, log_dict

        # Denoising: use permuted coords to generate noisy samples and perform denoising
        # x_denoised: [..., N_sample, N_atom, 3]
        # x_noise_level: [..., N_sample]
        N_sample = self.diffusion_batch_size
        drop_conditioning = random.random() < self.configs.model.condition_embedding_drop_rate
        _, x_denoised, x_noise_level = autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion_training)(
            sample_diffusion_training
        )(
            noise_sampler=self.train_noise_sampler,
            denoise_net=self.diffusion_module,
            label_dict=label_dict,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=None if cache["pair_z"] is not None else z,
            pair_z=cache["pair_z"],
            p_lm=cache["p_lm/c_l"][0],
            c_l=cache["p_lm/c_l"][1],
            N_sample=N_sample,
            diffusion_chunk_size=self.configs.diffusion_chunk_size,
            use_conditioning=not drop_conditioning,
            enable_efficient_fusion=self.enable_efficient_fusion,
        )
        pred_dict.update(
            {
                "distogram": autocasting_disable_decorator(True)(self.distogram_head)(z),
                # [..., N_sample=48, N_atom, 3]: diffusion loss
                "coordinate": x_denoised,
                "noise_level": x_noise_level,
            }
        )

        # Auxiliary chemical mapping head on the denoised structures [..., N_sample, N_atom, 3]; it backpropagates
        # into the diffusion module. The head supervises one sample, the one with the smallest noise level.
        pred_dict["profile_1D"], pred_dict["profile_2D"] = self.run_chemical_mapping_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=z,
            x_pred_coords=x_denoised,
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            noise_level=x_noise_level,
        )

        # Permute symmetric atom/chain in each sample to match true structure
        # Note: currently chains cannot be permuted since label is cropped
        pred_dict, perm_log_dict, _, _ = symmetric_permutation.permute_diffusion_sample_to_match_label(
            input_feature_dict, pred_dict, label_dict, stage="train"
        )
        log_dict.update(perm_log_dict)

        return pred_dict, label_dict, log_dict

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: dict[str, Any],
        label_dict: dict[str, Any],
        mode: str = "inference",
        current_step: Optional[int] = None,
        symmetric_permutation: SymmetricPermutation = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Forward pass of Nucleo.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_full_dict (dict[str, Any]): Full label dictionary (uncropped).
            label_dict (dict[str, Any]): Label dictionary (cropped).
            mode (str): Mode of operation ('train', 'inference', 'eval'). Defaults to 'inference'.
            current_step (Optional[int]): Current training step. Defaults to None.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object. Defaults to None.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
                Prediction, updated label, and log dictionaries.
        """

        assert mode in ["train", "inference", "eval"]
        inplace_safe = not (self.training or torch.is_grad_enabled())
        chunk_size = self.configs.infer_setting.chunk_size if inplace_safe else None
        # Atom-template injection mode: 'input' (the input embedder, embedders.py) or 'both' (also the diffusion
        # atom encoder's pair distances, transformer.py).
        _at_mode = self.configs.data.template.get("atom_template_inject_mode", "both")
        _valid_modes = ("input", "both")
        if _at_mode not in _valid_modes:
            raise ValueError(f"atom_template_inject_mode must be one of {set(_valid_modes)}, got {_at_mode!r}")
        input_feature_dict["atom_template_inject_mode"] = _at_mode
        input_feature_dict = self.relative_position_encoding.generate_relp(input_feature_dict)
        input_feature_dict = update_input_feature_dict(input_feature_dict)

        if mode == "train":
            nc_rng = np.random.RandomState(current_step)
            N_cycle = nc_rng.randint(1, self.N_cycle + 1)
            assert self.training
            assert label_dict is not None
            assert symmetric_permutation is not None

            pred_dict, label_dict, log_dict = self.main_train_loop(
                input_feature_dict=input_feature_dict,
                label_full_dict=label_full_dict,
                label_dict=label_dict,
                N_cycle=N_cycle,
                symmetric_permutation=symmetric_permutation,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        elif mode == "inference":
            pred_dict, log_dict, time_tracker = self.main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=None,
                N_cycle=self.N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                N_model_seed=self.N_model_seed,
                symmetric_permutation=None,
            )
            log_dict.update({"time": time_tracker})
        elif mode == "eval":
            if label_dict is not None:
                assert label_dict["coordinate"].size() == label_full_dict["coordinate"].size()
                label_dict.update(label_full_dict)

            pred_dict, log_dict, time_tracker = self.main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=label_dict,
                N_cycle=self.N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                N_model_seed=self.N_model_seed,
                symmetric_permutation=symmetric_permutation,
            )
            log_dict.update({"time": time_tracker})

        return pred_dict, label_dict, log_dict
