# Inference-only CPU bond mask

This is an isolated candidate with local CPU contract tests; it has not run a
model or GPU parity test. It retains exactly `data['input_feature_dict']['bond_mask']`
on CPU during the original RNA runner's prediction transfer. It preserves the
tensor, dtype, values, key position and storage. The full CP11 feature is int64
`[22712,22712]`, 4,126,679,552 bytes, SHA256
`da56778ec251a39c43d89e199c2ebda750af49a97a17cba06b730246f23e030e`.
Avoiding that transfer does not establish that a complete full-size prediction
fits the Dell GPU.

The source basis is Nucleo `030a0045a32b4961a38cdaddc690b4726255287a`:
`runner/predict_rna.py:501–521` transfers the data then calls the model with
`mode='inference'`. `nucleo/utils/torch_utils.py:21–33` recursively mutates dict
values, reassigning each tensor's `.to(device)` result; lists and tuples inside a
dict are ignored. `nucleo/model/nucleo.py:1130–1141` dispatches inference without
loss calculation. The only model consumers of the atom-level `bond_mask` are the
bond losses in `nucleo/model/loss_rna.py:1784,1792`. **`token_bonds` is a different
feature used by pair initialization and still transfers normally.**

[bond_mask_transfer.py](bond_mask_transfer.py) pins the complete original runner,
model and transfer source files. `KeepBondMaskCPU(runner)` makes a private globals
dictionary for the unchanged original `predict` code object, changing only its
`to_device` binding. It reapplies the original `no_grad` decorator and installs
the bound method on that one runner instance. The class, model, global transfer
function, training and evaluation paths remain unchanged. Context exit restores
the original bound method, including when prediction raises.

```python
with KeepBondMaskCPU(runner) as adapter:
    prediction = runner.predict(fresh_data)
    transfer_receipt = adapter.snapshot()
```

Before any mutation, the candidate requires a CPU square int64 bond mask and
rejects another reference or overlapping CPU storage anywhere in the input,
including views, ignored lists and shared containers. Ambiguous input is not
silently changed. Eval flags on every submodule and `inference_dropout=False`
are checked at installation and invocation. All other tensor transfers retain
the original order, repeated calls, dict mutations, aliases and ignored values.
No tensor is removed, no activation/parameter cache is created, and no RNG is
drawn by the adapter. The snapshot contains metadata only.

Four meaningful CPU tests execute the pinned original `to_device` and original
`predict` function bodies with fake tensors, comparing the complete nested
mutation/alias structure and ordered transfer calls. They cover repeated tensor
references, shared dictionaries, ignored lists, normal `token_bonds` transfer,
five bond-storage alias cases, invalid/cyclic inputs, instance isolation,
exception restoration, and rejection after a child enters training or dropout
is enabled. These are transfer-contract tests, not simulated biological outputs.
Ruff formatting/checking and strict mypy pass; no Torch/GPU execution is needed.

The next separately audited test uses actual named-axis N128/N256 crops, the
same checkpoint, original resolved ten-recycle/sample-one configuration, and
fresh input/reset for each arm. Restore identical Python/NumPy/Torch CPU/all-CUDA
RNG immediately before every prediction. Compare complete original/candidate
returned trees bitwise, final RNG, and all other input mutations/device metadata;
require the retained mask unchanged on CPU. Run original/changed/original panels
and preserve every failure. No full-size admission or speed claim follows from
the local tests.
